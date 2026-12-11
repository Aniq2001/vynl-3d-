"""Live update core: signed manifest, safe unpack, staging (no Qt, stdlib only).

The app downloads a code-only zip and stages it as ``app.next``; the launcher
swaps the folders at the next start.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import ed25519

BASE_URL = "https://github.com/Anthony03s/postterra-sketchmapper-updates/releases/download/live/"
# The public half of the owner's update-signing key (made 2026-12-11 by `publish_update.py --make-key`).
PUBLIC_KEY: bytes = bytes.fromhex("4b1850320496f68690b70235d3487dce90836116912696ce178c9f89795d50e8")
MUTEX_NAME = "Local\\PostTerraSketchMapper.App"
_ZIP_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class UpdateError(Exception):
    pass


def base_url() -> str:
    return os.environ.get("POSTTERRA_UPDATE_URL") or BASE_URL


@dataclass(frozen=True)
class Manifest:
    format: int
    build: str
    version: str
    commit: str
    built_at: str
    runtime_id: str
    zip: str
    size: int
    sha256: str
    setup: dict | None


def parse_manifest(data: bytes, signature: bytes, public: bytes = None) -> Manifest:
    if public is None:
        public = PUBLIC_KEY
    try:
        sig = bytes.fromhex(bytes(signature).decode("ascii").strip())
    except (ValueError, UnicodeDecodeError):
        raise UpdateError("The update signature is not valid.") from None
    if len(sig) != 64 or not ed25519.verify(public, data, sig):
        raise UpdateError("The update is not signed by PostTerra.")
    try:
        d = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise UpdateError("The update list is not readable.") from None
    if not isinstance(d, dict):
        raise UpdateError("The update list is not readable.")
    if d.get("format") != 1 or isinstance(d.get("format"), bool):
        raise UpdateError("This update needs a newer app.")
    strs = ("build", "version", "commit", "built_at", "runtime_id", "zip", "sha256")
    for k in strs + ("size",):
        if k not in d:
            raise UpdateError(f"The update list is missing '{k}'.")
    for k in strs:
        if not isinstance(d[k], str) or not d[k]:
            raise UpdateError(f"The update list has a bad '{k}'.")
    if not isinstance(d["size"], int) or isinstance(d["size"], bool) or d["size"] <= 0:
        raise UpdateError("The update list has a bad 'size'.")
    setup = d.get("setup")
    if setup is not None and not isinstance(setup, dict):
        raise UpdateError("The update list has a bad 'setup'.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", d["sha256"]):
        raise UpdateError("The update list has a bad 'sha256'.")
    z = d["zip"]
    if not _ZIP_RE.match(z) or z != f"app-{d['build']}.zip":
        raise UpdateError("The update file name is not allowed.")
    return Manifest(1, d["build"], d["version"], d["commit"], d["built_at"], d["runtime_id"],
                    z, d["size"], d["sha256"].lower(), setup)


def _when(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def newer(m: Manifest, current_build: str | None) -> bool:
    """True when the manifest's built_at is later than current_build (a built_at)."""
    if not current_build:
        return True
    try:
        return _when(m.built_at) > _when(current_build)
    except ValueError:
        return False


def install_dir() -> Path | None:
    """The installed app's folder (the exe beside runtime\\ and app\\, this code in app\\), else None (dev copy).

    The launcher runs Python inside its own process, so sys.executable is <install>\\PostTerra SketchMapper.exe (or
    the safe-graphics exe); jobs started with runtime\\python.exe or pythonw.exe count too."""
    exe_dir = Path(sys.executable).resolve().parent
    if exe_dir.name.lower() == "runtime":
        exe_dir = exe_dir.parent
    app = Path(__file__).resolve().parent.parent
    if app.name.lower() != "app" or not _same_path(app.parent, exe_dir):
        return None
    if not (exe_dir / "runtime").is_dir():
        return None
    return exe_dir


def _same_path(a: Path, b: Path) -> bool:
    return os.path.normcase(str(a)) == os.path.normcase(str(b))


def current_build(install: Path) -> dict | None:
    try:
        text = (Path(install) / "app" / "postterra_sketchmapper" / "BUILD.txt").read_text(encoding="utf-8")
    except OSError:
        return None
    out = {}
    for line in text.splitlines():
        k, sep, v = line.partition("=")
        if sep and k.strip() in ("build", "commit", "built_at"):
            out[k.strip()] = v.strip()
    return out if out.get("build") else None


def runtime_id(install: Path) -> str:
    try:
        return (Path(install) / "runtime" / "runtime-id.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _bad_file(install: Path) -> Path:
    return Path(install) / "updates" / "bad.txt"


def bad_builds(install) -> set[str]:
    try:
        text = _bad_file(install).read_text(encoding="utf-8")
    except OSError:
        return set()
    return {ln.strip() for ln in text.splitlines() if ln.strip()}


def mark_bad(install, build: str) -> None:
    if build in bad_builds(install):
        return
    p = _bad_file(install)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(build + "\n")


def _bad_name(name: str) -> bool:
    n = name.replace("\\", "/")
    if not n or n.startswith("/") or re.match(r"^[A-Za-z]:", n) or "\x00" in n:
        return True
    return ".." in n.split("/")


def safe_unpack(zip_path: Path, dest: Path, max_bytes: int = 64 * 2**20, max_files: int = 5000) -> int:
    """Unpack a zip with limits; on any problem nothing is left behind."""
    dest = Path(dest)
    written: list[Path] = []
    made_dest = not dest.exists()
    try:
        with zipfile.ZipFile(zip_path) as z:
            infos = z.infolist()
            files = [i for i in infos if not i.is_dir()]
            if len(files) > max_files:
                raise UpdateError("The update has too many files.")
            if sum(i.file_size for i in files) > max_bytes:
                raise UpdateError("The update is too big.")
            for i in infos:
                if _bad_name(i.filename):
                    raise UpdateError("The update has a file with an unsafe name.")
            dest.mkdir(parents=True, exist_ok=True)
            root = dest.resolve()
            total = 0
            for i in files:
                target = (dest / i.filename.replace("\\", "/")).resolve()
                if root != target and root not in target.parents:
                    raise UpdateError("The update has a file with an unsafe name.")
                target.parent.mkdir(parents=True, exist_ok=True)
                written.append(target)
                with z.open(i) as src, open(target, "wb") as out:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise UpdateError("The update is too big.")
                        out.write(chunk)
        return len(files)
    except UpdateError:
        _undo(dest, written, made_dest)
        raise
    except (zipfile.BadZipFile, OSError, RuntimeError, EOFError) as e:
        _undo(dest, written, made_dest)
        raise UpdateError("The update file could not be unpacked.") from e


def _undo(dest: Path, written: list, made_dest: bool) -> None:
    if made_dest:
        shutil.rmtree(dest, ignore_errors=True)
        return
    for p in written:
        try:
            p.unlink()
        except OSError:
            pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage(install: Path, zip_path: Path, m: Manifest) -> Path:
    install, zip_path = Path(install), Path(zip_path)
    nxt, tmp = install / "app.next", install / "app.next.tmp"
    if zip_path.stat().st_size != m.size:
        raise UpdateError("The downloaded update has the wrong size.")
    if _sha256(zip_path) != m.sha256.lower():
        raise UpdateError("The downloaded update is damaged.")
    shutil.rmtree(nxt, ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        safe_unpack(zip_path, tmp)
        os.replace(tmp, nxt)
        (nxt / "READY").write_text(m.build, encoding="utf-8")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(nxt, ignore_errors=True)
        raise
    return nxt


def staged_build(install) -> str | None:
    try:
        text = (Path(install) / "app.next" / "READY").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


def pending(install) -> bool:
    return staged_build(install) is not None


def clear_pending(install) -> None:
    for name in ("app.next", "app.next.tmp"):
        shutil.rmtree(Path(install) / name, ignore_errors=True)


def carry_over(install) -> None:
    """Copy big art folders from app.prev into app where missing."""
    install = Path(install)
    prev, cur = install / "app.prev", install / "app"
    if not prev.is_dir() or not cur.is_dir():
        return
    from . import khubaib  # lazy: needs numpy
    pkg = Path(__file__).resolve().parent
    rels = [Path("postterra_sketchmapper") / "icons" / "design_tiles"]
    try:
        rels.append(Path("postterra_sketchmapper") / (Path(khubaib.FIGURES) / "cut").relative_to(pkg))
    except ValueError:
        pass
    for rel in rels:
        src = prev / rel
        if src.is_dir():
            _copy_missing(src, cur / rel)


def _copy_missing(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            _copy_missing(item, target)
        elif not target.exists():
            try:
                shutil.copy2(item, target)
            except OSError:
                pass


def hold_running_mutex():
    """Create the 'app is running' mutex; keep the handle for the process lifetime."""
    if not sys.platform.startswith("win"):
        return None
    try:
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        return k32.CreateMutexW(None, False, MUTEX_NAME) or None
    except Exception:
        return None
