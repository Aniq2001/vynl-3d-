"""Publish the app's code as a signed update that installed copies of PostTerra SketchMapper download by themselves.

    python tools/publish_update.py [repo]          # one run (the auto-sync starts it after each push)
    python tools/publish_update.py --make-key      # once: the signing key; prints the public key for the app
    python tools/publish_update.py --create        # once: the public updates repository and its 'live' release
    python tools/publish_update.py --setup <exe>   # after a setup is built: upload it, its runtime becomes the
                                                   # reference, and the code is published again on that runtime
    python tools/publish_update.py --folder <dir>  # publish into a folder instead of GitHub (checks)
    python tools/publish_update.py --reference <packaged folder>   # check with this packaged app's runtime

A run does nothing when the app's files (postterra_sketchmapper/, not *.md) are the same as the last published
commit's (with the same reference runtime and setup), when a pytest run or a package build is busy on this PC, when
the folder is not on master, or when there is no packaged runtime to check with. Otherwise, at below-normal priority
and without windows: `git archive` of the commit into a temp folder, build app\\ from it (BUILD.txt, the Rust engine),
compile it and start it offscreen on the reference runtime (draw a building, render, save and open a project), pack
exactly the files that passed, then upload the zip, manifest.json.sig and manifest.json (Ed25519-signed), and delete
zips beyond the newest three. Every outcome is one line in .git/live-update.log. The GitHub sign-in comes from Git's
credential helper and stays in memory; neither it nor the signing key is ever printed or logged.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_package as bp  # noqa: E402
import build_rust  # noqa: E402
from postterra_sketchmapper import ed25519, liveupdate  # noqa: E402

NAME = bp.NAME
APP_DATA = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / NAME
KEY_PATH = APP_DATA / "update-signing.key"
# reference\ (exe + runtime of the last --setup, its setup.json), check\ (the check runs there), work\ (the build),
# rust-target\ (cargo's build folder, kept so a changed engine builds quickly)
LIVE_DIR = APP_DATA / "live-update"

UPDATES_REPO = "Anthony03s/postterra-sketchmapper-updates"
UPDATES_TAG = "live"
API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"

MANIFEST = "manifest.json"
SIGNATURE = "manifest.json.sig"
RECORD = "live-update.json"  # in .git: the last published commit and build
FAILED = "live-update-failed.json"  # in .git: the commit whose check failed last (tried again after an hour)
LOCK = "live-update.lock"
LOG = "live-update.log"
FILES_LIST = "app-files.json"  # in the check folder: the files of check\app that passed, with their sha256
KEEP_ZIPS = 3
LOCK_STALE_S = 15 * 60
RETRY_FAILED_S = 60 * 60
CARGO_TIMEOUT_S = 10 * 60
ENGINE_CACHE_KEEP = 3  # built Rust engines kept in live-update\rust-cache\<source hash>\
LOG_MAX_BYTES = 512 * 1024
CHECK_OK = "UPDATE CHECK OK"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
QUIET = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) | NO_WINDOW

_SECRETS: set[str] = set()  # the token and the key's hex: cut from anything logged or printed, should one slip in


class PublishError(Exception):
    pass


# ---------------------------------------------------------------------------------------------- the check
CHECK_CODE = r"""
import os, sys, tempfile
from pathlib import Path
from PySide6 import QtWidgets
app = QtWidgets.QApplication(sys.argv[:1])
import shapely
from postterra_sketchmapper import gui
from postterra_sketchmapper.project import Project
win = gui.MainWindow()
win.synchronous = True  # nobody is there to answer a question
win.show()
app.processEvents()
win.project.add_building(shapely.box(0, 0, 12, 8), 6.0)
redraw = getattr(win, "_after_model_change", None)
if redraw is not None:
    redraw()
win.plotter.render()
app.processEvents()
with tempfile.TemporaryDirectory(prefix="ptsm_check_", ignore_cleanup_errors=True) as tmp:
    path = Path(tmp) / "check.ptsm"
    win.project.save(path)
    n = len(Project.open(path).buildings)
    assert n == 1, f"the saved project opened with {n} buildings"
win.close()
app.processEvents()
print("UPDATE CHECK OK", flush=True)
os._exit(0)
"""


def _check_python(check_dir: Path) -> Path:
    """The Python that compiles the app for the check: the reference runtime's own."""
    return Path(check_dir) / "runtime" / "python.exe"


def _check_command(check_dir: Path) -> list[str]:
    """The packaged app's exe in its Python mode, running CHECK_CODE."""
    return [str(Path(check_dir) / f"{NAME}.exe"), "-c", CHECK_CODE]


def _sha256_file(path: Path) -> str | None:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def record_files(check_dir: Path) -> dict[str, str]:
    """List every file of check_dir\\app with its sha256 (in check_dir\\app-files.json): exactly what gets packed."""
    check_dir = Path(check_dir)
    app = check_dir / "app"
    files = {p.relative_to(app).as_posix(): _sha256_file(p) for p in sorted(app.rglob("*")) if p.is_file()}
    (check_dir / FILES_LIST).write_text(json.dumps({"files": files}, indent=1), encoding="utf-8")
    return files


def checked_files(check_dir: Path) -> dict[str, str] | None:
    """The file list the last check left (record_files), or None."""
    try:
        files = json.loads((Path(check_dir) / FILES_LIST).read_text(encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return files if isinstance(files, dict) and files else None


def _make_sourceless(app_dir: Path, python: Path) -> int:
    try:
        return bp.make_sourceless(app_dir, python)  # its compileall runs with CREATE_NO_WINDOW
    except SystemExit as e:  # build_package's way of saying a file did not compile
        raise PublishError(f"the app did not compile: {e}") from None
    except OSError as e:
        raise PublishError(f"the app could not be compiled: {e}") from None


def _stop(proc: subprocess.Popen) -> None:
    """End the check's process and anything it started."""
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30,
                       creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        proc.kill()
    except OSError:
        pass


def check(app: Path, check_dir: Path, timeout: float = 180) -> tuple[bool, str]:
    """Start the new app on the reference runtime, offscreen, in a clean environment: draw a 12 x 8 m building,
    render, save and open a project. check_dir holds the reference exe + runtime\\ (sync_check_dir); check_dir\\app is
    replaced by a compiled copy of *app*, whose files are listed (record_files) before the run. Returns (passed, the
    last 20 lines of output); a library the runtime lacks gives (False, "needs a new setup: <module>")."""
    app, check_dir = Path(app), Path(check_dir)
    target = check_dir / "app"
    (check_dir / FILES_LIST).unlink(missing_ok=True)
    shutil.rmtree(target, ignore_errors=True)
    if target.exists():
        return False, "the last check's app folder could not be removed (still in use?)"
    shutil.copytree(app, target)
    try:
        _make_sourceless(target, _check_python(check_dir))
    except PublishError as e:
        return False, str(e)
    files = record_files(check_dir)
    timed_out = False
    with tempfile.TemporaryDirectory(prefix="ptsm_check_", ignore_cleanup_errors=True) as tmp:
        home, cwd = Path(tmp) / "home", Path(tmp) / "cwd"
        home.mkdir()
        cwd.mkdir()
        env = bp.clean_env(home)
        env["QT_QPA_PLATFORM"] = "offscreen"
        # it runs in an installed layout (exe, runtime\, app\): it must not act as an installed app (no update checks,
        # no running-app mutex, no carry-over)
        env["POSTTERRA_NO_UPDATES"] = "1"
        try:
            proc = subprocess.Popen(_check_command(check_dir), cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                    errors="replace", creationflags=QUIET)
        except OSError as e:
            return False, f"the app could not be started for the check: {e}"
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop(proc)
            out, _ = proc.communicate()
            timed_out = True
    out = out or ""
    lines = out.strip().splitlines()
    tail = "\n".join(lines[-20:])
    missing = re.search(r"ModuleNotFoundError: No module named '([^']+)'", out)
    if missing:
        return False, f"needs a new setup: {missing.group(1)}"
    if timed_out:
        return False, f"the check took longer than {timeout:g} s\n{tail}".strip()
    changed = sorted(rel for rel, h in files.items() if _sha256_file(target / rel) != h)
    if changed:
        return False, f"the app changed its own file {changed[0]} during the check\n{tail}".strip()
    if proc.returncode != 0 or CHECK_OK not in (ln.strip() for ln in lines):
        return False, tail or f"the app ended with code {proc.returncode} and printed nothing"
    return True, tail


# ---------------------------------------------------------------------------------------------- reference runtime
def is_packaged(folder: Path) -> bool:
    """A packaged app's exe and its runtime\\ (what the check runs on)."""
    folder = Path(folder)
    return (folder / f"{NAME}.exe").is_file() and (folder / "runtime" / "python.exe").is_file()


def reference_runtime() -> Path:
    """The exe + runtime\\ of the last --setup (app data\\live-update\\reference). Before the first --setup it holds
    none, and nothing is published (--reference <folder> overrides it for checks)."""
    return LIVE_DIR / "reference"


def reference_id(ref: Path) -> str:
    """The reference runtime's id: runtime\\runtime-id.txt as build_package wrote it, else worked out from it."""
    try:
        rid = (Path(ref) / "runtime" / "runtime-id.txt").read_text(encoding="utf-8").strip()
    except OSError:
        rid = ""
    return rid or bp.runtime_id(Path(ref) / "runtime")


def load_setup(ref: Path) -> dict | None:
    """The setup recorded by the last --setup beside its runtime (setup.json), or None."""
    try:
        d = json.loads((Path(ref) / "setup.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    keys = {"file", "runtime_id", "size", "sha256"}
    return {k: d[k] for k in sorted(keys)} if isinstance(d, dict) and keys <= set(d) else None


def sync_check_dir(ref: Path, check_dir: Path, rid: str) -> None:
    """Copy the reference exe + runtime\\ into check_dir, once per runtime id."""
    ref, check_dir = Path(ref), Path(check_dir)
    marker = check_dir / "reference-id.txt"
    try:
        if marker.read_text(encoding="utf-8").strip() == rid and is_packaged(check_dir):
            return
    except OSError:
        pass
    shutil.rmtree(check_dir, ignore_errors=True)
    if check_dir.exists():
        raise PublishError(f"the check folder {check_dir} could not be emptied (in use?)")
    check_dir.mkdir(parents=True)
    shutil.copy2(ref / f"{NAME}.exe", check_dir / f"{NAME}.exe")
    shutil.copytree(ref / "runtime", check_dir / "runtime")
    marker.write_text(rid + "\n", encoding="utf-8")


def set_reference(packaged: Path, setup: dict) -> Path:
    """Make *packaged*'s exe + runtime\\ the reference, with setup.json beside them; returns the reference folder."""
    packaged = Path(packaged)
    ref = LIVE_DIR / "reference"
    new, old = ref.with_name("reference.new"), ref.with_name("reference.old")
    for d in (new, old):
        shutil.rmtree(d, ignore_errors=True)
    new.mkdir(parents=True)
    shutil.copy2(packaged / f"{NAME}.exe", new / f"{NAME}.exe")
    shutil.copytree(packaged / "runtime", new / "runtime")
    if not (new / "runtime" / "runtime-id.txt").is_file():
        (new / "runtime" / "runtime-id.txt").write_text(setup["runtime_id"] + "\n", encoding="ascii")
    (new / "setup.json").write_text(json.dumps(setup, indent=1), encoding="utf-8")
    if ref.exists():
        ref.rename(old)
    new.rename(ref)
    shutil.rmtree(old, ignore_errors=True)
    return ref


# ---------------------------------------------------------------------------------------------- git
def _git_env() -> dict:
    return dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")


def _git(repo: Path, *args: str, check: bool = True) -> str:
    try:
        r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=_git_env(), creationflags=NO_WINDOW, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise PublishError(f"git {args[0]} did not run: {e}") from None
    if check and r.returncode != 0:
        raise PublishError(f"git {args[0]} failed: {r.stderr.strip()[-300:]}")
    return r.stdout.strip() if r.returncode == 0 else ""


def _git_dir(repo: Path) -> Path:
    return Path(_git(repo, "rev-parse", "--absolute-git-dir"))


def app_changed(repo: Path, since: str | None, commit: str) -> bool:
    """Whether the app's files (postterra_sketchmapper/, not *.md) differ between *since* and *commit*."""
    if not since:
        return True
    try:
        r = subprocess.run(["git", "diff", "--name-only", since, commit, "--", "postterra_sketchmapper"], cwd=repo,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=_git_env(),
                           creationflags=NO_WINDOW, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return True
    if r.returncode != 0:
        return True  # e.g. the last published commit is gone from the history: publish again
    return any(n.strip() and not n.strip().lower().endswith(".md") for n in r.stdout.splitlines())


def token_from_git() -> str:
    """The GitHub sign-in this PC already has (Git Credential Manager), never shown or stored."""
    try:
        r = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=_git_env(),
                           creationflags=NO_WINDOW, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        raise PublishError("no GitHub sign-in") from None
    if r.returncode == 0:
        for line in r.stdout.splitlines():
            key, _, value = line.partition("=")
            if key == "password" and value.strip():
                _SECRETS.add(value.strip())
                return value.strip()
    raise PublishError("no GitHub sign-in")


def busy_in(text: str, own_pid: int) -> str | None:
    """From "<pid> <command line>" lines of Python processes: what heavy job runs, if any (not this process)."""
    for line in text.splitlines():
        pid, _, cmdline = line.strip().partition(" ")
        if pid == str(own_pid):
            continue
        low = cmdline.lower()
        if "pytest" in low:
            return "a pytest run"
        if "build_package" in low:
            return "a package build"
    return None


def busy() -> str | None:
    """A pytest run or a package build on this PC (one heavy job at a time), or None."""
    query = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
             "ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", query], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW, timeout=90)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return busy_in(r.stdout, os.getpid())


# ---------------------------------------------------------------------------------------------- the build
def _archive(repo: Path, commit: str, dest: Path) -> None:
    """The commit's app, Rust engine and pyproject.toml (as stored: LF line ends) into *dest*."""
    names = set(_git(repo, "ls-tree", "--name-only", commit).splitlines())
    paths = [p for p in ("postterra_sketchmapper", "rust", "pyproject.toml") if p in names]
    if "postterra_sketchmapper" not in paths:
        raise PublishError(f"commit {commit[:7]} has no postterra_sketchmapper folder")
    try:
        r = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=tar",
                            commit, *paths], cwd=repo, capture_output=True, env=_git_env(), creationflags=NO_WINDOW,
                           timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise PublishError(f"git archive did not run: {e}") from None
    if r.returncode != 0:
        raise PublishError(f"git archive failed: {r.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(r.stdout)) as t:
        t.extractall(dest, filter="data")


def _cargo_build(crate: Path, dest: Path) -> None:
    """Build the Rust engine from *crate* (below-normal priority, no window) and put it at *dest*."""
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo.exe")
    if not Path(cargo).is_file():
        raise PublishError("the Rust engine changed, and Rust is not installed to build it")
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe" and python.with_name("python.exe").is_file():
        python = python.with_name("python.exe")
    target_dir = LIVE_DIR / "rust-target"
    env = dict(os.environ, PYO3_PYTHON=str(python), CARGO_TARGET_DIR=str(target_dir))
    env["PATH"] = str(Path(cargo).parent) + os.pathsep + env.get("PATH", "")
    try:
        r = subprocess.run([cargo, "build", "--release", "--manifest-path", str(crate / "Cargo.toml")], cwd=crate,
                           env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           creationflags=QUIET, timeout=CARGO_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise PublishError("the Rust engine took too long to build") from None
    except OSError as e:
        raise PublishError(f"cargo did not run: {e}") from None
    if r.returncode != 0:
        raise PublishError("the Rust engine did not build: " + " | ".join(r.stderr.strip().splitlines()[-5:]))
    shutil.copy2(target_dir / "release" / "_core.dll", dest)


def _cache_engine(cache: Path, key: str, built: Path, keep: int = ENGINE_CACHE_KEEP) -> None:
    """Keep *built* as cache\\<key>\\_core.pyd, and only the newest *keep* engines. A cache that can't be written
    only means the next build runs cargo again."""
    try:
        part = cache / f"{key}.part"
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        shutil.copy2(built, part / "_core.pyd")
        try:
            part.rename(cache / key)
        except OSError:  # already there (built twice): keep the one there
            shutil.rmtree(part, ignore_errors=True)
        entries = sorted((d for d in cache.iterdir() if d.is_dir() and not d.name.endswith(".part")),
                         key=lambda d: d.stat().st_mtime, reverse=True)
        others = [d for d in entries if d.name != key]
        for d in others[keep - 1:]:
            shutil.rmtree(d, ignore_errors=True)
    except OSError:
        pass


def _add_engine(repo: Path, src: Path, pkg: Path) -> None:
    """_core.pyd for the built app, always from this commit's Rust source (rust_source_hash): the working folder's
    when its stamp says it was built from that source, else the one cached for that source, else built by cargo
    (then cached). A commit without rust/ gets none (the app then uses its NumPy versions)."""
    crate = src / "rust"
    if not (crate / "Cargo.toml").is_file():
        return
    want = build_rust.rust_source_hash(crate)
    dest = pkg / "_core.pyd"
    live = Path(repo) / "postterra_sketchmapper"
    try:
        stamp = (live / "_core.pyd.stamp").read_text(encoding="ascii").strip()
    except OSError:
        stamp = ""
    if stamp == want and (live / "_core.pyd").is_file():
        shutil.copy2(live / "_core.pyd", dest)
        return
    cache = LIVE_DIR / "rust-cache"
    cached = cache / want / "_core.pyd"
    if cached.is_file():
        shutil.copy2(cached, dest)
        try:
            os.utime(cached.parent, None)  # recently used: kept when older ones go
        except OSError:
            pass
        return
    # git archive dates every file with its commit's time, and cargo rebuilds only sources newer than its last
    # build: changed source from a commit dated earlier than that build would count as built already
    now = time.time()
    for p in crate.rglob("*"):
        if p.is_file():
            os.utime(p, (now, now))
    _cargo_build(crate, dest)
    _cache_engine(cache, want, dest)


def _version(src: Path) -> str:
    try:
        return str(tomllib.loads((src / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        text = (src / "postterra_sketchmapper" / "__init__.py").read_text(encoding="utf-8")
    except OSError:
        return "0"
    m = re.search(r"""^__version__\s*=\s*["']([^"']+)["']""", text, re.M)
    return m.group(1) if m else "0"


def prepare(repo: Path, commit: str, work: Path, now: datetime | None = None) -> Path:
    """Build *commit*'s app in *work* (never from the live working folder): git archive into work\\src, the app as
    build_package builds it in work\\app, BUILD.txt, the Rust engine. Returns work\\app."""
    repo, work = Path(repo), Path(work)
    src = work / "src"
    _archive(repo, commit, src)
    bp.build_app(work, src / "postterra_sketchmapper")
    pkg = work / "app" / "postterra_sketchmapper"
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    bp.write_build_info(pkg, bp.build_stamp(commit, now), commit, f"{now:%Y-%m-%dT%H:%M:%SZ}")
    _add_engine(repo, src, pkg)
    return work / "app"


# ---------------------------------------------------------------------------------------------- packing
def pack(app: Path, out: Path, files: dict[str, str] | None = None) -> tuple[int, str]:
    """Zip *app* (paths relative to it): sorted order, every date 1980-01-01, deflate, so the same files give the
    same zip. With *files* (relative path -> sha256, from the check) exactly those, each checked against its sha256.
    Returns (size, sha256) of the zip."""
    app, out = Path(app), Path(out)
    if files is None:
        names = sorted(p.relative_to(app).as_posix() for p in app.rglob("*") if p.is_file())
    else:
        names = sorted(files)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    with zipfile.ZipFile(part, "w") as z:
        for rel in names:
            try:
                data = (app / rel).read_bytes()
            except OSError:
                raise PublishError(f"{rel} is gone since the check") from None
            if files is not None and hashlib.sha256(data).hexdigest() != files[rel]:
                raise PublishError(f"{rel} changed after the check")
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 0
            info.external_attr = 0
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    os.replace(part, out)
    return out.stat().st_size, _sha256_file(out)


def _unpack_limits() -> tuple[int, int]:
    """What an installed app agrees to unpack (liveupdate.safe_unpack's limits)."""
    p = inspect.signature(liveupdate.safe_unpack).parameters
    return p["max_bytes"].default, p["max_files"].default


# ---------------------------------------------------------------------------------------------- where it goes
class Target(Protocol):
    def assets(self) -> dict[str, int]: ...

    def upload(self, name: str, data: bytes) -> None: ...

    def delete(self, asset_id: int) -> None: ...


class FolderTarget:
    """A folder standing in for the release (tests, and checks served by a local web server). `calls` records every
    upload and delete in order."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.calls: list[tuple[str, str]] = []
        self._names: dict[int, str] = {}

    def assets(self) -> dict[str, int]:
        names = sorted(p.name for p in self.path.iterdir() if p.is_file() and not p.name.endswith(".part"))
        self._names = dict(enumerate(names, 1))
        return {n: i for i, n in self._names.items()}

    def upload(self, name: str, data: bytes) -> None:
        if not _SAFE_NAME.match(name):
            raise PublishError(f"not a file name for the release: {name}")
        part = self.path / (name + ".part")
        part.write_bytes(data)
        os.replace(part, self.path / name)
        self.calls.append(("upload", name))

    def delete(self, asset_id: int) -> None:
        name = self._names.pop(asset_id, None)
        if name is None:
            raise PublishError(f"no file {asset_id} in the release folder")
        (self.path / name).unlink(missing_ok=True)
        self.calls.append(("delete", name))


class GitHubError(PublishError):
    def __init__(self, text: str, status: int | None = None):
        super().__init__(text)
        self.status = status


class GitHubTarget:
    """The 'live' release of the public updates repository. *token* None: asked from Git when first needed."""

    def __init__(self, token: str | None = None, repo: str = UPDATES_REPO, tag: str = UPDATES_TAG,
                 opener: Callable | None = None, timeout: float = 120):
        self.repo, self.tag, self.timeout = repo, tag, timeout
        self._token = token
        if token:
            _SECRETS.add(token)
        self._open = opener or urllib.request.urlopen
        self._release_id: int | None = None

    def _auth(self) -> str:
        if not self._token:
            self._token = token_from_git()
        return self._token

    def request(self, method: str, url: str, data: bytes | None = None, content_type: str | None = None,
                what: str = "") -> bytes:
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self._auth()}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        req.add_header("User-Agent", "PostTerra-SketchMapper-publisher")
        if content_type:
            req.add_header("Content-Type", content_type)
        what = what or f"{method} {urllib.parse.urlsplit(url).path}"
        try:
            with self._open(req, timeout=self.timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:  # its text names the status, never the request's headers
            raise GitHubError(f"GitHub refused {what} ({e.code} {e.reason})", e.code) from None
        except (urllib.error.URLError, OSError) as e:
            raise GitHubError(f"no connection to GitHub for {what} ({getattr(e, 'reason', e)})") from None

    def api(self, method: str, path: str, body: dict | None = None, what: str = ""):
        data = None if body is None else json.dumps(body).encode("utf-8")
        raw = self.request(method, API + path, data, "application/json" if data is not None else None, what)
        return json.loads(raw) if raw.strip() else {}

    def assets(self) -> dict[str, int]:
        d = self.api("GET", f"/repos/{self.repo}/releases/tags/{urllib.parse.quote(self.tag)}",
                     what=f"the '{self.tag}' release")
        self._release_id = int(d["id"])
        return {a["name"]: int(a["id"]) for a in d.get("assets") or []}

    def upload(self, name: str, data: bytes) -> None:
        if self._release_id is None:
            self.assets()
        url = f"{UPLOADS}/repos/{self.repo}/releases/{self._release_id}/assets?name={urllib.parse.quote(name)}"
        self.request("POST", url, data, "application/octet-stream", what=f"the upload of {name}")

    def delete(self, asset_id: int) -> None:
        self.request("DELETE", f"{API}/repos/{self.repo}/releases/assets/{int(asset_id)}",
                     what=f"deleting release file {int(asset_id)}")


README = """# PostTerra SketchMapper updates

Signed updates for PostTerra SketchMapper. Installed copies of the app check the `live` release of this repository
and update themselves from it.

There is no source code here. Each update is a zip of the compiled app, listed in `manifest.json`; the manifest is
signed with Ed25519 (`manifest.json.sig`), and the app installs an update only when that signature checks out with
the public key built into it.
"""
RELEASE_BODY = "Signed code updates for PostTerra SketchMapper (manifest.json, its signature and the app zips)."


def create_updates_repo(token: str, repo: str = UPDATES_REPO, tag: str = UPDATES_TAG,
                        opener: Callable | None = None) -> list[str]:
    """Make the public updates repository with its README and the release, each only when it is missing."""
    gh = GitHubTarget(token, repo, tag, opener)
    owner, name = repo.split("/")
    done = []
    try:
        gh.api("GET", f"/repos/{repo}", what="the updates repository")
        done.append(f"{repo}: already there")
    except GitHubError as e:
        if e.status != 404:
            raise
        login = str(gh.api("GET", "/user", what="who is signed in").get("login", ""))
        if login.lower() != owner.lower():
            raise PublishError(f"signed in to GitHub as {login or 'nobody'}, not {owner}") from None
        gh.api("POST", "/user/repos", {"name": name, "description": "Signed updates for PostTerra SketchMapper",
                                       "private": False, "has_issues": False, "has_wiki": False,
                                       "has_projects": False, "auto_init": False}, what="making the repository")
        done.append(f"{repo}: made (public)")
    try:
        gh.api("GET", f"/repos/{repo}/contents/README.md", what="the README")
        done.append("README.md: already there")
    except GitHubError as e:
        if e.status != 404:
            raise
        gh.api("PUT", f"/repos/{repo}/contents/README.md",
               {"message": "Say what this repository is",
                "content": base64.b64encode(README.encode("utf-8")).decode("ascii")}, what="writing the README")
        done.append("README.md: written")
    try:
        gh.api("GET", f"/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}", what=f"the '{tag}' release")
        done.append(f"release '{tag}': already there")
    except GitHubError as e:
        if e.status != 404:
            raise
        gh.api("POST", f"/repos/{repo}/releases", {"tag_name": tag, "name": "Live updates", "body": RELEASE_BODY,
                                                  "draft": False, "prerelease": False}, what="making the release")
        done.append(f"release '{tag}': made")
    return done


def _put(target: Target, name: str, data: bytes) -> None:
    """Upload *name*; one already there is deleted first (a release can't hold two files of one name)."""
    old = target.assets().get(name)
    if old is not None:
        target.delete(old)
    target.upload(name, data)


def _prune_zips(target: Target, current: str, keep: int = KEEP_ZIPS) -> int:
    """Delete app zips beyond the newest *keep* (names sort in time order); never the current one."""
    zips = {n: i for n, i in target.assets().items() if n.startswith("app-") and n.endswith(".zip")}
    older = sorted((n for n in zips if n != current), reverse=True)[keep - 1:]
    for n in older:
        target.delete(zips[n])
    return len(older)


# ---------------------------------------------------------------------------------------------- keys
def make_key() -> str:
    """Write a new random signing key (32-byte seed as 64 hex characters) to KEY_PATH, never over an existing one.
    Returns the public key's hex, for liveupdate.PUBLIC_KEY."""
    path = Path(KEY_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    seed = secrets.token_bytes(32)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    except FileExistsError:
        raise PublishError(f"a signing key is already in {path}; it is kept (installed apps trust only it)") from None
    with os.fdopen(fd, "wb") as f:
        f.write(seed.hex().encode("ascii"))
    return ed25519.public_key(seed).hex()


def read_key() -> bytes:
    try:
        text = Path(KEY_PATH).read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        raise PublishError("no signing key: run publish_update.py --make-key once") from None
    try:
        seed = bytes.fromhex(text)
    except ValueError:
        seed = b""
    if len(seed) != 32:
        raise PublishError(f"the signing key in {KEY_PATH} is damaged")
    _SECRETS.update((text.lower(), text.upper()))
    return seed


# ---------------------------------------------------------------------------------------------- log, lock, state
def _scrub(text: str) -> str:
    for s in sorted(_SECRETS, key=len, reverse=True):
        if len(s) >= 8:
            text = text.replace(s, "[hidden]")
    return text


def _one_line(text: str, limit: int = 3000) -> str:
    text = " | ".join(s.strip() for s in str(text).splitlines() if s.strip())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _log(gitdir: Path, commit: str, text: str) -> str:
    """One line in .git/live-update.log; returns the line's text (secrets cut out)."""
    text = _one_line(_scrub(text))
    path = Path(gitdir) / LOG
    try:
        if path.is_file() and path.stat().st_size > LOG_MAX_BYTES:
            keep = path.read_text(encoding="utf-8", errors="replace").splitlines()[-1000:]
            path.write_text("\n".join(keep) + "\n", encoding="utf-8")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {(commit or '-')[:7]} {text}\n")
    except OSError:
        pass
    return text


def log_outcome(repo: Path, text: str) -> str:
    try:
        return _log(_git_dir(Path(repo)), "", text)
    except PublishError:
        return _one_line(_scrub(text))


def _read_json(path: Path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _write_json(path: Path, obj: dict) -> None:
    part = Path(str(path) + ".part")
    part.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(part, path)


def _take_lock(lock: Path) -> str | None:
    """Take .git/live-update.lock; one older than 15 minutes was left by a run that died and is taken over.
    Returns this run's id, or None while another run holds it."""
    me = f"{os.getpid()} {uuid.uuid4().hex}"
    for _ in range(3):
        try:
            fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            try:
                age = time.time() - lock.stat().st_mtime
            except OSError:
                continue  # gone in between: try again
            if age < LOCK_STALE_S:
                return None
            try:
                lock.unlink()
            except OSError:
                return None
            continue
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(me)
        return me
    return None


def _touch(lock: Path) -> None:
    """Still at it: the lock stays fresh through a long run."""
    try:
        os.utime(lock, None)
    except OSError:
        pass


def _drop_lock(lock: Path, me: str) -> None:
    try:
        if lock.read_text(encoding="ascii") == me:
            lock.unlink()
    except OSError:
        pass


def _setup_sha(setup: dict | None) -> str | None:
    return (setup or {}).get("sha256")


# ---------------------------------------------------------------------------------------------- the run
def publish(repo: Path, target: Target, seed: bytes, check_fn=check, *, reference: Path | None = None,
            now: datetime | None = None) -> str:
    """One run: skip, or build + check + pack + sign + upload. Returns the outcome, also logged as one line.

    *check_fn(app, check_dir) -> (passed, text)* must leave the app that passed in check_dir\\app with its file list
    (record_files), as check() does; exactly those files are packed."""
    repo = Path(repo).resolve()
    if isinstance(seed, (bytes, bytearray)):
        _SECRETS.update((bytes(seed).hex(), bytes(seed).hex().upper()))
    try:
        gitdir = _git_dir(repo)
    except PublishError as e:
        return _one_line(_scrub(f"failed: {e}"))
    commit = ""
    try:
        if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
            return _log(gitdir, commit, "failed: the signing key is not valid")
        if _git(repo, "symbolic-ref", "--quiet", "--short", "HEAD", check=False) != "master":
            return _log(gitdir, commit, "skipped: not on master")
        commit = _git(repo, "rev-parse", "HEAD")
        ref = Path(reference) if reference else reference_runtime()
        if not is_packaged(ref):
            return _log(gitdir, commit, "skipped: no reference runtime")
        rid = reference_id(ref)
        setup = load_setup(ref)
        rec = _read_json(gitdir / RECORD)
        if (rec.get("runtime_id") == rid and rec.get("setup") == _setup_sha(setup)
                and not app_changed(repo, rec.get("commit"), commit)):
            return _log(gitdir, commit, "skipped: unchanged")
        failed = _read_json(gitdir / FAILED)
        at = failed.get("at")
        if (failed.get("commit") == commit and failed.get("runtime_id") == rid
                and isinstance(at, (int, float)) and time.time() - at < RETRY_FAILED_S):
            return _log(gitdir, commit, "skipped: the check failed for this commit; it is tried again after an hour")
        why = busy()
        if why:
            return _log(gitdir, commit, f"skipped: busy: {why}")
        lock = gitdir / LOCK
        me = _take_lock(lock)
        if me is None:
            return _log(gitdir, commit, "skipped: busy: another publish runs")
        try:
            return _log(gitdir, commit, _run(repo, gitdir, lock, target, bytes(seed), check_fn, ref, rid, setup,
                                             commit, now))
        finally:
            _drop_lock(lock, me)
    except PublishError as e:
        return _log(gitdir, commit, f"failed: {e}")
    except Exception as e:  # a background run has nobody to show a traceback to: the log says what broke
        return _log(gitdir, commit, f"failed: {type(e).__name__}: {e}")


def _run(repo: Path, gitdir: Path, lock: Path, target: Target, seed: bytes, check_fn, ref: Path, rid: str,
         setup: dict | None, commit: str, now: datetime | None) -> str:
    work = LIVE_DIR / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        app = prepare(repo, commit, work, now=now)
        _touch(lock)
        check_dir = LIVE_DIR / "check"
        sync_check_dir(ref, check_dir, rid)
        (check_dir / FILES_LIST).unlink(missing_ok=True)
        ok, text = check_fn(app, check_dir)
        _touch(lock)
        if not ok:
            _write_json(gitdir / FAILED, {"commit": commit, "runtime_id": rid, "at": time.time()})
            return text if text.startswith("needs a new setup") else f"check failed: {text}"
        files = checked_files(check_dir)
        if not files:
            raise PublishError("the check left no list of the files it checked")
        info = liveupdate.current_build(check_dir) or {}
        if info.get("commit") != commit or not info.get("built_at"):
            raise PublishError("the checked app's BUILD.txt is not this commit's")
        build = info["build"]
        max_bytes, max_files = _unpack_limits()
        total = sum((check_dir / "app" / rel).stat().st_size for rel in files if (check_dir / "app" / rel).is_file())
        if len(files) > max_files or total > max_bytes:
            raise PublishError(f"the update is too big for the app to take ({len(files)} files, "
                               f"{total / 2**20:.0f} MB)")
        zip_name = f"app-{build}.zip"
        size, sha = pack(check_dir / "app", work / zip_name, files)
        manifest = {"format": 1, "build": build, "version": _version(work / "src"), "commit": commit,
                    "built_at": info["built_at"], "runtime_id": rid, "zip": zip_name, "size": size, "sha256": sha,
                    "setup": setup}
        data = (json.dumps(manifest, indent=1) + "\n").encode("utf-8")
        signature = ed25519.sign(seed, data).hex().encode("ascii")
        _put(target, zip_name, (work / zip_name).read_bytes())
        _touch(lock)
        _put(target, SIGNATURE, signature)
        _put(target, MANIFEST, data)  # last: an app never sees a manifest whose zip is not there yet
        _write_json(gitdir / RECORD, {"commit": commit, "build": build, "runtime_id": rid,
                                      "setup": _setup_sha(setup)})
        (gitdir / FAILED).unlink(missing_ok=True)
        done = f"published {build} ({size / 1e6:.1f} MB zip"
        try:
            gone = _prune_zips(target, zip_name)
        except PublishError as e:
            return done + f"; old zips not deleted: {e})"
        return done + (f", {gone} old zip{'s' if gone != 1 else ''} deleted)" if gone else ")")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def add_setup(exe: Path, repo: Path, target: Target, seed: bytes, packaged: Path | None = None, check_fn=check,
              now: datetime | None = None) -> str:
    """--setup: upload the setup, make its packaged runtime (dist\\PostTerra SketchMapper beside it, or *packaged*)
    the reference with setup.json, then publish: the code is checked on that runtime and the manifest gets the setup.
    """
    exe = Path(exe)
    packaged = Path(packaged) if packaged else exe.parent / NAME
    gitdir = _git_dir(Path(repo).resolve())
    if not exe.is_file():
        raise PublishError(f"no setup at {exe}")
    if not _SAFE_NAME.match(exe.name):
        raise PublishError("the setup's file name may have only letters, digits, '.', '_' and '-'")
    if not is_packaged(packaged):
        raise PublishError(f"no packaged app (exe and runtime) in {packaged}")
    rid = reference_id(packaged)
    lock = gitdir / LOCK
    me = _take_lock(lock)  # a publish running now must not see the reference half replaced
    if me is None:
        raise PublishError("a publish is running right now: try --setup again in a few minutes")
    try:
        data = exe.read_bytes()
        setup = {"file": exe.name, "runtime_id": rid, "size": len(data),
                 "sha256": hashlib.sha256(data).hexdigest()}
        _put(target, exe.name, data)
        del data
        set_reference(packaged, setup)
        _log(gitdir, "", f"setup {exe.name} uploaded ({setup['size'] / 1e6:.0f} MB); its runtime is the reference "
                         "now")
    finally:
        _drop_lock(lock, me)
    return publish(repo, target, seed, check_fn, now=now)


# ---------------------------------------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Publish PostTerra SketchMapper's code as a signed update.")
    ap.add_argument("repo", nargs="?", default=str(ROOT), help="the SketchMapper folder (default: this one)")
    ap.add_argument("--make-key", action="store_true", help="make the signing key (once) and print its public key")
    ap.add_argument("--create", action="store_true", help="make the public updates repository and its release")
    ap.add_argument("--setup", metavar="EXE", help="upload this setup; its packaged runtime becomes the reference")
    ap.add_argument("--folder", metavar="DIR", help="publish into this folder instead of GitHub (checks)")
    ap.add_argument("--reference", metavar="FOLDER",
                    help="the packaged app (exe + runtime) to check with; with --setup, the one the setup was made of")
    args = ap.parse_args(argv)
    try:
        if args.make_key:
            public = make_key()
            print(f"Signing key saved in {KEY_PATH}: keep it safe, and never share it.")
            print(f"Public key (liveupdate.PUBLIC_KEY): {public}")
            return 0
        if args.create:
            for line in create_updates_repo(token_from_git()):
                print(line)
            return 0
    except PublishError as e:
        print(_one_line(_scrub(f"failed: {e}")))
        return 1
    repo = Path(args.repo)
    target = FolderTarget(args.folder) if args.folder else GitHubTarget()
    try:
        seed = read_key()
        if args.setup:
            out = add_setup(Path(args.setup), repo, target, seed, packaged=args.reference, check_fn=check)
        else:
            out = publish(repo, target, seed, check_fn=check, reference=args.reference)
    except PublishError as e:
        out = log_outcome(repo, f"failed: {e}")
    except Exception as e:  # noqa: BLE001 - one line in the log, never a traceback nobody sees
        out = log_outcome(repo, f"failed: {type(e).__name__}: {e}")
    print(out)
    return 1 if out.startswith("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
