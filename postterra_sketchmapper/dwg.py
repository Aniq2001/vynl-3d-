"""Convert between AutoCAD DXF and binary DWG drawings using an installed CAD converter.

Because DWG is Autodesk's proprietary binary format, Python libraries such as ``ezdxf`` read and write DXF natively
and hand off DWG conversion to a local converter tool. This module auto-detects any of three offline tools on the
user's computer (or a user-configured executable path):

* **ODA File Converter** (free from Open Design Alliance) — full DXF <-> DWG fidelity.
* **GNU LibreDWG** (``dxf2dwg`` / ``dwg2dxf``) — open-source command-line converters.
* **QCAD** (``dwg2dwg``) — CAD command-line converter.

Temporary conversion files are always deleted immediately so nothing piles up on disk. No Qt here.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

CONVERTER_KEY = "dwg/converter_path"
ENV_CONVERTER = "POSTTERRA_DWG_CONVERTER"
ODA_URL = "https://www.opendesign.com/guestfiles/oda_file_converter"
DEFAULT_VERSION = "ACAD2018"

# AutoCAD binary DWG files begin with a 6-byte version tag such as b"AC1027" or b"AC1032".
_DWG_MAGIC = b"AC10"

_DIR_CANDIDATES = (
    "ODAFileConverter.exe",
    "ODAFileConverter.bat",
    "ODAFileConverter",
    "Contents/MacOS/ODAFileConverter",
    "dxf2dwg.exe",
    "dxf2dwg",
    "dwgwrite.exe",
    "dwgwrite",
    "dwg2dxf.exe",
    "dwg2dxf",
    "dwgread.exe",
    "dwgread",
    "dwg2dwg.bat",
    "dwg2dwg.cmd",
    "dwg2dwg.exe",
    "dwg2dwg",
)

# Extensions that are never runnable converter binaries (installers, archives, docs, drawings, libraries).
_NON_EXE_SUFFIXES = frozenset({
    ".msi", ".msix", ".zip", ".7z", ".rar", ".tar", ".gz", ".dmg", ".pkg", ".deb", ".rpm",
    ".txt", ".md", ".pdf", ".log", ".json", ".xml", ".ini", ".cfg",
    ".dwg", ".dxf", ".png", ".jpg", ".jpeg", ".svg", ".ico",
    ".dll", ".so", ".dylib", ".lib", ".a", ".py", ".pyc",
})

_QCAD_VERSIONS = {
    "ACAD2018": "R32",
    "ACAD2013": "R27",
    "ACAD2010": "R24",
    "ACAD2007": "R21",
    "ACAD2004": "R18",
    "ACAD2000": "R15",
}


class DwgUnavailable(RuntimeError):
    """Raised when DWG conversion is requested but no local DWG converter is installed."""


@dataclass(frozen=True)
class Converter:
    """A detected local DWG converter executable."""

    kind: str  # "oda", "libredwg", or "qcad"
    exe: Path
    read_exe: Path | None = None  # separate dwg2dxf executable for LibreDWG

    @property
    def label(self) -> str:
        names = {"oda": "ODA File Converter", "libredwg": "LibreDWG", "qcad": "QCAD"}
        return names.get(self.kind, self.kind)

    @property
    def can_write(self) -> bool:
        if self.kind == "libredwg":
            return self.exe.stem.lower() not in ("dwg2dxf", "dwgread")
        return self.kind in ("oda", "qcad")

    @property
    def can_read(self) -> bool:
        if self.kind == "libredwg":
            return self.read_exe is not None or self.exe.stem.lower() in ("dwg2dxf", "dwgread")
        return self.kind in ("oda", "qcad")

    def supports(self, mode: str = "any") -> bool:
        if mode == "write":
            return self.can_write
        if mode == "read":
            return self.can_read
        return self.can_write or self.can_read


def _iter_dir_candidates(folder: Path):
    for rel in _DIR_CANDIDATES:
        cand = folder / rel
        if cand.is_file():
            yield cand


def identify_converter(path: str | Path) -> Converter | None:
    """Identify a single user-picked converter executable or folder, without falling back to PATH."""
    text = str(path or "").strip().strip('"')
    if not text:
        return None
    p = Path(text)
    if p.is_dir():
        for cand in _iter_dir_candidates(p):
            found = _classify_exe(cand)
            if found is not None:
                return found
        return None
    return _classify_exe(p)


def _find_sibling(path: Path, stems: tuple[str, ...]) -> Path | None:
    for s in stems:
        cand = path.with_name(s + path.suffix)
        if cand.is_file():
            return cand
    return None


def _classify_exe(path: Path) -> Converter | None:
    """Identify a converter executable by filename, or return None if unrecognised."""
    if not path.is_file():
        return None
    if path.suffix.lower() in _NON_EXE_SUFFIXES:
        return None
    name = path.name.lower()
    stem = path.stem.lower()
    if stem in ("odafileconverter", "odafc"):
        return Converter("oda", path)
    if stem in ("dxf2dwg", "dwgwrite"):
        sibling = _find_sibling(path, ("dwg2dxf", "dwgread"))
        return Converter("libredwg", path, sibling)
    if stem in ("dwg2dxf", "dwgread"):
        sibling = _find_sibling(path, ("dxf2dwg", "dwgwrite"))
        return Converter("libredwg", sibling or path, path)
    if stem == "dwg2dwg" or name.startswith("dwg2dwg."):
        return Converter("qcad", path)
    return None


def _windows_candidates() -> list[Path]:
    """Common Windows install directories for ODA File Converter and QCAD."""
    out: list[Path] = []
    roots = [
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
    ]
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        roots.append(os.path.join(local_app, "Programs"))
    for raw_root in roots:
        if not raw_root:
            continue
        root = Path(raw_root)
        oda_root = root / "ODA"
        try:
            if oda_root.is_dir():
                for child in sorted(oda_root.iterdir(), reverse=True):
                    exe = child / "ODAFileConverter.exe"
                    if exe.is_file():
                        out.append(exe)
        except OSError:
            pass
        for pattern in ("QCAD*", "QCAD Professional*"):
            try:
                if root.is_dir():
                    for child in sorted(root.glob(pattern), reverse=True):
                        for candidate in ("dwg2dwg.bat", "dwg2dwg.exe"):
                            exe = child / candidate
                            if exe.is_file():
                                out.append(exe)
            except OSError:
                pass
    try:
        from ezdxf.addons import odafc

        raw_p = odafc.get_win_exec_path()
        if raw_p:
            p = Path(raw_p)
            if p.is_file():
                out.append(p)
    except Exception:
        pass
    return out


def _unix_candidates() -> list[Path]:
    out: list[Path] = []
    for raw in (
        "/Applications/ODAFileConverter.app/Contents/MacOS/ODAFileConverter",
        "/usr/bin/ODAFileConverter",
        "/usr/local/bin/ODAFileConverter",
    ):
        p = Path(raw)
        if p.is_file():
            out.append(p)
    return out


def find_converter(configured: str | Path | None = None, *, mode: str = "any") -> Converter | None:
    """Locate an installed DWG converter supporting *mode*, preferring *configured* and ``POSTTERRA_DWG_CONVERTER``."""
    explicit: list[Path] = []
    for raw in (configured, os.environ.get(ENV_CONVERTER, "")):
        text = str(raw or "").strip().strip('"')
        if text:
            p = Path(text)
            if p.is_dir():
                explicit.extend(_iter_dir_candidates(p))
            else:
                explicit.append(p)

    for p in explicit:
        found = _classify_exe(p)
        if found is not None and found.supports(mode):
            return found

    for cmd in ("ODAFileConverter", "dxf2dwg", "dwgwrite", "dwg2dxf", "dwgread", "dwg2dwg"):
        hit = shutil.which(cmd)
        if hit:
            found = _classify_exe(Path(hit))
            if found is not None and found.supports(mode):
                return found

    candidates = _windows_candidates() if sys.platform.startswith("win") else _unix_candidates()
    for p in candidates:
        found = _classify_exe(p)
        if found is not None and found.supports(mode):
            return found
    return None


def _call_find(configured: str | Path | None, mode: str) -> Converter | None:
    if mode == "any":
        return find_converter(configured)
    try:
        found = find_converter(configured, mode=mode)
    except TypeError:
        found = find_converter(configured)
    return found if found is not None and found.supports(mode) else None


def available(configured: str | Path | None = None, *, mode: str = "any") -> bool:
    """True when a local DWG converter is ready for *mode* (``"any"``, ``"write"``, or ``"read"``)."""
    return _call_find(configured, mode) is not None


def is_dwg_file(path: str | Path) -> bool:
    """True when *path* begins with a standard 6-byte AutoCAD binary DWG header (``AC10xx``)."""
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(6)
        return len(hdr) == 6 and hdr.startswith(_DWG_MAGIC) and hdr[4:6].isdigit()
    except OSError:
        return False


def _missing_message() -> str:
    return (
        "AutoCAD DWG conversion needs the free ODA File Converter (or LibreDWG / QCAD) installed on this PC. "
        f"Download it from {ODA_URL}, or save as DXF instead (AutoCAD opens DXF directly with the same layers)."
    )


def _looks_like_dxf(path: Path) -> bool:
    """True when *path* is non-empty and looks like an ASCII or binary AutoCAD DXF."""
    try:
        size = path.stat().st_size
        if size == 0:
            return False
        with open(path, "rb") as fh:
            head = fh.read(4096)
            if head.startswith(b"AutoCAD Binary DXF"):
                return True
            if size > 4096:
                fh.seek(max(0, size - 4096))
                tail = fh.read(4096)
            else:
                tail = head
        return b"SECTION" in head or b"EOF" in tail
    except OSError:
        return False


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Terminate *proc* and any child processes it spawned (e.g. from a Windows .bat wrapper)."""
    if sys.platform.startswith("win"):
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                timeout=5.0,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    try:
        proc.wait(timeout=2.0)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _run_tool(args: list[str], timeout: float = 120.0, cwd: Path | None = None) -> subprocess.CompletedProcess:
    kwargs: dict = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if cwd is not None:
        kwargs["cwd"] = str(cwd)
    if sys.platform.startswith("win"):
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = subprocess.SW_HIDE
        kwargs["startupinfo"] = si
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(args, **kwargs)
    except OSError as exc:
        raise RuntimeError(f"Could not start DWG converter: {exc}") from exc
    try:
        stdout, stderr = proc.communicate(timeout=float(timeout))
    except subprocess.TimeoutExpired as exc:
        _kill_process_tree(proc)
        raise RuntimeError("DWG conversion timed out.") from exc
    return subprocess.CompletedProcess(args, proc.returncode, stdout, stderr)


def _linux_oda_shutdown_crash(tool: Converter, res: subprocess.CompletedProcess) -> bool:
    """ODAFileConverter on Linux sometimes crashes on exit even after writing a clean output file."""
    if tool.kind != "oda" or not sys.platform.startswith("linux"):
        return False
    err = (res.stderr or "").strip()
    return err in ("", "Quit (core dumped)")


def _resolve_converter(converter: Converter | str | Path | None, *, mode: str = "any") -> Converter:
    if isinstance(converter, Converter):
        return converter
    found = _call_find(converter, mode)
    if found is not None:
        return found
    if mode != "any":
        partial = _call_find(converter, "any")
        if partial is not None and partial.kind == "libredwg":
            if mode == "write":
                raise DwgUnavailable("Found dwg2dxf only; dxf2dwg is needed to save DWG files.")
            if mode == "read":
                raise DwgUnavailable("Found dxf2dwg only; dwg2dxf is needed to open DWG files.")
    raise DwgUnavailable(_missing_message())


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=".pt_dwg_", suffix=".part", dir=str(dst.parent))
    os.close(fd)
    part = Path(raw)
    try:
        shutil.copy2(src, part)
        part.replace(dst)
    finally:
        part.unlink(missing_ok=True)


def dxf_to_dwg(
    dxf_path: str | Path,
    dwg_path: str | Path,
    *,
    version: str = DEFAULT_VERSION,
    converter: Converter | str | Path | None = None,
) -> Path:
    """Convert an existing DXF file into a binary AutoCAD DWG at *dwg_path*."""
    src = Path(dxf_path)
    dst = Path(dwg_path)
    if not src.is_file():
        raise FileNotFoundError(f"DXF file not found: {src}")
    tool = _resolve_converter(converter, mode="write")
    if src.stat().st_size == 0:
        raise RuntimeError(f"DXF file is empty: {src.name}")

    with tempfile.TemporaryDirectory(prefix="pt_dwg_") as tmp:
        work = Path(tmp)
        in_dir = work / "in"
        out_dir = work / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        staged = in_dir / "drawing.dxf"
        shutil.copy2(src, staged)
        produced = out_dir / "drawing.dwg"

        if tool.kind == "oda":
            res = _run_tool([str(tool.exe), str(in_dir), str(out_dir), version, "DWG", "0", "1", staged.name], cwd=work)
        elif tool.kind == "libredwg":
            if tool.exe.stem.lower() in ("dwg2dxf", "dwgread"):
                raise DwgUnavailable("Found dwg2dxf only; dxf2dwg is needed to save DWG files.")
            if tool.exe.stem.lower() == "dwgwrite":
                cmd = [str(tool.exe), "-I", "DXF", "-o", str(produced), str(staged)]
            else:
                cmd = [str(tool.exe), "-o", str(produced), str(staged)]
            res = _run_tool(cmd, cwd=work)
        elif tool.kind == "qcad":
            rel = _QCAD_VERSIONS.get(version, "R32")
            res = _run_tool([str(tool.exe), "-f", "-r", rel, "-o", str(produced), str(staged)], cwd=work)
        else:
            raise DwgUnavailable(_missing_message())

        valid_out = produced.is_file() and is_dwg_file(produced) and produced.stat().st_size > 6
        if res.returncode != 0 and not (valid_out and _linux_oda_shutdown_crash(tool, res)):
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"{tool.label} failed to write DWG" + (f": {detail}" if detail else "."))
        if not valid_out:
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(
                f"{tool.label} did not produce a valid binary DWG file" + (f": {detail}" if detail else ".")
            )

        _atomic_copy(produced, dst)
    return dst


def dwg_to_dxf(
    dwg_path: str | Path,
    dxf_path: str | Path,
    *,
    version: str = DEFAULT_VERSION,
    converter: Converter | str | Path | None = None,
) -> Path:
    """Convert a binary AutoCAD DWG file into an ASCII DXF at *dxf_path*."""
    src = Path(dwg_path)
    dst = Path(dxf_path)
    if not src.is_file():
        raise FileNotFoundError(f"DWG file not found: {src}")
    tool = _resolve_converter(converter, mode="read")
    if src.stat().st_size == 0:
        raise RuntimeError(f"DWG file is empty: {src.name}")
    if not is_dwg_file(src):
        raise RuntimeError(f"{src.name} is not a valid binary AutoCAD DWG file.")

    with tempfile.TemporaryDirectory(prefix="pt_dwg_") as tmp:
        work = Path(tmp)
        in_dir = work / "in"
        out_dir = work / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        staged = in_dir / "drawing.dwg"
        shutil.copy2(src, staged)
        produced = out_dir / "drawing.dxf"

        if tool.kind == "oda":
            res = _run_tool([str(tool.exe), str(in_dir), str(out_dir), version, "DXF", "0", "1", staged.name], cwd=work)
        elif tool.kind == "libredwg":
            reader = tool.read_exe or (tool.exe if tool.exe.stem.lower() in ("dwg2dxf", "dwgread") else None)
            if reader is None:
                raise DwgUnavailable("Found dxf2dwg only; dwg2dxf is needed to open DWG files.")
            if reader.stem.lower() == "dwgread":
                cmd = [str(reader), "-O", "DXF", "-o", str(produced), str(staged)]
            else:
                cmd = [str(reader), "-o", str(produced), str(staged)]
            res = _run_tool(cmd, cwd=work)
        elif tool.kind == "qcad":
            rel = _QCAD_VERSIONS.get(version, "R32")
            res = _run_tool([str(tool.exe), "-f", "-r", rel, "-o", str(produced), str(staged)], cwd=work)
        else:
            raise DwgUnavailable(_missing_message())

        valid_out = produced.is_file() and _looks_like_dxf(produced)
        if res.returncode != 0 and not (valid_out and _linux_oda_shutdown_crash(tool, res)):
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"{tool.label} failed to read DWG" + (f": {detail}" if detail else "."))
        if not valid_out:
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(
                f"{tool.label} did not produce a readable DXF file" + (f": {detail}" if detail else ".")
            )

        _atomic_copy(produced, dst)
    return dst
