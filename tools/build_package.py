"""Build PostTerra SketchMapper for PCs without Python: a folder to run, a .zip of it and a setup .exe.

    python tools/build_package.py              # dist/PostTerra SketchMapper/ + zip + setup (with Inno Setup)
    python tools/build_package.py --no-setup --no-zip
    python tools/build_package.py --no-updates     # a build of your own changes: live updates never replace it
    python tools/build_package.py --check      # only check an existing build: its DLLs and a start with a bare PATH
    python tools/build_package.py --check --folder <unpacked copy>   # the same for a copy unpacked from the zip

What is in it:
  PostTerra SketchMapper.exe                   the app (asks laptops with two graphics chips for the fast one)
  PostTerra SketchMapper (safe graphics).exe   the same with --graphics=low: no glass, no animations
  runtime/   the Python running this script (3.13, 64-bit) with the libraries the app uses and the C++ runtime
  app/       the app, compiled ahead so the first start is quick; the design pictures drawn ahead

Qt parts the app never uses (the web engine, QML, Designer, translations) and every library's tests are left out.
The 3D Warehouse then opens the SketchUp site in the web browser instead of inside the app.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata as md
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "postterra_sketchmapper"
HERE = Path(__file__).resolve().parent / "package"
DIST = ROOT / "dist"
NAME = "PostTerra SketchMapper"
OUT = DIST / NAME

# imported by the app but not listed in pyproject's dependencies (pyvista imports matplotlib, laspy[lazrs])
EXTRA = ["lazrs", "matplotlib"]
LEAVE_OUT = {"pyside6-webengine", "pyside6-pdf", "pip", "setuptools", "wheel"}

# the Qt modules the app (with pyvistaqt and VTK's Qt widget) uses; the Qt DLLs follow from what these load
QT_MODULES = {"QtCore", "QtGui", "QtWidgets", "QtNetwork", "QtOpenGL", "QtOpenGLWidgets", "QtSvg", "QtSvgWidgets",
              "QtTest", "QtMultimedia", "QtMultimediaWidgets", "QtPrintSupport", "QtConcurrent", "QtXml", "QtDBus"}
QT_PLUGIN_DIRS = {"platforms", "imageformats", "iconengines", "styles", "tls", "networkinformation", "multimedia",
                  "platforminputcontexts", "printsupport"}
QT_PLUGIN_SKIP = {"qpdf.dll"}  # needs Qt Pdf
QT_DLL_ALWAYS = {"d3dcompiler_47.dll"}  # loaded by name at run time, not in any import table
VC_RUNTIME = ["msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
              "msvcp140_codecvt_ids.dll", "concrt140.dll", "vcomp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"]
# DLLs in System32 on this PC that a fresh Windows may not have (installed by the C++ runtime or by drivers)
NOT_ON_A_FRESH_PC = re.compile(r"^(msvcp\d|vcruntime|concrt|vcomp|mfc|vccorlib|opencl|nvcuda|cudart|vulkan-1)",
                               re.I)
STDLIB_SKIP = {"test", "idlelib", "tkinter", "turtledemo", "ensurepip", "site-packages", "__pycache__", "lib2to3"}
DLLS_SKIP = re.compile(r"^(_tkinter|tcl\d|tk\d|_test|xxlimited|_ctypes_test|_testbuffer).*|.*\.pdb$", re.I)


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------- what goes in
def version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def distributions() -> dict:
    """Every installed distribution the app needs: pyproject's dependencies and what they need in turn."""
    from packaging.requirements import Requirement

    wanted = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    todo = [Requirement(r) for r in wanted] + [Requirement(r) for r in EXTRA]
    seen: dict = {}
    while todo:
        req = todo.pop()
        key = norm(req.name)
        if key in seen or key in LEAVE_OUT:
            continue
        try:
            dist = md.distribution(req.name)
        except md.PackageNotFoundError:
            raise SystemExit(f"{req.name} is not installed for {sys.executable}: pip install {req.name}")
        seen[key] = dist
        extras = set(req.extras)
        for r in dist.requires or []:
            sub = Requirement(r)
            if sub.marker is None or any(sub.marker.evaluate({"extra": e}) for e in (extras or {""})):
                todo.append(sub)
    return seen


def keep_library_file(rel: str) -> bool:
    """Whether site-packages file *rel* (forward slashes) goes into the package."""
    parts = rel.split("/")
    low = rel.lower()
    if parts[0] == ".." or "__pycache__" in parts or "tests" in parts:
        return False
    if low.endswith((".pyc", ".pyi", ".pdb", ".lib", ".a", ".pxd", ".pyx", ".h", ".hpp")):
        return False
    if parts[0] in ("PySide6", "shiboken6"):
        return keep_qt_file(parts)
    return True


def keep_qt_file(parts: list) -> bool:
    if parts[0] == "shiboken6":
        return True
    name = parts[-1]
    low = name.lower()
    if len(parts) == 2:  # in PySide6/ itself
        if low.endswith(".exe") or low == "opengl32sw.dll" or low.startswith(("dxcompiler", "dxil")):
            return False
        if low.endswith(".pyd"):
            return name[:-4].split(".")[0] in QT_MODULES
        return True  # .py files; the DLLs are thinned later by what the kept parts load
    if parts[1] == "plugins":
        return len(parts) == 4 and parts[2] in QT_PLUGIN_DIRS and low not in QT_PLUGIN_SKIP
    return parts[1] == "support"  # signature support; not qml, translations, resources, include, typesystems...


# ---------------------------------------------------------------------------------------------- PE imports
def pe_imports(path: Path) -> tuple[list, list] | None:
    """The DLL names a Windows binary loads (its import table) and those it delay-loads; None if not a PE file."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if data[:2] != b"MZ":
        return None
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        return None
    coff = pe + 4
    nsec, = struct.unpack_from("<H", data, coff + 2)
    optsize, = struct.unpack_from("<H", data, coff + 16)
    opt = coff + 20
    magic, = struct.unpack_from("<H", data, opt)
    ddir = opt + (112 if magic == 0x20B else 96)
    imp_rva, = struct.unpack_from("<I", data, ddir + 8)
    dly_rva, = struct.unpack_from("<I", data, ddir + 13 * 8)
    secs = []
    for i in range(nsec):
        vsize, va, rsize, raw = struct.unpack_from("<IIII", data, opt + optsize + 40 * i + 8)
        secs.append((va, max(vsize, rsize), raw))

    def off(rva):
        for va, size, raw in secs:
            if va <= rva < va + size:
                return rva - va + raw
        return None

    def name_at(rva):
        o = off(rva)
        return None if o is None else data[o:data.index(b"\0", o)].decode("ascii", "replace")

    def table(rva, step, at):
        names, o = [], off(rva) if rva else None
        while o is not None and o + step <= len(data):
            n_rva, = struct.unpack_from("<I", data, o + at)
            if n_rva == 0:
                break
            n = name_at(n_rva)
            if n:
                names.append(n)
            o += step
        return names

    return table(imp_rva, 20, 12), table(dly_rva, 32, 4)


def binaries(top: Path):
    for p in top.rglob("*"):
        if p.suffix.lower() in (".dll", ".pyd", ".exe") and p.is_file():
            yield p


def thin_qt_dlls(qt: Path):
    """Leave out the Qt and FFmpeg DLLs that nothing kept in PySide6 loads."""
    need = {n.lower() for n in QT_DLL_ALWAYS}
    todo = [p for p in binaries(qt) if p.parent != qt or p.suffix.lower() == ".pyd"]
    todo += [qt / n for n in os.listdir(qt) if n.lower().startswith(("pyside6", "shiboken6"))]
    here = {n.lower(): qt / n for n in os.listdir(qt) if n.lower().endswith(".dll")}
    while todo:
        p = todo.pop()
        found = pe_imports(p)
        for dep in (found[0] + found[1]) if found else []:
            d = dep.lower()
            if d in here and d not in need:
                need.add(d)
                todo.append(here[d])
    gone = 0
    for n, p in here.items():
        if n not in need and not n.startswith(("msvcp", "vcruntime", "concrt", "pyside6", "shiboken6")):
            gone += p.stat().st_size
            p.unlink()
    log(f"  Qt DLLs nothing loads: {gone / 1e6:.0f} MB left out")


def check_dlls(top: Path) -> list:
    """Every DLL a binary in the package imports must be in the package or a part of Windows itself."""
    runtime = top / "runtime"
    sysdir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    search = [runtime] + [p for p in (runtime / "Lib" / "site-packages").glob("*.libs")] + \
             [runtime / "Lib" / "site-packages" / "PySide6", runtime / "Lib" / "site-packages" / "shiboken6"]
    names = {}
    for d in search:
        if d.is_dir():
            for n in os.listdir(d):
                names.setdefault(n.lower(), d)
    problems, delayed = [], set()
    for p in binaries(top):
        found = pe_imports(p)
        if not found:
            continue
        local = {n.lower() for n in os.listdir(p.parent)}
        for dep, late in [(d, False) for d in found[0]] + [(d, True) for d in found[1]]:
            d = dep.lower()
            if d.startswith(("api-ms-win-", "ext-ms-")) or d in local or d in names:
                continue
            if (sysdir / dep).is_file() and not NOT_ON_A_FRESH_PC.match(d):
                continue
            if late:
                delayed.add(f"{dep} (delay-loaded by {p.relative_to(top)})")
            else:
                problems.append(f"{p.relative_to(top)} needs {dep}")
    for d in sorted(delayed):
        log("  only if used:", d)
    return problems


# ---------------------------------------------------------------------------------------------- building
def copy_tree(src: Path, dst: Path, skip_dir=lambda name: False, skip_file=lambda name: False) -> int:
    n = 0
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if not skip_dir(d) and d != "__pycache__"]
        rel = Path(dirpath).relative_to(src)
        for f in filenames:
            if skip_file(f) or f.endswith(".pyc"):
                continue
            target = dst / rel / f
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(dirpath) / f, target)
            n += target.stat().st_size
    return n


def build_runtime(out: Path):
    base = Path(sys.base_prefix)
    rt = out / "runtime"
    rt.mkdir(parents=True)
    ver = f"{sys.version_info.major}{sys.version_info.minor}"
    for n in ("python.exe", "pythonw.exe", "python3.dll", f"python{ver}.dll", "vcruntime140.dll",
              "vcruntime140_1.dll", "LICENSE.txt"):
        if (base / n).is_file():
            shutil.copy2(base / n, rt / n)
    size = copy_tree(base / "DLLs", rt / "DLLs", skip_file=lambda f: bool(DLLS_SKIP.match(f)))
    size += copy_tree(base / "Lib", rt / "Lib", skip_dir=lambda d: d in STDLIB_SKIP,
                      skip_file=lambda f: f in ("turtle.py",))
    sysdir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for n in VC_RUNTIME:  # the Microsoft C++ runtime, app-local: a fresh Windows may not have it
        if not (rt / n).is_file() and (sysdir / n).is_file():
            shutil.copy2(sysdir / n, rt / n)
    (rt / f"python{ver}._pth").write_text(
        "# the only places Python looks for modules: a Python installed on the PC never mixes in\n"
        ".\nDLLs\nLib\nLib\\site-packages\n..\\app\nimport site\n", encoding="utf-8")
    log(f"  Python {sys.version.split()[0]} and its standard library: {size / 1e6:.0f} MB")


def build_libraries(out: Path):
    site = out / "runtime" / "Lib" / "site-packages"
    dists = distributions()
    total = 0
    for key, dist in sorted(dists.items()):
        n = 0
        for f in dist.files or []:
            rel = str(f).replace("\\", "/")
            if not keep_library_file(rel):
                continue
            src = Path(dist.locate_file(f))
            if not src.is_file():
                continue
            dst = site / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            n += src.stat().st_size
        total += n
    thin_qt_dlls(site / "PySide6")
    log(f"  {len(dists)} libraries: {total / 1e6:.0f} MB before thinning Qt")


# What the app folder may ship. Anything else under postterra_sketchmapper\ stops a setup build and a live update
# (tools/publish_update.py uses these too), so a file dropped there by mistake never goes public. The .pyc files and
# BUILD.txt are made later; _core.pyd is the Rust engine.
SHIP_SUFFIXES = {".py", ".pyc", ".svg", ".png", ".webp", ".json", ".ico", ".html", ".geoid", ".txt"}
SHIP_NAMES = {"_core.pyd", "SOURCE-CODE.zip"}
APP_SKIP_DIRS = {"design_tiles", "__pycache__"}  # drawn again on the PC; Python's own cache


def _app_skip_file(name: str) -> bool:
    """Never copied: the self-test's outputs, compiled files and tools/build_rust.py's note beside the engine."""
    return name.startswith("postterra_selftest") or name.endswith(".pyc") or name == "_core.pyd.stamp"


def not_shipped(names) -> list:
    """Those of *names* (paths in the app folder) that are not a kind of file the app ships, sorted."""
    return sorted(n for n in names if Path(n).name not in SHIP_NAMES and Path(n).suffix.lower() not in SHIP_SUFFIXES)


def app_files(src: Path) -> list:
    """The files build_app copies from *src*: paths relative to it, with forward slashes."""
    found = []
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = sorted(d for d in dirnames if d not in APP_SKIP_DIRS)
        rel = Path(dirpath).relative_to(src)
        found += [(rel / f).as_posix() for f in sorted(filenames) if not _app_skip_file(f)]
    return found


def build_app(out: Path, src: Path = APP):
    """Copy the app from *src* into out\\app\\<its name>. Refuses (SystemExit naming them) when *src* holds files the
    app never ships. Python files get LF line ends, as git stores them, so their compiled files carry the same source
    hash as a live update's (built from git): pictures drawn ahead stay valid after an update."""
    files = app_files(src)
    stray = not_shipped(files)
    if stray:
        raise SystemExit(f"files the app never ships are in {src.name}: {', '.join(stray)} (move them out of the "
                         "folder: the app ships only code, pictures and data)")
    dst = out / "app" / src.name
    size = 0
    for rel in files:
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith(".py"):
            target.write_bytes((src / rel).read_bytes().replace(b"\r\n", b"\n"))
            shutil.copystat(src / rel, target)
        else:
            shutil.copy2(src / rel, target)
        size += target.stat().st_size
    log(f"  the app: {size / 1e6:.1f} MB")


# The app is GPL-3.0-or-later (LICENSE): every build and every live update carries its own source code, as
# app\postterra_sketchmapper\SOURCE-CODE.zip (tools/publish_update.py makes it from the commit it publishes).
SOURCE_ZIP = "SOURCE-CODE.zip"
SOURCE_TOP = "postterra-sketchmapper"  # the folder inside the zip
SOURCE_PARTS = ("postterra_sketchmapper", "rust", "tools/build_package.py", "tools/build_rust.py", "tools/package",
                "pyproject.toml", "requirements.txt", "LICENSE", "README.md")
SOURCE_SKIP_DIRS = {"__pycache__", "target", "design_tiles", ".git"}
# pictures, icons and the geoid ship as they are in the app folder; .pyc / .pyd are what the zip is the source of
SOURCE_SKIP_SUFFIXES = {".svg", ".png", ".webp", ".ico", ".jpg", ".jpeg", ".pyd", ".pyc", ".geoid", ".zip", ".stamp"}
TEXT_SUFFIXES = {".py", ".rs", ".toml", ".md", ".txt", ".c", ".rc", ".iss", ".json", ".html", ".lock", ""}


def source_files(root: Path) -> list:
    """The files of SOURCE_PARTS under *root* (a checkout or a `git archive`) that go in the source zip, sorted."""
    root, out = Path(root), []
    for part in SOURCE_PARTS:
        p = root / part
        if p.is_file():
            out.append(part)
            continue
        for dirpath, dirnames, filenames in os.walk(p):
            dirnames[:] = sorted(d for d in dirnames if d not in SOURCE_SKIP_DIRS)
            rel = Path(dirpath).relative_to(root)
            out += [(rel / f).as_posix() for f in filenames
                    if Path(f).suffix.lower() not in SOURCE_SKIP_SUFFIXES and not _app_skip_file(f)]
    return sorted(out)


def write_source_zip(root: Path, dest: Path) -> int:
    """SOURCE-CODE.zip of the source under *root*, at *dest*: sorted, every date 1980-01-01, text with LF line ends,
    so the same source gives the same zip. Returns how many files it holds."""
    files = source_files(root)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with zipfile.ZipFile(part, "w") as z:
        for rel in files:
            data = (Path(root) / rel).read_bytes()
            if Path(rel).suffix.lower() in TEXT_SUFFIXES:
                data = data.replace(b"\r\n", b"\n")
            info = zipfile.ZipInfo(f"{SOURCE_TOP}/{rel}", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 0
            info.external_attr = 0
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    os.replace(part, dest)
    return len(files)


def make_sourceless(app_dir: Path, python: Path) -> int:
    """Compile every module under *app_dir* to a .pyc beside it (hash-based, never checked), then delete the .py
    files and __pycache__ folders: the package ships compiled code only. Returns how many modules were compiled.
    The compiled files name their source as app\\<path in app_dir> (never this PC's folders), so tracebacks on other
    PCs carry no path of the PC that built them."""
    r = subprocess.run([str(python), "-m", "compileall", "-b", "-q", "-j", "0", "--invalidation-mode",
                        "unchecked-hash", "-s", str(app_dir), "-p", "app", str(app_dir)], capture_output=True,
                       text=True, encoding="utf-8", errors="replace",
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    out = r.stdout + r.stderr
    if r.returncode != 0:
        bad = [ln for ln in out.splitlines() if ln.startswith("***") or ".py" in ln]
        raise SystemExit("a file did not compile:\n" + "\n".join(bad or [out.strip()]))
    n = 0
    for py in sorted(app_dir.rglob("*.py")):
        if not py.with_suffix(".pyc").is_file():
            raise SystemExit(f"{py} has no compiled file")
        py.unlink()
        n += 1
    for cache in list(app_dir.rglob("__pycache__")):
        shutil.rmtree(cache, ignore_errors=True)
    return n


def runtime_id(runtime: Path) -> str:
    """Names this Python and its libraries: the same id means a code-only update fits the installed runtime."""
    parts = [f"python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"]
    site = runtime / "Lib" / "site-packages"
    for d in sorted(site.glob("*.dist-info")) if site.is_dir() else []:
        name, _, ver = d.name[: -len(".dist-info")].rpartition("-")
        parts.append(f"{name}=={ver}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def build_stamp(commit: str, when: datetime.datetime) -> str:
    """"2026-12-10T1505Z-a1b2c3d": the build's name (UTC time, first 7 hex digits of the commit)."""
    return f"{when.astimezone(datetime.timezone.utc):%Y-%m-%dT%H%MZ}-{commit[:7]}"


def write_build_info(pkg: Path, build: str, commit: str, built_at: str):
    (pkg / "BUILD.txt").write_text(f"build={build}\ncommit={commit}\nbuilt_at={built_at}\n", encoding="utf-8")


def git_commit() -> str:
    """The commit this build comes from, with "-dirty" when the tree has uncommitted changes."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                              errors="replace").stdout.strip()
    sha = git("rev-parse", "HEAD") or "unknown"
    return sha + "-dirty" if git("status", "--porcelain") else sha


def clean_env(home: Path) -> dict:
    """The environment of a PC with nothing installed: Windows' own folders on PATH, no Python settings."""
    keep = ("SystemRoot", "SystemDrive", "WINDIR", "TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
            "HOMEDRIVE", "HOMEPATH", "USERNAME", "USERDOMAIN", "COMPUTERNAME", "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER", "OS", "ComSpec", "PATHEXT", "ProgramData",
            "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "CommonProgramFiles", "PUBLIC")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    win = env.get("SystemRoot", r"C:\Windows")
    env["PATH"] = rf"{win}\System32;{win};{win}\System32\Wbem;{win}\System32\WindowsPowerShell\v1.0"
    env["POSTTERRA_HOME"] = str(home)
    return env


def run_bundled(out: Path, code: str, env: dict, timeout=600) -> subprocess.CompletedProcess:
    """Run *code* with the package's own exe (in its Python mode), from a folder with nothing in it."""
    with tempfile.TemporaryDirectory(prefix="ptsm_clean_") as cwd:
        return subprocess.run([str(out / f"{NAME}.exe"), "-c", code], cwd=cwd, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout)


def compile_ahead(out: Path, python: Path | None = None):
    """Compile the libraries and the app ahead (runtime\\Lib\\..., app\\...: the compiled files name their source by
    its place in the package, never by this PC's folders)."""
    t = time.time()
    r = subprocess.run([str(python or out / "runtime" / "python.exe"), "-m", "compileall", "-q", "-j", "0",
                        "--invalidation-mode", "unchecked-hash", "-s", str(out), str(out / "runtime" / "Lib"),
                        str(out / "app")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    bad = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("***")]
    log(f"  compiled ahead in {time.time() - t:.0f} s" + (f" ({len(bad)} files could not be, all in libraries' "
                                                          f"spare parts)" if bad else ""))
    for ln in bad[:5]:
        log("   ", ln)


DRAW_TILES = r"""
import os, sys
from PySide6 import QtWidgets
app = QtWidgets.QApplication(sys.argv[:1])
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.ui import designs_panel as dp
n = 0
ready = [d.key for d in ds.DESIGNS if dp.ready_picture(d.key) is not None]
for d in ds.DESIGNS:
    if d.key in ready:
        continue
    path = dp._tile_files(d.key, dp.ICON, 2.0)[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    if dp._draw_design(d.key, dp.ICON, 2.0).save(str(path), "PNG"):
        n += 1
print(len(ready), "of", len(ds.DESIGNS), "design pictures ship as they are,", n, "more drawn ahead")
from postterra_sketchmapper import khubaib as kb
looks = [o for o in ("",) + kb.OUTFITS if kb.outfit_or_everyday(o) == o]
cut = sum(kb.save_cutout(kb.cut_files(o)[0], *kb.cut_now(o)) for o in looks)
print(cut, "of", len(looks), "Khubaib cut-outs made ahead")
"""


def draw_tiles(out: Path):
    with tempfile.TemporaryDirectory(prefix="ptsm_home_") as home:
        r = run_bundled(out, DRAW_TILES, clean_env(Path(home)))
    log("  " + (r.stdout.strip() or r.stderr.strip()[-600:]))


def find_vcvars() -> Path | None:
    """Visual Studio's vcvars64.bat (not an Insiders preview), or None when the C++ tools are not on this PC."""
    return next((p for p in sorted(Path(r"C:\Program Files\Microsoft Visual Studio").glob(
        "*/*/VC/Auxiliary/Build/vcvars64.bat")) if "Insiders" not in str(p)), None)


def compile_launcher(work: Path, safe: bool = False) -> Path:
    """Build the launcher in *work* (its sources are copied there): normal.exe, or safe.exe (--graphics=low)."""
    vcvars = find_vcvars()
    if vcvars is None:
        raise SystemExit("Visual Studio's C++ tools (vcvars64.bat) are needed to build the launcher")
    work.mkdir(parents=True, exist_ok=True)
    for n in ("launcher.c", "launcher.rc"):
        shutil.copy2(HERE / n, work / n)
    shutil.copy2(APP / "icons" / "app.ico", work / "app.ico")
    nums = [int(x) for x in re.findall(r"\d+", version())[:3]] + [0, 0, 0]
    commas = ",".join(str(x) for x in nums[:4])
    dots = ".".join(str(x) for x in nums[:3])
    (work / "version.h").write_text(f'#define VER_COMMAS {commas}\n#define VER_DOTS "{dots}"\n', encoding="ascii")
    name = "safe" if safe else "normal"
    cl = "cl /nologo /O2 /MT /W3 /DUNICODE /D_UNICODE" + (" /DSAFE_GRAPHICS" if safe else "")
    link = "/link /SUBSYSTEM:WINDOWS shell32.lib user32.lib"
    cmd = (f'call "{vcvars}" >nul && rc /nologo /fo launcher.res launcher.rc && '
           f'{cl} /Fo"{name}.obj" /Fe"{name}.exe" launcher.c launcher.res {link}')
    r = subprocess.run(cmd, shell=True, cwd=work, capture_output=True, text=True, errors="replace",
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise SystemExit(f"the launcher did not build:\n{r.stdout}\n{r.stderr}")
    return work / f"{name}.exe"


def turn_updates_off(out: Path):
    """--no-updates: the installed copy never looks for live updates. They carry the published app, so they would take
    the place of changes that are only on this PC. Python runs this file at each start; a later setup replaces it."""
    (out / "runtime" / "Lib" / "site-packages" / "sitecustomize.py").write_text(
        "# a build of local changes (tools/build_package.py --no-updates)\n"
        "import os\n\nos.environ.setdefault(\"POSTTERRA_NO_UPDATES\", \"1\")\n", encoding="utf-8")
    log("  live updates: off in this build")


def build_launchers(out: Path):
    work = DIST / "_build"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copy2(compile_launcher(work), out / f"{NAME}.exe")
    shutil.copy2(compile_launcher(work, safe=True), out / f"{NAME} (safe graphics).exe")
    log("  launchers built")


README = """PostTerra SketchMapper {version}
====================================

Start it with "PostTerra SketchMapper.exe". Nothing needs to be installed: Python and every library come with it.
To open a project straight away, drop a .ptsm file on the exe (the setup also makes .ptsm files open with a double-click).

If the 3D view is slow, flickers or stays black (an old laptop, a virtual machine, Remote Desktop), start
"PostTerra SketchMapper (safe graphics).exe" instead. You can also choose in the app: View > Graphics quality
(Automatic, High, Balanced, Low). Automatic picks Low or Balanced on weak graphics and small memory by itself.

Needs: Windows 10 or 11 (64-bit) and graphics that can do OpenGL 3.2 (almost every PC since 2012).
Your settings and projects are kept in your own user folder, not here, so this folder can be replaced by a new version.

PostTerra SketchMapper is free software under the GNU General Public License, version 3 or any later version
(app\\postterra_sketchmapper\\LICENSE-GPL-3.0.txt). It comes WITHOUT ANY WARRANTY. Its source code is in
app\\postterra_sketchmapper\\SOURCE-CODE.zip, and every update brings the source of that version.
"""


def build(args):
    t0 = time.time()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    log(f"Building {OUT}")
    build_runtime(OUT)
    build_libraries(OUT)
    if args.no_updates:
        turn_updates_off(OUT)
    build_app(OUT)
    (OUT / "runtime" / "runtime-id.txt").write_text(runtime_id(OUT / "runtime") + "\n", encoding="ascii")
    now = datetime.datetime.now(datetime.timezone.utc)
    commit = git_commit()
    write_build_info(OUT / "app" / APP.name, build_stamp(commit, now), commit, f"{now:%Y-%m-%dT%H:%M:%SZ}")
    build_launchers(OUT)
    compile_ahead(OUT)
    n = make_sourceless(OUT / "app", OUT / "runtime" / "python.exe")
    log(f"  {n} app modules compiled, their source removed")
    n = write_source_zip(ROOT, OUT / "app" / APP.name / SOURCE_ZIP)  # GPL: the source goes with it
    log(f"  {SOURCE_ZIP}: {n} source files")
    draw_tiles(OUT)
    (OUT / "Read me.txt").write_text(README.format(version=version()), encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    log(f"Folder ready: {size / 1e6:.0f} MB in {time.time() - t0:.0f} s")


CLEAN_START = r"""
import os, sys, time, ctypes, ctypes.wintypes as w
t = time.perf_counter()
import numpy, scipy.spatial, shapely, pyproj, pyogrio, laspy, trimesh, ezdxf, PIL.Image, collada, contourpy
import vtkmodules.vtkRenderingOpenGL2, pyvista, pyvistaqt
from PySide6 import QtWidgets, QtSvg, QtNetwork, QtMultimedia
import postterra_sketchmapper.gui
import postterra_sketchmapper.qt_env
import postterra_sketchmapper.planpic
import postterra_sketchmapper.sky_lighting
import postterra_sketchmapper.showcase
import postterra_sketchmapper.smart_automation
import postterra_sketchmapper.framing_bom
import postterra_sketchmapper.build_stages
import postterra_sketchmapper.community
import postterra_sketchmapper.ui.showcase_overlay
import postterra_sketchmapper.ui.automation_dialog
import postterra_sketchmapper.auto_floorplan
import postterra_sketchmapper.manual_framing
import postterra_sketchmapper.ui.manual_framing_dialog
import postterra_sketchmapper.model_texture
import postterra_sketchmapper.ui.model_texture_tools
import postterra_sketchmapper.escalator_anim
import postterra_sketchmapper.ui.escalator_anim_tools
import postterra_sketchmapper.present_explore
import postterra_sketchmapper.ui.present_explore_tools
import postterra_sketchmapper.tiff_studio
import postterra_sketchmapper.ui.tiff_studio_dialog
import postterra_sketchmapper.roof_complex
import postterra_sketchmapper.roof_manual
import postterra_sketchmapper.ui.roof_manual_tools
import postterra_sketchmapper.ui.help_dialog
import postterra_sketchmapper.ui.sketchup_draw_tools
import postterra_sketchmapper.ui.sketchup_pro_panels
import postterra_sketchmapper.map_texture_copy
import postterra_sketchmapper.ui.protractor_gizmo
import postterra_sketchmapper.texture_uv
import postterra_sketchmapper.ui.texture_position
import postterra_sketchmapper.ui.image_place_tools
import postterra_sketchmapper.pinpoint3d
import postterra_sketchmapper.ui.pinpoint_tools
import postterra_sketchmapper.ui.smooth_drag
import postterra_sketchmapper.ui.edge_blocks
import postterra_sketchmapper.ui.toolbar_customize
import postterra_sketchmapper.plugins
import postterra_sketchmapper.builtin_plugins
import postterra_sketchmapper.ui.extension_manager
import postterra_sketchmapper._dev_credits
print(f"imports {time.perf_counter() - t:.1f} s")
top = os.path.dirname(sys.executable).lower()
print("python", sys.version.split()[0], "from", sys.executable)
bad = [p for p in sys.path if p and not os.path.abspath(p).lower().startswith(top)]
print("sys.path outside the package:", bad or "none")
psapi, k32 = ctypes.WinDLL("psapi"), ctypes.WinDLL("kernel32")
mods = (w.HMODULE * 4096)(); need = w.DWORD()
psapi.EnumProcessModules(k32.GetCurrentProcess(), mods, ctypes.sizeof(mods), ctypes.byref(need))
win = os.environ["SystemRoot"].lower()
outside, vc_sys = [], []
for h in mods[:need.value // ctypes.sizeof(w.HMODULE)]:
    buf = ctypes.create_unicode_buffer(32768)
    k32.GetModuleFileNameW(w.HMODULE(h), buf, 32768)
    p = buf.value.lower()
    if not p.startswith(top) and not p.startswith(win):
        outside.append(p)
    if p.startswith(win) and os.path.basename(p).startswith(("msvcp1", "vcruntime", "concrt", "vcomp")):
        vc_sys.append(p)
print("DLLs from outside the package and Windows:", outside or "none")
print("C++ runtime taken from Windows instead of the package:", vc_sys or "none")
print("OK" if not bad and not outside and not vc_sys else "PROBLEM")
"""


def check(args) -> bool:
    top = Path(args.folder) if getattr(args, "folder", None) else OUT
    if not (top / f"{NAME}.exe").is_file():
        raise SystemExit(f"no build in {top}")
    log(f"Checking every DLL {top} loads is in it (or part of Windows)...")
    problems = check_dlls(top)
    for p in problems:
        log("  MISSING:", p)
    log("  all found" if not problems else f"  {len(problems)} missing")
    log("Starting it with a bare PATH, no Python settings, from an empty folder...")
    with tempfile.TemporaryDirectory(prefix="ptsm_home_") as home:
        r = run_bundled(top, CLEAN_START, clean_env(Path(home)))
    out = (r.stdout + r.stderr).strip()
    for ln in out.splitlines()[-12:]:
        log("  " + ln)
    ok = r.returncode == 0 and out.splitlines()[-1:] == ["OK"] and not problems
    log("Check passed" if ok else "Check FAILED")
    return ok


def make_zip():
    target = DIST / f"PostTerra-SketchMapper-{version()}-win64.zip"
    t = time.time()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, Path(NAME) / p.relative_to(OUT))
    log(f"Zip: {target} ({target.stat().st_size / 1e6:.0f} MB, {time.time() - t:.0f} s)")


def make_setup():
    iscc = next((p for p in (Path(os.environ.get(v, "")) / d / "ISCC.exe"
                             for v in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")
                             for d in ("Inno Setup 7", "Inno Setup 6", r"Programs\Inno Setup 7",
                                       r"Programs\Inno Setup 6")) if p.is_file()), None)
    if iscc is None:
        log("Setup: Inno Setup is not on this PC, so only the folder and the zip were made")
        return
    t = time.time()
    r = subprocess.run([str(iscc), "/Q", f"/DSourceDir={OUT}", f"/DAppVersion={version()}", f"/O{DIST}",
                        str(HERE / "setup.iss")], capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"the setup did not build:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    setup = DIST / f"PostTerra-SketchMapper-Setup-{version()}.exe"
    log(f"Setup: {setup} ({setup.stat().st_size / 1e6:.0f} MB, {time.time() - t:.0f} s)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only check an existing build")
    ap.add_argument("--folder", help="with --check: the build to check, e.g. one unpacked from the zip elsewhere")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--no-setup", action="store_true")
    ap.add_argument("--no-updates", action="store_true", help="the installed copy never takes live updates")
    args = ap.parse_args(argv)
    if sys.version_info[:2] != (3, 13) or struct.calcsize("P") != 8:
        log(f"note: the package gets this Python ({sys.version.split()[0]}); the launcher expects 3.13, 64-bit")
    if not args.check:
        build(args)
    ok = check(args)
    if ok and not args.check:
        if not args.no_zip:
            make_zip()
        if not args.no_setup:
            make_setup()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
