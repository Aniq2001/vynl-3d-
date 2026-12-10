"""Build the Rust speed-ups (rust/) and put them next to the Python code.

    python tools/build_rust.py

Needs Rust (https://rustup.rs). The result is postterra_sketchmapper/_core.pyd on Windows (_core.abi3.so elsewhere);
one build works for every Python from 3.10 on. Without it the app still runs, using the NumPy versions in fast.py.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CRATE = REPO / "rust"
PACKAGE = REPO / "postterra_sketchmapper"


def find_cargo() -> str:
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo"))
    if not Path(cargo).exists():
        raise SystemExit("Rust is not installed: get it from https://rustup.rs, then run this again.")
    return cargo


def rust_source_hash(crate: Path) -> str:
    """sha256 over the crate's Cargo.toml, Cargo.lock and every file under src/ (sorted relative paths + bytes)."""
    files = [crate / "Cargo.toml", crate / "Cargo.lock"] + [p for p in (crate / "src").rglob("*") if p.is_file()]
    h = hashlib.sha256()
    for f in sorted((f for f in files if f.is_file()), key=lambda f: f.relative_to(crate).as_posix()):
        h.update(f.relative_to(crate).as_posix().encode("utf-8") + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def main() -> int:
    cargo = find_cargo()
    env = dict(os.environ, PYO3_PYTHON=sys.executable)
    env["PATH"] = str(Path(cargo).parent) + os.pathsep + env.get("PATH", "")
    r = subprocess.run([cargo, "build", "--release", "--manifest-path", str(CRATE / "Cargo.toml")], env=env)
    if r.returncode != 0:
        return r.returncode
    release = CRATE / "target" / "release"
    if sys.platform == "win32":
        built, target = release / "_core.dll", PACKAGE / "_core.pyd"
    elif sys.platform == "darwin":
        built, target = release / "lib_core.dylib", PACKAGE / "_core.abi3.so"
    else:
        built, target = release / "lib_core.so", PACKAGE / "_core.abi3.so"
    try:
        shutil.copy2(built, target)
    except PermissionError:
        raise SystemExit(f"{target.name} is in use: close PostTerra SketchMapper (and any Python using it) and run "
                         "this again.")
    (PACKAGE / "_core.pyd.stamp").write_text(rust_source_hash(CRATE) + "\n", encoding="ascii")
    print(f"Built {target.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
