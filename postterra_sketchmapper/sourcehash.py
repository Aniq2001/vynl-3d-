"""What to fingerprint for a piece of code, whether the app runs from .py files or from compiled .pyc files only."""
from __future__ import annotations

from pathlib import Path


def code_bytes(path: Path) -> bytes:
    """The bytes that stand for *path*'s code. A hash-based .pyc (the packaged app) holds the hash of its source in
    bytes 8..16, the same in every build of the same code (the rest of the file is not); that hash is returned.
    Any other file gives its bytes; a missing file gives its name."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return str(path).encode()
    if Path(path).suffix == ".pyc" and len(data) >= 16 and int.from_bytes(data[4:8], "little") & 1:
        return data[8:16]
    return data
