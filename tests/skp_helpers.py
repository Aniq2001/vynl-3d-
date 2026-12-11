"""Shared helpers for the .skp tests (test files import this as ``from skp_helpers import ...``)."""
from __future__ import annotations

import re
from pathlib import Path

DATA = Path(__file__).parent / "data" / "skp"
# 2021+ files kept as cross-checks for the reader (everything else in DATA is a 2013-2020 file).
CROSS_CHECK = {"nesting_2021.skp", "face_colors_2021.skp", "instance_scale_term_2021.skp", "texture_tiff_2021.skp"}

_VERSION = re.compile(r"\{\d+\.\d+\.\d+\}")


def header_version(path) -> str:
    """The ``{major.minor.build}`` in the file's first 512 bytes read as UTF-16-LE; "" when absent."""
    with open(path, "rb") as f:
        head = f.read(512)
    m = _VERSION.search(head.decode("utf-16-le", errors="ignore"))
    return m.group(0) if m else ""


def header_major(path) -> int:
    v = header_version(path)
    return int(v[1:].split(".")[0]) if v else 0
