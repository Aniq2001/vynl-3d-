"""Hatch patterns from .pat files (the plain-text pattern files of CAD programs), read with care and drawn on cuts (no
Qt).

A pattern is ``*NAME, what it is`` and then one row for each family of parallel lines::

    angle, x-origin, y-origin, shift along the line, distance to the next line [, dash, -gap, dash, -gap ...]

A dash of 0 is a dot. ``read(path)`` gives plain dicts {"name", "about", "unit", "rows"} that are kept in the project as
they are; "unit" is the number of mm one unit of the file is on the paper (a file in inches: 25.4). Nothing in a file is
ever run or looked up; a row that is no good is left out and said.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import shapely

MAX_BYTES = 4_000_000
MAX_PATTERNS = 2000
MAX_ROWS = 500  # families of one pattern
MAX_DASHES = 64
MAX_VALUE = 1e6
MAX_PIECES = 20000  # lines of one hatch: past it the pattern is made wider apart
MIN_GAP = 0.2  # mm on the paper between two lines
DOT = 0.12  # mm
_UNITS = re.compile(r"^;\s*%UNITS\s*=\s*(MM|INCH(?:ES)?)", re.I)


class PatError(ValueError):
    """A .pat file that cannot be used; the message says why."""


def _text(raw: bytes) -> str:
    if b"\x00" in raw[:4000] and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise PatError("That is not a hatch pattern file (.pat): it is not plain text.")
    for enc in (("utf-16",) if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "cp1252", "latin-1")):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise PatError("That hatch pattern file cannot be read as text.")


def _row(line: str):
    """The numbers of one row, None when it is no good."""
    try:
        v = [float(x) for x in line.rstrip(", \t").split(",")]
    except ValueError:
        return None
    if not 5 <= len(v) <= 5 + MAX_DASHES or not all(math.isfinite(x) and abs(x) <= MAX_VALUE for x in v):
        return None
    if abs(v[4]) < 1e-6:
        return None  # the next line would lie on this one
    if len(v) > 5 and sum(abs(x) for x in v[5:]) < 1e-6:
        return None
    return v


def parse(text: str) -> tuple:
    """([pattern dicts], [what was left out, in words])."""
    out, notes, now, unit, bad = [], [], None, None, 0
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(";"):
            got = _UNITS.match(line)
            if got:
                unit = 1.0 if got.group(1).upper() == "MM" else 25.4
            continue
        line = line.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("*"):
            if len(out) >= MAX_PATTERNS:
                notes.append(f"Only the first {MAX_PATTERNS} patterns were read.")
                break
            name, _c, about = line[1:].partition(",")
            name = "".join(c for c in name.strip() if c.isprintable())[:60]
            now = {"name": name or f"Pattern {len(out) + 1}", "about": about.strip()[:120], "rows": []}
            out.append(now)
            continue
        row = _row(line)
        if row is None or now is None or len(now["rows"]) >= MAX_ROWS:
            bad += 1
            continue
        now["rows"].append(row)
    empty = [p["name"] for p in out if not p["rows"]]
    out = [p for p in out if p["rows"]]
    if bad:
        notes.append(f"{bad} line{'' if bad == 1 else 's'} of the file could not be used.")
    if empty:
        notes.append("No lines in: " + ", ".join(empty[:5]) + (" …" if len(empty) > 5 else "") + ".")
    if out and unit is None:  # files in inches have lines a fraction of a unit apart
        gaps = [min(abs(r[4]) for r in p["rows"]) for p in out]
        unit = 25.4 if float(np.median(gaps)) < 0.8 else 1.0
    for p in out:
        p["unit"] = unit
    return out, notes


def read(path) -> tuple:
    """([pattern dicts], notes) of a .pat file. PatError with plain words when there is nothing to use."""
    path = Path(path)
    try:
        if path.stat().st_size > MAX_BYTES:
            raise PatError(f"{path.name} is too big for a hatch pattern file.")
        raw = path.read_bytes()
    except OSError as e:
        raise PatError(f"{path.name} could not be opened: {e.strerror or e}") from e
    got, notes = parse(_text(raw))
    if not got:
        raise PatError(f"There is no hatch pattern in {path.name}. A pattern starts with a line like *BRICK, and has rows "
                       "of numbers under it.")
    return got, notes


def clean(p):
    """A pattern kept in a project, checked again (the file may have been changed by hand); None when it is no good."""
    if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not isinstance(p.get("rows"), list):
        return None
    rows = []
    for r in p["rows"][:MAX_ROWS]:
        if isinstance(r, list) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r):
            got = _row(",".join(repr(float(v)) for v in r))
            if got is not None:
                rows.append(got)
    u = p.get("unit")
    if not rows or isinstance(u, bool) or not isinstance(u, (int, float)) or not 1e-3 <= u <= 1e4:
        return None
    return {"name": p["name"][:60], "about": str(p.get("about") or "")[:120], "unit": float(u), "rows": rows}


# ---- drawing --------------------------------------------------------------------------------------------------------

def _family(row, unit: float, f: float):
    """(u, v, origin, shift, gap, dashes) of a row on the paper, *f* times as big."""
    a = math.radians(row[0])
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    s = unit * f
    return u, v, np.array(row[1:3]) * s, row[3] * s, row[4] * s, [x * s for x in row[5:]]


def _count(polys, rows, unit, f) -> float:
    n = 0.0
    for row in rows:
        _u, _v, _o, _dx, gap, dashes = _family(row, unit, f)
        if abs(gap) < MIN_GAP:
            return math.inf
        period = sum(abs(x) for x in dashes)
        for p in polys:
            x0, y0, x1, y1 = p.bounds
            d = math.hypot(x1 - x0, y1 - y0)
            lines = d / abs(gap) + 1
            n += max(lines, p.area / abs(gap) / period * max(1, len(dashes) / 2)) if period > 0 else lines
    return n


def lines(pattern: dict, polys, size: float = 1.0) -> list:
    """The pattern's polylines (N, 2) inside shapely polygons (view mm). One that would draw too many lines, or lines that
    run into each other, is made bigger."""
    if not polys:
        return []
    rows, unit, f = pattern["rows"], float(pattern["unit"]), float(size)
    for _ in range(60):
        if _count(polys, rows, unit, f) <= MAX_PIECES:
            break
        f *= 1.5
    else:
        return []
    out = []
    for row in rows:
        u, v, o, dx, gap, dashes = _family(row, unit, f)
        period = sum(abs(x) for x in dashes)
        for p in polys:
            c = np.asarray(p.exterior.coords, float) - o
            a, b = c @ u, c @ v
            ks = np.arange(math.ceil(min(b.min() / gap, b.max() / gap)), math.floor(max(b.min() / gap, b.max() / gap)) + 1)
            if not len(ks):
                continue
            ends = np.stack([o + np.outer(np.full(len(ks), a.min() - 1.0), u) + np.outer(ks * gap, v),
                             o + np.outer(np.full(len(ks), a.max() + 1.0), u) + np.outer(ks * gap, v)], axis=1)
            parts, which = shapely.get_parts(shapely.intersection(shapely.linestrings(ends), p), return_index=True)
            for g, w in zip(parts, which):
                if g.geom_type != "LineString" or g.length <= 0.02:
                    continue
                q = np.asarray(g.coords, float)
                at = float((q[0] - o) @ u)
                s0, s1 = sorted((at, float((q[-1] - o) @ u)))
                base = o + v * float(ks[w] * gap)
                if period <= 0:
                    out.append(np.array([base + u * s0, base + u * s1]))
                    continue
                start = float(ks[w] * dx)  # where this line's dashes begin
                s = start + math.floor((s0 - start) / period) * period
                while s < s1:
                    for x in dashes:
                        n = DOT if x == 0 else abs(x)
                        if x >= 0:
                            e0, e1 = max(s, s0), min(s + n, s1)
                            if e1 - e0 > 0.02:
                                out.append(np.array([base + u * e0, base + u * e1]))
                        s += abs(x)
    return out
