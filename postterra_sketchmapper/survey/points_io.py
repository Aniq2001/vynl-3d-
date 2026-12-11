"""Survey point list reader: sniff a text point file, then read it into arrays.

Coordinates come back as read from the file, in the file's own CRS: x = easting,
y = northing, z = height. The UI shifts them into design coordinates later.

Column roles: ``id``, ``e``, ``n``, ``z``, ``code`` and ``skip``. The first three
numeric columns after the id are plan, plan, height. Text columns after the id
are the code. Extra numeric columns are skipped.

E/N order: the first plan column is easting unless its values sit outside
100 000 to 900 000 while the second's sit inside it. With a UTM EPSG (326xx or
327xx) or no EPSG, the same rule is checked again against every row. With any
other EPSG the guess passed in is used as it stands.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WHITESPACE = "whitespace"
SNIFF_ROWS = 200
_INT_RE = re.compile(r"^[+-]?\d+$")
_WS_TOKEN_RE = re.compile(r'"([^"]*)"|(\S+)')
_EASTING_LO = 100_000.0
_EASTING_HI = 900_000.0
_LOOKS_LIKE_EASTING = 0.9
_NUMERIC_SHARE = 0.5
_MIN_EXPLICIT_COLS = 3
_EXPLICIT_SEPS = ("\t", ";", ",")


@dataclass
class Guess:
    sep: str  # ",", ";", "\t" or WHITESPACE
    header: bool
    roles: dict  # column index -> role
    order: str  # "EN" or "NE"


@dataclass
class ReadResult:
    ids: list
    xyz: np.ndarray  # shape (n, 3), file CRS
    codes: list
    duplicates: list  # ids that appeared more than once; the last values are kept
    skipped_rows: int


def _to_float(text):
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _split(line, sep):
    if sep == WHITESPACE:
        return [a or b for a, b in _WS_TOKEN_RE.findall(line)]
    if not line.strip():
        return []
    row = next(csv.reader([line], delimiter=sep, quotechar='"'))
    return [field.strip() for field in row]


def _clean_lines(text_lines):
    return [line.rstrip("\r\n") for line in text_lines if line.strip()]


def _read_text(path):
    data = Path(path).read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _choose_sep(lines):
    for sep in _EXPLICIT_SEPS:
        counts = [len(_split(line, sep)) for line in lines]
        cols = max(set(counts), key=counts.count)
        if cols >= _MIN_EXPLICIT_COLS and sum(c == cols for c in counts) >= len(counts) - 1:
            return sep
    return WHITESPACE


def _is_header(fields):
    if not fields:
        return False
    non_numeric = sum(_to_float(f) is None for f in fields)
    return non_numeric * 2 > len(fields)


def _analyse(rows, width):
    columns = []
    for j in range(width):
        vals = [r[j] for r in rows if j < len(r) and r[j] != ""]
        if not vals:
            columns.append(None)
            continue
        floats = [_to_float(v) for v in vals]
        share = sum(f is not None for f in floats) / len(vals)
        columns.append(
            {
                "numeric": share >= _NUMERIC_SHARE,
                "intlike": all(_INT_RE.match(v) for v in vals),
                "unique": len(set(vals)) == len(vals),
                "vals": vals,
            }
        )
    return columns


def _easting_share(vals):
    floats = [f for f in (_to_float(v) for v in vals) if f is not None]
    if not floats:
        return 0.0
    inside = sum(_EASTING_LO <= f <= _EASTING_HI for f in floats)
    return inside / len(floats)


def _en_order(first_vals, second_vals):
    first_is_e = _easting_share(first_vals) >= _LOOKS_LIKE_EASTING
    second_is_e = _easting_share(second_vals) >= _LOOKS_LIKE_EASTING
    if second_is_e and not first_is_e:
        return "NE"
    return "EN"


def _assign_roles(columns):
    roles = {}
    numeric_idx = [j for j, c in enumerate(columns) if c and c["numeric"]]

    id_col = None
    for j, c in enumerate(columns):
        if c is None:
            continue
        numeric_after = [x for x in numeric_idx if x > j]
        if not c["numeric"] or (c["intlike"] and c["unique"] and len(numeric_after) >= 3):
            id_col = j
            break
    if id_col is not None:
        roles[id_col] = "id"

    plan = [j for j in numeric_idx if j != id_col]
    order = "EN"
    if len(plan) >= 2:
        first, second = plan[0], plan[1]
        order = _en_order(columns[first]["vals"], columns[second]["vals"])
        if order == "NE":
            roles[first], roles[second] = "n", "e"
        else:
            roles[first], roles[second] = "e", "n"
    if len(plan) >= 3:
        roles[plan[2]] = "z"
    for j in plan[3:]:
        roles[j] = "skip"

    for j, c in enumerate(columns):
        if c is None or j in roles:
            continue
        roles[j] = "code" if not c["numeric"] else "skip"
    return roles, order


def sniff(text_lines):
    """Guess the separator, header row, column roles and E/N order from the first lines."""
    lines = _clean_lines(text_lines)[:SNIFF_ROWS]
    if lines:
        lines[0] = lines[0].lstrip("﻿")
    if not lines:
        return Guess(sep=",", header=False, roles={}, order="EN")

    sep = _choose_sep(lines)
    rows = [_split(line, sep) for line in lines]
    header = _is_header(rows[0])
    data = rows[1:] if header else rows
    if not data:
        return Guess(sep=sep, header=header, roles={}, order="EN")

    width = max(len(r) for r in data)
    roles, order = _assign_roles(_analyse(data, width))
    return Guess(sep=sep, header=header, roles=roles, order=order)


def preview_rows(path, n=20):
    """First ``n`` non-blank rows of the file, split with the sniffed separator."""
    lines = _clean_lines(_read_text(path).splitlines())
    if not lines:
        return []
    sep = sniff(lines).sep
    return [_split(line, sep) for line in lines[:n]]


def _is_utm(epsg):
    match = re.search(r"\d+", str(epsg))
    if not match:
        return False
    code = int(match.group())
    return 32601 <= code <= 32660 or 32701 <= code <= 32760


def _role_col(roles, role):
    for j in sorted(roles):
        if roles[j] == role:
            return j
    return None


def _resolve_order(rows, roles):
    plan = sorted(j for j, r in roles.items() if r in ("e", "n"))
    if len(plan) != 2:
        return roles
    first, second = plan
    first_vals = [r[first] for r in rows if first < len(r)]
    second_vals = [r[second] for r in rows if second < len(r)]
    roles = dict(roles)
    if _en_order(first_vals, second_vals) == "NE":
        roles[first], roles[second] = "n", "e"
    else:
        roles[first], roles[second] = "e", "n"
    return roles


def _cell(fields, j):
    if j is None or j >= len(fields):
        return ""
    return fields[j]


def read_points(path, guess, epsg=None):
    """Read the point file using ``guess``. Duplicate ids keep the last values."""
    lines = _clean_lines(_read_text(path).splitlines())
    if guess.header and lines:
        lines = lines[1:]
    rows = [_split(line, guess.sep) for line in lines]

    roles = dict(guess.roles)
    if epsg is None or _is_utm(epsg):
        roles = _resolve_order(rows, roles)

    e_col = _role_col(roles, "e")
    n_col = _role_col(roles, "n")
    z_col = _role_col(roles, "z")
    id_col = _role_col(roles, "id")
    code_cols = sorted(j for j, r in roles.items() if r == "code")
    if e_col is None or n_col is None:
        raise ValueError("Could not find easting and northing columns in this file.")

    ids, codes, points = [], [], []
    index = {}
    duplicates = []
    seen_dup = set()
    skipped = 0
    for number, fields in enumerate(rows, start=1):
        e = _to_float(_cell(fields, e_col))
        n = _to_float(_cell(fields, n_col))
        z = 0.0 if z_col is None else _to_float(_cell(fields, z_col))
        if e is None or n is None or z is None:
            skipped += 1
            continue
        pid = _cell(fields, id_col) if id_col is not None else ""
        if not pid:
            pid = str(number)
        code = " ".join(c for c in (_cell(fields, j) for j in code_cols) if c)

        if pid in index:
            i = index[pid]
            points[i] = (e, n, z)
            codes[i] = code
            if pid not in seen_dup:
                seen_dup.add(pid)
                duplicates.append(pid)
        else:
            index[pid] = len(ids)
            ids.append(pid)
            codes.append(code)
            points.append((e, n, z))

    xyz = np.array(points, dtype=float).reshape(-1, 3)
    return ReadResult(ids=ids, xyz=xyz, codes=codes, duplicates=duplicates, skipped_rows=skipped)
