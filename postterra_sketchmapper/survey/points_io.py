"""Survey point list reader: sniff a text point file, then read it into arrays.

Coordinates come back as read from the file, in the file's own CRS: x = easting,
y = northing, z = height. The UI shifts them into design coordinates later.

Column roles: ``id``, ``e``, ``n``, ``z``, ``code`` and ``skip``. The first column
is the id when it is text, or whole numbers followed by three more numeric columns
(ids may repeat or mix text and numbers). The next three numeric columns are plan,
plan, height. Every other filled column is code, kept as text even when numeric.
Rows may differ in length (optional code), trailing empty columns are ignored, and
with ";", tab or whitespace separators a decimal comma ("12,3") is read as 12.3.
``skip`` is never guessed; the UI may set it.

E/N order: header names (N/North/Northing, E/East/Easting) decide when present.
Otherwise the first plan column is easting unless its values sit outside
100 000 to 900 000 while the second's sit inside it. ``read_points`` with no guess
sniffs the file and, with a UTM EPSG (326xx or 327xx) or no EPSG, checks the same
rule again against every row. A guess passed in (the import window's choices) is
used as it stands.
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
_DECIMAL_COMMA_RE = re.compile(r"^[+-]?\d+,\d+$")
_WORD_RE = re.compile(r"[a-z]+")
_WS_TOKEN_RE = re.compile(r'"([^"]*)"|(\S+)')
_EASTING_LO = 100_000.0
_EASTING_HI = 900_000.0
_LOOKS_LIKE_EASTING = 0.9
_NUMERIC_SHARE = 0.5
_FRACTION_SHARE = 0.2  # a first column with this share of decimals is a coordinate, not an id
_ROW_SHARE = 0.8  # share of rows that must fit a separator
_MIN_EXPLICIT_COLS = 3
_EXPLICIT_SEPS = ("\t", ";", ",")
_NORTH_NAMES = {"n", "north", "northing", "northings"}
_EAST_NAMES = {"e", "east", "easting", "eastings"}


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


def _to_float(text, sep=","):
    """Parse a number. With any separator but comma, a decimal comma ("12,3") is accepted."""
    try:
        value = float(text)
    except ValueError:
        if sep == "," or not _DECIMAL_COMMA_RE.match(text):
            return None
        value = float(text.replace(",", "."))
    return value if math.isfinite(value) else None


def split_line(line, sep):
    """One line's fields with separator *sep* (",", ";", "\\t" or WHITESPACE)."""
    if sep == WHITESPACE:
        return [a or b for a, b in _WS_TOKEN_RE.findall(line)]
    if not line.strip():
        return []
    row = [field.strip() for field in next(csv.reader([line], delimiter=sep, quotechar='"'))]
    while row and row[-1] == "":
        row.pop()  # trailing empty columns from spreadsheet exports
    return row


def clean_lines(text_lines):
    """The non-blank lines, line ends taken off."""
    return [line.rstrip("\r\n") for line in text_lines if line.strip()]


def read_text(path):
    """The file's text (UTF-8, else Windows-1252)."""
    data = Path(path).read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


_split, _clean_lines, _read_text = split_line, clean_lines, read_text  # the old private names


def _numeric_count(fields, sep):
    return sum(_to_float(f, sep) is not None for f in fields)


def _choose_sep(lines):
    """First explicit separator that gives most rows 3+ fields with 2+ numbers; else whitespace.

    Rows may differ in length (an optional code column), so the test is a share of rows,
    not an exact column count.
    """
    # Header and units rows carry no digits; judge the separator on the data lines.
    lines = [line for line in lines if any(ch.isdigit() for ch in line)] or lines
    for sep in _EXPLICIT_SEPS:
        rows = [split_line(line, sep) for line in lines]
        fits = sum(len(r) >= _MIN_EXPLICIT_COLS and _numeric_count(r, sep) >= 2 for r in rows)
        if fits >= _ROW_SHARE * len(rows) or (len(rows) > 1 and fits >= len(rows) - 1):
            return sep
    return WHITESPACE


def _is_header(fields, sep):
    """Mostly text, ignoring empty fields, and at least one field with a letter."""
    filled = [f for f in fields if f]
    if not filled or not any(ch.isalpha() for f in filled for ch in f):
        return False
    non_numeric = sum(_to_float(f, sep) is None for f in filled)
    return non_numeric * 2 > len(filled)


def _analyse(rows, width, sep):
    columns = []
    for j in range(width):
        vals = [r[j] for r in rows if j < len(r) and r[j] != ""]
        if not vals:
            columns.append(None)
            continue
        floats = [_to_float(v, sep) for v in vals]
        nums = [f for f in floats if f is not None]
        fractional = sum(f is not None and not _INT_RE.match(v) for v, f in zip(vals, floats))
        columns.append(
            {
                "numeric": len(nums) / len(vals) >= _NUMERIC_SHARE,
                "frac": fractional / len(vals),
                "median": float(np.median(np.abs(nums))) if nums else 0.0,
                "vals": vals,
            }
        )
    return columns


def _easting_share(vals, sep=","):
    floats = [f for f in (_to_float(v, sep) for v in vals) if f is not None]
    if not floats:
        return 0.0
    inside = sum(_EASTING_LO <= f <= _EASTING_HI for f in floats)
    return inside / len(floats)


def _en_order(first_vals, second_vals, sep=","):
    first_is_e = _easting_share(first_vals, sep) >= _LOOKS_LIKE_EASTING
    second_is_e = _easting_share(second_vals, sep) >= _LOOKS_LIKE_EASTING
    if second_is_e and not first_is_e:
        return "NE"
    return "EN"


def _header_order(header, first, second):
    """"NE" or "EN" from header names like North/East, else None."""
    if not header or second >= len(header):
        return None

    def word(name):
        match = _WORD_RE.match(name.strip().lower())
        return match.group() if match else ""

    a, b = word(header[first]), word(header[second])
    if a in _NORTH_NAMES and b in _EAST_NAMES:
        return "NE"
    if a in _EAST_NAMES and b in _NORTH_NAMES:
        return "EN"
    return None


def _first_is_coordinate(columns, first, after):
    """True when a numeric first column reads better as easting/northing than as an id."""
    c = columns[first]
    if c["frac"] >= _FRACTION_SHARE:
        return True
    # All whole numbers: still a coordinate when it sits on the same scale as the next
    # column and the fourth number is a whole-number code (E, N, Z, code).
    if len(after) != 3 or columns[after[2]]["frac"] > 0:
        return False
    nxt = columns[after[0]]["median"]
    return nxt > 0 and 0.1 <= c["median"] / nxt <= 10.0


def _assign_roles(columns, sep=",", header=None):
    roles = {}
    present = [j for j, c in enumerate(columns) if c]
    numeric_idx = [j for j in present if columns[j]["numeric"]]

    id_col = None
    if present:
        first = present[0]
        after = [j for j in numeric_idx if j > first]
        if not columns[first]["numeric"]:
            id_col = first
        elif len(after) >= 3 and not _first_is_coordinate(columns, first, after):
            id_col = first
    if id_col is not None:
        roles[id_col] = "id"

    plan = [j for j in numeric_idx if j != id_col][:3]
    order = "EN"
    if len(plan) >= 2:
        first, second = plan[0], plan[1]
        order = _header_order(header, first, second) or _en_order(
            columns[first]["vals"], columns[second]["vals"], sep
        )
        if order == "NE":
            roles[first], roles[second] = "n", "e"
        else:
            roles[first], roles[second] = "e", "n"
    if len(plan) >= 3:
        roles[plan[2]] = "z"

    # Every other filled column is code text, numeric feature codes included.
    for j in present:
        roles.setdefault(j, "code")
    return roles, order


def sniff(text_lines):
    """Guess the separator, header row, column roles and E/N order from the first lines."""
    lines = clean_lines(text_lines)[:SNIFF_ROWS]
    if lines:
        lines[0] = lines[0].lstrip("\ufeff")
    if not lines:
        return Guess(sep=",", header=False, roles={}, order="EN")

    sep = _choose_sep(lines)
    rows = [split_line(line, sep) for line in lines]
    header = _is_header(rows[0], sep)
    data = rows[1:] if header else rows
    data = [r for r in data if _numeric_count(r, sep)]  # drop a units row and other text rows
    if not data:
        return Guess(sep=sep, header=header, roles={}, order="EN")

    width = max(len(r) for r in data)
    columns = _analyse(data, width, sep)
    roles, order = _assign_roles(columns, sep, rows[0] if header else None)
    return Guess(sep=sep, header=header, roles=roles, order=order)


def preview_rows(path, n=20):
    """First ``n`` non-blank rows of the file, split with the sniffed separator."""
    lines = clean_lines(read_text(path).splitlines())
    if not lines:
        return []
    sep = sniff(lines).sep
    return [split_line(line, sep) for line in lines[:n]]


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


def _resolve_order(rows, roles, sep, header=None):
    plan = sorted(j for j, r in roles.items() if r in ("e", "n"))
    if len(plan) != 2:
        return roles
    first, second = plan
    order = _header_order(header, first, second)
    if order is None:
        first_vals = [r[first] for r in rows if first < len(r)]
        second_vals = [r[second] for r in rows if second < len(r)]
        order = _en_order(first_vals, second_vals, sep)
    roles = dict(roles)
    if order == "NE":
        roles[first], roles[second] = "n", "e"
    else:
        roles[first], roles[second] = "e", "n"
    return roles


def _cell(fields, j):
    if j is None or j >= len(fields):
        return ""
    return fields[j]


def read_points(path, guess=None, epsg=None):
    """Read the point file using ``guess`` (sniffed, and the E/N order checked against every row, when None; a
    guess passed in is used as it stands). Duplicate ids keep the last values."""
    lines = clean_lines(read_text(path).splitlines())
    recheck = guess is None
    if recheck:
        guess = sniff(lines)
    sep = guess.sep
    rows = [split_line(line, sep) for line in lines]
    header = None
    if guess.header and rows:
        header, rows = rows[0], rows[1:]
    # Text-only rows before the first number (a units row such as ",m,m,m") are not points.
    lead = 0
    while lead < len(rows) and not _numeric_count(rows[lead], sep):
        lead += 1
    rows = rows[lead:]

    roles = dict(guess.roles)
    if recheck and (epsg is None or _is_utm(epsg)):
        roles = _resolve_order(rows, roles, sep, header)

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
        e = _to_float(_cell(fields, e_col), sep)
        n = _to_float(_cell(fields, n_col), sep)
        z = 0.0 if z_col is None else _to_float(_cell(fields, z_col), sep)
        if e is None or n is None or z is None:
            skipped += 1
            continue
        if id_col is None:
            pid = str(number)
        else:
            # A blank id gets a label that cannot collide with a real numeric id.
            pid = _cell(fields, id_col) or f"row {number}"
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
