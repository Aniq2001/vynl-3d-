"""Drafting aids for the modeller: typed numbers and points, ortho/polar/grid locks, object snaps,
measuring, offsets, arrays and the command-line command list.

Pure logic (numpy + shapely), no GUI code. Units are metres, angles are degrees counter-clockwise
from +X, and points are tuples of floats.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass

import numpy as np
import shapely


class CadInputError(ValueError):
    """Something the user typed could not be used. The message is shown to them as-is."""


# ---------------------------------------------------------------- typed numbers

LENGTH_HINT = "Type a distance like 5 or 2.5m"
ANGLE_HINT = "Type an angle in degrees like 30 or -45"
SLOPE_HINT = "Type a slope as rise:run, like 3:12"
POINT_HINT = "Type a point like 10,5 or @3,4 or @5<30"
NO_LAST_POINT = "There is no previous point yet: type an absolute point like 10,5"

# a unit suffix becomes a bit of arithmetic glued to its number, so "1200mm" reads as (1200/1000)
_FOOT_M = 0.3048
_INCH_M = 0.0254
_LENGTH_UNITS = {
    "mm": "/1000", "cm": "/100", "m": "", "km": "*1000",
    "ft": f"*{_FOOT_M}", "'": f"*{_FOOT_M}",
    "in": f"*{_INCH_M}", '"': f"*{_INCH_M}", "''": f"*{_INCH_M}",
}
_ANGLE_UNITS = {"deg": "", "d": "", "°": "", "rad": f"*180/{math.pi!r}"}
_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

# Combined architectural feet + inches: 10'6", 10'-6", 10' 6", 10'6.5", 10' 6 1/2", 10' 3-1/2", 10'6, 10ft 6in
_FT_IN_RE = re.compile(
    r"(?<![\w.])"
    r"(\d+\.?\d*|\.\d+)\s*(?:'|ft(?![a-z]))"
    r"(?:-\s*|\s*)"
    r"(?:"
    r"(\d+)(?:\s+|-)(\d+)\s*/\s*(\d+)"
    r"|(\d+)\s*/\s*(\d+)"
    r"|(\d+\.?\d*|\.\d+)"
    r")"
    r"(?:\s*(?:\"|\'\'|in(?![a-z])))?"
    r"(?!\s*(?:'|ft(?![a-z])|mm(?![a-z])|cm(?![a-z])|km(?![a-z])|m(?![a-z])))"
    r"(?![\w.])"
)
# Standalone mixed or simple fractional inches: 4 1/2", 4-1/2", 3/4", 4 1/2 in, 3/4in
_FRAC_IN_RE = re.compile(
    r"(?<![\w.])"
    r"(?:"
    r"(\d+)(?:\s+|-)(\d+)\s*/\s*(\d+)"
    r"|(\d+)\s*/\s*(\d+)"
    r")"
    r"\s*(?:\"|\'\'|in(?![a-z]))"
)


def _unit_pattern(units: dict[str, str]) -> re.Pattern:
    names = "|".join(re.escape(u) for u in sorted(units, key=len, reverse=True))
    return re.compile(rf"(?<![\w.])(\d+\.?\d*|\.\d+)\s*({names})(?![a-z])")


_LENGTH_RE, _ANGLE_RE = _unit_pattern(_LENGTH_UNITS), _unit_pattern(_ANGLE_UNITS)


def _replace_ft_in(m: re.Match) -> str:
    ft = m.group(1)
    if m.group(2) is not None:
        inc = f"({m.group(2)}+({m.group(3)}/{m.group(4)}))"
    elif m.group(5) is not None:
        inc = f"({m.group(5)}/{m.group(6)})"
    else:
        inc = m.group(7)
    return f"(({ft}*{_FOOT_M})+({inc}*{_INCH_M}))"


def _replace_frac_in(m: re.Match) -> str:
    if m.group(1) is not None:
        inc = f"({m.group(1)}+({m.group(2)}/{m.group(3)}))"
    else:
        inc = f"({m.group(4)}/{m.group(5)})"
    return f"({inc}*{_INCH_M})"


def _preprocess_length(raw: str) -> str:
    s = raw.lower().replace("\u2032", "'").replace("\u2033", '"')
    s = _FT_IN_RE.sub(_replace_ft_in, s)
    s = _FRAC_IN_RE.sub(_replace_frac_in, s)
    return _LENGTH_RE.sub(lambda m: f"({m.group(1)}{_LENGTH_UNITS[m.group(2)]})", s)


def _calculate(node: ast.AST) -> float:
    """Work out a parsed expression that may only hold numbers, + - * / and brackets."""
    if isinstance(node, ast.Expression):
        return _calculate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _calculate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _calculate(node.left), _calculate(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError
        return _OPERATORS[type(node.op)](left, right)
    raise TypeError("not allowed")


def _evaluate_expression(raw: str, expression: str, hint: str) -> float:
    try:
        value = _calculate(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        raise CadInputError(f"You can't divide by zero. {hint}") from None
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError, MemoryError):
        raise CadInputError(f'Can\'t read "{raw[:30]}". {hint}') from None
    if not math.isfinite(value):
        raise CadInputError(f"That number is too large. {hint}")
    return value


def _evaluate(text: str, units: dict[str, str], pattern: re.Pattern, hint: str) -> float:
    """Read a number with optional unit suffixes and simple arithmetic; never uses eval."""
    raw = (text or "").strip()
    if not raw:
        raise CadInputError(hint)
    expression = pattern.sub(lambda m: f"({m.group(1)}{units[m.group(2)]})", raw.lower())
    return _evaluate_expression(raw, expression, hint)


def _evaluate_length(text: str, hint: str) -> float:
    raw = (text or "").strip()
    if not raw:
        raise CadInputError(hint)
    return _evaluate_expression(raw, _preprocess_length(raw), hint)


def parse_length(text: str) -> float:
    """A distance in metres from metric or imperial text like "12", "35cm", "1200mm", "30'", "10'6\"", "9\"", "4 1/2\""."""
    return _evaluate_length(text, LENGTH_HINT)


def parse_angle(text: str) -> float:
    """An angle in degrees from text like "30", "-45", "30deg" or "1.5708rad", or a slope "3:12" (rise:run, as
    SketchUp's Rotate takes it)."""
    raw = (text or "").strip()
    if ":" in raw:
        parts = raw.split(":")
        if len(parts) != 2 or not all(t.strip() for t in parts):
            raise CadInputError(SLOPE_HINT)
        rise, run = (_evaluate_length(t, SLOPE_HINT) for t in parts)
        if rise == 0 and run == 0:
            raise CadInputError(SLOPE_HINT)
        return math.degrees(math.atan2(rise, run))
    return _evaluate(text, _ANGLE_UNITS, _ANGLE_RE, ANGLE_HINT)


def _cos_sin(angle_deg: float) -> tuple[float, float]:
    """Cosine and sine of an angle, exact on the axes so 90 degrees gives (0, 1) and not (6e-17, 1)."""
    if angle_deg % 90 == 0:
        return [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][int(angle_deg // 90) % 4]
    rad = math.radians(angle_deg)
    return math.cos(rad), math.sin(rad)


def _xyz(point) -> tuple[float, float, float | None]:
    z = point[2] if len(point) > 2 else None
    return float(point[0]), float(point[1]), None if z is None else float(z)


def parse_point(text: str, last: tuple | None = None) -> tuple[float, float, float | None]:
    """A point typed AutoCAD-style: "x,y", "x,y,z", "@dx,dy[,dz]", "@d<a", "d<a" or "@".

    The @ forms are relative to `last`. z is None when it was not typed(or carried over from `last`).
    """
    raw = (text or "").strip()
    if not raw:
        raise CadInputError(POINT_HINT)
    relative = raw.startswith("@")
    body = raw[1:].strip() if relative else raw
    if relative and last is None:
        raise CadInputError(NO_LAST_POINT)
    lx, ly, lz = _xyz(last) if relative else (0.0, 0.0, None)
    if relative and not body:
        return lx, ly, lz
    try:
        if "<" in body:
            distance, angle = body.split("<", 1)
            cos_a, sin_a = _cos_sin(parse_angle(angle))
            d = parse_length(distance)
            return lx + d * cos_a, ly + d * sin_a, lz
        parts = [parse_length(part) for part in body.split(",")]
    except CadInputError:
        raise CadInputError(f'Can\'t read "{raw[:30]}". {POINT_HINT}') from None
    if len(parts) not in (2, 3):
        raise CadInputError(POINT_HINT)
    z = parts[2] if len(parts) == 3 else None
    if not relative:
        return parts[0], parts[1], z
    if z is not None:
        z += lz or 0.0  # a typed dz on a point without height starts from 0
    return lx + parts[0], ly + parts[1], z if z is not None else lz


# ---------------------------------------------------------------- drawing locks

def direction_point(base, toward, length: float) -> tuple[float, float]:
    """The point `length` away from `base` in the direction of `toward` (+X when they coincide)."""
    dx, dy = toward[0] - base[0], toward[1] - base[1]
    norm = math.hypot(dx, dy)
    ux, uy = (dx / norm, dy / norm) if norm > 1e-12 else (1.0, 0.0)
    return float(base[0] + ux * length), float(base[1] + uy * length)


def ortho(base, point) -> tuple[float, float]:
    """Lock `point` to the X or Y axis through `base`, whichever it is closer to."""
    dx, dy = point[0] - base[0], point[1] - base[1]
    if abs(dx) >= abs(dy):
        return float(point[0]), float(base[1])
    return float(base[0]), float(point[1])


def polar_snap(base, point, step_deg: float = 15.0) -> tuple[float, float]:
    """Keep the distance from `base` but round the direction to the nearest `step_deg`."""
    dx, dy = point[0] - base[0], point[1] - base[1]
    distance = math.hypot(dx, dy)
    if step_deg <= 0 or distance == 0:
        return float(point[0]), float(point[1])
    angle = round(math.degrees(math.atan2(dy, dx)) / step_deg) * step_deg
    cos_a, sin_a = _cos_sin(angle)
    return float(base[0] + distance * cos_a), float(base[1] + distance * sin_a)


def grid_snap(point, step: float) -> tuple[float, float]:
    """Round x and y to the nearest multiple of `step` (no change when step <= 0)."""
    if step <= 0:
        return float(point[0]), float(point[1])
    return tuple(float(math.floor(v / step + 0.5) * step) for v in point[:2])


# ---------------------------------------------------------------- object snaps

ENDPOINT, MIDPOINT, CENTER, INTERSECTION, PERPENDICULAR, NEAREST = (
    "endpoint", "midpoint", "center", "intersection", "perpendicular", "nearest")
ALL_SNAPS = frozenset({ENDPOINT, MIDPOINT, CENTER, INTERSECTION, PERPENDICULAR, NEAREST})
SNAP_LABELS = {ENDPOINT: "Endpoint", MIDPOINT: "Midpoint", CENTER: "Center",
               INTERSECTION: "Intersection", PERPENDICULAR: "Perpendicular", NEAREST: "Nearest"}
SNAP_MARKERS = {ENDPOINT: "square", MIDPOINT: "triangle", CENTER: "circle",
                INTERSECTION: "x", PERPENDICULAR: "perp", NEAREST: "hourglass"}
# lower wins: a corner a little further away still beats "somewhere on the edge"
SNAP_WEIGHTS = {ENDPOINT: 0.6, INTERSECTION: 0.7, MIDPOINT: 0.8, CENTER: 0.9, PERPENDICULAR: 1.0, NEAREST: 1.3}
_MAX_CROSSING_SEGMENTS = 300  # keeps the pairwise intersection test small when zoomed far out


@dataclass(frozen=True)
class Snap:
    kind: str
    point: tuple[float, float]


def polygon_segments(geom) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Every edge of a shapely (Multi)Polygon, including holes, or of a (Multi)LineString."""
    if geom is None or geom.is_empty:
        return []
    if hasattr(geom, "geoms"):
        return [seg for part in geom.geoms for seg in polygon_segments(part)]
    if geom.geom_type == "Polygon":
        return [seg for ring in (geom.exterior, *geom.interiors) for seg in polygon_segments(ring)]
    coords = [(float(c[0]), float(c[1])) for c in geom.coords]
    return [(a, b) for a, b in zip(coords, coords[1:]) if a != b]


class OutlineCorners:
    """Every corner of the buildings' outlines (outer rings and holes) as one (n, 2) array, for the snap grid, or None
    without buildings. Kept until an outline changes: reading them all on each mouse move took 8 ms on 400 buildings.
    Outlines are shapely shapes, which never change in place, so a building with a new shape has a new object: the
    ones last read are held, so a new one can't be taken for an old one at the same address."""

    def __init__(self):
        self._polygons: list | None = None
        self._corners: np.ndarray | None = None

    def __call__(self, buildings) -> np.ndarray | None:
        polygons = [b.polygon for b in buildings]
        old = self._polygons
        if old is None or len(old) != len(polygons) or any(p is not q for p, q in zip(polygons, old)):
            rings = [np.asarray(r.coords)[:, :2] for poly in polygons for r in [poly.exterior, *poly.interiors]]
            self._corners = np.vstack(rings) if rings else None
            self._polygons = polygons
        return self._corners


def _segment_array(segments) -> np.ndarray:
    arr = np.asarray(segments, dtype=float)
    return arr.reshape(-1, 4) if arr.size else np.empty((0, 4))


def _closest_on_segments(a: np.ndarray, b: np.ndarray, p: np.ndarray, clip: bool = True):
    """For each segment a-b: the parameter t of the foot of p (clipped to the segment when `clip`)."""
    d = b - a
    length2 = np.einsum("ij,ij->i", d, d)
    t = np.divide(np.einsum("ij,ij->i", p - a, d), length2, out=np.zeros(len(a)), where=length2 > 0)
    return (np.clip(t, 0.0, 1.0) if clip else t), length2


def _crossings(seg: np.ndarray) -> np.ndarray:
    """Points where two segments properly cross (touching at a shared endpoint does not count)."""
    if len(seg) < 2:
        return np.empty((0, 2))
    i, j = np.triu_indices(len(seg), 1)
    p, r = seg[i, :2], seg[i, 2:] - seg[i, :2]
    q, s = seg[j, :2], seg[j, 2:] - seg[j, :2]
    denom = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
    qp = q - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / denom
        u = (qp[:, 0] * r[:, 1] - qp[:, 1] * r[:, 0]) / denom
    eps = 1e-9
    ok = np.abs(denom) > 1e-12 * np.hypot(*r.T) * np.hypot(*s.T)
    ok &= (t >= -eps) & (t <= 1 + eps) & (u >= -eps) & (u <= 1 + eps)
    ok &= ~(((t < eps) | (t > 1 - eps)) & ((u < eps) | (u > 1 - eps)))
    return p[ok] + t[ok, None] * r[ok]


def find_snap(cursor, segments, centers=(), tolerance: float = 0.5, kinds=ALL_SNAPS,
              base=None) -> Snap | None:
    """The best snap point within `tolerance` of the cursor, or None.

    `segments` is a list of ((x1, y1), (x2, y2)) (or an (n, 4) array), `centers` extra points for
    CENTER, and `base` the previous point, needed for PERPENDICULAR. Each candidate is scored by its
    distance times its SNAP_WEIGHTS weight and the lowest score wins.
    """
    kinds = set(kinds)
    c = np.array([float(cursor[0]), float(cursor[1])])
    seg = _segment_array(segments)
    lo, hi = np.minimum(seg[:, :2], seg[:, 2:]), np.maximum(seg[:, :2], seg[:, 2:])
    near = seg[np.all((lo - tolerance <= c) & (c <= hi + tolerance), axis=1)]
    a, b = near[:, :2], near[:, 2:]
    found = []

    def offer(kind: str, points: np.ndarray) -> None:
        if kind not in kinds or len(points) == 0:
            return
        distance = np.hypot(*(points - c).T)
        k = int(np.argmin(distance))
        if distance[k] <= tolerance:
            found.append((distance[k] * SNAP_WEIGHTS[kind], SNAP_WEIGHTS[kind], kind, points[k]))

    t, _ = _closest_on_segments(a, b, c)
    nearest = a + t[:, None] * (b - a)
    offer(ENDPOINT, np.vstack([a, b]))
    offer(MIDPOINT, (a + b) / 2)
    offer(NEAREST, nearest)
    centers = list(centers)
    if centers:
        offer(CENTER, np.asarray(centers, dtype=float).reshape(len(centers), -1)[:, :2])
    if base is not None and PERPENDICULAR in kinds:
        t_base, length2 = _closest_on_segments(a, b, np.array([base[0], base[1]], dtype=float), clip=False)
        on = (length2 > 0) & (t_base >= 0) & (t_base <= 1)
        offer(PERPENDICULAR, a[on] + t_base[on, None] * (b - a)[on])
    if INTERSECTION in kinds and len(near) > 1:
        gap = np.hypot(*(nearest - c).T)
        close = np.flatnonzero(gap <= tolerance)
        close = close[np.argsort(gap[close])[:_MAX_CROSSING_SEGMENTS]]
        offer(INTERSECTION, _crossings(near[close]))
    if not found:
        return None
    _, _, kind, point = min(found, key=lambda f: (f[0], f[1]))
    return Snap(kind, (float(point[0]), float(point[1])))


# ---------------------------------------------------------------- measuring and editing

def distance_info(p1, p2) -> dict:
    """Distance, deltas and XY angle (0-360) from p1 to p2; 3D distance when both have a z."""
    x1, y1, z1 = _xyz(p1)
    x2, y2, z2 = _xyz(p2)
    dx, dy = x2 - x1, y2 - y1
    dz = z2 - z1 if z1 is not None and z2 is not None else 0.0
    angle = math.degrees(math.atan2(dy, dx)) % 360.0 if (dx or dy) else 0.0
    return {"distance": math.sqrt(dx * dx + dy * dy + dz * dz), "dx": dx, "dy": dy, "dz": dz, "angle": angle}


def area_info(points) -> dict:
    """Area and perimeter of the closed polygon through the given (x, y) points."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) < 3:
        raise CadInputError("Pick at least 3 points to measure an area")
    pairs = list(zip(pts, pts[1:] + pts[:1]))
    area = abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in pairs)) / 2
    perimeter = sum(math.hypot(x2 - x1, y2 - y1) for (x1, y1), (x2, y2) in pairs)
    return {"area": area, "perimeter": perimeter}


def offset_footprint(poly, distance: float):
    """`poly` grown (distance > 0) or shrunk (< 0) with sharp corners; the largest piece if it splits."""
    grown = poly.buffer(distance, join_style="mitre")
    parts = [p for p in shapely.get_parts(grown) if p.geom_type == "Polygon" and p.area > 0]
    if not parts:
        raise CadInputError("That offset leaves nothing of the shape")
    return max(parts, key=lambda p: p.area)


def rect_array_offsets(rows: int, cols: int, dx: float, dy: float) -> list[tuple[float, float]]:
    """Offsets of every copy in a rows x cols grid, row by row, leaving out the original at (0, 0)."""
    if rows < 1 or cols < 1:
        raise CadInputError("An array needs at least 1 row and 1 column")
    return [(c * dx, r * dy) for r in range(rows) for c in range(cols) if (r, c) != (0, 0)]


def polar_array_angles(count: int, total_angle: float = 360.0) -> list[float]:
    """Rotation angles of the copies (not the original) for `count` items spread over `total_angle`."""
    if count < 2:
        raise CadInputError("A polar array needs at least 2 items")
    if total_angle == 0:
        raise CadInputError("Type an angle to fill other than 0, like 360 or 180")
    full = math.isclose(abs(total_angle), 360.0)
    step = total_angle / count if full else total_angle / (count - 1)
    return [step * i for i in range(1, count)]


def _number(value: float, decimals: int) -> str:
    return f"{round(float(value), decimals) + 0.0:.{decimals}f}"  # + 0.0 turns -0.00 into 0.00


def format_length(value: float, decimals: int = 2, unit: str = "m") -> str:
    """A length for display, like "12.35 m" or "30'-0\"" when *unit* is "ft_in"."""
    from . import units as _units

    return _units.format_length(value, unit=unit, decimals=decimals)


def format_point(p, decimals: int = 2) -> str:
    """A point for display, like "12.35, 4.00" (with ", z" when it has a height)."""
    values = [p[0], p[1]] + ([p[2]] if len(p) > 2 and p[2] is not None else [])
    return ", ".join(_number(v, decimals) for v in values)


# ---------------------------------------------------------------- commands

@dataclass(frozen=True)
class CommandSpec:
    name: str
    aliases: tuple
    title: str
    help: str


def _cmd(name: str, aliases: str, help_text: str, title: str = "") -> CommandSpec:
    return CommandSpec(name, tuple(aliases.split()), title or name.capitalize(), help_text)


COMMANDS: tuple[CommandSpec, ...] = (
    _cmd("rectangle", "rec rect", "Draw a rectangle: pick one corner, then the opposite one (or type @width,depth)."),
    _cmd("polygon", "pol pl", "Draw a shape corner by corner, clicking or typing each point; Enter closes it."),
    _cmd("pushpull", "pp p", "Push or pull a flat shape into a block: pick it, then drag or type the distance.",
         "Push/Pull"),
    _cmd("height", "h", "Set the exact height of the selected objects, like 3 or 2.5m."),
    _cmd("move", "m", "Move the selected objects: pick a base point, then where it goes (or type @dx,dy)."),
    _cmd("copy", "co cp cop", "Copy the selected objects: pick a base point, then where each copy goes."),
    _cmd("rotate", "ro", "Turn the selected objects around a point: pick the center, then pick or type the angle."),
    _cmd("tilt", "", "Tilt the selected models round the red, green or blue axis: pick the axis, then type the angle "
         "(buildings stay upright)."),
    _cmd("turnscan", "", "Turn the scan itself round its middle: type the angle (Ctrl+Z puts it back).",
         "Turn the scan"),
    _cmd("scale", "sc", "Make the selected objects bigger or smaller from a base point, like 2 or 0.5."),
    _cmd("mirror", "mi", "Flip the selected objects across a line you pick with two points."),
    _cmd("array", "ar", "Make many copies of the selection in rows and columns or around a center point."),
    _cmd("offset", "o", "Grow or shrink a footprint by a distance; a negative distance shrinks it."),
    _cmd("erase", "e del", "Delete the selected objects."),
    _cmd("undo", "u", "Take back the last change."),
    _cmd("redo", "re", "Put back the change you just undid."),
    _cmd("distance", "di dist", "Measure the distance and angle between two points."),
    _cmd("area", "aa", "Measure the area and perimeter of a shape you pick point by point."),
    _cmd("zoom", "z", "Zoom to fit everything, or just the selected objects."),
    _cmd("layer", "la", "Show, hide or choose the layer that new objects go on."),
    _cmd("import", "imp i", "Bring in a model or point cloud file."),
    _cmd("export", "exp", "Save the model as a file that other programs can open."),
    _cmd("paint", "b", "Paint a color or material onto a face."),
    _cmd("sticker", "st", "Place an image sticker on a face."),
    _cmd("ortho", "or", "Turn ortho on or off: lines then only run along the X and Y directions."),
    _cmd("osnap", "os", "Choose which points the cursor snaps to, such as endpoints and midpoints.",
         "Object Snap"),
    _cmd("grid", "gr", "Turn the snap grid on or off, or change its spacing."),
    _cmd("select", "sel", "Pick the objects the next command will work on."),
    _cmd("circle", "c ci", "Draw a round building: pick the centre, then pick or type the radius."),
    _cmd("ngon", "", "Draw a building with equal sides: pick the centre, then a corner or type the radius "
                            "(8s: 8 sides).", "Equal-sided Polygon"),
    _cmd("arc3", "3parc", "3 Point Arc: click where the arc starts, a point it passes through and where it "
                          "ends (12s: 12 pieces).", "3 Point Arc"),
    _cmd("curve", "cv arc cur", "Bend a wall into a curve: press on the wall, drag out or in, then type the exact "
                            "bulge. While drawing a polygon, A makes the next side curved and L straight."),
    _cmd("shapes", "shp", "Ready building shapes (circle, oval, L, U, star...): click one, then click the "
                          "ground."),
    _cmd("text", "tx", "Put a text label on a point: click where it goes, then type the text."),
    _cmd("section", "sec", "Cut the model open with a section plane: click a wall or roof, then drag it in."),
    _cmd("scene", "scn", "Save the current view as a scene, to come back to it with one click."),
    _cmd("style", "sty", "Change how faces are drawn: textured, shaded, monochrome, hidden line, wireframe or X-ray."),
    _cmd("line", "ln", "Split a face with a line: click an edge of the face, then another edge (clicks between bend "
                       "the line; back to the first point closes a shape). On a wall, R runs a level line round "
                       "every wall."),
    _cmd("around", "band", "A level line round the walls of the selected building at a typed height (minus: down from "
                           "the top), then the band above it pulled out (+) or pushed in (-) all the way round.",
         "Line round the walls"),
    _cmd("inset", "in f", "Offset a face's outline inwards (SketchUp's Offset): click the face, then click or type "
                          "the distance."),
    _cmd("auto", "auto3d", "Make the 3D model from the scan in one click: outlines, roof shapes, colours, ground and "
                           "trees.", "Auto 3D model"),
    _cmd("facade", "fac", "Put a real building's facade from photos onto the selected building's walls: its "
                          "windows, doors, signboards and balconies as stickers, or the whole facade picture.",
         "Facade from photos"),
    _cmd("ornament", "orn trace", "Make a rose window, grille, carved panel or railing from a photo: it is traced, "
                                  "cleaned up by its symmetry and made 3D better, then pushed into a wall, hung on it or "
                                  "stood on the ground.", "Ornament from a photo"),
    _cmd("block", "blk", "Turn the selected shaped buildings back into plain blocks (footprint and height)."),
    _cmd("group", "grp", "Group the selection (a box asks for the group's name)."),
    _cmd("component", "comp", "Make a component from the selection (the Create Component box)."),
    _cmd("explode", "xp", "Take the selected groups or components apart."),
    _cmd("followme", "fm follow", "Run a profile (cornice, eaves, plinth ...) round a building, or spin a dome, spire or column on a roof (SketchUp's Follow Me); then type a size. Tools > Follow Me > Your own shape and path: any face along any path.", "Follow Me"),
    _cmd("3dtext", "t3d", "Letters as a 3D model: type the text in the box, then click a wall, roof or the ground.", "3D Text"),
    _cmd("walk", "wk", "Walk through the model: hold the left button and move the mouse up to walk, sideways to turn.", "Walk"),
    _cmd("lookaround", "look lk", "Turn your head where you stand: drag to look around.", "Look Around"),
    _cmd("camera", "poscam pc", "Stand somewhere: click a floor or the ground, then type an eye height.", "Position Camera"),
    _cmd("angle", "protractor prot", "Put a guide line at an angle: click the centre, the base line, then the angle (or a slope like 1:2).", "Protractor"),
    _cmd("box", "rotrect rr", "Draw a rectangle at any angle: two corners for one side, then the width.", "Rotated Rectangle"),
    _cmd("axes", "", "Turn the drawing axes and grid: click the origin and a point along the red axis, or type "
                     "AXES 30 (AXES 0 puts them back).", "Turn axes"),
    _cmd("terrain", "fromscratch scratch", "A terrain grid to shape: click two corners on the ground (type the grid spacing first).", "Sandbox From Scratch"),
    _cmd("contours", "fromcontours", "A terrain through the selected contour shapes, each at its height.", "Sandbox From Contours"),
    _cmd("smoove", "sm", "Hills and hollows: press on a terrain and drag up or down (type the radius first).", "Smoove"),
    _cmd("stamp", "stp", "Sink a building into a terrain: a level pad under it and a smooth slope round it.", "Stamp"),
    _cmd("drape", "dp", "Sit the selected buildings and models on the terrain under them.", "Drape"),
    _cmd("adddetail", "", "Cut a terrain's triangles finer where you click (type the radius first; all: the whole "
                          "terrain).", "Add Detail"),
    _cmd("flipedge", "", "Turn the edge between two triangles of a terrain: a ridge becomes a valley.", "Flip Edge"),
    _cmd("toggleterrain", "", "The map under the design flat, or with the place's real hills.", "Toggle Terrain"),
    _cmd("maproofs", "mr maproof", "Paint the roofs (the selected buildings, else all) with the map's "
                                            "satellite photo of their place and lay the map on the ground, in one "
                                            "undo step. The design must be on the map (LOCATE) first.",
         "Roofs from the map"),
    _cmd("locate", "loc find where", "Find where the design is on the map: LOCATE alone guesses it from the model's "
                                     "and file's names (or shows where the file put it, with the street address); "
                                     "LOCATE and a building, road or place name finds that place.", "Find location"),
    _cmd("compact", "cpt", "Make the model smaller to save and lighter to open, with its textures locked."),
    _cmd("lasso", "", "Select by drawing round things: everything fully inside the loop is picked.", "Lasso"),
    _cmd("tag", "", "Tag tool: pick a tag, then click things to put them on it (Alt+click takes a thing's tag).",
         "Tag"),
    _cmd("dimension", "dim", "A dimension that stays in the model: click two points, then where the line sits.",
         "Dimension"),
    _cmd("pipe", "", "Pipe Along Path: click the path's points (or pick an edge), Enter makes a round pipe; type the "
                     "radius.", "Pipe Along Path"),
    _cmd("copypath", "cpath", "Copy Along Path: click the path, then type how many copies or their spacing; Tab "
                              "turns them with the path.", "Copy Along Path"),
    _cmd("curtain", "cw", "Curtain wall: click a wall for glass in a frame; type the panels (4,3) or their size.",
         "Curtain wall"),
    _cmd("lattice", "", "Lattice: click a wall or roof for a grid of bars; Tab: square or diagonal.", "Lattice"),
    _cmd("union", "", "Join two things into one (the two selected, or click them).", "Union"),
    _cmd("subtract", "", "Cut one thing out of another: click the cutter, then what it cuts (the cutter goes).",
         "Subtract"),
    _cmd("intersect", "", "Keep only what two things share.", "Intersect"),
    _cmd("trim", "", "Cut one thing out of another: click the cutter, then what it cuts (the cutter stays).", "Trim"),
    _cmd("split", "", "Three pieces from two things: each alone, and what they share.", "Split"),
    _cmd("shell", "", "Outer Shell: join every selected thing into one shape, the faces inside gone.", "Outer Shell"),
    _cmd("checksolid", "cs", "Is the selected model a closed solid? Its open edges show in red.", "Check solid"),
    _cmd("fixsolid", "", "Mend the selected model: close holes, turn faces the same way, drop specks.", "Fix solid"),
    _cmd("round", "", "Round Corner: type the radius for the selected buildings' corners or roof edges; Tab for "
                      "the choices.", "Round Corner"),
    _cmd("stretch", "", "Stretch the selected building to a floor area you type (120, or 120,x one way).",
         "Stretch to area"),
    _cmd("purge", "", "Take away the components and tags nothing uses.", "Purge unused"),
    _cmd("nopaint", "", "Take every texture and colour off the buildings and models.", "Remove all paint"),
    _cmd("help", "?", "List every command with its short forms."),
    _cmd("new", "", "Start a new, empty model (a box asks for its name)."),
    _cmd("open", "", "Open a saved project."),
    _cmd("save", "", "Save the project."),
    _cmd("saveas", "", "Save the project under another name, or the design as another type of file."),
)


TAKES_TEXT = {"locate", "axes"}  # commands that take the rest of the typed line ("LOCATE Jalan Padungan")


AXIS_LOCK_DEG = 2.5  # a point this near straight along X or Y from the last one goes onto that axis


def axis_lock(base, point, tolerance_deg: float = AXIS_LOCK_DEG):
    """SketchUp-style axis inference: a point almost straight along X (red) or Y (green) from *base* is put
    exactly on that axis. Returns ((x, y), "x" | "y" | None)."""
    bx, by = float(base[0]), float(base[1])
    px, py = float(point[0]), float(point[1])
    if math.hypot(px - bx, py - by) < 1e-9:
        return (px, py), None
    angle = math.degrees(math.atan2(py - by, px - bx)) % 180.0
    if min(angle, 180.0 - angle) <= tolerance_deg:
        return (px, by), "x"
    if abs(angle - 90.0) <= tolerance_deg:
        return (bx, py), "y"
    return (px, py), None


EXTRA_COMMANDS: dict[str, CommandSpec] = {}  # those of ui/more_tools.py; each takes the rest of the typed line itself


def add_command(name: str, aliases: str, help_text: str, title: str = "") -> CommandSpec:
    """Add a command that a part of the window brings (the same again when a second window opens)."""
    EXTRA_COMMANDS[name] = _cmd(name, aliases, help_text, title)
    return EXTRA_COMMANDS[name]


def takes_text(name: str) -> bool:
    return name in TAKES_TEXT or name in EXTRA_COMMANDS


def resolve_command(text: str) -> CommandSpec | None:
    """The command for typed text: an exact name or alias, or a unique name prefix of 3+ letters."""
    word = (text or "").strip().lower()
    if not word:
        return None
    for spec in COMMANDS:
        if word == spec.name or word in spec.aliases:
            return spec
    for spec in EXTRA_COMMANDS.values():
        if word == spec.name or word in spec.aliases:
            return spec
    for specs in (COMMANDS, EXTRA_COMMANDS.values()):
        matches = [spec for spec in specs if spec.name.startswith(word)] if len(word) >= 3 else []
        if matches:
            return matches[0] if len(matches) == 1 else None
    return None


def suggestions(prefix: str, limit: int = 6) -> list[CommandSpec]:
    """Commands whose name or alias starts with `prefix`: exact matches first, then name prefixes,
    then alias prefixes, alphabetical within each group."""
    word = (prefix or "").strip().lower()
    if not word or limit <= 0:
        return []
    ranked = []
    for spec in (*COMMANDS, *EXTRA_COMMANDS.values()):
        if word == spec.name or word in spec.aliases:
            ranked.append((0, spec.name, spec))
        elif spec.name.startswith(word):
            ranked.append((1, spec.name, spec))
        elif any(alias.startswith(word) for alias in spec.aliases):
            ranked.append((2, spec.name, spec))
    return [spec for _, _, spec in sorted(ranked, key=lambda r: r[:2])][:limit]
