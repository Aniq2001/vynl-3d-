"""Read SVG drawings: their shapes become building footprints (no Qt).

:func:`read_svg` reads paths (every command, curves and arcs too), rectangles, circles, ellipses, polygons and
polylines, with the transforms of the groups they are in, <use> copies, nested drawings, units and viewBox. The shapes
come out in the page's own pixels (96 to the inch, the SVG rule), y up. :func:`footprints` turns them into polygons in
metres at the scale the user picked.

* A filled shape follows its fill rule, so the hole of an "O" is a hole. An open filled path is closed, as it is drawn.
* An outline without a fill counts when it is closed; open lines, text and pictures are left out (and counted).
* Shapes that are separate in the drawing stay separate; with *nest* a shape inside another one is cut out of it (the
  right choice for line drawings, where a courtyard is just one more outline).

The file is not trusted: it is read with Python's own XML reader, which fetches nothing; outside entities, entities
that hold others and files that blow up in size are refused, and there are limits on depth, copies and points.
"""
from __future__ import annotations

import gzip
import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from xml.parsers import expat

import numpy as np
import shapely
from shapely.geometry import LinearRing, Point, Polygon
from shapely.ops import polygonize, unary_union

PX = 0.0254 / 96.0  # metres in one SVG pixel
MAX_BYTES = 64 * 1024 * 1024
MAX_DEPTH = 120
MAX_SHAPES = 50_000
MAX_POINTS = 2_000_000
CURVE_STEPS = 64  # the most corners one curve, or a quarter of a circle, gets
_UNITS = {"": 1.0, "px": 1.0, "pt": 96 / 72, "pc": 16.0, "mm": 96 / 25.4, "cm": 96 / 2.54, "in": 96.0, "q": 96 / 101.6,
          "m": 96 / 0.0254}
_SKIP = {"defs", "symbol", "clippath", "mask", "pattern", "marker", "lineargradient", "radialgradient", "filter",
         "style", "script", "metadata", "title", "desc", "foreignobject", "font", "text", "image"}


class SvgError(ValueError):
    """The drawing can't be read; the message is for the user."""


@dataclass
class SvgShape:
    rings: list  # (N, 2) arrays in page pixels, y UP, without the first point again
    rule: str = "nonzero"  # or "evenodd"
    filled: bool = True
    name: str = ""


@dataclass
class SvgDrawing:
    path: str = ""
    shapes: list = field(default_factory=list)
    left_out: dict = field(default_factory=dict)  # what was not taken: {"open lines": 3, "text": 1}
    unit_px: float = 1.0  # pixels in one of the drawing's own units (its viewBox)
    real_size: bool = False  # the file gives its width in mm, cm, inches ...

    def size(self) -> tuple:
        """(width, height) of the shapes together, in pixels."""
        b = self.bounds()
        return b[2] - b[0], b[3] - b[1]

    def bounds(self) -> tuple:
        pts = [r for s in self.shapes for r in s.rings]
        if not pts:
            return 0.0, 0.0, 0.0, 0.0
        a = np.vstack(pts)
        return (*map(float, a.min(axis=0)), *map(float, a.max(axis=0)))


# =========================================================================== the XML
class _El:
    __slots__ = ("tag", "attrs", "kids", "text")

    def __init__(self, tag, attrs):
        self.tag, self.attrs, self.kids, self.text = tag, attrs, [], ""


def _local(name: str) -> str:
    return name.rsplit("}", 1)[-1]


def _parse(data: bytes) -> _El:
    """The file as a tree. Plain entities written in the file are fine (Illustrator makes them); others are not."""
    parser = expat.ParserCreate(namespace_separator="}")
    parser.buffer_text = True
    root: list = []
    stack: list = []

    def entity(name, is_param, value, _base, system_id, public_id, _notation):
        if is_param or system_id or public_id or value is None:
            raise SvgError("This SVG asks for other files (an outside entity), so it was not opened.")
        if "&" in value or "%" in value or len(value) > 2000:
            raise SvgError("This SVG has entities made of other entities, so it was not opened.")

    def start(tag, attrs):
        if len(stack) >= MAX_DEPTH:
            raise SvgError("This SVG has too many groups inside each other.")
        el = _El(_local(tag).lower(), {_local(k): v for k, v in attrs.items()})
        (stack[-1].kids if stack else root).append(el)
        stack.append(el)

    def end(_tag):
        stack.pop()

    def words(s):
        if stack and stack[-1].tag in ("title", "style") and len(stack[-1].text) < 200_000:
            stack[-1].text += s

    parser.EntityDeclHandler = entity
    parser.ExternalEntityRefHandler = lambda *_a: 0  # never followed
    parser.StartElementHandler, parser.EndElementHandler, parser.CharacterDataHandler = start, end, words
    try:
        parser.Parse(data, True)
    except expat.ExpatError as e:
        raise SvgError(f"This is not a good SVG file (line {e.lineno}: {expat.ErrorString(e.code)}).") from e
    if not root or root[0].tag != "svg":
        raise SvgError("This file is not an SVG drawing.")
    return root[0]


def _bytes(path) -> bytes:
    path = Path(path)
    try:
        if path.stat().st_size > MAX_BYTES:
            raise SvgError("This SVG is too big to read (more than 64 MB).")
        data = path.read_bytes()
        if data[:2] == b"\x1f\x8b":  # .svgz
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as z:
                data = z.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise SvgError("This SVG is too big to read (more than 64 MB).")
    except (OSError, EOFError) as e:
        raise SvgError(f"Could not open {path.name}: {e}") from e
    return data


# =========================================================================== numbers, styles, transforms
_NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_NUM_RE = re.compile(_NUM)
_LEN_RE = re.compile(rf"\s*({_NUM})\s*([a-zA-Z%]*)\s*$")


def _ok(v: float) -> float:
    if not math.isfinite(v) or abs(v) > 1e12:
        raise SvgError("This SVG has a number that is far too big.")
    return v


def _length(text, whole: float = 0.0, default: float = 0.0) -> float:
    """A length in user units; percent of *whole*."""
    m = _LEN_RE.match(str(text)) if text is not None else None
    if not m:
        return default
    v, unit = _ok(float(m[1])), m[2].lower()
    if unit == "%":
        return v / 100.0 * whole
    if unit in ("em", "rem"):
        return v * 16.0
    if unit == "ex":
        return v * 8.0
    return v * _UNITS.get(unit, 1.0)


def _numbers(text) -> list:
    return [_ok(float(x)) for x in _NUM_RE.findall(str(text or ""))]


_TRANSFORM_RE = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")


def transform(text) -> np.ndarray:
    """An SVG transform list as a 3 x 3 matrix."""
    m = np.eye(3)
    for name, args in _TRANSFORM_RE.findall(str(text or "")):
        v = _numbers(args)
        t = np.eye(3)
        if name == "matrix" and len(v) == 6:
            t[:2] = [[v[0], v[2], v[4]], [v[1], v[3], v[5]]]
        elif name == "translate" and v:
            t[0, 2], t[1, 2] = v[0], v[1] if len(v) > 1 else 0.0
        elif name == "scale" and v:
            t[0, 0], t[1, 1] = v[0], v[1] if len(v) > 1 else v[0]
        elif name == "rotate" and v:
            a = math.radians(v[0])
            c, s = math.cos(a), math.sin(a)
            x, y = (v[1], v[2]) if len(v) >= 3 else (0.0, 0.0)
            t[:2] = [[c, -s, x - c * x + s * y], [s, c, y - s * x - c * y]]
        elif name == "skewX" and v:
            t[0, 1] = math.tan(math.radians(v[0]))
        elif name == "skewY" and v:
            t[1, 0] = math.tan(math.radians(v[0]))
        m = m @ t
    return m


def _style(el, sheet) -> dict:
    """The few style properties that matter, as they are set on *el* (its style attribute wins)."""
    keys = ("fill", "fill-rule", "display", "visibility", "stroke")
    out = {k: el.attrs[k].strip().lower() for k in keys if k in el.attrs}
    for name in (el.tag, *("." + c for c in el.attrs.get("class", "").split()), "#" + el.attrs.get("id", "")):
        out.update(sheet.get(name, {}))
    for k, v in _declarations(el.attrs.get("style", "")).items():
        if k in keys:
            out[k] = v
    return out


def _declarations(text) -> dict:
    out = {}
    for row in str(text).split(";"):
        k, _, v = row.partition(":")
        if v:
            out[k.strip().lower()] = v.replace("!important", "").strip().lower()
    return out


def _sheet(root) -> dict:
    """The plain rules of the drawing's <style>: by element, .class or #id (Illustrator writes its fills there)."""
    css, todo = [], [root]
    while todo:
        el = todo.pop()
        if el.tag == "style":
            css.append(el.text)
        todo += el.kids
    out: dict = {}
    for names, body in re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", " ".join(css), flags=re.S)):
        for name in names.split(","):
            if re.fullmatch(r"[.#]?[\w-]+", name.strip()):
                out.setdefault(name.strip(), {}).update(_declarations(body))
    return out


# =========================================================================== paths
def _steps(size: float, tol: float) -> int:
    return int(min(CURVE_STEPS, max(2, math.ceil(math.sqrt(max(size, 0.0) / max(tol, 1e-12))))))


def _curve(points, tol) -> np.ndarray:
    """A Bézier curve (3 or 4 points) as points after the first, close to it within about *tol*."""
    p = np.asarray(points, float)
    bend = np.abs(np.diff(p, 2, axis=0)).sum(axis=1).max()
    n = _steps(bend * (0.75 if len(p) == 4 else 0.25), tol)
    t = np.linspace(0, 1, n + 1)[1:, None]
    u = 1 - t
    if len(p) == 3:
        out = u * u * p[0] + 2 * u * t * p[1] + t * t * p[2]
    else:
        out = u ** 3 * p[0] + 3 * u * u * t * p[1] + 3 * u * t * t * p[2] + t ** 3 * p[3]
    out[-1] = p[-1]
    return out


def _arc_points(centre, rx, ry, turn, a0, sweep, scale, tol) -> np.ndarray:
    """Points along an ellipse's arc after its start; *scale* is how much the drawing enlarges it."""
    r = max(rx, ry) * scale
    step = 2 * math.acos(max(-1.0, 1 - min(tol / r, 1.0))) if r > 0 else math.pi
    quarter = math.pi / 2
    n = math.ceil(abs(sweep) / max(step, quarter / CURVE_STEPS))
    n = max(n, math.ceil(abs(sweep) / (math.pi / 8)), 1)
    a = a0 + sweep * np.arange(1, n + 1) / n
    c, s = math.cos(turn), math.sin(turn)
    x, y = rx * np.cos(a), ry * np.sin(a)
    return np.column_stack([centre[0] + c * x - s * y, centre[1] + s * x + c * y])


def _arc(p0, rx, ry, turn_deg, large, sweep, p1, scale, tol) -> np.ndarray:
    """A path's arc, by its end points, as the SVG specification works it out (appendix B.2)."""
    rx, ry = abs(rx), abs(ry)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if rx < 1e-12 or ry < 1e-12 or np.allclose(p0, p1, atol=1e-12):
        return p1[None, :]
    phi = math.radians(turn_deg % 360.0)
    c, s = math.cos(phi), math.sin(phi)
    dx, dy = (p0 - p1) / 2
    x, y = c * dx + s * dy, -s * dx + c * dy
    over = (x / rx) ** 2 + (y / ry) ** 2
    if over > 1:  # too small to reach: made just big enough
        rx, ry = rx * math.sqrt(over), ry * math.sqrt(over)
    top = (rx * ry) ** 2 - (rx * y) ** 2 - (ry * x) ** 2
    k = math.sqrt(max(0.0, top / ((rx * y) ** 2 + (ry * x) ** 2))) * (-1 if large == sweep else 1)
    cx, cy = k * rx * y / ry, -k * ry * x / rx
    centre = np.array([c * cx - s * cy, s * cx + c * cy]) + (p0 + p1) / 2
    a0 = math.atan2((y - cy) / ry, (x - cx) / rx)
    a1 = math.atan2((-y - cy) / ry, (-x - cx) / rx)
    d = a1 - a0
    if sweep and d < 0:
        d += 2 * math.pi
    elif not sweep and d > 0:
        d -= 2 * math.pi
    out = _arc_points(centre, rx, ry, phi, a0, d, scale, tol)
    out[-1] = p1
    return out


_ARGS = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}
_CMD_RE = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])")


def _arc_args(text) -> list:
    """The numbers of an A command. Its two flags may be stuck to what follows: "a5 5 0 0110 10"."""
    out, at = [], 0
    while True:
        m = re.compile(r"[\s,]*([01])" if len(out) % 7 in (3, 4) else rf"[\s,]*({_NUM})").match(text, at)
        if not m:
            return out
        out.append(_ok(float(m[1])))
        at = m.end()


def path_rings(d, scale: float = 1.0, tol: float = 0.05) -> list:
    """The parts of a path's *d* as [(points (N, 2), closed)]. Reading stops at the first mistake, as SVG wants."""
    parts = _CMD_RE.split(str(d or ""))
    if parts[0].strip(" \t\r\n,"):
        return []
    out, pts, start, at = [], [], np.zeros(2), np.zeros(2)
    ctrl, last = None, ""
    total = 0

    def done(closed: bool):
        if len(pts) > 1:
            out.append((np.vstack(pts), closed))
        pts.clear()

    for cmd, rest in zip(parts[1::2], parts[2::2]):
        up, rel = cmd.upper(), cmd.islower()
        if not last and up != "M":
            return []
        if up == "Z":
            done(True)
            at = start.copy()
            ctrl, last = None, "Z"
            continue
        n = _ARGS[up]
        v = _arc_args(rest) if up == "A" else _numbers(rest)
        good = len(v) // n * n
        for i in range(0, good, n):
            a = v[i:i + n]
            base = at if rel else np.zeros(2)
            if up == "M" and i == 0:
                done(False)
                at = start = base + a
                pts.append(at[None, :])
                last = "M"
                continue
            if not pts:  # after Z the next part starts where the last one began
                pts.append(at[None, :])
            if up in ("M", "L"):
                new = (base + a)[None, :]
            elif up == "H":
                new = np.array([[a[0] + (at[0] if rel else 0.0), at[1]]])
            elif up == "V":
                new = np.array([[at[0], a[0] + (at[1] if rel else 0.0)]])
            elif up == "A":
                new = _arc(at, a[0], a[1], a[2], a[3] > 0, a[4] > 0, base + a[5:], scale, tol)
            else:
                q = [base + a[j:j + 2] for j in range(0, n, 2)]
                if up == "S":
                    q.insert(0, 2 * at - ctrl if last in ("C", "S") else at)
                elif up == "T":
                    q.insert(0, 2 * at - ctrl if last in ("Q", "T") else at)
                ctrl = q[-2]
                new = _curve(np.array([at, *q]) * scale, tol) / scale
            pts.append(new)
            at = new[-1].copy()
            last = up
            total += len(new)
            if total > MAX_POINTS:
                raise SvgError("This SVG has too many points.")
        if len(v) != good or not good:
            break  # a number is missing
    done(False)
    return out


# =========================================================================== the drawing
class _Reader:
    def __init__(self, root):
        self.root, self.sheet = root, _sheet(root)
        self.ids: dict = {}
        todo = [root]
        while todo:
            el = todo.pop()
            if el.attrs.get("id"):
                self.ids.setdefault(el.attrs["id"], el)
            todo += el.kids
        self.out = SvgDrawing()
        self.points = self.seen = 0

    def skipped(self, what: str) -> None:
        self.out.left_out[what] = self.out.left_out.get(what, 0) + 1

    def page(self) -> tuple:
        """(matrix from the drawing's units to page pixels, its width and height in its own units)."""
        a = self.root.attrs
        box = _numbers(a.get("viewBox"))
        box = box if len(box) == 4 and box[2] > 0 and box[3] > 0 else None
        size = [_length(a.get(k), 0.0, 0.0) if "%" not in str(a.get(k, "%")) else 0.0 for k in ("width", "height")]
        m = _LEN_RE.match(a.get("width", "") or "")
        self.out.real_size = bool(m and m[2].lower() in ("mm", "cm", "in", "pt", "pc", "q", "m") and size[0] > 0)
        if box is None:
            return np.eye(3), (size[0] or 300.0, size[1] or 150.0)
        w, h = size
        if w <= 0 and h <= 0:
            w, h = box[2], box[3]
        elif w <= 0:
            w = h * box[2] / box[3]
        elif h <= 0:
            h = w * box[3] / box[2]
        return _fit(box, 0.0, 0.0, w, h, a.get("preserveAspectRatio", "")), (box[2], box[3])

    def read(self) -> SvgDrawing:
        m, size = self.page()
        self.out.unit_px = math.sqrt(abs(np.linalg.det(m[:2, :2])))
        self.reach = max(size[0] * abs(m[0, 0]), size[1] * abs(m[1, 1]), 1e-9)  # how big the page is, in pixels
        self.kids(self.root, m, size, {}, 0, "")
        return self.out

    def kids(self, el, m, size, style, depth, name) -> None:
        for k in el.kids:
            self.element(k, m, size, style, depth + 1, name)

    def element(self, el, m, size, style, depth, name) -> None:
        self.seen += 1
        if self.seen > 20 * MAX_SHAPES or depth > MAX_DEPTH:
            raise SvgError("This SVG has too many shapes or copies of copies to read.")
        if el.tag in _SKIP:
            if el.tag in ("text", "image"):
                self.skipped("text" if el.tag == "text" else "pictures")
            return
        own = _style(el, self.sheet)
        style = {**style, **{k: v for k, v in own.items() if v != "inherit"}}
        if own.get("display") == "none":
            return
        a = el.attrs
        if "transform" in a:
            m = m @ transform(a["transform"])
        title = next((k.text.strip() for k in el.kids if k.tag == "title" and k.text.strip()), "")
        name = title or a.get("label", "").strip() or name
        if el.tag in ("g", "a", "switch"):
            return self.kids(el, m, size, style, depth, name)
        w, h = size
        if el.tag == "svg":
            x, y = _length(a.get("x"), w), _length(a.get("y"), h)
            sw, sh = _length(a.get("width"), w, w), _length(a.get("height"), h, h)
            return self.view(el, m, x, y, sw, sh, style, depth, name)
        if el.tag == "use":
            target = self.ids.get(str(a.get("href", "")).removeprefix("#")) if str(a.get("href", "")).startswith(
                "#") else None
            if target is None:
                return self.skipped("links to other files")
            m = m @ np.array([[1, 0, _length(a.get("x"), w)], [0, 1, _length(a.get("y"), h)], [0, 0, 1.0]])
            if target.tag in ("symbol", "svg"):
                return self.view(target, m, 0.0, 0.0, _length(a.get("width"), w, w), _length(a.get("height"), h, h),
                                 style, depth, name)
            return self.element(target, m, size, style, depth + 1, name)
        if style.get("visibility") in ("hidden", "collapse"):
            return
        self.shape(el, m, size, style, name)

    def view(self, el, m, x, y, w, h, style, depth, name) -> None:
        """A drawing inside the drawing (<svg>, <symbol>)."""
        box = _numbers(el.attrs.get("viewBox"))
        if len(box) == 4 and box[2] > 0 and box[3] > 0:
            m, size = m @ _fit(box, x, y, w, h, el.attrs.get("preserveAspectRatio", "")), (box[2], box[3])
        else:
            m, size = m @ np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]]), (w, h)
        self.kids(el, m, size, style, depth, name)

    def shape(self, el, m, size, style, name) -> None:
        a, (w, h) = el.attrs, size
        scale = math.sqrt(max(np.linalg.eigvalsh(m[:2, :2].T @ m[:2, :2]).max(), 0.0))
        if not math.isfinite(scale) or scale <= 1e-12:
            return
        tol = self.reach / 8000.0  # page pixels
        diag = math.hypot(w, h) / math.sqrt(2)
        if el.tag == "path":
            parts = path_rings(a.get("d"), scale, tol)
        elif el.tag == "rect":
            parts = _rect(*(_length(a.get(k), v) for k, v in (("x", w), ("y", h), ("width", w), ("height", h))),
                          _length(a.get("rx"), w, None), _length(a.get("ry"), h, None), scale, tol)
        elif el.tag in ("circle", "ellipse"):
            c = (_length(a.get("cx"), w), _length(a.get("cy"), h))
            if el.tag == "circle":
                rx = ry = _length(a.get("r"), diag)
            else:
                rx, ry = _length(a.get("rx"), w, None), _length(a.get("ry"), h, None)
                rx, ry = (rx if rx is not None else ry) or 0.0, (ry if ry is not None else rx) or 0.0
            parts = [(_arc_points(c, rx, ry, 0.0, 0.0, 2 * math.pi, scale, tol), True)] if rx > 0 and ry > 0 else []
        elif el.tag in ("polygon", "polyline"):
            v = _numbers(a.get("points"))
            pts = np.array(v[:len(v) // 2 * 2]).reshape(-1, 2)
            parts = [(pts, el.tag == "polygon")] if len(pts) > 1 else []
        elif el.tag == "line":
            return self.skipped("open lines")
        else:
            return
        filled = style.get("fill", "black") not in ("none", "transparent")
        rings = []
        for pts, closed in parts:
            p = pts @ m[:2, :2].T + m[:2, 2]
            if not np.isfinite(p).all() or np.abs(p).max() > 1e12:
                raise SvgError("This SVG has a shape that is far too big.")
            ends_meet = np.linalg.norm(p[0] - p[-1]) <= self.reach * 1e-5
            if not (closed or filled or ends_meet):
                self.skipped("open lines")
                continue
            p = p[np.r_[True, np.abs(np.diff(p, axis=0)).max(axis=1) > self.reach * 1e-9]]
            if len(p) > 1 and np.abs(p[0] - p[-1]).max() <= self.reach * 1e-5:
                p = p[:-1]
            if len(p) < 3:
                if filled and not closed:
                    self.skipped("open lines")
                continue
            self.points += len(p)
            rings.append(p * (1.0, -1.0))
        if self.points > MAX_POINTS or len(self.out.shapes) >= MAX_SHAPES:
            raise SvgError("This SVG has too many shapes to read.")
        if rings:
            rule = "evenodd" if style.get("fill-rule") == "evenodd" or not filled else "nonzero"
            self.out.shapes.append(SvgShape(rings, rule, filled, name[:200]))


def _fit(box, x, y, w, h, how) -> np.ndarray:
    """The matrix that puts viewBox *box* in the rectangle x, y, w, h (preserveAspectRatio)."""
    sx, sy = w / box[2], h / box[3]
    words = str(how).split()
    align = words[0] if words else "xMidYMid"
    dx = dy = 0.0
    if align != "none":
        k = max(sx, sy) if "slice" in words else min(sx, sy)
        left, below = w - k * box[2], h - k * box[3]
        dx = left * (0.0 if "xMin" in align else 1.0 if "xMax" in align else 0.5)
        dy = below * (0.0 if "YMin" in align else 1.0 if "YMax" in align else 0.5)
        sx = sy = k
    return np.array([[sx, 0, x + dx - box[0] * sx], [0, sy, y + dy - box[1] * sy], [0, 0, 1.0]])


def _rect(x, y, w, h, rx, ry, scale, tol) -> list:
    if w <= 0 or h <= 0:
        return []
    rx, ry = (rx if rx is not None else ry) or 0.0, (ry if ry is not None else rx) or 0.0
    rx, ry = min(max(rx, 0.0), w / 2), min(max(ry, 0.0), h / 2)
    if rx <= 0 or ry <= 0:
        return [(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float), True)]
    pts = []
    for cx, cy, a0 in ((x + w - rx, y + ry, -90), (x + w - rx, y + h - ry, 0), (x + rx, y + h - ry, 90),
                       (x + rx, y + ry, 180)):
        a0 = math.radians(a0)
        pts.append([[cx + rx * math.cos(a0), cy + ry * math.sin(a0)]])
        pts.append(_arc_points((cx, cy), rx, ry, 0.0, a0, math.pi / 2, scale, tol))
    return [(np.vstack(pts), True)]


def read_svg(path) -> SvgDrawing:
    """Every closed shape of the SVG (or .svgz) at *path*."""
    out = _Reader(_parse(_bytes(path))).read()
    out.path = str(path)
    return out


# =========================================================================== footprints
def _winding(ring, p) -> int:
    """How many times *ring* goes round point *p*."""
    a = np.asarray(ring, float) - p
    b = np.roll(a, -1, axis=0)
    side = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    up, down = (a[:, 1] <= 0) & (b[:, 1] > 0), (a[:, 1] > 0) & (b[:, 1] <= 0)
    return int(np.count_nonzero(up & (side > 0)) - np.count_nonzero(down & (side < 0)))


def _filled(rings, rule: str) -> list:
    """The polygons a set of rings fills by its fill rule; rings that cross themselves are sorted out."""
    if len(rings) == 1:
        p = Polygon(rings[0])
        if p.is_valid:
            return [p] if p.area > 0 else []
    lines = unary_union([LinearRing(r) for r in rings])
    keep = []
    lo, hi = (np.array([getattr(r, f)(axis=0) for r in rings]) for f in ("min", "max"))
    for face in polygonize(lines):
        c = face.representative_point()
        near = np.flatnonzero(((lo <= (c.x, c.y)) & (hi >= (c.x, c.y))).all(axis=1))
        n = [_winding(rings[i], (c.x, c.y)) for i in near]
        if (sum(n) if rule == "nonzero" else sum(n) % 2) != 0:
            keep.append(face)
    joined = unary_union(keep) if keep else None
    return [g for g in shapely.get_parts(joined) if g.geom_type == "Polygon" and g.area > 0] if keep else []


def _nested(items) -> list:
    """(polygon, name) rows with every shape that lies inside another cut out of it; one inside a hole is solid again."""
    once = {shapely.normalize(shapely.set_precision(p, 1e-6)).wkb: (p, n) for p, n in reversed(items)}
    items = sorted(once.values(), key=lambda r: -r[0].area)  # the same outline drawn twice is one
    tree = shapely.STRtree([p for p, _n in items])
    depth, parent, holes = [], [], {}
    for i, (p, _n) in enumerate(items):
        inside = [int(j) for j in tree.query(p.representative_point(), predicate="within")
                  if j < i and items[j][0].buffer(1e-9).contains(p)]
        parent.append(max(inside) if inside else None)  # the smallest one round it
        depth.append(0 if not inside else depth[parent[i]] + 1)
        if depth[i] % 2:
            holes.setdefault(parent[i], []).append(p)
    out = []
    for i, (p, n) in enumerate(items):
        if depth[i] % 2:
            continue
        cut = p.difference(unary_union(holes[i])) if i in holes else p
        out += [(g, n) for g in shapely.get_parts(cut) if g.geom_type == "Polygon" and g.area > 0]
    return out


def suggest_nest(drawing: SvgDrawing) -> bool:
    """A line drawing (nothing filled) most likely means its inner outlines as holes."""
    return bool(drawing.shapes) and not any(s.filled for s in drawing.shapes)


def footprints(drawing: SvgDrawing, scale: float, nest: bool = False, min_area: float = 0.0) -> list:
    """[(polygon, name)] in metres, the middle of the drawing at 0,0. *scale* is metres for one page pixel."""
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise SvgError("The scale must be more than 0.")
    x0, y0, x1, y1 = drawing.bounds()
    mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    rows = []
    for s in drawing.shapes:
        rows += [(p, s.name) for p in _filled([(r - mid) * scale for r in s.rings], s.rule)]
    if nest:
        rows = _nested(rows)
    out = []
    for p, name in rows:
        p = p.simplify(1e-6)
        if p.is_valid and not p.is_empty and p.area > max(min_area, 1e-8):
            out.append((shapely.geometry.polygon.orient(p, 1.0), name))
    return out


def add_to_project(project, rows, height: float = 3.0) -> list:
    """Put footprints in the design as buildings (one undo step): at 0,0 in an empty design, else to the right of what
    is there. Returns the new buildings."""
    from shapely import affinity

    from .outlines import Building
    from .project import MODEL_GAP

    height = float(height)
    if not math.isfinite(height) or height <= 0:
        raise SvgError("The height must be more than 0.")
    rows = list(rows)
    if not rows:
        raise SvgError("There are no closed shapes to bring in (open lines, text and pictures are left out).")
    box = project.scene_bounds()
    dx = dy = 0.0
    if box is not None:
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
        dx = float(hi[0]) + MODEL_GAP - min(p.bounds[0] for p, _n in rows)
        dy = float(lo[1] + hi[1]) / 2
    project.checkpoint()
    active = project.active_storey()
    next_id = max((b.id for b in project.buildings), default=0) + 1
    middle = Point(dx, dy)
    base = float(project.ground_z((middle.x, middle.y)))  # all on one level: it is one drawing
    new = [Building(polygon=affinity.translate(p, dx, dy), base_z=base, roof_z=base + height, id=next_id + i, name=name,
                    layer=project.current_layer, storey_id=active.id if active is not None else None)
           for i, (p, name) in enumerate(rows)]
    project.buildings.extend(new)
    project._rebuild()
    return new
