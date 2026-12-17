"""Line classes, weights, DXF layers and the drawing primitives every sheet is made of (no Qt).

A Drawing is a flat list of primitives in millimetres: a view's own paper millimetres ("view mm", (0, 0) at the
view's anchor) while a view is built, paper mm once a sheet is composed. Every primitive carries a line class
(CLASSES); the class picks the pen weight (WEIGHTS, mm), the DXF layer (LAYERS) and, for "hidden", the dash (DASH).
Painters and writers draw the primitives in list order, so the order they are added in is the draw order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np

CLASSES = ("cut", "outline", "detail", "hidden", "dim", "text", "hatch", "sheet")
WEIGHTS = {"cut": 0.50, "outline": 0.25, "detail": 0.13, "hidden": 0.13, "dim": 0.13, "text": 0.18,
           "hatch": 0.09, "sheet": 0.35}
LAYERS = {c: "PT-" + c.upper() for c in CLASSES}
DASH = (1.6, 1.0)  # mm on, mm off, for "hidden"
INK = (0, 0, 0)
RED = (200, 0, 0)
POCHE = (64, 64, 64)

ALIGNS = ("left", "center", "right")
VALIGNS = ("bottom", "middle", "top")
CHAR_W = 0.8  # rough Arial advance per character, in cap heights (for bbox only)
LINE_PITCH = 1.6  # distance between lines of one text, in cap heights (for bbox only)


def _check_cls(cls):
    if cls not in CLASSES:
        raise ValueError(f"unknown line class {cls!r}; expected one of {CLASSES}")


def _pts(p) -> np.ndarray:
    """(N, 2) float points; one point may be given as (2,). Anything else (world (N, 3) points, a flat list of
    numbers) is refused rather than silently reshaped into wrong points."""
    a = np.asarray(p, float)
    if a.size == 0:
        return np.zeros((0, 2))
    if a.ndim == 1 and a.shape[0] == 2:
        return a.reshape(1, 2)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"points must be (N, 2) view mm, not an array of shape {a.shape}")
    return a


@dataclass(eq=False)
class DimInfo:
    """The dimension some primitives draw together (their ``dim``), so a DXF can have a real DIMENSION in their place:
    a and b are the arrow tips, p and q the points measured (where the extension lines start), all in mm; text as it
    is shown, and at where its middle sits. k: mm on paper per metre."""
    a: np.ndarray
    b: np.ndarray
    p: np.ndarray
    q: np.ndarray
    text: str = ""
    at: np.ndarray | None = None
    angle: float = 0.0  # of the text, degrees
    k: float = 10.0
    own_text: bool = False  # words of the user's own, not just the length
    rgb: tuple = INK
    look: dict | None = None  # its ends, the size and place of its text, when chosen (dimension_style.py)

    def moved(self, d) -> DimInfo:
        return replace(self, a=self.a + d, b=self.b + d, p=self.p + d, q=self.q + d,
                       at=None if self.at is None else self.at + d)

    def grown(self, f: float, d) -> DimInfo:
        """f times as big, then moved by d: for a drawing at another size (k is then its units per metre)."""
        return replace(self, a=self.a * f + d, b=self.b * f + d, p=self.p * f + d, q=self.q * f + d,
                       at=None if self.at is None else self.at * f + d, k=self.k * f)


@dataclass(eq=False)
class Line:
    cls: str
    pts: np.ndarray  # (N, 2)
    closed: bool = False
    rgb: tuple = INK
    dim: DimInfo | None = None  # the dimension it is a part of
    tag: str | None = None  # the tag (layer) of the thing it draws, for drawings at true size
    weight: float | None = None  # a pen of its own, mm (None: its class's)
    dash: tuple | None = None  # mm on, mm off, ... of its own (None: its class's)

    def __post_init__(self):
        _check_cls(self.cls)
        self.pts = _pts(self.pts)


@dataclass(eq=False)
class Fill:
    """Rings filled even-odd: a ring inside another one is a hole."""
    cls: str
    rings: list  # [(N, 2)]
    rgb: tuple = INK
    dim: DimInfo | None = None
    tag: str | None = None

    def __post_init__(self):
        _check_cls(self.cls)
        self.rings = [_pts(r) for r in self.rings]


@dataclass(eq=False)
class Text:
    cls: str
    pos: np.ndarray  # (2,) the anchor point; align/valign say where it sits on the text
    text: str
    height: float  # cap height, mm
    angle: float = 0.0  # degrees, counter-clockwise
    align: str = "center"  # left | center | right
    valign: str = "middle"  # bottom | middle | top
    rgb: tuple = INK
    bold: bool = False
    dim: DimInfo | None = None
    tag: str | None = None

    def __post_init__(self):
        _check_cls(self.cls)
        if self.align not in ALIGNS:
            raise ValueError(f"align must be one of {ALIGNS}, not {self.align!r}")
        if self.valign not in VALIGNS:
            raise ValueError(f"valign must be one of {VALIGNS}, not {self.valign!r}")
        self.pos = np.asarray(self.pos, float).reshape(2)
        self.text = str(self.text)
        self.height = float(self.height)
        self.angle = float(self.angle)

    def corners(self) -> np.ndarray:
        """(4, 2) corners of the text's estimated box (CHAR_W per character, cap height per line)."""
        rows = self.text.split("\n")
        w = max(len(r) for r in rows) * CHAR_W * self.height
        h = self.height * (1 + LINE_PITCH * (len(rows) - 1))
        x0 = {"left": 0.0, "center": -w / 2, "right": -w}[self.align]
        y0 = {"bottom": 0.0, "middle": -h / 2, "top": -h}[self.valign]
        box = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]])
        a = math.radians(self.angle)
        c, s = math.cos(a), math.sin(a)
        return box @ np.array([[c, s], [-s, c]]) + self.pos


@dataclass
class Logo:
    """The PostTerra logo (icons/logo.svg) drawn into rect = (x0, y0, x1, y1)."""
    rect: tuple
    cls: ClassVar[str] = "sheet"

    def __post_init__(self):
        self.rect = tuple(float(v) for v in self.rect)


@dataclass(eq=False)
class Picture:
    """A picture (H, W, 3 or 4) uint8 drawn into rect = (x0, y0, x1, y1), filling it."""
    rect: tuple
    image: np.ndarray
    name: str = "Picture"
    angle: float = 0.0  # degrees counter-clockwise, turned about the middle of rect
    cls: ClassVar[str] = "sheet"

    def __post_init__(self):
        self.rect = tuple(float(v) for v in self.rect)

    def corners(self) -> np.ndarray:
        x0, y0, x1, y1 = self.rect
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        return (np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) - c) @ turn_matrix(self.angle).T + c


def turn_matrix(deg: float) -> np.ndarray:
    """(2, 2) turning points counter-clockwise by deg: p @ turn_matrix(deg).T; exact on the quarter turns."""
    q = float(deg) % 360.0
    c, s = {0.0: (1.0, 0.0), 90.0: (0.0, 1.0), 180.0: (-1.0, 0.0), 270.0: (0.0, -1.0)}.get(
        q, (math.cos(math.radians(q)), math.sin(math.radians(q))))
    return np.array([[c, -s], [s, c]])


def _ok(a) -> bool:
    return bool(np.isfinite(a).all())


class Drawing:
    def __init__(self, prims: list | None = None):
        self.prims: list = list(prims) if prims else []

    # ---- adding ---------------------------------------------------------------------------------------------------

    def add(self, prim):
        self.prims.append(prim)
        return prim

    def extend(self, other) -> Drawing:
        """Append another Drawing's primitives (or any iterable of primitives), in their order."""
        self.prims.extend(other.prims if isinstance(other, Drawing) else other)
        return self

    def line(self, cls, pts, closed=False, rgb=INK, weight=None, dash=None) -> Line | None:
        """A polyline; nothing is added (None) when it has fewer than 2 points or a point is not finite."""
        _check_cls(cls)
        p = _pts(pts)
        if len(p) < 2 or not _ok(p):
            return None
        return self.add(Line(cls, p, closed, tuple(rgb), weight=weight, dash=dash))

    def fill(self, cls, rings, rgb=INK) -> Fill | None:
        """An even-odd filled area; rings with fewer than 3 points or a point that is not finite are left out,
        and nothing is added (None) when no ring is left."""
        _check_cls(cls)
        keep = [r for r in (_pts(r) for r in rings) if len(r) >= 3 and _ok(r)]
        if not keep:
            return None
        return self.add(Fill(cls, keep, tuple(rgb)))

    def text(self, cls, pos, text, height, angle=0.0, align="center", valign="middle", rgb=INK,
             bold=False) -> Text | None:
        """A text anchored at pos; nothing is added (None) when pos is not finite."""
        t = Text(cls, pos, text, height, angle, align, valign, tuple(rgb), bold)
        if not _ok(t.pos):
            return None
        return self.add(t)

    # ---- copies and queries ---------------------------------------------------------------------------------------

    def moved(self, dx, dy) -> Drawing:
        """A copy with every primitive shifted by (dx, dy); this drawing is left as it was."""
        d = np.array([dx, dy], float)
        out, dims = [], {}

        def dim(p):  # the parts of one dimension stay parts of one dimension
            if p.dim is None:
                return None
            if id(p.dim) not in dims:
                dims[id(p.dim)] = p.dim.moved(d)
            return dims[id(p.dim)]

        for p in self.prims:
            if isinstance(p, Line):
                out.append(replace(p, pts=p.pts + d, dim=dim(p)))
            elif isinstance(p, Fill):
                out.append(replace(p, rings=[r + d for r in p.rings], dim=dim(p)))
            elif isinstance(p, Text):
                out.append(replace(p, pos=p.pos + d, dim=dim(p)))
            elif isinstance(p, Picture):
                x0, y0, x1, y1 = p.rect
                out.append(replace(p, rect=(x0 + dx, y0 + dy, x1 + dx, y1 + dy)))
            elif isinstance(p, Logo):
                x0, y0, x1, y1 = p.rect
                out.append(Logo((x0 + dx, y0 + dy, x1 + dx, y1 + dy)))
            else:
                out.append(p)
        return Drawing(out)

    def turned(self, deg: float) -> Drawing:
        """A copy turned counter-clockwise by deg about (0, 0), its texts and pictures with it."""
        R = turn_matrix(deg).T
        out, dims = [], {}

        def dim(p):
            i = p.dim
            if i is None:
                return None
            if id(i) not in dims:
                dims[id(i)] = replace(i, a=i.a @ R, b=i.b @ R, p=i.p @ R, q=i.q @ R,
                                      at=None if i.at is None else i.at @ R, angle=i.angle + deg)
            return dims[id(i)]

        for p in self.prims:
            if isinstance(p, Line):
                out.append(replace(p, pts=p.pts @ R, dim=dim(p)))
            elif isinstance(p, Fill):
                out.append(replace(p, rings=[r @ R for r in p.rings], dim=dim(p)))
            elif isinstance(p, Text):
                out.append(replace(p, pos=p.pos @ R, angle=p.angle + deg, dim=dim(p)))
            elif isinstance(p, Picture):
                x0, y0, x1, y1 = p.rect
                d = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
                d = d @ R - d
                out.append(replace(p, rect=(x0 + d[0], y0 + d[1], x1 + d[0], y1 + d[1]), angle=p.angle + deg))
            else:
                out.append(p)
        return Drawing(out)

    def bbox(self) -> tuple | None:
        """(x0, y0, x1, y1) over every primitive (texts by their estimated box), None when there is nothing."""
        parts = []
        for p in self.prims:
            if isinstance(p, Line):
                parts.append(p.pts)
            elif isinstance(p, Fill):
                parts.extend(p.rings)
            elif isinstance(p, Text):
                parts.append(p.corners())
            elif isinstance(p, Picture):
                parts.append(p.corners())
            elif isinstance(p, Logo):
                x0, y0, x1, y1 = p.rect
                parts.append(np.array([[x0, y0], [x1, y1]]))
        parts = [q for q in parts if len(q)]
        if not parts:
            return None
        allp = np.concatenate(parts)
        lo, hi = allp.min(0), allp.max(0)
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])

    def count(self, cls) -> int:
        return sum(1 for p in self.prims if getattr(p, "cls", None) == cls)

    def texts(self) -> list:
        return [p.text for p in self.prims if isinstance(p, Text)]

    def lines(self, cls) -> list:
        return [p.pts for p in self.prims if isinstance(p, Line) and p.cls == cls]
