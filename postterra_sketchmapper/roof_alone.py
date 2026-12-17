"""A building's roof piece (roofs.py) changed on its own, without its walls: its size read and typed (width, length,
height), the piece moved, turned, scaled or stretched by a matrix, and its faces pushed and pulled. A roof is free
unless locked to its walls (RoofSpec.locked; docs/superpowers/specs/2026-12-14-free-roof-design.md). A roof made from
its settings stays one: it is built again from them on its new footprint. No Qt here; Project puts the pieces on."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import roofs
from .solid import FaceError

LOCKED_SIZE = ("This roof is locked to its walls, so they set its width and length: unlock it (right-click the roof) "
               "to size it on its own.")
UP = 0.05  # a face whose normal points up more than this is a top (a slope, a flat top); down more: the underside
MIN_SPAN = 0.1  # the least a roof's footprint may be across, in metres


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)[:2]
    return v / max(float(np.hypot(*v)), 1e-12)


def _frame(piece):
    """(centre (2,), along (2,), across (2,)): the roof's own axes; the ridge runs along."""
    c, a, b, _L, _W = piece.axes()
    return np.asarray(c, float)[:2], _unit(a), _unit(b)


def height_of(piece) -> float:
    """A sloping roof's ridge over its eaves (its rise), a flat roof's thickness, a spire's height; a hand-made roof's
    top over its eaves."""
    spec = piece.spec
    if piece.parametric:
        if spec.kind == "flat":
            return float(spec.thickness)
        if spec.rise is not None:
            return float(spec.rise)
    return piece.top() - float(piece.eave)


def size_of(piece) -> dict:
    """{"width", "length", "height"}: eaves to eaves across and along the ridge, and height_of."""
    c, a, b = _frame(piece)
    V = np.asarray(piece.solid.vertices, float)[:, :2] - c
    along, across = V @ a, V @ b
    return {"width": float(np.ptp(across)), "length": float(np.ptp(along)), "height": height_of(piece)}


def _similar(a) -> bool:
    """A move, turn, mirror or same-in-every-way scale (the piece's settings follow it exactly)."""
    a = np.asarray(a, float)
    m = a[:2, :2]
    s = math.sqrt(abs(float(np.linalg.det(m))))
    return (np.allclose(m.T @ m, s * s * np.eye(2), atol=1e-9) and abs(abs(float(a[2, 2])) - s) < 1e-9
            and np.allclose(a[2, :2], 0.0) and np.allclose(a[:2, 2], 0.0))


def _rebuilt(piece, spec, outline=None, eave=None, move=None):
    """The roof *spec* makes on *outline* at *eave* (default: where *piece* is), with *piece*'s cuts made in it again
    (moved by the 4x4 *move* first). Raises FaceError when it can't be made there."""
    outline = piece.outline if outline is None else outline
    eave = piece.eave if eave is None else eave
    new = roofs.build(spec, outline, eave)
    zones = piece.solid.zones
    if zones:
        from . import wallcut

        if move is not None:
            zones = [c.transformed(move) for c in zones]
        s, _kept, _lost = wallcut.recut(new.solid, zones, floor=-math.inf)
        new = replace(new, solid=s)
    return new


def transformed(piece, a, keep_overhang: bool = False):
    """*piece* moved, turned, scaled or stretched by the 4x4 matrix *a*. A roof made from settings stays one: built
    again on its stretched footprint (with *keep_overhang*: the overhang it had), or, when that can't be made, the
    stretched shape as a hand-made roof."""
    t = piece.transformed(a)
    if float(np.asarray(a, float)[2, 2]) < 0:
        return t.with_solid(t.solid)
    if not piece.parametric or (_similar(a) and not keep_overhang):
        return t
    spec = replace(t.spec, overhang=piece.spec.overhang) if keep_overhang else t.spec
    if keep_overhang and spec.extra.get("ends"):  # the ends pulled on their own stay as far out
        spec = replace(spec, extra={**spec.extra, "ends": [[x, y, old[2]] for (x, y, _d), old
                                                           in zip(spec.extra["ends"], piece.spec.extra["ends"])]})
    try:
        return _rebuilt(piece, spec, t.outline, t.eave, move=a)
    except ValueError:
        return t.with_solid(t.solid)


def _stretch(u, k: float, s0: float) -> np.ndarray:
    """4x4: plan points stretched by *k* along the unit plan direction *u*, those at u . p = *s0* staying."""
    u = _unit(u)
    m = np.eye(4)
    m[:2, :2] += (k - 1.0) * np.outer(u, u)
    m[:2, 3] = -(k - 1.0) * s0 * u
    return m


def _scale_z(z0: float, k: float) -> np.ndarray:
    m = np.eye(4)
    m[2, 2] = k
    m[2, 3] = (1.0 - k) * z0
    return m


def with_height(piece, h: float):
    """*piece* *h* high (height_of): a sloping roof's ridge raised or lowered (its eaves stay), a flat roof made that
    thick, a hand-made roof stretched up or down from its eaves."""
    h = float(h)
    if not h > 0:
        raise FaceError("The roof's height must be more than 0.")
    spec = piece.spec
    if piece.parametric:
        if spec.kind == "flat":
            new = replace(spec, thickness=h)
        elif spec.kind == "spire":
            new = replace(spec, extra={**spec.extra, "height": h})
        elif spec.kind == "drawn":
            r0 = height_of(piece)
            k = h / max(r0, 1e-9)
            new = replace(spec, rise=None, ridge=tuple((x, y, piece.eave + (z - piece.eave) * k)
                                                       for x, y, z in spec.ridge))
        else:
            new = replace(spec, rise=h, pitch=None)
        return _rebuilt(piece, new)
    h0 = piece.top() - float(piece.eave)
    if h0 <= 1e-6:
        raise FaceError("This roof has no height to stretch.")
    return piece.transformed(_scale_z(piece.eave, h / h0))


def _with_span(piece, u, value: float, what: str):
    """*piece* *value* across, eaves to eaves, along the plan direction *u*: stretched about its middle; a roof made
    from settings keeps its overhang (its footprint is stretched) and its ridge height."""
    value = float(value)
    if not value > 0:
        raise FaceError(f"The roof's {what} must be more than 0.")
    t = np.asarray(piece.solid.vertices, float)[:, :2] @ u
    outer = float(np.ptp(t))
    if not piece.parametric:
        return piece.transformed(_stretch(u, value / outer, float(t.min() + t.max()) / 2))
    f = np.asarray(piece.outline.exterior.coords, float)[:, :2] @ u
    fw, eaves = float(np.ptp(f)), outer - float(np.ptp(f))
    if value - eaves < MIN_SPAN:
        raise FaceError(f"The roof can't be that narrow with its overhangs: make its {what} more than "
                        f"{eaves + MIN_SPAN:.2f} m.")
    return transformed(piece, _stretch(u, (value - eaves) / fw, float(f.min() + f.max()) / 2), keep_overhang=True)


def sized(piece, width=None, length=None, height=None):
    """*piece* with its width (across the ridge), length (along it) and height (height_of) as given (None: as it is).
    Raises FaceError, the piece unchanged, for a size it can't take."""
    out = piece
    if height is not None:
        out = with_height(out, height)
    _c, a, b = _frame(piece)
    if width is not None:
        out = _with_span(out, b, width, "width")
    if length is not None:
        out = _with_span(out, a, length, "length")
    return out


def pushed(piece, f: int, distance: float, hand=None):
    """*piece* with its face *f* pushed out *distance* (in, when negative), as Push/Pull does on a free roof: a face
    looking up (a slope, a flat top) raises or lowers the roof's height; a side (a fascia, a gable end) moves that side
    of the roof out or in, the other side staying; the underside is pushed by hand (*hand(solid)* gives the new solid,
    and the roof becomes hand-made)."""
    n = piece.solid.normal(f)
    if n[2] > UP:
        return with_height(piece, height_of(piece) + float(distance))
    if n[2] < -UP:
        if hand is None:
            raise FaceError("Push or pull the top or a side of the roof.")
        return piece.with_solid(hand(piece.solid))
    if roofs.is_gable_edge(piece.solid, f):  # the roof's edge over a gable end: that edge alone
        new = roofs.with_gable_edge(piece, f, distance)
        return _rebuilt(piece, new.spec) if new.parametric and piece.solid.zones else new
    u = _unit(n)
    pts = (np.asarray(piece.outline.exterior.coords, float) if piece.parametric
           else np.asarray(piece.solid.vertices, float))[:, :2] @ u
    span = float(np.ptp(pts))
    if span + float(distance) < MIN_SPAN:
        raise FaceError("That would push the roof's side past its other side.")
    m = _stretch(u, (span + float(distance)) / span, float(pts.min()))
    return transformed(piece, m, keep_overhang=True) if piece.parametric else piece.transformed(m)
