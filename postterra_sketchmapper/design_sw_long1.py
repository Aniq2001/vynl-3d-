"""Longhouse pieces, part 1 of the Sarawak kinds (design_sarawak.py): a Berawan lijeng burial post with its jar
niche, a Bidayuh awah (the covered bamboo verandah), a bamboo trestle bridge, a raised bamboo walkway, a bamboo
water pipe with its spout, the fit-out of a baruk (the round head house: hearth and seat ring), a roof of halved
bamboo laid like Spanish tiles, a bamboo-and-rattan hanging bridge, a bubu fish trap and a Dayak gateway under a
longhouse roof.

Each is built the way the real one is: every post, beam, joist, rafter, slat, culm, shingle and row of thatch its
own piece, bamboo with its node rings, rattan lashings at the joints, planks and slats with gaps between them,
carvings in several depths (a grooved raised outline, then eyes, teeth and curl ends standing out further).
Irregularities (slat and shingle lengths, the ragged eave of the thatch) come from a fixed seed, so a piece is the
same every time it is built.

Built like the rest of designs.py: closed pieces gathered by colour and piece into named parts; x across, y away
from the front, z up, from the piece's bottom middle."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient

from . import design_sarawak as sw
from . import designs as ds
from .solid import _polygons

_P = ds.Param
KIND = "Longhouse"
X, Y, Z = np.eye(3)
STONEWARE = (92, 64, 40)  # a brown-glazed stoneware (martaban) jar
EARTH = (104, 80, 58)  # the beaten earth of a hearth box
ASH = (70, 66, 62)  # the burnt firewood and ash on a hearth
NETTING = (160, 140, 100)  # twisted rattan / fibre cords of a bridge's side netting
WATER = (150, 196, 220)  # water pouring from a spout
TIMBER = sw.TIMBER_LIGHT
WORDS = {STONEWARE: "stoneware", EARTH: "earth", ASH: "charcoal", NETTING: "netting", WATER: "water"}
NODE_BULGE = 1.12  # a bamboo node ring stands this much proud of its culm (in diameter)


# =========================================================================== shared helpers
def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


_CAPS: dict = {}


def _section_cap(S: np.ndarray):
    """Triangles (indices into the loop *S*) covering the section *S* (counter-clockwise), cached."""
    key = S.tobytes()
    if key not in _CAPS:
        pts, tri = ds._cap(Polygon(S))
        d = ((pts[:, None, :] - S[None, :, :]) ** 2).sum(-1)
        _CAPS[key] = np.argmin(d, axis=1)[tri]
    return _CAPS[key]


def _circle2(r: float, n: int) -> np.ndarray:
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


MAX_RUN = 1.5  # m: a long member is cut into rings at most this far apart, so a tile drawn far to near by
# triangle (designs_panel.mesh_image) sorts it right against the roof or deck in front of it


def _sweep(path, section, scale=None, up=Z, maxlen=MAX_RUN):
    """(V, F): the 2D *section* (a loop in (u, w): u across, w towards *up*) swept along the polyline *path*,
    scaled by *scale* at each point; closed at both ends, facing outwards. A straight run longer than *maxlen* gets
    rings in between (no long thin triangles)."""
    P = np.asarray(path, float)
    S = np.asarray(section, float)
    if Polygon(S).exterior.is_ccw is False:
        S = S[::-1].copy()
    sc = np.ones(len(P)) if scale is None else np.asarray(scale, float)
    if maxlen and len(P) > 1:
        run = np.linalg.norm(np.diff(P, axis=0), axis=1)
        if run.max() > maxlen:
            Ps, ss = [P[:1]], [sc[:1]]
            for i, d in enumerate(run):
                m = int(math.ceil(d / maxlen))
                f = np.arange(1, m + 1)[:, None] / m
                Ps.append(P[i] + f * (P[i + 1] - P[i]))
                ss.append(sc[i] + f[:, 0] * (sc[i + 1] - sc[i]))
            P, sc = np.vstack(Ps), np.concatenate(ss)
    k, q = len(P), len(S)
    seg = np.diff(P, axis=0)
    seg = seg / np.linalg.norm(seg, axis=1)[:, None]
    T = np.vstack([seg[:1], seg[:-1] + seg[1:], seg[-1:]]) if k > 2 else np.vstack([seg, seg])
    T = T / np.linalg.norm(T, axis=1)[:, None]
    up = np.asarray(up, float)
    W = up - (T @ up)[:, None] * T
    bad = np.linalg.norm(W, axis=1) < 1e-6
    if bad.any():
        W[bad] = X - (T[bad] @ X)[:, None] * T[bad]
    W = W / np.linalg.norm(W, axis=1)[:, None]
    U = np.cross(W, T)
    V = (P[:, None, :] + sc[:, None, None] * (S[None, :, :1] * U[:, None, :] + S[None, :, 1:] * W[:, None, :]))
    V = V.reshape(-1, 3)
    i = np.arange(q)
    j = (i + 1) % q
    F = []
    for s in range(k - 1):
        a, b = s * q, (s + 1) * q
        F += [np.column_stack([a + i, a + j, b + j]), np.column_stack([a + i, b + j, b + i])]
    cap = _section_cap(S)
    F += [cap[:, ::-1], cap + (k - 1) * q]
    return V, np.vstack(F)


def _rod(p0, p1, r, n=12):
    """A round bar from p0 to p1."""
    return _sweep([p0, p1], _circle2(r, n))


def _culm(p0, p1, r, gap=0.35, n=12, offset=0.17, bulge=NODE_BULGE, nodes=None):
    """A bamboo culm from p0 to p1, *r* in radius, its node rings standing proud every *gap* (one closed piece)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    e = min(0.012, 0.08 * gap)
    k = int(max(0, (L - offset - 0.05) // gap) + 1) if nodes is None else nodes
    ts, ss = [0.0], [1.0]
    for i in range(k):
        t = offset + i * gap if nodes is None else (i + 1) * L / (k + 1)
        if e < t < L - e:
            ts += [t - e, t, t + e]
            ss += [1.0, bulge, 1.0]
    ts.append(L)
    ss.append(1.0)
    d = (p1 - p0) / L
    return _sweep([p0 + t * d for t in ts], _circle2(r, n), ss)


def _torus(centre, axis, R, r, n=12, m=5):
    """A ring of radius *R* (a tube *r* thick) round *axis* through *centre*: a turn of rattan lashing."""
    axis = _unit(axis)
    e1 = _unit(np.cross(axis, X if abs(axis[0]) < 0.9 else Y))
    e2 = np.cross(axis, e1)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    b = np.linspace(0, 2 * math.pi, m, endpoint=False)
    A, B = np.meshgrid(a, b, indexing="ij")
    rad = (R + r * np.cos(B))[..., None]
    V = (np.asarray(centre, float) + rad * (np.cos(A)[..., None] * e1 + np.sin(A)[..., None] * e2)
         + (r * np.sin(B))[..., None] * axis).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    i1, j1 = (i + 1) % n, (j + 1) % m
    idx = lambda u, w: (u * m + w).ravel()  # noqa: E731
    F = np.vstack([np.column_stack([idx(i, j), idx(i1, j), idx(i1, j1)]),
                   np.column_stack([idx(i, j), idx(i1, j1), idx(i, j1)])])
    return _outwards(V, F)


def _outwards(V, F):
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return V, F


def _lash(m, centre, axis, r, turns=3, colour=sw.RATTAN, piece="lashings", n=12):
    """A rattan lashing of *turns* side by side round a member of radius *r* along *axis* at *centre*."""
    axis = _unit(axis)
    t = max(0.004, 0.16 * r)
    for k in range(turns):
        c = np.asarray(centre, float) + (k - (turns - 1) / 2) * 2.05 * t * axis
        m.add(colour, *_torus(c, axis, r + t * 0.9, t, n, 4), piece=piece)


def _bar(p0, p1, w, h, up=Z, chamfer=0.0):
    """A sawn timber *w* wide and *h* deep from p0 to p1 (its depth towards *up*), its long edges chamfered."""
    c = min(chamfer, 0.3 * w, 0.3 * h)
    a, b = w / 2, h / 2
    if c > 0:
        S = [(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c)]
    else:
        S = [(-a, -b), (a, -b), (a, b), (-a, b)]
    return _sweep([p0, p1], np.asarray(S, float), up=up)


def _half_culm(p0, p1, r, up=Z, thick=None, n=8, scale=None, path=None):
    """A culm split lengthwise: its half-ring section open towards -*up* (a cap) or, with up=-Z, a channel."""
    t = thick or max(0.006, 0.14 * r)
    a = np.linspace(0, math.pi, n + 1)
    outer = np.column_stack([r * np.cos(a), r * np.sin(a)])
    inner = np.column_stack([(r - t) * np.cos(a[::-1]), (r - t) * np.sin(a[::-1])])
    S = np.vstack([outer, inner])
    pts = path if path is not None else [p0, p1]
    return _sweep(pts, S, scale, up=up)


def _put(m, colour, geom, frame, n0, n1, piece, tol=2e-4):
    """Every polygon of *geom* (drawn in (s, t)) given depth n0..n1 along frame's normal; frame = (origin, es, et)
    with es x et the normal."""
    o, es, et = frame
    geom = shapely.make_valid(geom.simplify(tol)).buffer(0)
    for poly in _polygons(geom, 1e-7):
        V, F = ds.extrude(poly, es, et, n0, n1)
        m.add(colour, V + o, F, piece=piece)


def _mesh_of(geom, es, et, n0, n1, tol=0.002):
    """(V, F) of every polygon of *geom* given depth (for meshes reused many times)."""
    geom = shapely.make_valid(geom.simplify(tol)).buffer(0)
    Vs, Fs, base = [], [], 0
    for poly in _polygons(geom, 1e-7):
        V, F = ds.extrude(poly, es, et, n0, n1)
        Vs.append(V)
        Fs.append(F + base)
        base += len(V)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.vstack(Vs), np.vstack(Fs)


def _spiral(cx, cy, r_out, turns, hand=1.0, start=0.0, r_in_frac=0.22, n=None):
    """The points of a spiral curl from radius *r_out* in to *r_in_frac* of it, *turns* round, *hand* +1 turning
    anticlockwise inwards, -1 clockwise; *start* the angle of its outer end."""
    n = n or max(10, int(18 * turns))
    t = np.linspace(0.0, 1.0, n)
    r = r_out * (1.0 - (1.0 - r_in_frac) * t)
    a = start + hand * 2 * math.pi * turns * t
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def _groove(line, w, cut=0.34, res=4):
    """A raised band *w* wide along *line* with a groove *cut* of its width cut down its middle (two rims)."""
    ls = LineString(line)
    band = ls.buffer(w / 2, res)
    return band.difference(ls.buffer(w * cut / 2, res)) if cut > 0 else band


def _mirror(g):
    return shapely.unary_union([g, affinity.scale(g, -1.0, 1.0, origin=(0, 0))])


def _loop(centre, e1, e2, a, b, r, n=12, m=4):
    """A rattan loop: an oval ring *a* by *b* (along e1, e2) of cord *r* thick, round two members tied together."""
    e1, e2 = _unit(e1), _unit(e2)
    ax = np.cross(e1, e2)
    A = np.linspace(0, 2 * math.pi, n, endpoint=False)
    B = np.linspace(0, 2 * math.pi, m, endpoint=False)
    AA, BB = np.meshgrid(A, B, indexing="ij")
    rad = (np.cos(AA)[..., None] * e1 + np.sin(AA)[..., None] * e2)
    V = (np.asarray(centre, float) + (a * np.cos(AA))[..., None] * e1 + (b * np.sin(AA))[..., None] * e2
         + (r * np.cos(BB))[..., None] * rad + (r * np.sin(BB))[..., None] * ax).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    i1, j1 = (i + 1) % n, (j + 1) % m
    idx = lambda u, w: (u * m + w).ravel()  # noqa: E731
    F = np.vstack([np.column_stack([idx(i, j), idx(i1, j), idx(i1, j1)]),
                   np.column_stack([idx(i, j), idx(i1, j1), idx(i, j1)])])
    return _outwards(V, F)


class _Collect:
    """Pieces gathered before they go into the mesh, so the whole can be moved (a roof set down on z = 0)."""

    def __init__(self):
        self.items = []

    def add(self, colour, V, F, piece=None):
        self.items.append((colour, np.asarray(V, float), F, piece))

    def low(self) -> float:
        return min(V[:, 2].min() for _c, V, _F, _p in self.items)

    def into(self, m, dz=0.0):
        """Put the pieces into *m*, moved up *dz*: those of one colour and piece as one mesh (adding thousands of
        small pieces one by one to designs._Mesh is slow)."""
        groups = {}
        for colour, V, F, piece in self.items:
            groups.setdefault((tuple(colour), piece), []).append((V, F))
        for (colour, piece), vf in groups.items():
            base = np.cumsum([0] + [len(V) for V, _F in vf[:-1]])
            V = np.vstack([V for V, _F in vf]) + (0.0, 0.0, dz)
            F = np.vstack([np.asarray(F, np.int64) + b for (_V, F), b in zip(vf, base)])
            m.add(colour, V, F, piece=piece)


def _batched(builder):
    """*builder* with its pieces gathered first and put into the mesh a part at a time."""
    def run(m, v):
        c = _Collect()
        builder(c, v)
        c.into(m)
    run.__doc__, run.__name__ = builder.__doc__, builder.__name__
    return run


def _strip(w, t, crown=0.35):
    """The section of a flattened split-bamboo strip *w* wide and *t* thick, its crowned outer skin on top (its
    top at 0, so a strip swept along a line has its top on it)."""
    return np.array([(-w / 2, -t), (w / 2, -t), (w / 2, -t * crown), (w * 0.3, 0.0), (-w * 0.3, 0.0),
                     (-w / 2, -t * crown)])


def _slat(p0, p1, w, t, up=Z, nodes=0, maxlen=MAX_RUN):
    """A split-bamboo slat from p0 to p1 (its top along the line), with *nodes* node ridges across it."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if nodes <= 0:
        return _sweep([p0, p1], _strip(w, t), up=up, maxlen=maxlen)
    ts, ss = [0.0], [1.0]
    for k in range(nodes):
        f = (k + 0.5 + 0.15 * math.sin(7.3 * k)) / nodes
        ts += [f - 0.01, f, f + 0.01]
        ss += [1.0, 1.08, 1.0]
    ts.append(1.0)
    ss.append(1.0)
    ts = np.clip(ts, 0, 1)
    return _sweep([p0 + f * (p1 - p0) for f in ts], _strip(w, t), ss, up=up, maxlen=maxlen)


def _notched_log(m, p0, p1, thick, width, colour=sw.BELIAN, piece="ladder", step=0.28):
    """A notched log ladder from its foot p0 up to p1: a squared log with a notch cut for each step."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    es = d / L
    side = _unit(np.cross(es, Z))
    et = np.cross(side, es)  # square to the log, upwards
    pts = [(0.0, -thick / 2)]
    pts.append((L, -thick / 2))
    top = [(L, thick / 2)]
    k = int((L - 0.25) / step)
    for i in range(k, 0, -1):
        s = 0.2 + i * step
        if s > L - 0.08:
            continue
        top += [(s + 0.02, thick / 2), (s - 0.03, thick / 2 - 0.07), (s - 0.11, thick / 2)]
    top.append((0.0, thick / 2))
    poly = orient(Polygon(pts + top), 1.0)
    V, F = ds.extrude(poly, es, et, -width / 2, width / 2)  # es x et = -side
    m.add(colour, V + p0, F, piece=piece)


def _thatch_rows(m, x0, x1, eave, top, rng, row=0.2, thick=0.03, eave_thick=0.07, jag=0.05, tooth=0.07,
                 colour=sw.ATAP, piece="thatch", lap=2.2, teeth=4000):
    """Overlapping rows of atap thatch on the roof plane from its eave line *eave* = (y, z) up to *top* = (y, z),
    from x0 to x1 across: each row laid as atap panels (leaf folded over a stick, at most MAX_RUN long, their joints
    staggered row to row), each panel's bottom edge ragged with leaf ends of uneven length (some hanging lower),
    lifted onto the row below it; the eave row thicker. Short panels also let a tile drawn far to near sort them."""
    ye, ze = eave
    yt, zt = top
    et = _unit((0.0, yt - ye, zt - ze))
    es = X if yt > ye else -X  # so es x et points out of the roof
    en = np.cross(es, et)
    s0, s1 = (x0, x1) if yt > ye else (-x1, -x0)
    Ls = math.hypot(yt - ye, zt - ze)
    n = max(2, int(math.ceil(Ls / row)))
    step = Ls / n
    o = np.array([0.0, ye, ze])
    tooth = max(tooth, (s1 - s0) * n / teeth)  # coarser leaf ends on a very big roof, so it stays smooth to draw
    nc = max(1, int(math.ceil((s1 - s0) / MAX_RUN)))
    for j in range(n):
        t0 = j * step
        L = min(step * lap, Ls - t0)
        th = eave_thick if j == 0 else thick
        lift = 0.0 if j == 0 else 2.4 * thick
        cuts = np.linspace(s0, s1, nc + 1)
        if j % 2:  # joints staggered over the row below: a half panel at each end
            cuts = np.concatenate([[s0], s0 + (np.arange(nc) + 0.5) * (s1 - s0) / nc, [s1]])
        for a, b in zip(cuts[:-1], cuts[1:]):
            k = max(2, int((b - a) / tooth))
            xs = np.linspace(a, b, k + 1)
            tw = (b - a) / k
            bottom = [(a, 0.0)]
            for i in range(1, k):
                deep = rng.uniform(0.2, 1.0) * (1.8 if rng.random() < 0.15 else 1.0)  # a leaf end hanging lower
                bottom.append((xs[i] - rng.uniform(0.2, 0.4) * tw, -deep * jag))
                bottom.append((xs[i], -rng.uniform(0.0, 0.35) * jag))
            bottom.append((b, 0.0))
            pc = Polygon(bottom + [(b, L), (a, L)])
            if not pc.is_valid:
                pc = pc.buffer(0)
            for poly in _polygons(pc, 1e-7):
                V, F = ds.extrude(poly, es, et, 0.0, th)
                tl = V @ et
                V = V + o + t0 * et + (lift * (1 - np.clip(tl / L, 0, 1)))[:, None] * en
                m.add(colour, V, F, piece=piece)
    return en


# =========================================================================== carved motifs
def aso_motif(W: float, H: float, cut: float = 0.34, fill: float = 0.06, face_at: float = 0.5) -> dict:
    """An aso (the dragon-dog of Orang Ulu carving) face in a panel W wide and H tall, its bottom middle at (0, 0):
    "low" the raised, grooved scroll bands and the panel's frame, "high" what stands out further (pupils, eye rings,
    teeth, fang tips, the knob at every curl's end).

    Drawn on the right half and mirrored: spiral eyes linked by S-scrolls to big ear and cheek scrolls, a long upper
    snout curling up and back over the nose, an inner groove line following the face's outline, the open jaw with
    its teeth and curled fangs, a chin tendril, and kelawit hooks sprouting into every space left (each grown off the
    nearest scroll), so no large empty background is left, as in the real carving. In a tall or wide panel the face
    keeps its proportions (in the middle, or with *face_at* 1 at the top of a tall panel) and the hooks fill the
    rest, like the tendrils running down a carved post under its face."""
    u = min(W, H)
    w = 0.085 * u  # a scroll's width: broad bands, narrow gaps between them
    fr = 0.06 * u
    Wf, Hf = min(W, 1.45 * H), min(H, 1.25 * W)  # the face's own box, in the middle of the panel
    z0 = face_at * (H - Hf)
    low, high = [], []

    def at(fx, fz):
        return np.array([fx * Wf, z0 + fz * Hf])

    def curl(c, r, turns, hand, start, width=w, knob=True, inner=0.22):
        pts = _spiral(c[0], c[1], r, turns, hand, start, inner)
        low.append(_groove(pts, width, cut))
        if knob:
            high.append(Point(pts[-1]).buffer(0.62 * width, 8))
        return pts

    def link(*pts, width=w, n=14):
        p = [np.asarray(q, float) for q in pts]
        line = _bezier(*p, n) if len(p) == 4 else np.array(p)
        low.append(_groove(line, width, cut))
        return line

    # the eye: a ring-like spiral round a raised pupil and eye ring, its tail running down and out
    E = at(0.19, 0.6)
    eye = curl(E, 0.15 * u, 1.05, 1.0, -0.35 * math.pi, inner=0.62, knob=False)
    high += [Point(E).buffer(0.045 * u, 12),
             Point(E).buffer(0.078 * u, 14).difference(Point(E).buffer(0.062 * u, 14))]
    # the brow: from the top middle over the eye into a big ear scroll at the upper corner
    ear = curl(at(0.37, 0.8), 0.11 * u, 1.7, -1.0, 0.85 * math.pi)
    link(at(0.0, 0.84), at(0.12, 0.92), at(0.22, 0.9), ear[0], width=0.9 * w)
    # the long upper snout up the middle, curling up and back over the nose; nostrils stand out
    snout = curl(at(0.085, 0.885), 0.06 * u, 1.4, -1.0, math.pi)
    link(at(0.02, 0.42), at(0.03, 0.6), at(0.0, 0.78), snout[0], width=0.85 * w)
    high.append(Point(at(0.065, 0.47)).buffer(0.03 * u, 10))
    # the cheek: a big scroll under the ear, linked to the eye's tail by an S-curve
    cheek = curl(at(0.36, 0.42), 0.12 * u, 1.6, 1.0, 0.75 * math.pi)
    link(eye[0], eye[0] + (0.04 * Wf, -0.06 * Hf), cheek[0] - (0.05 * Wf, -0.04 * Hf), cheek[0])
    # the inner groove line following the face's outline
    a = np.linspace(0.47 * math.pi, -0.47 * math.pi, 28)
    link(*np.column_stack([0.465 * Wf * np.cos(a), z0 + 0.5 * Hf + 0.43 * Hf * np.sin(a)]), width=0.55 * w)
    # the open jaw: the upper lip, the U of the lower jaw, teeth hanging between them, fangs curling out and down
    zl, zj, xj = z0 + 0.3 * Hf, z0 + 0.15 * Hf, 0.27 * Wf
    link((0.0, zl), (xj, zl), width=0.8 * w)
    a = np.linspace(1.5 * math.pi, 2.0 * math.pi, 14)
    link(*np.column_stack([xj * np.cos(a), zl + (zl - zj) * np.sin(a)]), width=0.8 * w)
    k = max(3, int(0.24 * Wf / (0.06 * u)))
    for i in range(k):
        x = 0.02 * Wf + (i + 0.5) * 0.22 * Wf / k
        tw = 0.36 * 0.22 * Wf / k
        high.append(Polygon([(x - tw, zl - 0.4 * w), (x + tw, zl - 0.4 * w), (x, zl - 0.4 * w - 0.07 * Hf)]))
    fang = _bezier((xj - 0.02 * Wf, zl), (xj + 0.02 * Wf, zl - 0.05 * Hf), (xj + 0.07 * Wf, zl - 0.08 * Hf),
                   (xj + 0.08 * Wf, zl - 0.14 * Hf), 10)
    high.append(LineString(fang).buffer(0.022 * u, 4).union(Point(fang[0]).buffer(0.03 * u, 8)))
    curl(fang[-1] + (0.035 * u, 0.0), 0.035 * u, 1.2, -1.0, math.pi, width=0.7 * w)
    # the chin: a tendril curling under the jaw
    chin = curl(at(0.13, 0.08) + (0.0, 0.04 * u), 0.045 * u, 1.3, 1.0, 0.5 * math.pi, width=0.75 * w)
    link((0.03 * Wf, zj), chin[0], width=0.7 * w)
    # kelawit hooks grown into every space left, each off the nearest scroll (the space measured on the whole,
    # mirrored face, so a gap down its middle is seen whole)
    inner = box(-W / 2 + fr, fr, W / 2 - fr, H - fr)
    taken = _mirror(shapely.unary_union(low + high).buffer(0.012 * u, 4))
    for i in range(60):
        best = None
        for part in _polygons(inner.difference(taken), 1e-9):
            line = shapely.maximum_inscribed_circle(part, 0.004 * u)
            if best is None or line.length > best.length:
                best = line
        if best is None or best.length < fill * u:
            break
        (cx, cy), (tx, ty) = best.coords
        if cx < 0:  # drawn on the right half (it is mirrored)
            cx, tx = -cx, -tx
        n_lo, n_hi = len(low), len(high)
        rr = min(0.8 * best.length, 0.1 * u)
        start = math.atan2(ty - cy, tx - cx)
        hook = curl((cx, cy), rr, 1.3 if rr > 0.05 * u else 1.0, 1.0 if i % 2 else -1.0, start,
                    width=min(w, 0.55 * rr) if rr < 0.06 * u else 0.8 * w)
        link(hook[0], (tx + 0.3 * (tx - cx), ty + 0.3 * (ty - cy)), width=0.6 * w)
        taken = taken.union(_mirror(shapely.unary_union(low[n_lo:] + high[n_hi:]).buffer(0.012 * u, 4)))
    low.append(box(-W / 2, 0, W / 2, H).difference(box(-W / 2 + fr, fr, W / 2 - fr, H - fr)))
    frame = box(-W / 2, 0, W / 2, H)
    lo = _mirror(shapely.unary_union(low)).intersection(frame)
    hi = _mirror(shapely.unary_union(high)).intersection(frame)
    return {"low": lo, "high": hi}


def _bezier(p0, p1, p2, p3, n=16):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def kelawit_motif(W: float, H: float, cut: float = 0.34, teeth: bool = True, cells: int = 0) -> dict:
    """A frieze of kelawit (interlocking hook scrolls) in a panel W wide and H tall, bottom middle at (0, 0): "low"
    the grooved S-scrolls, their tendrils and the frame, "high" the curl ends, the eyes in the curls and (with
    *teeth*) the teeth along the frame; *cells* hook cells along it (0: about one to every half its height)."""
    u = min(W, H)
    fr = 0.06 * u
    low = [box(-W / 2, 0, W / 2, H).difference(box(-W / 2 + fr, fr, W / 2 - fr, H - fr))]
    high = []
    k = cells or max(1, int(round(W / (0.5 * H))))
    cw = (W - 2 * fr) / k
    r = min(0.22 * H, 0.36 * cw)
    w = 0.22 * r
    for i in range(k):
        cx = -W / 2 + fr + (i + 0.5) * cw
        cu, cd = (cx - 0.2 * cw, H - fr - 1.15 * r), (cx + 0.2 * cw, fr + 1.15 * r)
        up = _spiral(*cu, r, 1.5, -1.0, -math.pi / 2)  # the upper hook, its outer end at its bottom
        dn = _spiral(*cd, r, 1.5, -1.0, math.pi / 2)  # the lower hook, its outer end at its top
        d = 0.55 * (cd[0] - cu[0]) + 0.3 * r
        stem = _bezier(up[0], up[0] + (d, 0), dn[0] - (d, 0), dn[0])
        mid = stem[len(stem) // 2]
        t1 = _spiral(cx + 0.27 * cw, H - fr - 0.9 * r, 0.42 * r, 1.2, 1.0, math.pi)
        t2 = _spiral(cx - 0.27 * cw, fr + 0.9 * r, 0.42 * r, 1.2, 1.0, 0.0)
        cell_lo = [_groove(up, w, cut), _groove(dn, w, cut), _groove(stem, w, cut),
                   _groove(np.vstack([[mid], _bezier(mid, mid + (0.1 * cw, 0.1 * H), t1[0] - (0, 0.1 * H), t1[0], 8),
                                      t1]), 0.75 * w, cut),
                   _groove(np.vstack([[mid], _bezier(mid, mid - (0.1 * cw, 0.1 * H), t2[0] + (0, 0.1 * H), t2[0], 8),
                                      t2]), 0.75 * w, cut)]
        cell_hi = [Point(cu).buffer(0.6 * w, 10), Point(cd).buffer(0.6 * w, 10), Point(t1[-1]).buffer(0.45 * w, 8),
                   Point(t2[-1]).buffer(0.45 * w, 8), Point(mid).buffer(0.7 * w, 10)]
        lo, hi = shapely.unary_union(cell_lo), shapely.unary_union(cell_hi)
        if i % 2:  # every other cell the mirror image, so the hooks interlock along the band
            lo, hi = affinity.scale(lo, -1, 1, origin=(cx, 0)), affinity.scale(hi, -1, 1, origin=(cx, 0))
        low.append(lo)
        high.append(hi)
    n = max(4, int((W - 2 * fr) / (0.06 * u))) if teeth else 0
    for j in range(n):  # little teeth along the frame, top and bottom
        x0 = -W / 2 + fr + j * (W - 2 * fr) / n
        x1 = x0 + (W - 2 * fr) / n
        high.append(Polygon([(x0, fr), (x1, fr), ((x0 + x1) / 2, fr + 0.05 * u)]))
        high.append(Polygon([(x0, H - fr), ((x0 + x1) / 2, H - fr - 0.05 * u), (x1, H - fr)]))
    frame = box(-W / 2, 0, W / 2, H)
    return {"low": shapely.unary_union(low).intersection(frame), "high": shapely.unary_union(high).intersection(frame)}


# =========================================================================== the lijeng burial post
# Ref: Berawan lijeng (Baram: Long Teru, Long Jegan, Batu Belah): one massive belian post, richly carved, with a
# niche near its head holding a small jar for the secondary burial, capped by a heavy plank or a small roof
# (borneohistory.net "Berawan funeral"; Sarawak Museum "vanishing monumental heritage"). The related klirieng poles
# (Punan Ba, Kejaman: Sarawak Museum, British Museum) are carved all round the trunk in stacked bands of kelawit hook
# scrolls and aso faces cut into the round belian, the ground between the scrolls cut back; 4-12 m tall, 0.5-1.2 m
# across, a niche about 0.5 m on a side.
LIJENG_CAP = 0.42  # the cap's height over the post: a 0.1 m plank under a low hipped roof of belian shingles
_LIJ_CUT = 0.02  # how far the ground of a carved band is cut back into the trunk
_LIJ_D1, _LIJ_D2 = 0.012, 0.03  # how far the carving's bands and its details stand out of the trunk's surface
_LIJ_FRAME = 0.055  # the width of the carved frame round the niche


def lijeng_niche(v) -> tuple:
    """(z0, z1, size, back): the niche's floor and top, its width (and height), and how far into the post (y) its
    back wall is. Its top is *niche* under the post's top (kept 1.5 m + its size off the ground)."""
    r = v["diameter"] / 2
    s = min(0.5, 1.24 * r)
    z1 = max(v["height"] - LIJENG_CAP - v["niche"], 1.5 + s)
    return z1 - s, z1, s, s / 2


def lijeng_bands(v) -> list:
    """(z0, z1) of each carved band round the trunk: from 0.6 m to just under the niche, then on above it (from over
    the collar on the niche's frame) to just under the cap, if there is room."""
    z0, z1, _s, _b = lijeng_niche(v)
    top = z0 - 0.25
    n = max(2, int(round((top - 0.6) / 0.9)))
    h = (top - 0.6) / n
    bands = [(0.6 + i * h, 0.6 + (i + 1) * h) for i in range(n)]
    a, b = z1 + 0.12 + 0.05, v["height"] - LIJENG_CAP - 0.1
    if b - a >= 0.35:
        k = max(1, int(round((b - a) / 0.9)))
        bands += [(a + i * (b - a) / k, a + (i + 1) * (b - a) / k) for i in range(k)]
    return bands


def _wrapped(geom, r_ref, n0, n1, tol=0.004, seg=0.1, copies=(0.0,)):
    """(V, F) of *geom* (drawn flat in (s, z), s round the post: s = 0 at its front, -y) carved onto a round post:
    each point goes round to the angle s / r_ref from the front and n0..n1 out from the axis, so the relief follows
    the trunk's curve (its outlines cut into short runs first, so no long flat face cuts through the curve). One
    copy for each shift in *copies* (in s) round the post."""
    geom = shapely.make_valid(geom.simplify(tol)).buffer(0)
    geom = shapely.segmentize(geom, seg)
    Vs, Fs, base = [], [], 0
    for poly in _polygons(geom, 1e-7):
        V, F = ds.extrude(poly, X, Z, n0, n1)  # X x Z = -Y: V = (s, -n, z)
        Vs.append(V)
        Fs.append(F + base)
        base += len(V)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    V, F = np.vstack(Vs), np.vstack(Fs)
    n = -V[:, 1]
    out = []
    for c in copies:
        a = -math.pi / 2 + (V[:, 0] + c) / r_ref
        out.append(np.column_stack([n * np.cos(a), n * np.sin(a), V[:, 2]]))
    F = np.vstack([F + i * len(V) for i in range(len(copies))])
    return _outwards(np.vstack(out), F)


_CARVED: dict = {}  # carved bands already cut, by kind and size (a slider moved back, a model built again)


def _keep(key, value):
    if len(_CARVED) > 48:
        _CARVED.pop(next(iter(_CARVED)))
    _CARVED[key] = value


@_batched
def _lijeng(m, v):
    H, D, ov = v["height"], v["diameter"], v["overhang"]
    r = D / 2
    z0, z1, s, yb = lijeng_niche(v)
    top = H - LIJENG_CAP
    rng = np.random.default_rng(7)
    seg = 40
    bands = lijeng_bands(v)
    rc = r - _LIJ_CUT

    def trunk(za, zb, foot=False):
        """The trunk from za to zb (a lathe), the ground of each carved band in it cut back."""
        prof = [(0, za)] + ([(r * 1.07, za), (r * 1.03, za + 0.25), (r, za + 0.5)] if foot else [(r, za)])
        for b0, b1 in bands:
            if za < b0 and b1 < zb:
                prof += [(r, b0), (rc, b0), (rc, b1), (r, b1)]
        return prof + [(r, zb), (0, zb)]

    # the trunk: a slightly flared foot, cut through by the niche (open at the front, a back wall behind it)
    m.add(sw.BELIAN, *sw.lathe(trunk(0.0, z0, True), seg), piece="post")
    ring = Polygon(_circle2(r, seg))
    c_shape = ring.difference(box(-s / 2, -r - 1, s / 2, yb))
    for poly in _polygons(c_shape, 1e-7):
        m.add(sw.BELIAN, *ds.prism(poly, z0, z1), piece="post")
    m.add(sw.BELIAN, *sw.lathe(trunk(z1, top), seg), piece="post")
    # the niche: a carved sill, and a frame round its opening that follows the trunk's curve, a groove down its
    # middle and a scroll cut into each corner (kept inside the frame)
    m.add(sw.BELIAN, *_bar((-s / 2 - 0.02, -r * 0.92, z0 + 0.02), (s / 2 + 0.02, -r * 0.92, z0 + 0.02), 0.1, 0.05,
                           chamfer=0.01), piece="niche sill")
    fw = _LIJ_FRAME
    se = (r - 0.02) * math.asin(min(1.0, s / 2 / (r - 0.02)))  # the opening's edge, as an arc on the trunk
    so = r * math.asin(min(1.0, (s / 2 + fw - 0.012) / (r + _LIJ_D1)))  # the frame's outer edge
    outer = box(-so, z0 - fw, so, z1 + fw)
    frame = outer.difference(box(-se, z0, se, z1))
    mid = LineString([(-(se + so) / 2, z0 - fw / 2), ((se + so) / 2, z0 - fw / 2), ((se + so) / 2, z1 + fw / 2),
                      (-(se + so) / 2, z1 + fw / 2), (-(se + so) / 2, z0 - fw / 2)])
    cut_in = mid.buffer(0.006, 2)
    for cx, cz in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        c = (cx * (se + so) / 2, z0 - fw / 2 if cz < 0 else z1 + fw / 2)
        cut_in = cut_in.union(LineString(_spiral(*c, 0.42 * fw, 1.4, cx * cz)).buffer(0.0045, 3))
        cut_in = cut_in.difference(Point(c).buffer(0.1 * fw, 8))
    frame = frame.difference(cut_in).intersection(outer)
    m.add(sw.BELIAN, *_wrapped(frame, r, r - 0.02, r + _LIJ_D1 + 0.01, tol=0.001, seg=0.02), piece="niche frame")
    # the collars between the carved bands
    edges = sorted({round(a, 9) for b in bands for a in b} | {round(z1 + 0.12, 9)})
    for z in edges:
        m.add(sw.BELIAN, *sw.lathe([(r - 0.05, z - 0.05), (r + 0.03, z - 0.05), (r + 0.036, z),
                                    (r + 0.03, z + 0.05), (r - 0.05, z + 0.05)], seg), piece="collars")
    # the bands carved round the trunk: aso faces (four round the post) and continuous kelawit friezes in turn,
    # each wrapped onto the round trunk: its scrolls stand on the cut-back ground, their knobs, eyes and teeth further
    circ = 2 * math.pi * r
    n0 = rc - 0.006
    for i, (b0, b1) in enumerate(bands):
        hb = b1 - b0 - 0.1
        kind = "aso" if (i % 2 == 0 and b1 < z0) else "kelawit"
        key = ("lijeng", kind, round(hb, 6), round(r, 6))
        if key not in _CARVED:
            copies = (0.0,)
            if kind == "aso":  # four faces round the post
                mot = _motif("aso", round(circ / 4 - 0.02, 6), round(hb, 6), 0.34, 0.07)
                copies = tuple(k * circ / 4 for k in range(4))
            else:  # a frieze all the way round, in framed lengths of two interlocking cells
                nu = max(2, int(round(circ / hb)))
                mot = _motif("kelawit", round(circ / nu - 0.004, 6), round(hb, 6))
                copies = tuple(k * circ / nu for k in range(nu))
            tol = 0.007 if D <= 0.9 else 0.009
            _keep(key, (_wrapped(mot["low"], r, n0, r + _LIJ_D1, tol, copies=copies),
                        _wrapped(mot["high"], r, n0, r + _LIJ_D2, tol, copies=copies)))
        low, high = _CARVED[key]
        for VF, piece in ((low, "carving"), (high, "carving detail")):
            m.add(sw.BELIAN, *ds._moved(VF, dz=b0 + 0.05), piece=piece)
    # the jar in the niche, its lid and four lugs on its shoulder
    R, jh = min(0.17, 0.36 * s), min(0.7 * (z1 - z0), 0.36)
    yc = yb - R - 0.04
    prof = [(0, 0), (0.6 * R, 0), (0.66 * R, 0.04 * jh), (0.92 * R, 0.25 * jh), (R, 0.45 * jh), (0.93 * R, 0.66 * jh),
            (0.62 * R, 0.82 * jh), (0.45 * R, 0.88 * jh), (0.47 * R, 0.95 * jh), (0.52 * R, 0.97 * jh),
            (0.5 * R, jh), (0, jh)]
    m.add(STONEWARE, *ds._moved(sw.lathe(prof, 24), 0.0, yc, z0), piece="jar")
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        c = (0.8 * R * math.cos(a), yc + 0.8 * R * math.sin(a), z0 + 0.7 * jh)
        m.add(STONEWARE, *_torus(c, (-math.sin(a), math.cos(a), 0.0), 0.035 * jh / 0.36, 0.012, 10, 5), piece="jar")
    lid = [(0, 0), (0.56 * R, 0), (0.56 * R, 0.03), (0.3 * R, 0.05), (0.12 * R, 0.05), (0.12 * R, 0.08),
           (0, 0.085)]
    m.add(STONEWARE, *ds._moved(sw.lathe(lid, 20), 0.0, yc, z0 + jh), piece="jar lid")
    # the cap: a chamfered plank, then a low hipped roof of belian shingles with hip boards and a finial
    a_c = r + max(ov, 0.05)
    c = 0.025
    plan = Polygon([(-a_c + c, -a_c), (a_c - c, -a_c), (a_c, -a_c + c), (a_c, a_c - c), (a_c - c, a_c),
                    (-a_c + c, a_c), (-a_c, a_c - c), (-a_c, -a_c + c)])
    m.add(sw.BELIAN, *ds.prism(plan, top, top + 0.1), piece="cap")
    hb0, apex = top + 0.1, H - 0.06
    a_r = a_c - 0.03
    m.add(sw.BELIAN, *_pyramid(a_r - 0.02, hb0, apex - 0.02), piece="cap")
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        p0 = (a_r * math.sqrt(2) * math.cos(a), a_r * math.sqrt(2) * math.sin(a), hb0 + 0.02)
        m.add(sw.BELIAN, *_bar(p0, (0, 0, apex), 0.05, 0.04, chamfer=0.01), piece="cap")
    _shingle_pyramid(m, a_r, hb0, apex, rng)
    m.add(sw.BELIAN, *sw.lathe([(0, apex - 0.05), (0.06, apex - 0.05), (0.075, apex), (0.04, H - 0.035),
                                (0.05, H - 0.02), (0, H)], 16), piece="finial")
    # river stones round its foot
    for k in range(11):
        a = 2 * math.pi * k / 11 + rng.uniform(-0.1, 0.1)
        rr = r + 0.13 + rng.uniform(-0.02, 0.03)
        rx, ry, rz = rng.uniform(0.07, 0.1), rng.uniform(0.05, 0.08), rng.uniform(0.05, 0.08)
        m.add(sw.GRANITE, *ds._ellipsoid(rr * math.cos(a), rr * math.sin(a), rz - 0.05, rx, ry, rz, 10, 6),
              piece="footing stones")


def _pyramid(a, z0, z1):
    """A square pyramid *a* (half) wide at z0 to a point at z1."""
    V = np.array([(-a, -a, z0), (a, -a, z0), (a, a, z0), (-a, a, z0), (0, 0, z1)], float)
    F = np.array([(0, 2, 1), (0, 3, 2), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
    return V, F


def _shingle_pyramid(m, a, z0, z1, rng, colour=sw.BELIAN, piece="shingles", width=0.12, expose=0.11):
    """Rows of overlapping shingles (lengths varied a little) over the four faces of a pyramid *a* (half) wide at
    z0 up to its point at z1, each shingle's bottom lifted off the one under it."""
    h = z1 - z0
    slope = math.hypot(a, h)
    rows = max(3, int(slope / expose))
    es, et = X, _unit((0.0, a, h))  # the face looking -y: along its eave, up its slope
    en = np.cross(es, et)
    for k in range(4):
        c, s_ = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
        R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        for j in range(rows):
            t0 = j * slope / rows
            half = a * (1 - t0 / slope)
            n = max(1, int(2 * half / width))
            wv = 2 * half / n
            for i in range(n):
                L = min(slope / rows * 1.9 * (1 + rng.uniform(-0.12, 0.08)), slope - t0 - 0.01)
                if L < 0.02:
                    continue
                shrink = (1 - (t0 + L) / slope) / (1 - t0 / slope)  # the face narrows towards the point
                x0, x1 = -half + i * wv + 0.006, -half + (i + 1) * wv - 0.006
                poly = Polygon([(x0, 0), (x1, 0), (x1 * shrink, L), (x0 * shrink, L)])
                if not poly.is_valid or poly.area < 1e-5:
                    continue
                V, F = ds.extrude(poly, es, et, 0.004, 0.018)
                lift = 0.012 * (1 - (V @ et) / L).clip(0, 1)
                V = V + np.array([0.0, -a, z0]) + t0 * et + lift[:, None] * en
                m.add(colour, V @ R.T, F, piece=piece)


# =========================================================================== the awah verandah
# Ref: Annah Rais (Padawan): the awah is the long covered common verandah with a springy bamboo floor (Lonely
# Planet); its floor of strips about 3 in (7-8 cm) wide split from big bamboo, tied down with rattan to woody or
# bamboo joists, gaps between the strips for air (Borneo Post, "Not all lost to modernisation", 2014). Hardwood
# stilts 1-3.5 m, a lean-to atap roof off the house wall on a row of posts, low bamboo benches along its edge.
AWAH_EAVE = 0.4  # m the roof runs past the end units
_AWAH_PITCH = math.radians(20)


@_batched
def _awah(m, v):
    u, L, Dp, F = int(v["units"]), v["unit"], v["depth"], v["floor"]
    rng = np.random.default_rng(11)
    W = u * L
    xa, xb = -W / 2, W / 2
    q = min(1.0, 15.0 / W)  # thinner detail (fewer node rings, coarser thatch) on a long verandah: smooth to draw
    nseg = 12  # sides of a round culm: truly round; a long verandah drops node rings instead
    t_s, r_j = 0.018, 0.045  # slat thickness, joist radius
    z_bt = F - t_s - 2 * r_j  # the bearers' top
    rows = (0.15, Dp / 2, Dp - 0.15)
    # stilts: belian posts every half unit in three rows, a bearer along each row
    for k in range(2 * u + 1):
        x = xa + k * L / 2
        for y in rows:
            m.add(sw.BELIAN, *ds._moved(ds.frustum(0.085, 0.075, 0.0, z_bt - 0.14, 14), x, y), piece="stilts")
    for y in rows:
        m.add(sw.BELIAN, *_bar((xa - 0.1, y, z_bt - 0.07), (xb + 0.1, y, z_bt - 0.07), 0.12, 0.14, chamfer=0.015),
              piece="bearers")
    # joists across the bearers, about 0.6 m apart; split-bamboo slats along them with gaps
    nj = max(2, int(round(L / 0.6)))
    jx = [xa + (i + 0.5) * L / nj + j * L for j in range(u) for i in range(nj)]
    for x in jx:
        m.add(sw.BAMBOO, *_culm((x, -0.05, z_bt + r_j), (x, Dp - 0.02, z_bt + r_j), r_j, gap=1.1 / q, n=nseg),
              piece="joists")
    pitch = 0.095
    ns = int((Dp - 0.08) / pitch)
    nodes = int(max(0, min(L / 0.45, (8_000 / (u * ns) - 20) / 36)))
    slat_y = []
    for j in range(u):
        for i in range(ns):
            y = i * pitch + 0.04 + rng.uniform(-0.004, 0.004)
            x0, x1 = xa + j * L + 0.005 + rng.uniform(0, 0.02), xa + (j + 1) * L - 0.005 - rng.uniform(0, 0.02)
            m.add(sw.BAMBOO, *_slat((x0, y, F), (x1, y, F), 0.08, t_s, nodes=nodes, maxlen=2.6), piece="floor slats")
            if j == 0:
                slat_y.append(y)
    # hold-down battens over every other joist, lashed through the gaps
    every = max(8, int(math.ceil(u * (nj // 2) * ns / 300)))
    for i, x in enumerate(jx):
        if i % 2:
            continue
        m.add(sw.BAMBOO, *_half_culm((x, -0.02, F), (x, Dp - 0.05, F), 0.028, n=6), piece="battens")
        for k, y in enumerate(slat_y[:-1]):
            if k % every == 1:
                yc = (y + slat_y[k + 1]) / 2
                m.add(sw.RATTAN, *_loop((x, yc, F - 0.04), X, Z, 0.05, 0.073, 0.005, 10, 4), piece="lashings")
    # the roof: posts on the deck, wall plates, bamboo rafters and purlins, rows of atap
    yf, yk = 0.1, Dp - 0.1
    zf = F + 2.3
    zk = zf + (yk - yf) * math.tan(_AWAH_PITCH)
    for j in range(u + 1):
        x = min(max(xa + j * L, xa + 0.08), xb - 0.08)
        for y, z in ((yf, zf), (yk, zk)):
            m.add(sw.BELIAN, *_rod((x, y, F), (x, y, z - 0.12), 0.07, 14), piece="roof posts")
    for y, z in ((yf, zf), (yk, zk)):
        m.add(sw.BELIAN, *_bar((xa - AWAH_EAVE + 0.02, y, z - 0.06), (xb + AWAH_EAVE - 0.02, y, z - 0.06), 0.1, 0.12,
                               chamfer=0.012), piece="wall plates")
    cp, sp_ = math.cos(_AWAH_PITCH), math.sin(_AWAH_PITCH)
    slope = np.array([0.0, cp, sp_])
    nrm = np.array([0.0, -sp_, cp])
    r_r, r_p = 0.04, 0.025
    base = np.array([0.0, yf, zf]) + r_r * nrm  # a rafter's axis over the front plate
    s_lo, s_hi = (-0.6 - yf) / cp, (Dp - 0.06 - yf) / cp
    span = W + 2 * AWAH_EAVE - 0.1
    nr = int(span / 0.6) + 1
    rx = [xa - AWAH_EAVE + 0.05 + i * span / (nr - 1) for i in range(nr)]
    for x in rx:
        m.add(sw.BAMBOO, *_culm(base + s_lo * slope + x * X, base + s_hi * slope + x * X, r_r, gap=1.1 / q, n=nseg),
              piece="rafters")
    npur = int((s_hi - s_lo) / 0.4) + 1  # battens about two rows of atap apart
    seg = max(1, int(math.ceil((W + 2 * AWAH_EAVE) / 8.0)))  # culms up to 8 m long
    for k in range(npur):
        s = s_lo + 0.08 + k * (s_hi - s_lo - 0.12) / (npur - 1)
        c = base + s * slope + (r_r + r_p) * nrm
        for j in range(seg):
            xs0 = xa - AWAH_EAVE + j * (W + 2 * AWAH_EAVE) / seg
            xs1 = xs0 + (W + 2 * AWAH_EAVE) / seg
            m.add(sw.BAMBOO, *_culm(c + xs0 * X, c + xs1 * X, r_p, gap=3.0 / q, n=nseg,
                                    offset=0.1 + 0.07 * (k % 4)), piece="purlins")
        if k % 2 == 0:
            for x in rx[::max(3, int(round(3 / q ** 0.5)))]:
                m.add(sw.RATTAN, *_loop(c + x * X - (r_p + 0.5 * r_r) * nrm, slope, nrm, 0.05, 0.085, 0.005, 8, 4),
                      piece="lashings")
    e0 = base + s_lo * slope + (r_r + 2 * r_p) * nrm
    e1 = base + s_hi * slope + (r_r + 2 * r_p) * nrm
    _thatch_rows(m, xa - AWAH_EAVE, xb + AWAH_EAVE, (e0[1], e0[2]), (e1[1], e1[2]), rng, row=0.28,
                 tooth=0.15, jag=0.06, teeth=2500)
    # benches along the front edge, one to a unit: bamboo legs, cross pieces, rails and a seat of culms
    for j in range(u):
        cx = xa + (j + 0.5) * L
        bl = 0.62 * L
        zs = F + 0.42
        for sx in (-1, 1):
            xl = cx + sx * bl / 2 * 0.92
            for y in (0.22, 0.52):
                m.add(sw.BAMBOO, *_culm((xl, y, F), (xl, y, zs - 0.03), 0.03, nodes=1, n=nseg), piece="benches")
            m.add(sw.BAMBOO, *_culm((xl, 0.17, zs - 0.06), (xl, 0.57, zs - 0.06), 0.025, nodes=0, n=10),
                  piece="benches")
        for y in (0.22, 0.52):
            m.add(sw.BAMBOO, *_culm((cx - bl / 2, y, zs - 0.12), (cx + bl / 2, y, zs - 0.12), 0.022, gap=0.9 / q,
                                    n=10), piece="benches")
        for i in range(5):
            y = 0.2 + i * 0.085
            m.add(sw.BAMBOO, *_culm((cx - bl / 2 - 0.05, y, zs - 0.035), (cx + bl / 2 + 0.05, y, zs - 0.035), 0.035,
                                    gap=0.6 / q, offset=0.1 + 0.05 * i, n=nseg), piece="benches")
    # a notched log up to the floor at one end
    _notched_log(m, (xa + 0.6, -0.55 * F - 0.1, 0.06), (xa + 0.6, 0.15, F - 0.02), 0.2, 0.26)


# =========================================================================== the bamboo trestle bridge
# Ref: Kampung Benuk (Bidayuh) bamboo bridge of "two criss-crossing rows of large bamboo poles stuck into the ground
# to form a 'V'" (MAA Cambridge photo caption); trestles every 2.5-3.5 m, a deck of 2-4 bundled poles in each
# crotch, sloping bamboo handrails tied to the trestle tops (Annah Rais, Bengoh, Padawan).
TRESTLE_DECK_OVER = 0.6  # m the deck runs on past the end trestles onto the banks


def trestle_count(span: float, spacing: float) -> int:
    return int(round(span / spacing)) + 1


@_batched
def _trestle_bridge(m, v):
    S, w, h, sp = v["span"], v["width"], v["height"], v["spacing"]
    n = trestle_count(S, sp)
    xs = np.linspace(-S / 2, S / 2, n)
    nb = max(2, int(round(w / 0.15)))
    rc = w / (2 * nb * NODE_BULGE)
    rp, rl = 0.055, 0.04  # a trestle pole, a ledger
    c = min(0.75, h - 0.3)  # how far under the deck the poles cross
    k = max(0.45, (w / 2 + rp + 0.02) / (c + rc * NODE_BULGE))  # the poles' lean (across per up)
    z_top, z_c = h + 0.95, h - c
    lean = math.atan(k)
    for x in xs:
        for sgn, dx in ((1.0, -rp * 1.05), (-1.0, rp * 1.05)):
            z0 = rp * math.sin(lean)
            p0 = np.array([x + dx, sgn * k * (z0 - z_c), z0])
            p1 = np.array([x + dx, sgn * k * (z_top - z_c), z_top])
            m.add(sw.BAMBOO, *_culm(p0, p1, rp, gap=0.38, n=12), piece="trestles")
            d = _unit(p1 - p0)
            m.add(sw.RATTAN, *_torus((x + dx, 0.0, z_c), d, rp + 0.006, 0.006, 12, 4), piece="lashings")
            for zz in (h - rl, h + 0.9):
                _lash(m, (x + dx, sgn * k * (zz - z_c), zz), d, rp, turns=2)
        half = k * (c - rl) + 0.14
        m.add(sw.BAMBOO, *_culm((x - 2.2 * rp - rl, -half, h - rl), (x - 2.2 * rp - rl, half, h - rl), rl, nodes=2,
                                n=10), piece="ledgers")
        m.add(sw.RATTAN, *_loop((x - 1.1 * rp, 0.0, z_c), Y, Z, 0.07, 0.03, 0.006, 12, 4), piece="lashings")
    # the deck: bundled culms in the crotches, each two bays long, staggered so the joints don't line up
    x0, x1 = -S / 2 - TRESTLE_DECK_OVER, S / 2 + TRESTLE_DECK_OVER
    zd = h + rc * NODE_BULGE
    for i in range(nb):
        y = -w / 2 + rc * NODE_BULGE * (2 * i + 1)
        cuts = [x0] + [float(xs[j]) for j in range(1 + i % 2, n - 1, 2)] + [x1]
        for a, b in zip(cuts[:-1], cuts[1:]):
            m.add(sw.BAMBOO, *_culm((a + (0.01 if a > x0 else 0), y, zd), (b - (0.01 if b < x1 else 0), y, zd), rc,
                                    gap=0.4, offset=0.15 + 0.07 * i, n=12), piece="deck")
    nt = max(2, int((x1 - x0) / 0.9))
    for i in range(nt):
        x = x0 + (i + 0.5) * (x1 - x0) / nt
        m.add(sw.RATTAN, *_loop((x, 0.0, zd), Y, Z, w / 2 + 0.008, rc * NODE_BULGE + 0.008, 0.005, 14, 4),
              piece="lashings")
    # handrails: culms tied along the trestle tops, each over two bays
    yr = k * (h + 0.9 - z_c) + rp + 0.035
    for sgn in (-1.0, 1.0):
        cuts = [-S / 2 - 0.3] + [float(xs[j]) for j in range(2, n - 1, 2)] + [S / 2 + 0.3]
        for a, b in zip(cuts[:-1], cuts[1:]):
            m.add(sw.BAMBOO, *_culm((max(a - 0.15, x0), sgn * yr, h + 0.9), (min(b + 0.15, x1), sgn * yr, h + 0.9),
                                    0.035, gap=0.4, n=10), piece="handrails")


# =========================================================================== the raised bamboo walkway
# Ref: Annah Rais and Kampung Benuk bamboo walkways (loupiote.com photo series; Sarawak Cultural Village): split
# bamboo slats 8-10 cm lashed across round bamboo joists, on forked hardwood posts every 1.5-2 m, a bamboo handrail
# at 0.9 m on one or both sides.
_SLAT_PITCH = 0.105  # m: an 8.5 cm slat and its 2 cm gap


def walkway_slats(length: float) -> int:
    return max(1, int(round(length / _SLAT_PITCH)))


@_batched
def _walkway(m, v):
    L, w, h, sp, rails = v["length"], v["width"], v["height"], v["spacing"], int(v["rails"])
    rng = np.random.default_rng(5)
    npos = math.ceil(L / sp) + 1
    xs = np.linspace(-L / 2 + 0.08, L / 2 - 0.08, npos)
    q = min(1.0, math.sqrt(20.0 / L))
    t_s, r_j, r_cb = 0.018, 0.04, 0.05
    z_jt = h - t_s  # the joists' top
    z_cb = z_jt - 2 * r_j - r_cb  # the cross beams' axis
    half = w / 2 + 0.14
    yp = w / 2 - 0.06
    for x in xs:
        for y in (-yp, yp):
            zf = z_cb - 0.3 * r_cb
            m.add(sw.BELIAN, *ds._moved(ds.frustum(0.065, 0.055, 0.0, zf, 12), x, y), piece="posts")
            for s in (-1.0, 1.0):  # the fork's two prongs cradle the cross beam
                m.add(sw.BELIAN, *_rod((x + s * 0.012, y, zf - 0.04), (x + s * (r_cb + 0.04), y, z_cb + 0.6 * r_cb),
                                       0.03, 12),
                      piece="post forks")
        m.add(sw.BELIAN, *_rod((x, -half, z_cb), (x, half, z_cb), r_cb, 12), piece="cross beams")
    nj = 3 if w < 1.2 else 4
    jy = np.linspace(-w / 2 + 0.08, w / 2 - 0.08, nj)
    seg = max(1, int(math.ceil(L / 6.0)))
    cuts = np.linspace(-L / 2, L / 2, seg + 1)
    for y in jy:
        for a, b in zip(cuts[:-1], cuts[1:]):
            m.add(sw.BAMBOO, *_culm((a, y, z_jt - r_j), (b, y, z_jt - r_j), r_j, gap=0.4 / q, n=10), piece="joists")
        for x in xs:
            m.add(sw.RATTAN, *_loop((x, y, z_cb + r_cb * 0.2), X, Z, 0.05, r_j + r_cb + 0.01, 0.005, 10, 4),
                  piece="lashings")
    n = walkway_slats(L)
    pw = L / n
    nodes = 2 if L * w < 40 else 0
    for i in range(n):
        x = -L / 2 + (i + 0.5) * pw
        y0, y1 = -w / 2 + rng.uniform(0, 0.008), w / 2 - rng.uniform(0, 0.008)
        m.add(sw.BAMBOO, *_slat((x, y0, h), (x, y1, h), pw - 0.02, t_s, nodes=nodes), piece="slats")
        if i % 2 == 0:
            for y in (jy[0], jy[-1]):
                m.add(sw.RATTAN, *_loop((x + pw / 2, y, z_jt - r_j + 0.01), Y, Z, 0.02, r_j + 0.03, 0.004, 8, 4),
                      piece="lashings")
    if rails:
        r_r = 0.035
        for sgn in ((1.0,) if rails == 1 else (1.0, -1.0)):
            yr = sgn * (w / 2 + 0.08)
            for x in xs:
                m.add(sw.BAMBOO, *_culm((x + 0.06, yr, z_cb - 0.15), (x + 0.06, yr, h + 0.88), 0.032, gap=0.4, n=10),
                      piece="handrail")
                for zz in (z_cb, h + 0.45, h + 0.82):
                    _lash(m, (x + 0.06, yr, zz), Z, 0.032, turns=2)
            for zz, rr in ((h + 0.9 - r_r * NODE_BULGE, r_r), (h + 0.45, 0.025)):
                for a, b in zip(cuts[:-1], cuts[1:]):
                    m.add(sw.BAMBOO, *_culm((a, yr + sgn * 0.06, zz), (b, yr + sgn * 0.06, zz), rr, gap=0.42 / q,
                                            n=10), piece="handrail")


# =========================================================================== the bamboo water pipe
# Ref: Bidayuh hill villages (Bengoh, Padawan; Kampung Danu's gravity supply, Dayak Daily): culms of 10-15 cm with
# the nodes knocked out, joined end to end (each joint in a short wider sleeve, lashed), on crossed sticks 0.5-1.5 m
# high, running down a hillside to a split-bamboo spout over a bathing place: the ground falls, the sticks stay short.
PIPE_UP = 1.0  # m: the pipe's axis over the ground all the way down


def pipe_heights(v) -> tuple:
    """(high, low): the pipe's axis at its start and at its spout end."""
    return PIPE_UP + v["drop"], PIPE_UP


def pipe_supports(length: float, spacing: float) -> int:
    return int(math.ceil(length / spacing))


def pipe_culms(length: float) -> int:
    return int(math.ceil(length / 5.0))


@_batched
def _water_pipe(m, v):
    L, d, sp = v["length"], v["diameter"], v["spacing"]
    r = d / 2
    rng = np.random.default_rng(3)
    z_hi, z_lo = pipe_heights(v)

    def at(x):
        return np.array([x, 0.0, z_hi + (z_lo - z_hi) * (x + L / 2) / L])

    def ground(x):  # the bank falling from the drop at the start to the ground at the spout
        return max(0.0, float(at(min(max(x, -L / 2), L / 2))[2]) - PIPE_UP)

    # the bank: earth falling to the bathing place, cut into short lengths, its top a little uneven
    xb = np.concatenate([[-L / 2 - 1.2], np.arange(-L / 2, L / 2, 0.75), [L / 2]])
    tops = [ground(x) + (rng.uniform(-0.04, 0.03) if 0 < i < len(xb) - 1 else 0.0) for i, x in enumerate(xb)]
    if v["drop"] > 0.02:
        cuts_b = np.arange(0, len(xb), 2)
        if cuts_b[-1] != len(xb) - 1:
            cuts_b = np.append(cuts_b, len(xb) - 1)
        for i0, i1 in zip(cuts_b[:-1], cuts_b[1:]):
            top = [(xb[i], tops[i]) for i in range(i0, i1 + 1)]
            poly = Polygon([(xb[i0], 0.0), (xb[i1], 0.0)] + top[::-1])
            if poly.area < 1e-4:
                continue
            m.add(EARTH, *ds.extrude(poly.buffer(0), X, Z, -0.9, 0.9), piece="bank")

    nc = pipe_culms(L)
    cuts = np.linspace(-L / 2, L / 2, nc + 1)
    da = _unit(at(1.0) - at(0.0))
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        m.add(sw.BAMBOO, *_culm(at(a + (0.004 if i else 0)), at(b - (0.004 if i < nc - 1 else 0)), r, gap=0.4,
                                offset=0.2 + 0.05 * i, n=16), piece="pipe")
    for b in cuts[1:-1]:  # a sleeve over each joint, lashed both sides
        m.add(sw.BAMBOO, *_rod(at(b) - 0.11 * da, at(b) + 0.11 * da, r * 1.28, 16), piece="joints")
        for s in (-1, 1):
            _lash(m, at(b) + s * 0.09 * da, da, r * 1.28, turns=3)
    ns = pipe_supports(L, sp)
    for j in range(ns):
        x = -L / 2 + (j + 0.5) * L / ns
        zp = at(x)[2]
        zg = ground(x)
        z_x = zp - min(0.35, 0.6 * (zp - zg))  # the sticks cross under the pipe, which lies in the V over the crossing
        k = (r * 1.12 + 0.03) / (zp - z_x)  # their lean (across per up)
        for sgn, dx in ((1.0, -0.03), (-1.0, 0.03)):
            lean = math.atan(k)
            z0 = zg + 0.025 * math.sin(lean) - 0.06  # pushed a little into the bank
            p0 = np.array([x + dx, sgn * k * (z0 - z_x), z0])
            p1 = np.array([x + dx, sgn * k * (zp + 0.22 - z_x), zp + 0.22])
            m.add(sw.BARK, *_rod(p0, p1, 0.025, 12), piece="supports")
            _lash(m, (x + dx, 0.0, z_x), _unit(p1 - p0), 0.025, turns=2)
        m.add(sw.RATTAN, *_loop(at(x) - (0, 0, 0.3 * r), Y, Z, r + 0.05, r * 0.9 + 0.02, 0.005, 12, 4),
              piece="lashings")
    # the spout: a split culm under the pipe's end on its own crossed prop, pouring onto a flat stone
    e = at(L / 2)
    s0 = e + np.array([-0.08, 0.0, -r * 0.7])
    s1 = s0 + np.array([0.72, 0.0, -0.08])
    m.add(sw.BAMBOO, *_half_culm(s0, s1, r * 1.1, up=-Z, n=8), piece="spout")
    for sgn in (-1.0, 1.0):
        m.add(sw.BARK, *_rod((e[0] + 0.45, sgn * 0.15, 0.01), (e[0] + 0.45, -sgn * 0.05, s1[2] + 0.04), 0.022, 12),
              piece="spout prop")
    m.add(sw.RATTAN, *_loop((e[0] + 0.45, 0.0, s1[2] + 0.02), Y, Z, r * 1.2 + 0.02, r * 0.9, 0.005, 12, 4),
          piece="lashings")
    fall = s1 + np.array([0.01, 0.0, -0.01])
    m.add(WATER, *_sweep([fall, fall + (0.06, 0, -0.25), (fall[0] + 0.1, 0.0, 0.12)], _circle2(r * 0.35, 10),
                         [1.0, 0.8, 1.2]), piece="water")
    m.add(sw.GRANITE, *ds._ellipsoid(fall[0] + 0.1, 0.0, 0.04, 0.45, 0.38, 0.09, 16, 6), piece="bathing stone")
    for k in range(9):
        a = 2 * math.pi * k / 9
        m.add(sw.GRANITE, *ds._ellipsoid(fall[0] + 0.1 + 0.62 * math.cos(a), 0.56 * math.sin(a), 0.02,
                                         rng.uniform(0.08, 0.13), rng.uniform(0.07, 0.1), 0.07, 10, 5),
              piece="bathing stone")
    # a screen of split bamboo round three sides of the bathing place, on bamboo posts with rails
    fx, hb = fall[0] + 0.1, 1.6
    sides = (((fx - 0.9, -1.0), (fx + 1.0, -1.0)), ((fx + 1.0, -1.0), (fx + 1.0, 1.0)), ((fx + 1.0, 1.0), (fx - 0.9, 1.0)))
    for (ax, ay), (bx, by) in sides:
        a, b = np.array([ax, ay, 0.0]), np.array([bx, by, 0.0])
        along = _unit(b - a)
        out = np.cross(along, Z)
        m.add(sw.BAMBOO, *_culm(a, a + (0, 0, hb + 0.1), 0.035, nodes=3, n=10), piece="screen posts")
        for zz in (0.35, hb - 0.15):
            m.add(sw.BAMBOO, *_culm(a + zz * Z - 0.04 * out, b + zz * Z - 0.04 * out, 0.022, nodes=3, n=8),
                  piece="screen posts")
        L_ = float(np.linalg.norm(b - a))
        ns_ = int(L_ / 0.065)
        for i in range(ns_):
            c = a + (i + 0.5) * L_ / ns_ * along
            top = hb - 0.04 * (i % 3 == 1) + rng.uniform(-0.02, 0.02)
            m.add(sw.BAMBOO, *_slat(c + 0.12 * Z, c + top * Z, 0.055, 0.012, up=-out), piece="screen")
        for i in range(0, ns_, 4):
            for zz in (0.35, hb - 0.15):
                c = a + (i + 0.5) * L_ / ns_ * along + zz * Z - 0.02 * out
                m.add(sw.RATTAN, *_loop(c, out, Z, 0.045, 0.03, 0.004, 8, 4), piece="lashings")
    m.add(sw.BAMBOO, *_culm((fx + 1.0, -1.0, 0.0), (fx + 1.0, -1.0, hb + 0.1), 0.035, nodes=3, n=10),
          piece="screen posts")
    m.add(sw.BAMBOO, *_culm((fx + 1.0, 1.0, 0.0), (fx + 1.0, 1.0, hb + 0.1), 0.035, nodes=3, n=10),
          piece="screen posts")


# =========================================================================== the baruk hearth and seats
# Ref: the Bidayuh baruk (head house) is round, raised on hardwood posts with a bamboo or wood floor and a thatched
# roof (Sarawak Cultural Village; Annah Rais headhouse, Lonely Planet; Yunitha & Guntur 2020, "Baruk ... its space
# related to structure", Atlantis Press: a ring of posts carrying the wall plate and the roof's tie beams); a
# fireplace in its middle (cooking at Gawai and rituals), a raised platform running round its many-sided wall, a
# bamboo rack over the fire for smoking and drying, firewood kept under the platform.
BARUK_SEAT = 0.4  # m: the platform's top over the floor
BARUK_PLATE = 2.85  # m: the wall plate's underside (the wall posts' tops)


def _slab(poly: Polygon, z0: float, z1: float, c: float):
    """(V, F): a convex plank of outline *poly* from z0 to z1, its top edges chamfered by *c* (closed, outwards)."""
    P = np.asarray(orient(poly, 1.0).exterior.coords)[:-1]
    k = len(P)
    # the top's outline: each edge moved in by c, corners where the moved edges meet
    d = np.roll(P, -1, axis=0) - P
    nrm = np.column_stack([-d[:, 1], d[:, 0]]) / np.linalg.norm(d, axis=1)[:, None]  # inwards (counter-clockwise)
    Q = []
    for i in range(k):
        p0, n0, d0 = P[i - 1] + c * nrm[i - 1], nrm[i - 1], d[i - 1]
        p1, d1 = P[i] + c * nrm[i], d[i]
        A = np.array([d0, -d1]).T
        t = np.linalg.solve(A, p1 - p0)[0]
        Q.append(p0 + t * d0)
    Q = np.asarray(Q)
    V = np.vstack([np.column_stack([P, np.full(k, z0)]), np.column_stack([P, np.full(k, z1 - c)]),
                   np.column_stack([Q, np.full(k, z1)])])
    i = np.arange(k)
    j = (i + 1) % k
    F = []
    for a, b in ((0, k), (k, 2 * k)):
        F += [np.column_stack([a + i, a + j, b + j]), np.column_stack([a + i, b + j, b + i])]
    F += [np.column_stack([np.zeros(k - 2, int), np.arange(2, k), np.arange(1, k - 1)]),
          np.column_stack([np.full(k - 2, 2 * k), 2 * k + np.arange(1, k - 1), 2 * k + np.arange(2, k)])]
    return _outwards(V, np.vstack(F))


@_batched
def _baruk(m, v):
    Dm, n, hs, dp = v["diameter"], int(v["sides"]), v["hearth"], v["depth"]
    R = Dm / 2
    A = R * math.cos(math.pi / n)
    tan = math.tan(math.pi / n)
    a_in = A - dp
    a_out = A - 0.26  # the outer ring beam, just inside the wall posts
    rng = np.random.default_rng(9)
    t_p, gap = 0.03, 0.012
    npl = max(3, int(round(dp / 0.2)))
    w_p = dp / npl
    zb = BARUK_SEAT - t_p
    zw = BARUK_PLATE
    for k in range(n):
        ang = (k + 0.5) * 2 * math.pi / n - math.pi / 2
        R2 = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])

        def put(colour, VF, piece):
            m.add(colour, VF[0] @ R2.T, VF[1], piece=piece)

        def trap(a0, a1, g=0.0):  # a band of this side between apothems a0 and a1, mitred at the corners
            return Polygon([(-a0 * tan + g, a0), (a0 * tan - g, a0), (a1 * tan - g, a1), (-a1 * tan + g, a1)])

        # in the side's own axes: x along the wall, y out towards it
        for i in range(npl):  # the seat planks, gaps between them, their top edges chamfered
            a0 = a_in + i * w_p + (gap / 2 if i else 0)
            a1 = a_in + (i + 1) * w_p - (gap / 2 if i < npl - 1 else 0)
            put(sw.BELIAN, _slab(trap(a0, a1, gap * 0.7), zb, BARUK_SEAT, 0.006), "planks")
        for a in (a_in + 0.06, a_out):  # inner and outer ring beams
            put(sw.BELIAN, ds.prism(trap(a - 0.06, a + 0.06), zb - 0.14, zb), "bearers")
        for f in (-0.5, 0.0, 0.5):  # joists from the inner beam out to the wall
            p0 = np.array([f * (a_in + 0.12) * tan * 1.6, a_in + 0.12, zb - 0.06])
            p1 = np.array([f * (A - 0.12) * tan * 1.6, A - 0.12, zb - 0.06])
            put(sw.BELIAN, _bar(p0, p1, 0.08, 0.12, chamfer=0.01), "bearers")
        for f in (-0.55, 0.55):  # legs: two under the inner ring beam, one under the outer
            put(sw.BELIAN, ds._moved(ds.frustum(0.065, 0.06, 0.0, zb - 0.14, 12), f * a_in * tan, a_in + 0.06), "legs")
        put(sw.BELIAN, ds._moved(ds.frustum(0.065, 0.06, 0.0, zb - 0.14, 12), 0.0, a_out), "legs")
        # the front edge board, pegged into the inner ring beam
        put(sw.BELIAN, _slab(trap(a_in - 0.04, a_in), 0.1, BARUK_SEAT - 0.005, 0.005), "edge boards")
        half = (a_in - 0.04) * tan
        for f in (-0.6, 0.0, 0.6):
            put(TIMBER, _rod((f * half, a_in - 0.05, zb - 0.07), (f * half, a_in + 0.05, zb - 0.07), 0.014, 12), "pegs")
        # wall posts at this side's corner (its left end) and middle, the wall plate along the side on them
        c0 = np.array([-(R - 0.1) * math.sin(math.pi / n), (R - 0.1) * math.cos(math.pi / n)])
        c1 = c0 * (-1, 1)
        for x, y in (c0, (0.0, A - 0.1)):
            put(sw.BELIAN, ds._moved(sw.lathe([(0, 0), (0.1, 0), (0.095, 0.15), (0.09, 0.3), (0.09, zw), (0, zw)],
                                              16), x, y), "wall posts")
        put(sw.BELIAN, _bar((*c0, zw + 0.075), (*c1, zw + 0.075), 0.14, 0.15, chamfer=0.012), "wall plate")
        if k % 2 == 0:  # woven rattan mats on every other side: a border, weft strips, warp strips over and under
            mw, md = min(1.2, a_in * tan * 1.4), min(0.9, dp - 0.2)
            y0, y1 = A - 0.35 - md, A - 0.35
            z = BARUK_SEAT
            put(sw.RATTAN, ds.block(-mw / 2, y0, z, mw / 2, y0 + 0.03, z + 0.008), "mats")
            put(sw.RATTAN, ds.block(-mw / 2, y1 - 0.03, z, mw / 2, y1, z + 0.008), "mats")
            nwf = int((md - 0.06) / 0.055)
            for i in range(nwf):
                y = y0 + 0.03 + (i + 0.5) * (md - 0.06) / nwf
                put(sw.RATTAN, ds.block(-mw / 2, y - 0.022, z, mw / 2, y + 0.022, z + 0.005 + 0.002 * (i % 2)), "mats")
            for i in range(int(mw / 0.12)):
                x = -mw / 2 + (i + 0.5) * mw / int(mw / 0.12)
                put(sw.RATTAN, ds.block(x - 0.02, y0, z + 0.004, x + 0.02, y1, z + 0.009), "mats")
        elif k % 4 == 1:  # firewood stacked under the platform, between its legs
            for row in range(3):
                for i in range(5 - row):
                    x = (i - (4 - row) / 2) * 0.1 + rng.uniform(-0.01, 0.01)
                    zz = 0.045 + row * 0.08
                    L = min(1.1, 0.9 * a_in * tan * 1.6)
                    put(sw.BARK, _rod((x - 0.02, a_in + 0.35, zz), (x + 0.02, a_in + 0.35 + L, zz),
                                      0.04 + 0.006 * ((i + row) % 2), 12), "firewood")
        if k % 4 == 3:  # a tray rack of split bamboo under the platform: two rails, slats across them
            for x in (-0.6, 0.6):
                put(sw.BAMBOO, _culm((x, a_out - 1.0, 0.22), (x, a_out - 0.15, 0.22), 0.022, nodes=2, n=12), "rack")
                for y in (a_out - 0.95, a_out - 0.2):
                    put(sw.BAMBOO, _culm((x, y, 0.0), (x, y, 0.2), 0.02, nodes=0, n=12), "rack")
            for i in range(9):
                y = a_out - 0.95 + i * 0.75 / 8
                put(sw.BAMBOO, _slat((-0.66, y, 0.262), (0.66, y, 0.262), 0.06, 0.012), "rack")
    # the bamboo floor round the hearth: split-bamboo slats inside the platform's edge, with gaps, round the hearth
    inner = Polygon([((a_in - 0.04) / math.cos(math.pi / n) * math.cos(-math.pi / 2 + k * 2 * math.pi / n),
                      (a_in - 0.04) / math.cos(math.pi / n) * math.sin(-math.pi / 2 + k * 2 * math.pi / n))
                     for k in range(n)])
    floor = inner.difference(box(-hs / 2, -hs / 2, hs / 2, hs / 2))
    ns = int(2 * a_in / 0.095)
    for i in range(ns):
        y = -a_in + (i + 0.5) * 2 * a_in / ns
        line = LineString([(-R, y), (R, y)]).intersection(floor)
        for seg in getattr(line, "geoms", [line]):
            if seg.is_empty or seg.length < 0.1:
                continue
            (xa, _), (xb, _) = list(seg.coords)[0], list(seg.coords)[-1]
            xa, xb = sorted((xa, xb))
            cuts = np.linspace(xa, xb, int(math.ceil((xb - xa) / 1.4)) + 1)
            for a, b in zip(cuts[:-1], cuts[1:]):
                m.add(sw.BAMBOO, *_slat((a + 0.005, y, 0.0), (b - 0.005, y, 0.0), 0.08, 0.016, nodes=1),
                      piece="bamboo floor")
    # the hearth: a belian box filled with earth, three stones under a pot, firewood and ash
    hh, t = 0.3, 0.06
    a = hs / 2
    for (x0, y0, x1, y1) in ((-a, -a, a, -a + t), (-a, a - t, a, a), (-a, -a + t, -a + t, a - t),
                             (a - t, -a + t, a, a - t)):
        m.add(sw.BELIAN, *ds.block(x0, y0, 0.0, x1, y1, hh), piece="hearth")
    for (x0, y0, x1, y1) in ((-a, -a, a, -a + t + 0.02), (-a, a - t - 0.02, a, a)):
        m.add(sw.BELIAN, *ds.block(x0, y0, hh, x1, y1, hh + 0.03), piece="hearth")
    m.add(EARTH, *ds.block(-a + t, -a + t, 0.0, a - t, a - t, hh - 0.04), piece="earth")
    for k in range(3):
        ang = math.pi / 2 + k * 2 * math.pi / 3
        m.add(sw.GRANITE, *ds._ellipsoid(0.17 * math.cos(ang), 0.17 * math.sin(ang), hh + 0.04, 0.08, 0.07, 0.1,
                                         12, 6), piece="hearth stones")
    m.add(sw.CAST_IRON, *sw.lathe([(0, hh + 0.14), (0.1, hh + 0.14), (0.17, hh + 0.22), (0.18, hh + 0.3),
                                   (0.15, hh + 0.36), (0.16, hh + 0.38), (0, hh + 0.38)], 20), piece="pot")
    for k in range(5):
        ang = k * 2 * math.pi / 5 + 0.3
        p0 = np.array([0.08 * math.cos(ang), 0.08 * math.sin(ang), hh + 0.03])
        p1 = np.array([0.7 * a * math.cos(ang), 0.7 * a * math.sin(ang), hh + 0.01])
        m.add(sw.BARK, *_rod(p0, p1, 0.03 + 0.008 * (k % 2), 12), piece="firewood")
    m.add(ASH, *ds._ellipsoid(0.0, 0.0, hh - 0.04, 0.2, 0.2, 0.05, 12, 5), piece="ashes")
    # the tie beam across the room (along x), resting on the wall plate over a wall post at each end: the corner
    # post at +x, and the post opposite (a corner with an even number of sides, a side's middle with odd)
    x_far = (R - 0.1) if n % 2 == 0 else (A - 0.1)
    zt = zw + 0.15
    m.add(sw.BELIAN, *_bar((R - 0.1 + 0.12, 0.0, zt + 0.08), (-x_far - 0.12, 0.0, zt + 0.08), 0.14, 0.16,
                           up=Z, chamfer=0.015), piece="tie beam")
    # the smoke rack hung over the fire from the tie beam
    zr, ra = 1.75, 0.45 * hs
    for s in (-1, 1):
        m.add(sw.BAMBOO, *_culm((-ra, s * ra, zr), (ra, s * ra, zr), 0.025, nodes=2, n=12), piece="smoke rack")
        m.add(sw.BAMBOO, *_culm((s * ra, -ra - 0.03, zr + 0.05), (s * ra, ra + 0.03, zr + 0.05), 0.025, nodes=2, n=12),
              piece="smoke rack")
    nsl = max(5, int(2 * ra / 0.07))
    for i in range(nsl):
        x = -ra + 0.03 + i * (2 * ra - 0.06) / (nsl - 1)
        m.add(sw.BAMBOO, *_slat((x, -ra + 0.02, zr + 0.087), (x, ra - 0.02, zr + 0.087), 0.045, 0.012),
              piece="smoke rack")
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.add(sw.RATTAN, *_rod((sx * ra, sy * ra, zr + 0.06), (sx * ra * 0.6, sy * 0.05, zt), 0.007, 8),
                  piece="hangers")
        m.add(sw.RATTAN, *_loop((sx * ra * 0.6, 0.0, zt + 0.08), Y, Z, 0.11, 0.11, 0.008, 12, 4), piece="hangers")
    for i in range(4):  # firewood drying on the rack
        y = -ra + 0.15 + i * (2 * ra - 0.3) / 3
        m.add(sw.BARK, *_rod((-ra * 0.8, y, zr + 0.12), (ra * 0.8, y + rng.uniform(-0.05, 0.05), zr + 0.12), 0.03, 12),
              piece="firewood")


# =========================================================================== the halved-bamboo roof
# Ref: halved bamboo laid like Spanish tiles: one row with its hollow up (a channel), the next over the joint with
# its hollow down (a cap), from ridge to eave, the nodes knocked out; best at 40 degrees on rafters no more than
# 60 cm apart (ArchDaily "Roofing systems for bamboo buildings"; naturalbuildingblog; greenhomebuilding Q&A). Farm
# huts (dangau) round the Bidayuh villages of Padawan and Bau.
def roof_columns(length: float, culm: float) -> int:
    return max(2, int(round(length / culm)))


def _roof_layers(v) -> tuple:
    """(rafter r, purlin r, channel r, channel thickness, inset): the sizes of the roof's layers, and how far in from
    the roof's edge its slope starts so that the eave ends of the layers (which stand off the rafters' underside
    square to the slope) reach just to the edge."""
    p = math.radians(v["pitch"])
    rc = v["length"] / roof_columns(v["length"], v["culm"]) / 2 * 0.98
    tc = max(0.006, 0.12 * rc)
    r_r, r_p = 0.045, 0.03
    top = r_r + 2 * r_p + max(tc + 0.002 + 1.07 * rc, 2 * rc + 0.03 + 0.035 * NODE_BULGE)
    return r_r, r_p, rc, tc, math.sin(p) * top


def roof_run(v) -> float:
    """The level run of one slope: from where it starts at the eave in to the ridge (gable) or the far side."""
    return (v["width"] / 2 if int(v["style"]) == 0 else v["width"]) - _roof_layers(v)[4]


@_batched
def _half_roof(m, v):
    L, W, p, d, style = v["length"], v["width"], math.radians(v["pitch"]), v["culm"], int(v["style"])
    c = _Collect()
    n = roof_columns(L, d)
    pc = L / n
    r_r, r_p, rc, tc, d_in = _roof_layers(v)
    over = 0.35  # the eave's overhang past the wall plate
    slopes = (1.0, -1.0) if style == 0 else (1.0,)
    sl_len = roof_run(v) / math.cos(p)
    cap_budget = 24_000 / max(1, len(slopes) * (n - 1))
    cap_nodes = int(max(0, min(sl_len / 0.4, (cap_budget - 80) / 108)))
    for side in slopes:
        dirn = np.array([0.0, side * math.cos(p), math.sin(p)])  # up the slope from the eave at y = -side*W/2
        nrm = np.array([0.0, -side * math.sin(p), math.cos(p)])
        o = np.array([0.0, -side * (W / 2 - d_in), 0.0])
        nra = max(2, int(round(L / 0.9)) + 1)
        rafter_x = [-L / 2 + 0.08 + i * (L - 0.16) / (nra - 1) for i in range(nra)]
        base = o + r_r * nrm  # the rafters' axis line
        for s_pl in (over,) if style == 0 else (over, sl_len - over):
            plate = o + s_pl * dirn - 0.05 * Z
            c.add(sw.BELIAN, *_bar(plate - L / 2 * X, plate + L / 2 * X, 0.1, 0.1, chamfer=0.01), piece="wall plates")
        for x in rafter_x:
            end = sl_len + (0.12 if style == 0 else -0.02)
            c.add(sw.BAMBOO, *_culm(base + x * X + 0.02 * dirn, base + x * X + end * dirn, r_r, gap=0.45, n=12),
                  piece="rafters")
        npur = max(3, int(sl_len / 0.4) + 1)
        seg = max(1, int(math.ceil(L / 6.0)))
        for k in range(npur):
            s_ = 0.08 + k * (sl_len - 0.2) / (npur - 1)
            pc_ = base + s_ * dirn + (r_r + r_p) * nrm
            for j in range(seg):
                c.add(sw.BAMBOO, *_culm(pc_ + (-L / 2 + j * L / seg) * X, pc_ + (-L / 2 + (j + 1) * L / seg) * X,
                                        r_p, gap=0.9, n=12), piece="purlins")
            for x in rafter_x[::1 if L * W < 60 else 2]:
                c.add(sw.RATTAN, *_loop(pc_ + x * X - (r_p + 0.5 * r_r) * nrm, dirn, nrm, 0.05, r_p + r_r + 0.012,
                                        0.005, 8, 4), piece="lashings")
        # the channels (hollow up) and the caps over their joints (hollow down, rims down in the channels)
        z0 = base + (r_r + 2 * r_p) * nrm
        far = sl_len + (0.04 if style == 0 else 0.0)
        for i in range(n):
            a = z0 + (-L / 2 + (i + 0.5) * pc) * X + rc * nrm
            c.add(sw.BAMBOO, *_half_culm(a, a + far * dirn, rc, up=-nrm, thick=tc, n=8), piece="channels")
        for i in range(1, n):
            a = z0 + (-L / 2 + i * pc) * X + (tc + 0.002) * nrm
            pts, sc = [a, a + far * dirn], None
            if cap_nodes:
                ts, sc = [0.0], [1.0]
                for kk in range(cap_nodes):
                    f = (kk + 0.5 + 0.2 * math.sin(3.1 * i + kk)) / cap_nodes
                    ts += [f - 0.012, f, f + 0.012]
                    sc += [1.0, 1.07, 1.0]
                ts.append(1.0)
                sc.append(1.0)
                pts = [a + float(np.clip(t, 0, 1)) * far * dirn for t in ts]
            c.add(sw.BAMBOO, *_half_culm(None, None, rc, up=nrm, thick=tc, n=8, scale=sc, path=pts), piece="caps")
        for x in (-L / 2 + 0.04, L / 2 - 0.04):  # split-culm verges tied along the gable edges
            a = z0 + x * X + (2 * rc + 0.03) * nrm
            c.add(sw.BAMBOO, *_culm(a, a + far * dirn, 0.035, gap=0.45, n=10), piece="verges")
    if style == 0:
        zr = max(V[:, 2].max() for _c, V, _F, piece in c.items if piece == "caps")
        zb = max(V[:, 2].max() for _c, V, _F, piece in c.items if piece == "rafters") - 0.12
        rb = 0.06
        c.add(sw.BAMBOO, *_culm((-L / 2, 0.0, zb - rb), (L / 2, 0.0, zb - rb), rb, gap=0.45, n=12), piece="ridge beam")
        rcap = max(0.1, 2.0 * rc)
        seg = max(1, int(math.ceil(L / 3.0)))
        for j in range(seg):
            x0, x1 = -L / 2 + j * L / seg, -L / 2 + (j + 1) * L / seg
            c.add(sw.BAMBOO, *_half_culm((x0 + (0.0 if j == 0 else -0.06), 0.0, zr - rcap * 0.25),
                                         (x1, 0.0, zr - rcap * 0.25), rcap, up=Z, thick=0.012, n=12), piece="ridge cap")
            for x in np.linspace(x0 + 0.3, x1 - 0.3, max(2, int((x1 - x0) / 0.8))):
                c.add(sw.RATTAN, *_loop((x, 0.0, zr - rcap * 0.1), Y, Z, rcap + 0.008, rcap * 0.75, 0.005, 14, 4),
                      piece="lashings")
    c.into(m, -c.low())


# =========================================================================== the hanging bridge
# Ref: bamboo hanging bridges on the Bengoh / Semban trails, "hangs in mid-air like a suspension bridge" over a river
# 6-7 m down; Kampung Danu's suspension bridge (Dayak Daily): two sagging hand cables (rattan or steel) from A-frame
# towers anchored behind the banks, hangers down to cross beams under a plank or bamboo deck, V side netting.
CABLE_R = 0.022


def hanger_xs(span: float, spacing: float) -> np.ndarray:
    n = max(1, int(round(span / spacing)) - 1)
    return np.array([-span / 2 + (i + 1) * span / (n + 1) for i in range(n)])


def _catenary(span: float, sag: float):
    """z(x) of a cable hung between x = +-span/2 (0 at its ends), *sag* down in the middle."""
    lo, hi = span / 1e3, span * 1e3
    for _ in range(100):
        a = (lo * hi) ** 0.5
        if a * (math.cosh(span / (2 * a)) - 1) > sag:
            lo = a
        else:
            hi = a
    a = (lo * hi) ** 0.5
    k = math.cosh(span / (2 * a))
    return lambda x: a * (np.cosh(np.asarray(x, float) / a) - k)


def _curved_culm(f, x0, x1, y, r, gap=0.45, offset=0.2, n=12, step=0.5):
    """(V, F): a bamboo culm along the curve z = f(x) at *y* from x0 to x1, a node ring swelling it every *gap*
    (one ring each, so a long sagging stringer stays light to draw)."""
    nodes = np.arange(x0 + offset, x1 - 0.05, gap)
    xs = np.linspace(x0, x1, max(2, int(math.ceil((x1 - x0) / step)) + 1))
    xs = np.asarray(sorted(set(xs.tolist()) | set(nodes.tolist())))
    keep = np.concatenate([[True], np.diff(xs) > 0.03])  # no sliver rings next to a node
    xs = xs[keep]
    sc = [NODE_BULGE if np.min(np.abs(nodes - x), initial=1.0) < 1e-9 else 1.0 for x in xs]
    path = np.column_stack([xs, np.full(len(xs), y), f(xs)])
    return _sweep(path, _circle2(r, n), sc)


HAND = 1.0  # m: the hand cables over the deck all the way across


@_batched
def _hanging_bridge(m, v):
    S, w, T, sp = v["span"], v["width"], v["tower"], v["spacing"]
    sag = min(v["sag"], T - 1.5)  # kept short of the ground: the deck sags with the cables, 1 m under them
    z_end = T - 0.04  # the cables over the saddles
    zc = _catenary(S, sag - 0.04)
    yc = w / 2 + 0.22
    xs = hanger_xs(S, sp)
    q = min(1.0, math.sqrt(40.0 / S))
    rng = np.random.default_rng(13)
    rb, rs = 0.04, 0.035  # a cross beam, a stringer

    def z_hand(x):
        return z_end + zc(x)

    def z_deck(x):  # the deck's top, HAND under the hand cables: it sags with them
        return z_hand(x) - HAND

    def z_beam(x):  # the cross beams' axis, under the stringers under the slats
        return z_deck(x) - 0.018 - 2 * rs - rb

    z_land = z_end - HAND  # the deck's ends, at the towers
    # the towers: an A-frame at each end, legs leaning in to the cables' saddles, braced below the deck
    for sx in (-1.0, 1.0):
        x = sx * S / 2
        for sy in (-1.0, 1.0):
            m.add(sw.BELIAN, *_rod((x, sy * (yc + 0.9), 0.0), (x, sy * yc, T - 0.06), 0.1, 14), piece="towers")
            m.add(sw.BELIAN, *ds.block(x - 0.12, sy * yc - 0.12, T - 0.14, x + 0.12, sy * yc + 0.12, T), piece="towers")

        def leg_y(z):
            return yc + 0.9 * (1 - z / (T - 0.06))

        zb = min(z_land - 0.45, T * 0.4)
        m.add(sw.BELIAN, *_bar((x, -leg_y(zb) - 0.05, zb), (x, leg_y(zb) + 0.05, zb), 0.12, 0.14, chamfer=0.012),
              piece="towers")
        for sy in (-1.0, 1.0):
            m.add(sw.BELIAN, *_bar((x, sy * leg_y(0.3), 0.3), (x, -sy * leg_y(zb - 0.1), zb - 0.1), 0.08, 0.08),
                  piece="towers")
        # back stays to a buried log anchor behind the bank
        xa = x + sx * (0.5 * T + 2.0)
        for sy in (-1.0, 1.0):
            m.add(sw.RATTAN, *_rod((x, sy * yc, T - 0.08), (xa, sy * (yc + 0.6), 0.25), CABLE_R, 10), piece="stays")
            m.add(sw.RATTAN, *_rod((x, sy * yc, float(z_beam(x)) - rb - CABLE_R), (xa, sy * (yc + 0.45), 0.2), CABLE_R,
                                   10), piece="stays")
            for dx in (0.0, 0.5):
                m.add(sw.BELIAN, *_rod((xa + sx * (0.25 + dx), sy * (yc + 0.6), 0.0),
                                       (xa + sx * (0.32 + dx), sy * (yc + 0.6), 0.7), 0.05, 10), piece="anchors")
        m.add(sw.BELIAN, *_rod((xa, -yc - 1.0, 0.18), (xa, yc + 1.0, 0.18), 0.16, 14), piece="anchors")
        # a landing stage on the bank level with the deck's end, with rails, and a notched log up to it
        x0, x1 = x, x + sx * 2.2
        yl = w / 2 + 0.3
        for xx in (x + sx * 0.35, x1 - sx * 0.1):
            for sy in (-1.0, 1.0):
                m.add(sw.BELIAN, *ds._moved(ds.frustum(0.07, 0.06, 0.0, z_land - 0.17, 12), xx, sy * (yl - 0.1)),
                      piece="landing posts")
            m.add(sw.BELIAN, *_bar((xx, -yl, z_land - 0.12), (xx, yl, z_land - 0.12), 0.1, 0.1, chamfer=0.01),
                  piece="landing posts")
        npk = int((yl * 2) / 0.16)
        for i in range(npk):
            y = -yl + (i + 0.5) * 2 * yl / npk
            m.add(sw.BELIAN, *_bar((min(x0, x1), y, z_land - 0.035), (max(x0, x1), y, z_land - 0.035),
                                   2 * yl / npk - 0.012, 0.035, chamfer=0.004), piece="landings")
        for sy in (-1.0, 1.0):
            for xx in (x + sx * 0.35, x1 - sx * 0.1):
                m.add(sw.BAMBOO, *_culm((xx, sy * (yl + 0.05), z_land - 0.15), (xx, sy * (yl + 0.05), z_land + 0.9),
                                        0.03, nodes=2, n=12), piece="landing rails")
            for zz in (z_land + 0.45, z_land + 0.88):
                m.add(sw.BAMBOO, *_culm((x + sx * 0.25, sy * (yl + 0.09), zz), (x1, sy * (yl + 0.09), zz), 0.03,
                                        nodes=3, n=12), piece="landing rails")
        _notched_log(m, (x1 + sx * (0.25 + 0.5 * z_land), 0.0, 0.06), (x1 - sx * 0.1, 0.0, z_land - 0.02), 0.18, 0.24,
                     piece="ladders")
    # the hand cables, and the deck cables under the cross beams' ends, sagging alike
    nst = max(24, int(S / 0.5))
    Xs = np.linspace(-S / 2, S / 2, nst)
    for sy in (-1.0, 1.0):
        m.add(sw.RATTAN, *_sweep(np.column_stack([Xs, np.full(nst, sy * yc), z_hand(Xs)]), _circle2(CABLE_R, 10)),
              piece="cables")
        m.add(sw.RATTAN, *_sweep(np.column_stack([Xs, np.full(nst, sy * yc), z_beam(Xs) - rb - CABLE_R]),
                                 _circle2(CABLE_R, 10)), piece="deck cables")
    # cross beams lying on the deck cables, hung from the hand cables, stringers along them, the deck of slats
    for x in xs:
        zb_ = float(z_beam(x))
        m.add(sw.BAMBOO, *_culm((x, -yc - 0.06, zb_), (x, yc + 0.06, zb_), rb, nodes=2, n=12), piece="cross beams")
        for sy in (-1.0, 1.0):
            ztop = float(z_hand(x)) - CABLE_R
            m.add(sw.RATTAN, *_rod((x, sy * yc, zb_ - rb - 0.01), (x, sy * yc, ztop), 0.012, 8), piece="hangers")
            m.add(sw.RATTAN, *_torus((x, sy * yc, ztop + CABLE_R * 0.3), X, CABLE_R + 0.006, 0.006, 8, 4),
                  piece="lashings")
            m.add(sw.RATTAN, *_torus((x, sy * yc, zb_), Y, rb + 0.006, 0.006, 10, 4), piece="lashings")
    seg = max(1, int(math.ceil(S / 6.0)))
    cuts = np.linspace(-S / 2 + 0.05, S / 2 - 0.05, seg + 1)
    for y in np.linspace(-w / 2 + 0.07, w / 2 - 0.07, 3 if w < 1.0 else 4):
        for a, b in zip(cuts[:-1], cuts[1:]):
            m.add(sw.BAMBOO, *_curved_culm(lambda x: z_beam(x) + rb + rs, a, b, y, rs, gap=0.45 / q, n=12),
                  piece="stringers")
    nd = int((S - 0.12) / 0.125)
    for i in range(nd):
        x = -S / 2 + 0.06 + (i + 0.5) * (S - 0.12) / nd
        z = float(z_deck(x))
        slope = (float(z_deck(x + 0.05)) - float(z_deck(x - 0.05))) / 0.1
        up = _unit((-slope, 0.0, 1.0))  # each slat tilted with the deck's curve
        m.add(sw.BAMBOO, *_slat((x, -w / 2 + rng.uniform(0, 0.01), z), (x, w / 2 - rng.uniform(0, 0.01), z), 0.1,
                                0.018, up=up), piece="deck")
    xa_, xb_ = -S / 2 + 0.06, S / 2 - 0.06
    Xn = np.linspace(xa_, xb_, max(8, int((xb_ - xa_) / 0.5)))
    for sy in (-1.0, 1.0):
        ye = sy * (w / 2 + 0.02)
        m.add(NETTING, *_sweep(np.column_stack([Xn, np.full(len(Xn), ye), z_deck(Xn) + 0.02]), _circle2(0.008, 8)),
              piece="netting")
        # a diamond mesh of cords from the deck's edge up to the hand cable: two families of diagonals crossing,
        # and cords along it a third and two thirds of the way up
        step = max(0.3, (xb_ - xa_) / 300)
        for x in np.arange(xa_, xb_ + 1e-9, step):
            for dx in (-0.6, 0.6):
                xe_ = min(max(x + dx, xa_), xb_)
                if abs(xe_ - x) < 0.1:
                    continue
                m.add(NETTING, *_rod((x, ye, float(z_deck(x)) + 0.02), (xe_, sy * yc, float(z_hand(xe_)) - 0.03),
                                     0.005, 4), piece="netting")
        for f in (1 / 3, 2 / 3):
            pts = np.column_stack([Xn, np.full(len(Xn), ye + f * (sy * yc - ye)),
                                   z_deck(Xn) + 0.02 + f * (HAND - 0.05)])
            m.add(NETTING, *_sweep(pts, _circle2(0.005, 4)), piece="netting")


# =========================================================================== the bubu fish trap
# Ref: museum bubu from Sarawak (Penn Museum: a Kayan bubu from the Baram, bamboo, 134 cm; roots.gov.sg: "made of
# bamboo and fastened with rattan rings ... takes the shape of a cone"; MAA Cambridge: strips held by a weft of
# rattan twine, the inner opening of sharp strips slanting inwards): a cylinder narrowing to a cone, a funnel inside
# the mouth, the tail tied shut round a plug.
@_batched
def _bubu(m, v):
    L, M, ns, nr = v["length"], v["mouth"], int(v["strips"]), int(v["rings"])
    t_s, r_ring = 0.004, 0.007
    rho_c = M / 2 - t_s - 2 * r_ring
    rho_t = 0.12 * M / 2
    xm, xt = -L / 2, L / 2
    x_c = xm + 0.5 * L  # where the cylinder starts to narrow

    def rho(x):
        f = np.clip((np.asarray(x, float) - x_c) / (xt - x_c), 0, 1)
        return rho_c - (rho_c - rho_t) * (1 - np.cos(f * math.pi / 2) ** 1.3)

    za = M / 2
    nst = 14
    Xs = np.linspace(xm + 0.012, xt, nst)
    ws = min(0.9 * 2 * math.pi * rho_c / ns, 0.02)
    sc = np.ones(nst)
    sc[-3:] = (0.85, 0.6, 0.4)
    for i in range(ns):
        th = 2 * math.pi * (i + 0.5) / ns
        cs, sn = math.cos(th), math.sin(th)
        r_ = rho(Xs) + t_s / 2
        r_[-1] = rho_t * 0.6
        S = np.array([(-ws / 2, -t_s / 2), (ws / 2, -t_s / 2), (ws / 2, t_s / 2), (-ws / 2, t_s / 2)])
        m.add(sw.BAMBOO, *_sweep(np.column_stack([Xs, r_ * cs, za + r_ * sn]), S, sc, up=(0.0, cs, sn)),
              piece="strips")
    xr = np.linspace(xm + 0.06, x_c + 0.75 * (xt - x_c), nr)
    seg = max(16, min(48, ns))
    for x in xr:
        m.add(sw.RATTAN, *_torus((x, 0.0, za), X, float(rho(x)) + t_s + r_ring, r_ring, seg, 5), piece="rings")
    m.add(sw.RATTAN, *_torus((xm + 0.012, 0.0, za), X, rho_c + t_s + 0.002, 0.012, 48, 6), piece="rim")
    # rows of twined weft between the rings
    nw = int(min(40, (xt - 0.08 - xm) / 0.05))
    for k in range(nw):
        x = xm + 0.09 + k * (xt - 0.12 - xm - 0.09) / max(1, nw - 1)
        if np.min(np.abs(xr - x)) < 0.02:
            continue
        m.add(sw.RATTAN, *_torus((x, 0.0, za), X, float(rho(x)) + t_s + 0.0025, 0.0025, seg, 4), piece="weave")
    # the funnel: strips slanting in from the mouth to a narrow throat of sharp points
    nf = max(16, ns // 2)
    xf = xm + 0.38 * L
    rf = 0.2 * M / 2
    f = np.linspace(0, 1, 6)
    x_ = xm + 0.004 + f * (xf - xm - 0.004)
    r_ = (rho_c - 0.008) + f * (rf - rho_c + 0.008) - 0.02 * np.sin(f * math.pi)
    S = np.array([(-0.006, -0.0018), (0.006, -0.0018), (0.006, 0.0018), (-0.006, 0.0018)])
    for i in range(nf):
        th = 2 * math.pi * (i + 0.25) / nf
        cs, sn = math.cos(th), math.sin(th)
        m.add(sw.BAMBOO, *_sweep(np.column_stack([x_, r_ * cs, za + r_ * sn]), S, [1, 1, 1, 0.9, 0.6, 0.2],
                                 up=(0.0, cs, sn)), piece="funnel")
    for k in (1, 3):
        m.add(sw.RATTAN, *_torus((x_[k], 0.0, za), X, r_[k] + 0.004, 0.003, 32, 4), piece="funnel rings")
    # the tail: the strips gathered and bound, a wooden plug in the end
    for k in range(4):
        x = xt - 0.03 - k * 0.012
        m.add(sw.RATTAN, *_torus((x, 0.0, za), X, float(rho(x)) + t_s + 0.003, 0.004, 16, 4), piece="tail tie")
    m.add(sw.BARK, *_rod((xt - 0.12, 0.0, za), (xt - 0.004, 0.0, za), rho_t * 0.55, 10), piece="tail plug")


# =========================================================================== the longhouse-roof gateway
# Ref: Sarawak longhouse entrances and the gates of Sarawak Cultural Village and Annah Rais: a steep saddle roof of
# atap with long overhangs on two to four heavy posts, crossed bargeboards running on past the ridge into hornbill
# (kenyalang) or naga horns, carved and painted Dayak boards in the gables and over the opening (hornbill finials
# and crests on the SCV longhouses: penang-traveltips photo captions; the hornbill as messenger: roots.gov.sg).
_RIDGE_ROLL = 0.14


def _gate_roof(v):
    """(half depth, rise, ridge z, eave z) of the gateway's roof."""
    H, p = v["height"], math.radians(v["pitch"])
    hd = min(1.6 + 0.05 * v["width"], 0.42 * H / math.tan(p))
    rise = hd * math.tan(p)
    z_r = H - _RIDGE_ROLL * 0.9
    return hd, rise, z_r, z_r - rise


def horn_shape(hl: float, ang: float, z_r: float) -> dict:
    """A horn in (y, z): the bargeboard from the +y eave running on past the ridge crossing at (0, z_r) by *hl*,
    curving up into a hornbill head with a casque curl and a beak; "blade" its board, "carve" its grooves, "eye"
    the raised eye."""
    d = np.array([-math.cos(ang), math.sin(ang)])
    up = np.array([-0.35, 0.94])
    p0 = np.array([0.0, z_r])
    p1 = p0 + 0.45 * hl * d
    p2 = p1 + 0.45 * hl * _unit(d + up)
    p3 = p2 + 0.25 * hl * up
    line = _bezier(p0, p1, p2, p3, 24)
    wb = 0.1 * hl + 0.06
    curl = _spiral(p3[0] + 0.12 * hl, p3[1] - 0.02 * hl, 0.14 * hl, 1.3, -1.0, math.pi)
    blade = shapely.unary_union([LineString(line).buffer(wb / 2, 6, cap_style=2), LineString(curl).buffer(wb * 0.4, 6),
                                 Point(p3).buffer(wb * 0.62, 12),
                                 Polygon([p3 + (-0.03, wb * 0.2), p3 + (-0.32 * hl, -0.05 * hl),
                                          p3 + (-0.02, -wb * 0.4)])])
    carve = _groove(line[6:-4], wb * 0.45, 0.4).union(_groove(curl, wb * 0.3, 0.4)).intersection(blade)
    return {"blade": blade, "carve": carve, "eye": Point(p3 + (0.0, 0.02 * hl)).buffer(wb * 0.2, 10)}


def painted_motif(W: float, H: float) -> dict:
    """The painted Dayak motif of a board W wide and H tall (bottom middle at (0, 0)), one shape per paint: a black
    ground, white scroll outlines (kelawit hooks out from an aso face in the middle), yellow and red details."""
    fr = 0.06 * H
    ground = box(-W / 2 + fr, fr, W / 2 - fr, H - fr)
    k = max(3, int(W / (1.6 * H)) | 1)
    cw = (W - 2 * fr) / k
    aso = _motif("aso", cw * 0.96, H - 2 * fr, 0.0, 0.08)
    kel = _motif("kelawit", cw * 0.96, H - 2 * fr, 0.0)
    white, yellow, red = [], [], []
    for i in range(k):  # the panels side by side: the aso face in the middle, kelawit friezes either side of it
        cx = -W / 2 + fr + (i + 0.5) * cw
        mot = aso if i == k // 2 else kel
        (red if i == k // 2 else yellow).append(affinity.translate(mot["high"].difference(mot["low"]), cx, fr))
        white.append(affinity.translate(mot["low"], cx, fr))
    border = box(-W / 2, 0, W / 2, H).difference(box(-W / 2 + fr, fr, W / 2 - fr, H - fr))
    cuts = np.linspace(-W / 2, W / 2, int(math.ceil(W / MAX_RUN)) + 1)  # long strips cut short, so a tile sorts them
    strips = [box(a, -1.0, b, H + 1.0) for a, b in zip(cuts[:-1], cuts[1:])]
    return {"black paint": [ground.intersection(c) for c in strips], "white paint": white, "yellow paint": yellow,
            "red paint": red + [border.intersection(c) for c in strips]}


@lru_cache(maxsize=64)
def _motif(kind: str, W: float, H: float, cut: float = 0.34, fill: float = 0.06, teeth: bool = True,
           face_at: float = 0.5, cells: int = 0) -> dict:
    """aso_motif or kelawit_motif (or "vine": a kelawit frieze H long turned to run upright in a panel W wide),
    kept (the same panel is drawn again for every post, band and build)."""
    if kind == "aso":
        mot = aso_motif(W, H, cut, fill, face_at)
    elif kind == "vine":
        mot = kelawit_motif(H, W, cut, teeth, cells)
        mot = {k: affinity.translate(affinity.rotate(g, 90.0, origin=(0, 0)), W / 2, H / 2) for k, g in mot.items()}
    else:
        mot = kelawit_motif(W, H, cut, teeth)
    return {k: shapely.make_valid(g).buffer(0) for k, g in mot.items()}


def _mesh_many(geoms, es, et, n0, n1, tol=0.002):
    """(V, F) of every polygon of several shapes (side by side, not overlapping) given depth n0..n1."""
    out = [_mesh_of(g, es, et, n0, n1, tol) for g in geoms]
    out = [(V, F) for V, F in out if len(F)]
    base = np.cumsum([0] + [len(V) for V, _F in out[:-1]])
    return np.vstack([V for V, _F in out]), np.vstack([F + b for (_V, F), b in zip(out, base)])


GATE_RELIEF = (0.04, 0.058)  # how far a gate post's carved scrolls, and then their knobs, eyes and teeth stand out


def post_bands(z0: float, z1: float) -> list:
    """(kind, bottom, top) of the carved panels up a gate post's face from z0 to z1: a kelawit frieze (0.26 m) at
    the foot, an aso face at the top and a vine of interlocking kelawit hooks running up between them, as on carved
    Dayak house and gate posts."""
    hk, ha, gap = 0.26, 0.42, 0.03
    za = z1 - ha
    return [("kelawit", z0, z0 + hk), ("vine", z0 + hk + gap, za - gap), ("aso", za, z1)]


def _post_carving(sp: float, z0: float, z1: float) -> tuple:
    """((V, F) of the scrolls, (V, F) of the knobs, eyes and teeth) carved on one face (-y) of a square gate post
    *sp* on a side, from z0 to z1 (kept: every post and face shares it)."""
    key = ("gate post", round(sp, 6), round(z0, 6), round(z1, 6))
    if key not in _CARVED:
        pw = 0.8 * sp - 0.012  # the face between the post's chamfers
        n0 = sp / 2 - 0.01
        lo, hi = [], []
        for kind, a, b in post_bands(z0, z1):
            h = round(b - a, 6)
            mot = (_motif("aso", pw, h, 0.0, 0.12) if kind == "aso" else
                   _motif("vine", pw, h, 0.0, teeth=False, cells=max(2, int(round(h / (0.95 * pw))))) if kind == "vine"
                   else _motif("kelawit", pw, h, 0.0, teeth=False))
            lo.append(affinity.translate(mot["low"], 0.0, a))
            hi.append(affinity.translate(mot["high"], 0.0, a))
        _keep(key, (_mesh_many(lo, X, Z, n0, sp / 2 + GATE_RELIEF[0], tol=0.006),
                    _mesh_many(hi, X, Z, n0, sp / 2 + GATE_RELIEF[1], tol=0.006)))
    return _CARVED[key]


@_batched
def _gateway(m, v):
    Wd, H, hl, np_ = v["width"], v["height"], v["horns"], int(v["posts"])
    p = math.radians(v["pitch"])
    hd, rise, z_r, z_e = _gate_roof(v)
    rng = np.random.default_rng(17)
    sp_ = min(0.5, 0.28 + 0.015 * Wd)  # a post's side
    xe = Wd / 2 + 0.7 + 0.04 * Wd  # the roof's ends, past the posts (the gable overhang)
    rafter_d = 0.12
    cp, tp = math.cos(p), math.tan(p)
    off = 0.03 + rafter_d / 2 + 0.06  # the rafters' axis under the thatch
    yp = 0.72 * hd - 0.08  # the wall plates
    zp = z_e - off * cp + (hd - yp) * tp - rafter_d / 2 / cp - 0.07
    z_cb = zp - 0.17  # the cross beams on the posts
    z_tb = z_cb - 0.1  # the main beam's top
    z_pt = z_tb - 0.3  # the posts' tops
    # posts on granite plinths, carved up most of their height on all four faces (up to the motif boards)
    xs = np.linspace(-Wd / 2 + sp_ / 2, Wd / 2 - sp_ / 2, np_)
    bh = min(0.8, 0.12 * H)  # the motif boards' height
    low, high = _post_carving(sp_, 0.55, z_pt - bh - 0.13)
    for x in xs:
        m.add(sw.GRANITE, *ds.block(x - sp_ * 0.85, -sp_ * 0.85, -0.05, x + sp_ * 0.85, sp_ * 0.85, 0.12),
              piece="plinths")
        m.add(sw.GRANITE, *ds.block(x - sp_ * 0.68, -sp_ * 0.68, 0.12, x + sp_ * 0.68, sp_ * 0.68, 0.3),
              piece="plinths")
        m.add(sw.BELIAN, *_bar((x, 0.0, 0.3), (x, 0.0, z_pt), sp_, sp_, up=Y, chamfer=0.1 * sp_), piece="posts")
        for k in range(4):
            for VF, piece in ((low, "post carving"), (high, "post carving detail")):
                m.add(sw.BELIAN, *ds._moved(ds._turned(VF, k * math.pi / 2), x), piece=piece)
    # the main beam on the posts, cross beams out to the wall plates, knee braces, pegs through the joints
    m.add(sw.BELIAN, *_bar((-Wd / 2 - 0.35, 0.0, z_tb - 0.15), (Wd / 2 + 0.35, 0.0, z_tb - 0.15), 0.3, 0.3,
                           chamfer=0.03), piece="tie beam")
    for x in xs:
        m.add(sw.BELIAN, *_bar((x, -yp - 0.15, z_cb), (x, yp + 0.15, z_cb), 0.2, 0.2, chamfer=0.02), piece="tie beam")
        for s in (-1.0, 1.0):
            if abs(x + s * (sp_ / 2 + 0.7)) <= Wd / 2:
                m.add(sw.BELIAN, *_bar((x + s * sp_ / 2, 0.0, z_tb - 1.05), (x + s * (sp_ / 2 + 0.7), 0.0, z_tb - 0.32),
                                       0.12, 0.14, up=Y, chamfer=0.012), piece="braces")
            m.add(TIMBER, *_rod((x + s * 0.07, -0.18, z_tb - 0.15), (x + s * 0.07, 0.18, z_tb - 0.15), 0.022, 8),
                  piece="pegs")
    for s in (-1.0, 1.0):
        m.add(sw.BELIAN, *_bar((-xe + 0.15, s * yp, zp), (xe - 0.15, s * yp, zp), 0.14, 0.14, chamfer=0.015),
              piece="wall plates")
    zrb = z_r - off / cp - 0.1  # the ridge beam under the rafters' tops, on king posts
    for x in (xs[0], xs[-1]):
        m.add(sw.BELIAN, *_bar((x, 0.0, z_cb + 0.1), (x, 0.0, zrb - 0.09), 0.16, 0.16, up=Y, chamfer=0.015),
              piece="king posts")
    m.add(sw.BELIAN, *_bar((-xe + 0.1, 0.0, zrb), (xe - 0.1, 0.0, zrb), 0.16, 0.18, chamfer=0.015), piece="ridge")
    # rafters, purlins and rows of atap each side; a ridge roll of thatch lashed on top
    sl = hd / cp
    for side in (-1.0, 1.0):
        dirn = np.array([0.0, -side * cp, math.sin(p)])  # up the slope from the eave on side *side*
        n_ = np.array([0.0, side * math.sin(p), cp])
        eave = np.array([0.0, side * hd, z_e])
        base = eave - off * n_
        nra = max(3, int(round(2 * xe / 0.7)) + 1)
        for i in range(nra):
            x = -xe + 0.1 + i * (2 * xe - 0.2) / (nra - 1)
            m.add(sw.BELIAN, *_bar(base + x * X - 0.05 * dirn, base + x * X + (sl - 0.1) * dirn, 0.07, rafter_d, up=n_,
                                   chamfer=0.008), piece="rafters")
        npur = max(3, int(sl / 0.65) + 1)
        for k in range(npur):
            c_ = base + (0.15 + k * (sl - 0.3) / (npur - 1)) * dirn + (rafter_d / 2 + 0.03) * n_
            m.add(sw.BAMBOO, *_culm(c_ - xe * X, c_ + xe * X, 0.03, gap=max(3.2, xe / 1.5), n=12,
                                    offset=0.3 + 0.4 * (k % 3)),
                  piece="purlins")
        top = eave + sl * dirn
        _thatch_rows(m, -xe, xe, (eave[1], eave[2]), (top[1], top[2]), rng, row=0.2, thick=0.035, eave_thick=0.09,
                     tooth=0.1, jag=0.06, teeth=600)
    rr = _RIDGE_ROLL
    m.add(sw.ATAP, *_half_culm((-xe - 0.02, 0.0, H - rr), (xe + 0.02, 0.0, H - rr), rr, up=Z, thick=0.09, n=12),
          piece="ridge roll")
    for x in np.linspace(-xe + 0.3, xe - 0.3, max(3, int(2 * xe / 0.9))):
        m.add(sw.RATTAN, *_loop((x, 0.0, H - rr + 0.01), Y, Z, rr + 0.006, rr * 0.8, 0.006, 14, 4), piece="lashings")
    # bargeboards along the gable edges crossing at the ridge (running on into horns), the gable infill boards
    wb = 0.1 * hl + 0.06 if hl > 0 else 0.16
    clip = box(-100, -1, 100, H - 0.005)
    hs = horn_shape(hl, p, z_r + 0.06) if hl > 0 else None
    for sx in (-1.0, 1.0):
        for side in (-1.0, 1.0):
            x = sx * (xe + 0.04) + side * 0.035
            line = np.array([(side * (hd + 0.15), z_e + 0.06 - 0.15 * tp), (0.0, z_r + 0.06)])
            g = LineString(line).buffer(max(wb, 0.16) / 2, 4, cap_style=2).intersection(clip)
            for poly in _polygons(g, 1e-7):
                m.add(sw.BELIAN, *ds.side_profile(poly, x - 0.03, x + 0.03), piece="gable boards")
            groove = _groove(line[0] + np.outer(np.linspace(0.08, 0.85, 12), line[1] - line[0]), 0.06, 0.4)
            for poly in _polygons(shapely.make_valid(groove.intersection(clip)), 1e-7):
                m.add(sw.BELIAN, *ds.side_profile(poly, x - 0.045, x + 0.045), piece="carving")
            if hs:
                for key, piece, t in (("blade", "horns", 0.03), ("carve", "carving", 0.045),
                                      ("eye", "carving detail", 0.055)):
                    g = hs[key] if side > 0 else affinity.scale(hs[key], -1.0, 1.0, origin=(0, 0))
                    for poly in _polygons(shapely.make_valid(g.simplify(0.002)), 1e-7):
                        m.add(sw.BELIAN, *ds.side_profile(poly, x - t, x + t), piece=piece)
        # the gable infill: a triangular board pierced with round vents, a carved scroll and band on it
        xg = sx * (xe - 0.25)
        tri = Polygon([(-hd * 0.82, z_e + 0.15), (hd * 0.82, z_e + 0.15), (0.0, z_e + 0.15 + 0.82 * hd * tp)])
        holes = [Point(k * hd * 0.2, z_e + 0.15 + rise * 0.22).buffer(min(0.08, hd * 0.07), 12) for k in range(-2, 3)]
        board = tri.difference(shapely.unary_union(holes))
        for poly in _polygons(board, 1e-7):
            m.add(sw.BELIAN, *ds.side_profile(poly, xg - 0.025, xg + 0.025), piece="gable boards")
        lo = _groove(_spiral(-0.22 * hd, z_e + 0.15 + 0.45 * rise, 0.14 * rise, 1.4, 1.0, -math.pi / 2), 0.04)
        lo = _mirror(lo.union(_groove(np.array([(-0.7 * hd, z_e + 0.24), (0.7 * hd, z_e + 0.24)]), 0.05)))
        x0, x1 = sorted((xg + sx * 0.025, xg + sx * 0.045))
        for poly in _polygons(shapely.make_valid(lo.intersection(board).simplify(0.002)), 1e-7):
            m.add(sw.BELIAN, *ds.side_profile(poly, x0, x1), piece="carving")
    # the painted motif boards over the opening, front and back
    bw = Wd - sp_
    zb0 = z_pt - bh - 0.05
    paint = painted_motif(bw, bh)
    bx = np.linspace(-bw / 2, bw / 2, int(math.ceil(bw / MAX_RUN)) + 1)
    y0 = sp_ / 2
    paint_meshes = [(colour, piece, _mesh_many(paint[piece], X, Z, y0 + 0.055, y0 + 0.06 + t, tol=0.009))
                    for colour, piece, t in ((sw.MOTIF_BLACK, "black paint", 0.004),
                                             (sw.MOTIF_WHITE, "white paint", 0.007),
                                             (sw.MOTIF_YELLOW, "yellow paint", 0.009),
                                             (sw.MOTIF_RED, "red paint", 0.009))]
    for sy in (-1.0, 1.0):
        for a, b in zip(bx[:-1], bx[1:]):  # the board in short lengths (planks butted end to end)
            V, F = ds.block(a, -(y0 + 0.06), zb0, b, -y0, zb0 + bh)
            m.add(sw.BELIAN, V * (1, -1, 1) if sy > 0 else V, F[:, ::-1] if sy > 0 else F, piece="motif board")
        for colour, piece, (V, F) in paint_meshes:
            if sy > 0:  # the back: the black ground and its red border only (the scrolls painted on the front)
                if piece in ("yellow paint", "white paint"):
                    continue
                V, F = V * (1, -1, 1), F[:, ::-1]
            m.add(colour, V + (0, 0, zb0), F, piece=piece)


# =========================================================================== the library entries
DESIGNS: tuple = (
    ds.Design("berawan_lijeng_pole", KIND, "Lijeng burial post", "ground",
              "A carved Berawan burial post (lijeng) from the Baram: a massive belian post carved all round with aso "
              "faces and kelawit scrolls, a stoneware jar in a niche near its top under a shingled cap.",
              (_P("height", "Height", 7.0, 4.0, 12.0, 0.5), _P("diameter", "Diameter", 0.8, 0.5, 1.2, 0.05),
               _P("niche", "Niche under the top", 1.2, 0.6, 2.5, 0.1),
               _P("overhang", "Cap overhang", 0.3, 0.0, 0.6, 0.05))),
    ds.Design("bidayuh_awah_deck", KIND, "Awah bamboo verandah", "ground",
              "A Bidayuh awah: the covered verandah along a longhouse, a springy split-bamboo floor on belian stilts "
              "under a lean-to atap roof, with benches, repeated unit by unit.",
              (_P("units", "Units", 3, 1, 20, 1, "", 0), _P("unit", "Unit length", 5.0, 3.0, 8.0, 0.5),
               _P("depth", "Depth", 3.5, 2.0, 5.0, 0.1), _P("floor", "Floor height", 2.0, 1.0, 3.5, 0.1))),
    ds.Design("bidayuh_bamboo_trestle_bridge", KIND, "Bamboo trestle bridge", "ground",
              "A Bidayuh bamboo footbridge: bundled culms lying in the crotches of crossed-pole trestles lashed "
              "with rattan, handrails tied along the trestle tops.",
              (_P("span", "Span", 15.0, 5.0, 40.0, 0.5), _P("width", "Deck width", 0.6, 0.4, 1.2, 0.05),
               _P("height", "Height above water", 2.5, 1.0, 6.0, 0.1),
               _P("spacing", "Trestle spacing", 3.0, 2.0, 4.5, 0.1))),
    ds.Design("bidayuh_bamboo_walkway", KIND, "Raised bamboo walkway", "ground",
              "A raised Bidayuh path of split-bamboo slats lashed across bamboo joists on forked belian posts, with "
              "a bamboo handrail on one side, both or none.",
              (_P("length", "Length", 10.0, 2.0, 60.0, 0.5), _P("width", "Width", 1.0, 0.6, 1.8, 0.05),
               _P("height", "Deck height", 1.5, 0.5, 3.5, 0.1), _P("spacing", "Post spacing", 1.8, 1.2, 3.0, 0.1),
               _P("rails", "Handrail sides", 1, 0, 2, 1, "", 0))),
    ds.Design("bidayuh_bamboo_water_pipe", KIND, "Bamboo water pipe", "ground",
              "A Bidayuh gravity water line of bamboo culms joined end to end on short crossed sticks, running "
              "down a bank to a split-bamboo spout over a bathing stone.",
              (_P("length", "Length", 12.0, 3.0, 50.0, 0.5), _P("diameter", "Pipe diameter", 0.12, 0.06, 0.2, 0.01),
               _P("spacing", "Support spacing", 2.0, 1.0, 3.0, 0.1), _P("drop", "Drop", 1.5, 0.0, 5.0, 0.1))),
    ds.Design("bidayuh_baruk_hearth_ring", KIND, "Baruk hearth and seats", "ground",
              "The inside of a Bidayuh baruk (head house): a plank seat platform round its many-sided wall, an "
              "earth-filled hearth in the middle and a bamboo smoke rack hung over the fire.",
              (_P("diameter", "Room diameter", 9.0, 6.0, 14.0, 0.5), _P("sides", "Sides", 8, 6, 16, 1, "", 0),
               _P("hearth", "Hearth size", 1.4, 1.0, 2.0, 0.1), _P("depth", "Platform depth", 1.8, 1.0, 2.5, 0.1))),
    ds.Design("bidayuh_half_bamboo_roof", KIND, "Halved-bamboo roof", "ground",
              "A hill-hut roof of halved bamboo laid like Spanish tiles, hollow-up channels under hollow-down caps "
              "on bamboo purlins and rafters, as a gable (style 0) or a lean-to (style 1).",
              (_P("length", "Length", 6.0, 2.0, 15.0, 0.5), _P("width", "Width", 4.0, 2.0, 10.0, 0.5),
               _P("pitch", "Pitch", 35, 20, 50, 1, "°", 0), _P("culm", "Culm diameter", 0.10, 0.06, 0.15, 0.01),
               _P("style", "Style (0 gable, 1 lean-to)", 0, 0, 1, 1, "", 0))),
    ds.Design("bidayuh_hanging_bridge", KIND, "Bamboo hanging bridge", "ground",
              "A Dayak hanging footbridge: rattan hand cables between belian A-frame towers anchored behind the "
              "banks, a bamboo deck sagging with them on its own cables, side netting and landings.",
              (_P("span", "Span", 20.0, 10.0, 100.0, 1.0), _P("sag", "Sag (up to tower - 1.5 m)", 1.5, 0.5, 8.0, 0.1),
               _P("width", "Deck width", 0.8, 0.5, 1.5, 0.05), _P("tower", "Tower height", 5.0, 3.0, 8.0, 0.1),
               _P("spacing", "Hanger spacing", 1.5, 0.8, 3.0, 0.1))),
    ds.Design("river_bubu_trap", KIND, "Bubu fish trap", "ground",
              "A bubu fish trap of split bamboo strips bound with rattan rings, a cylinder narrowing to a tied tail "
              "with an inward funnel at its mouth, lying in the stream.",
              (_P("length", "Length", 1.2, 0.6, 2.0, 0.05), _P("mouth", "Mouth diameter", 0.45, 0.25, 0.7, 0.01),
               _P("strips", "Strips", 32, 16, 64, 1, "", 0), _P("rings", "Rings", 6, 3, 12, 1, "", 0))),
    ds.Design("longhouse_roof_gateway", KIND, "Longhouse-roof gateway", "ground",
              "A Dayak entrance gate under a steep atap longhouse roof on carved belian posts, crossed hornbill "
              "horns at the ridge ends and painted motif boards over the opening.",
              (_P("width", "Width", 8.0, 3.0, 15.0, 0.5), _P("height", "Height", 7.0, 4.0, 12.0, 0.1),
               _P("horns", "Ridge horn length", 1.2, 0.0, 3.0, 0.1), _P("pitch", "Roof pitch", 50, 35, 65, 1, "°", 0),
               _P("posts", "Posts", 2, 2, 4, 1, "", 0))),
)
BUILDERS: dict = {"berawan_lijeng_pole": _lijeng, "bidayuh_awah_deck": _awah,
                  "bidayuh_bamboo_trestle_bridge": _trestle_bridge, "bidayuh_bamboo_walkway": _walkway,
                  "bidayuh_bamboo_water_pipe": _water_pipe, "bidayuh_baruk_hearth_ring": _baruk,
                  "bidayuh_half_bamboo_roof": _half_roof, "bidayuh_hanging_bridge": _hanging_bridge,
                  "river_bubu_trap": _bubu, "longhouse_roof_gateway": _gateway}

sw.register(DESIGNS, BUILDERS, words=WORDS)
