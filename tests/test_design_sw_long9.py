"""Longhouse pieces, part 9 (design_sw_long9.py): a Seraheng offering stand, a Tibou giant swing, a Terendak hat
roof, a plaza paving medallion, a lamp post with a Dayak motif, a gong rack with its gongs, a Penan forest hut, a
Kelirieng with its capstone slab, a Sarawak longboat and a longboat shed with its slipway. Each builds at its
defaults and at the ends of its sliders, follows its sliders, has its parts named for what they are, is drawn in
real detail (every post, slat, leaf, tassel and curl its own piece) and stays within what the app draws smoothly."""
import math
import time

import numpy as np
import pytest
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from postterra_sketchmapper import design_sw_long9 as L9
from postterra_sketchmapper import designs as ds

KEYS = ("melanau_seraheng_stand", "melanau_tibou_swing", "terendak_cone_roof", "dayak_motif_paving_medallion",
        "dayak_motif_lamp_post", "dayak_gong_rack", "penan_lamin_hut", "punan_kelirieng_capstone", "river_longboat",
        "river_longboat_shed")


def _all(parts):
    return np.vstack([p.vertices for p in parts])


def _tris(parts) -> int:
    return int(sum(len(p.faces) for p in parts))


def _pieces(part) -> int:
    """How many separate closed pieces a part is made of."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[0]


def _by(key, values=None) -> dict:
    """The parts of a piece by what they are ("posts", "thatch"), the piece's name taken off."""
    name = ds.design(key).name
    return {p.name[len(name) + 1:]: p for p in ds.build(key, values)}


def _lo(key):
    return {p.key: p.lo for p in ds.design(key).params}


def _hi(key):
    return {p.key: p.hi for p in ds.design(key).params}


# ------------------------------------------------------------------ what touches what
# Every closed piece must reach the ground through pieces that touch it (within 1.5 mm), overlap it or hold it:
# nothing hangs in the air (a pupil off its eye, a chain off its beak, a carving off its trunk).
def _dot(a, b):
    return np.einsum("ki,ki->k", a, b)


def _components(parts):
    """Every separate closed piece of every part, with its triangles, for the touching test."""
    out = []
    for p in parts:
        V, F = np.asarray(p.vertices, float), np.asarray(p.faces, np.int64)
        uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
        F = inv.ravel()[F]
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
        n = len(uniq)
        k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        flab = lab[F[:, 0]]
        order = np.argsort(flab, kind="stable")
        bounds = np.searchsorted(flab[order], np.arange(k + 1))
        for c in range(k):
            Fc = F[order[bounds[c]:bounds[c + 1]]]
            if not len(Fc):
                continue
            idx = np.unique(Fc)
            out.append(_Comp(p.name, uniq[idx], uniq[Fc]))
    return out


class _Comp:
    def __init__(self, name, V, T):
        self.name, self.V, self.T = name, V, T
        self.cen = T.mean(1)
        self.rad = np.linalg.norm(T - self.cen[:, None, :], axis=-1).max(1)
        self.rmax = float(self.rad.max())
        self.tree = cKDTree(self.cen)
        self.vtree = cKDTree(V)
        self.lo, self.hi = V.min(0), V.max(0)


def _pairs(tree, P, r):
    if not len(P):
        return None, None
    M = cKDTree(P).sparse_distance_matrix(tree, r, output_type="ndarray")
    if not len(M):
        return None, None
    return M["i"], M["j"]


def _pt_tri_pairs(p, T):
    """distance from points p (k,3) to triangles T (k,3,3), pairwise."""
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    AB, AC, BC = B - A, C - A, C - B
    n = np.cross(AB, AC)
    nn = np.maximum(_dot(n, n), 1e-30)
    AP = p - A
    # barycentric of the projection
    w2 = _dot(np.cross(AB, AP), n) / nn
    w1 = _dot(np.cross(AP, AC), n) / nn
    inside = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1)
    d = np.where(inside, np.abs(_dot(AP, n)) / np.sqrt(nn), np.inf)
    for p0, e in ((A, AB), (A, AC), (B, BC)):
        t = np.clip(_dot(p - p0, e) / np.maximum(_dot(e, e), 1e-30), 0, 1)
        d = np.minimum(d, np.linalg.norm(p - (p0 + t[:, None] * e), axis=1))
    return d


def _seg_tri_pairs(o, e, T):
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    e1, e2 = B - A, C - A
    h = np.cross(e, e2)
    a = _dot(h, e1)
    ok = np.abs(a) > 1e-14
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = o - A
    u = f * _dot(s, h)
    q = np.cross(s, e1)
    v = f * _dot(e, q)
    t = f * _dot(e2, q)
    return bool(np.any(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)))


def _near(a, b, tol):
    """points of a within tol of b's surface?"""
    lo, hi = b.lo - tol, b.hi + tol
    P = a.V[np.all((a.V >= lo) & (a.V <= hi), axis=1)]
    if not len(P):
        return False
    if b.vtree.query(P, distance_upper_bound=tol)[0].min() <= tol:
        return True
    i, j = _pairs(b.tree, P, b.rmax + tol)
    if i is None:
        return False
    for s in range(0, len(i), 2_000_000):
        if _pt_tri_pairs(P[i[s:s + 2_000_000]], b.T[j[s:s + 2_000_000]]).min() <= tol:
            return True
    return False


def _cross(a, b):
    """an edge of a through a triangle of b?"""
    lo, hi = b.lo, b.hi
    tl, th = a.T.min(1), a.T.max(1)
    Ta = a.T[np.all((th >= lo) & (tl <= hi), axis=1)]
    if not len(Ta):
        return False
    E = np.concatenate([Ta[:, [0, 1]], Ta[:, [1, 2]], Ta[:, [2, 0]]])
    mid = E.mean(1)
    half = np.linalg.norm(E[:, 1] - E[:, 0], axis=1) / 2
    for sel in (half <= 0.05, (half > 0.05) & (half <= 0.5), half > 0.5):
        if not sel.any():
            continue
        Es = E[sel]
        i, j = _pairs(b.tree, mid[sel], b.rmax + half[sel].max())
        if i is None:
            continue
        for s in range(0, len(i), 2_000_000):
            ii, jj = i[s:s + 2_000_000], j[s:s + 2_000_000]
            if _seg_tri_pairs(Es[ii, 0], Es[ii, 1] - Es[ii, 0], b.T[jj]):
                return True
    return False


def _inside(p, T):
    o = np.broadcast_to(p, (len(T), 3))
    e = np.broadcast_to(np.array([0.1234, 0.2345, 1.0]) * 1e4, (len(T), 3))
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    e1, e2 = B - A, C - A
    h = np.cross(e, e2)
    a = _dot(h, e1)
    ok = np.abs(a) > 1e-14
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = o - A
    u = f * _dot(s, h)
    q = np.cross(s, e1)
    v = f * _dot(e, q)
    t = f * _dot(e2, q)
    return int(np.sum(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1))) % 2 == 1


def _touch(a, b, tol):
    """Do the closed pieces a and b touch (within tol), cross or hold one another?"""
    if np.any(a.lo - tol > b.hi) or np.any(b.lo - tol > a.hi):
        return False
    if _near(a, b, tol) or _near(b, a, tol) or _cross(a, b) or _cross(b, a):
        return True
    if np.all(a.lo >= b.lo) and np.all(a.hi <= b.hi) and _inside(a.V[0], b.T):
        return True
    return bool(np.all(b.lo >= a.lo) and np.all(b.hi <= a.hi) and _inside(b.V[0], a.T))


def _loose(parts, tol=0.0015, ground=0.002):
    """[(part name, centre)] of the groups of pieces that do not reach the ground through touching pieces."""
    C = _components(parts)
    n = len(C)
    parent = list(range(n + 1))  # n = the ground

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    lo = np.array([c.lo for c in C]) - tol
    hi = np.array([c.hi for c in C]) + tol
    for i in range(n):
        if lo[i, 2] <= ground:
            union(i, n)
    # big pieces first, so small ones join them quickly
    for i in np.argsort([-len(c.T) for c in C]):
        ov = np.where(np.all((lo <= hi[i]) & (hi >= lo[i]), axis=1))[0]
        for j in ov:
            if j == i or find(i) == find(j):
                continue
            if _touch(C[i], C[j], tol):
                union(i, j)
    g = find(n)
    out = {}
    for i in range(n):
        r = find(i)
        if r != g:
            out.setdefault(r, []).append(i)
    return [(sorted({C[i].name for i in grp}), np.round(np.vstack([C[i].V for i in grp]).mean(0), 2).tolist(), len(grp))
            for grp in out.values()]


# ------------------------------------------------------------------ every piece
@pytest.mark.parametrize("key", KEYS)
def test_the_piece_is_in_the_longhouse_kind(key):
    assert tuple(d.key for d in L9.DESIGNS) == KEYS
    d = ds.design(key)
    assert d.category == "Longhouse" and d.place == "ground" and d.key in ds.BUILDERS
    assert 2 <= len(d.params) <= 6 and d.tip.endswith(".")
    for p in d.params:
        assert p.lo <= p.default <= p.hi
        if p.step == 1 and p.unit == "":
            assert p.decimals == 0


@pytest.mark.parametrize("key", KEYS)
def test_every_piece_builds_named_and_within_budget(key):
    t = time.perf_counter()
    parts = ds.build(key)
    assert time.perf_counter() - t < 2.0, key
    assert _tris(parts) <= 150_000, (key, _tris(parts))
    assert all(" part " not in p.name for p in parts)
    for vals in (_lo(key), _hi(key)):
        some = ds.build(key, vals)
        V = _all(some)
        assert np.isfinite(V).all() and V[:, 2].min() >= -0.06
        assert all(" part " not in p.name for p in some)
    assert _tris(ds.build(key, _hi(key))) <= 400_000, key


@pytest.mark.parametrize("key", KEYS)
def test_every_piece_is_drawn_in_detail(key):
    """Not a stand-in: hundreds of separate pieces (posts, slats, leaves, curls) in many named parts."""
    parts = ds.build(key)
    assert len(parts) >= 6, key
    assert sum(_pieces(p) for p in parts) >= 60, key
    assert _tris(parts) >= 8_000, key


@pytest.mark.parametrize("key", KEYS)
def test_nothing_floats(key):
    """Every pupil, dot, tooth, chain link, leaf and roller touches what holds it, all the way down to the ground."""
    assert _loose(ds.build(key)) == [], key


@pytest.mark.parametrize("key", KEYS)
def test_the_panel_shows_every_piece(qapp, key):
    from postterra_sketchmapper.ui.designs_panel import ICON, _draw_design, tile_text

    shown = [d.key for d in ds.in_category("Longhouse")]
    for key in (key,):
        assert key in shown
        assert max(len(s) for s in tile_text(ds.design(key).name).split("\n")) <= 16, key
        t = time.perf_counter()
        img = _draw_design(key, ICON, 2.0)
        assert time.perf_counter() - t < 3.0, key
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.04, key  # something is drawn


# ------------------------------------------------------------------ the Seraheng offering stand
def test_melanau_seraheng_stand_tray_sits_on_its_pole_with_a_ring_of_tassels():
    key = "melanau_seraheng_stand"
    v = ds.design(key).values()
    by = _by(key)
    assert {"pole", "lashing", "spokes", "tray", "rim", "red weave", "yellow weave", "black weave", "tassel cords",
            "tassels", "tassel beads", "offerings"} <= set(by)
    V = _all(by.values())
    assert V[:, 2].max() == pytest.approx(v["height"] + v["depth"], rel=0.01)  # the rim's top
    assert np.ptp(V[:, 0]) == pytest.approx(v["diameter"], rel=0.02)
    assert _pieces(by["tassels"]) == 24 and _pieces(by["tassel beads"]) == 24
    more = _by(key, {"tassels": 40, "diameter": 1.4, "height": 3.5, "depth": 0.6})
    assert _pieces(more["tassels"]) == 40
    W = _all(more.values())
    assert W[:, 2].max() == pytest.approx(4.1, rel=0.01) and np.ptp(W[:, 0]) == pytest.approx(1.4, rel=0.02)
    nodes = _pieces(by["pole"])
    assert nodes >= 1 + int(v["height"] / 0.45)  # the bamboo with its node rings


def test_melanau_seraheng_stand_weave_layers_do_not_hide_each_other():
    """The inner diamonds are cut out of the outer ones (not stacked a hair above them), so every colour shows."""
    from shapely.geometry import Polygon as _Poly

    by = _by("melanau_seraheng_stand")

    def tops(part):  # the top faces of a weave, seen from above, as polygons
        V, F = np.asarray(part.vertices), np.asarray(part.faces)
        t = V[F]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        up = n[:, 2] > 0.4 * np.linalg.norm(n, axis=1)  # facing up off the sloping tray
        return shapely.unary_union([_Poly(x[:, :2]).buffer(0) for x in t[up]])

    red, yellow, black = (tops(by[k]) for k in ("red weave", "yellow weave", "black weave"))
    for a, b in ((red, black), (yellow, black), (red, yellow)):
        assert a.intersection(b).area < 0.02 * min(a.area, b.area)


def test_melanau_seraheng_stand_offerings_are_woven_leaf_packets():
    by = _by("melanau_seraheng_stand")
    cen = np.array([c.V.mean(0) for c in _components([by["offerings"]])])
    pairs = np.array(sorted(cKDTree(cen).query_pairs(0.08)) or [(0, 0)])
    n = len(cen)
    packets = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
                                   directed=False)[0]
    assert packets == 6
    assert n >= 6 * 5  # each a cube with its strips, knot and strip ends, not a lump
    assert len(by["offerings"].faces) >= 6 * 60


# ------------------------------------------------------------------ the Tibou giant swing
def test_melanau_tibou_swing_stands_on_two_a_frames_with_a_launch_platform():
    key = "melanau_tibou_swing"
    v = ds.design(key).values()
    by = _by(key)
    assert {"poles", "crossbar", "struts", "lashings", "ropes", "seat", "guy ropes", "stakes", "platform posts",
            "platform deck", "ladder", "railing"} <= set(by)
    V = _all(by.values())
    assert V[:, 2].max() == pytest.approx(v["height"], rel=0.01)
    assert _pieces(by["poles"]) == 4  # two A-frames
    P = by["poles"].vertices
    feet = P[P[:, 2] < 0.05]
    assert np.abs(feet[:, 0]).mean() == pytest.approx(v["span"] / 2, rel=0.05)
    seat = by["seat"].vertices
    assert seat[:, 2].min() == pytest.approx(v["height"] - v["rope"], abs=0.05)
    deck = by["platform deck"].vertices
    assert deck[:, 2].max() == pytest.approx(v["platform"], abs=0.01)
    wide = _by(key, {"span": 6.0, "height": 18.0, "rope": 15.0, "platform": 4.0})
    assert _all(wide.values())[:, 2].max() == pytest.approx(18.0, rel=0.01)
    P = wide["poles"].vertices
    assert np.abs(P[P[:, 2] < 0.05][:, 0]).mean() == pytest.approx(3.0, rel=0.05)
    assert wide["platform deck"].vertices[:, 2].max() == pytest.approx(4.0, abs=0.01)


def test_melanau_tibou_swing_lashings_are_tight_on_the_poles():
    """Each wrap lies on the pole it binds: no ring stands loose round a thinner pole."""
    by = _by("melanau_tibou_swing")
    v = ds.design("melanau_tibou_swing").values()
    held = _components([by["poles"], by["crossbar"], by["struts"]])
    for c in _components([by["lashings"]]):
        if c.V[:, 2].min() < v["platform"] + 0.8:  # the ladder's lashings
            continue
        r = 0.5 * max(np.ptp(c.V[:, 0]), np.ptp(c.V[:, 1]))
        assert any(_touch(c, p, 0.0015) for p in held), c.V.mean(0)
        if np.ptp(c.V[:, 2]) < 0.06:  # a level wrap round an upright pole: no wider than the pole and its cord
            assert r < 0.15 + 0.03, c.V.mean(0)


# ------------------------------------------------------------------ the Terendak hat roof
def test_terendak_cone_roof_is_a_flared_cone_on_a_ring_of_columns():
    key = "terendak_cone_roof"
    v = ds.design(key).values()
    by = _by(key)
    assert {"floor", "columns", "capitals", "ring beam", "rafters", "purlins", "roof", "ribs", "bands",
            "band motifs", "rim", "apex knob"} <= set(by)
    R = by["roof"].vertices
    assert np.ptp(R[:, 0]) == pytest.approx(v["diameter"], rel=0.02)
    assert np.ptp(R[:, 2]) == pytest.approx(v["rise"] + 0.0, rel=0.06)  # rim to apex
    assert _pieces(by["bands"]) == 4
    C = by["columns"].vertices
    assert C[:, 2].max() == pytest.approx(v["column"], rel=0.01)
    n_cols = _pieces(by["columns"])
    assert n_cols >= 8
    plain = _by(key, {"rings": 0})
    assert "bands" not in plain and "band motifs" not in plain
    big = _by(key, {"diameter": 36.0, "rings": 8})
    assert _pieces(big["columns"]) > n_cols and _pieces(big["bands"]) == 8
    assert np.ptp(big["roof"].vertices[:, 0]) == pytest.approx(36.0, rel=0.02)
    # a straight cone (no flare) lies on its chord, a flared one sags below it (concave, like the hat)
    for flare, below in ((0.0, False), (1.0, True)):
        R = _by(key, {"flare": flare})["roof"].vertices
        r = np.hypot(R[:, 0], R[:, 1])
        mid = np.abs(r - 0.5 * r.max()) < 0.03 * r.max()  # halfway out to the rim
        chord = R[:, 2].max() - (R[:, 2].max() - R[:, 2].min()) * 0.5
        if below:
            assert R[mid, 2].max() < chord - 0.1
        else:
            assert R[mid, 2].max() == pytest.approx(chord, abs=0.3)


def test_terendak_cone_roof_rafters_are_round_under_slim_purlins():
    """From below: round rafters, the purlin rings lying on them (not deeper shelves wrapped round them)."""
    by = _by("terendak_cone_roof")
    raf = _components([by["rafters"]])
    assert min(len(c.V) for c in raf) >= 12 * 8  # many-sided round poles, not square sticks
    RV = np.vstack([c.V for c in raf])
    rr = np.hypot(RV[:, 0], RV[:, 1])
    for p in _components([by["purlins"]]):
        rp = np.hypot(p.V[:, 0], p.V[:, 1]).mean()
        near = np.abs(rr - rp) < 0.8
        centre = np.polyval(np.polyfit(rr[near], RV[near, 2], 1), rp)  # the rafters' middle where this purlin lies
        assert p.V[:, 2].min() > centre - 0.01  # the purlin lies on them, not round them
        assert np.ptp(p.V[:, 2]) < 0.35


def test_terendak_cone_roof_band_diamonds_keep_their_shape_on_small_rings():
    """The band diamonds are sized in metres along the ring, so an inner ring's diamonds are no wider than tall."""
    by = _by("terendak_cone_roof")
    for c in _components([by["band motifs"]]):
        r = np.hypot(c.V[:, 0], c.V[:, 1])
        a = np.unwrap(np.arctan2(c.V[:, 1], c.V[:, 0]))
        along = np.ptp(a) * r.mean()
        assert along < 1.6 * np.ptp(r) + 0.02


# ------------------------------------------------------------------ the paving medallion
def test_dayak_motif_paving_medallion_is_round_flat_and_in_its_colours():
    key = "dayak_motif_paving_medallion"
    v = ds.design(key).values()
    by = _by(key)
    V = _all(by.values())
    assert np.ptp(V[:, 0]) == pytest.approx(v["diameter"], rel=0.02)
    assert np.ptp(V[:, 1]) == pytest.approx(v["diameter"], rel=0.02)
    assert V[:, 2].max() == pytest.approx(L9.PAVE_TOP) and V[:, 2].min() >= -0.06
    assert "bed" in by
    stones = [k for k in by if k.endswith(" stones")]
    assert len(stones) == 3
    for n in (2, 4):
        assert len([k for k in _by(key, {"colours": n}) if k.endswith(" stones")]) == n
    count = sum(_pieces(by[k]) for k in stones)
    more = _by(key, {"rings": 7})
    assert sum(_pieces(p) for k, p in more.items() if k.endswith(" stones")) > count
    petals = _by(key, {"petals": 12, "style": 0})
    assert _pieces(petals["red motif"]) == 12  # one cut stone a petal
    for style in (1, 2):
        assert any(k.endswith(" motif") for k in _by(key, {"style": style}))


@pytest.mark.parametrize("style", (0, 1, 2))
def test_dayak_motif_paving_medallion_uses_only_the_chosen_colours(style):
    key = "dayak_motif_paving_medallion"
    for n in (2, 3, 4):
        parts = ds.build(key, {"colours": n, "style": style})
        stone = {p.color for p in parts if ds.part_word(ds.design(key).name, p) not in ("bed", "grout")}
        assert len(stone) == n, (style, n)


def test_dayak_motif_paving_medallion_star_rays_fill_the_disc():
    """The compass star's rays are wide at their base and a second, shorter set sits between them."""
    by = _by("dayak_motif_paving_medallion", {"style": 1, "petals": 8})
    v = ds.design("dayak_motif_paving_medallion").values()
    motif = [p for k, p in by.items() if k.endswith(" motif")]
    rays = sum(_pieces(p) for p in motif)
    assert rays >= 2 * 2 * 8  # long and short rays, each split light and dark
    rm = 0.42 * v["diameter"] / 2
    area = 0.0
    for p in motif:  # the motif's area seen from above
        V, F = np.asarray(p.vertices), np.asarray(p.faces)
        t = V[F]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area += 0.5 * n[n[:, 2] > 0, 2].sum()
    assert area > 0.3 * math.pi * rm ** 2


# ------------------------------------------------------------------ the lamp post
def test_dayak_motif_lamp_post_has_a_lantern_on_each_arm_and_a_motif_band():
    key = "dayak_motif_lamp_post"
    v = ds.design(key).values()
    by = _by(key)
    assert {"base", "door", "post", "collars", "motif band", "arms", "hornbill heads", "beaks", "casques", "eyes",
            "pupils", "neck collars", "lantern frames", "lantern glass", "lamps", "finial"} <= set(by)
    V = _all(by.values())
    assert V[:, 2].max() == pytest.approx(v["height"], rel=0.01)
    B = by["base"].vertices
    assert np.ptp(B[:, 0]) == pytest.approx(v["base"], rel=0.02)
    assert _pieces(by["lamps"]) == 2
    four = _by(key, {"arms": 4, "style": 1, "band": 0.0, "height": 9.0})
    assert _pieces(four["lamps"]) == 4 and "fern scrolls" in four and "hornbill heads" not in four
    assert "motif band" not in four
    assert _all(four.values())[:, 2].max() == pytest.approx(9.0, rel=0.01)
    band = by["motif band"].vertices
    assert np.ptp(band[:, 2]) == pytest.approx(v["band"], rel=0.05)


def test_dayak_motif_lamp_post_band_is_dense_with_curls_and_fits_a_short_post():
    key = "dayak_motif_lamp_post"
    v = ds.design(key).values()
    by = _by(key)
    # at least six curl units round the sleeve in near-square cells, row on row up the band
    rows = max(1, round(v["band"] / (2 * math.pi * 0.1 / 6)))
    assert _pieces(by["motif band"]) >= 6 * rows * 3
    short = _by(key, {"height": 3.0, "band": 1.2})
    assert np.ptp(short["motif band"].vertices[:, 2]) >= 0.35  # not squeezed to a sliver


def test_dayak_motif_lamp_post_hornbill_heads_are_carved_in_relief():
    """Head, beak ridge, casque and eye ring stand at different depths (not one flat cut-out)."""
    by = _by("dayak_motif_lamp_post", {"arms": 1})

    def thick(part):  # across the head (the arm runs along x when there is one arm)
        return np.ptp(part.vertices[:, 1])

    assert thick(by["hornbill heads"]) >= 0.07
    assert thick(by["eyes"]) > thick(by["hornbill heads"]) - 0.005
    assert thick(by["casques"]) > 0.05 and thick(by["beaks"]) > 0.05
    assert _pieces(by["casques"]) >= 2  # the casque and its raised ridge
    assert len(by["hornbill heads"].faces) + len(by["casques"].faces) + len(by["beaks"].faces) >= 500


def test_dayak_motif_lamp_post_lanterns_hang_from_the_beaks():
    by = _by("dayak_motif_lamp_post")
    beak = _components([by["beaks"]])
    frames = _components([by["lantern frames"]])
    # the chain's first link runs through each beak (one beak a lamp, two lamps)
    assert sum(any(_touch(b, f, 0.0015) for f in frames) for b in beak) >= 2


# ------------------------------------------------------------------ the gong rack
def test_dayak_gong_rack_hangs_its_gongs_on_rattan_loops():
    key = "dayak_gong_rack"
    v = ds.design(key).values()
    by = _by(key)
    assert {"feet", "posts", "scroll tops", "top beam", "carving", "stretcher", "rattan loops", "gongs",
            "gong bosses", "beaters"} <= set(by)
    V = _all(by.values())
    assert V[:, 2].max() == pytest.approx(v["height"], rel=0.01)
    assert np.ptp(V[:, 0]) == pytest.approx(v["length"], rel=0.02)
    assert _pieces(by["gong bosses"]) == 4
    G = by["gongs"].vertices
    assert G[:, 2].min() > 0.05  # they hang clear of the floor
    eight = _by(key, {"gongs": 8, "length": 4.0})
    assert _pieces(eight["gong bosses"]) == 8
    assert np.ptp(_all(eight.values())[:, 0]) == pytest.approx(4.0, rel=0.02)
    one = _by(key, {"gongs": 1})
    assert _pieces(one["gong bosses"]) == 1


@pytest.mark.parametrize("values", ({}, {"length": 4.0, "gongs": 8, "largest": 1.0, "height": 2.2},
                                    {"largest": 0.85}, {"largest": 0.5}))
def test_dayak_gong_rack_largest_gong_follows_its_slider(values):
    key = "dayak_gong_rack"
    v = {**ds.design(key).values(), **values}
    gongs = _components([_by(key, values)["gongs"]])
    biggest = max(np.ptp(c.V[:, 0]) for c in gongs)
    assert biggest == pytest.approx(v["largest"], rel=0.02)
    xs = sorted((c.V[:, 0].min(), c.V[:, 0].max(), c.V[:, 1].mean()) for c in gongs)
    for a, b in zip(xs, xs[2:]):  # gongs in the same row do not run into each other
        assert a[1] <= b[0] + 1e-6


def test_dayak_gong_rack_posts_are_round_and_both_faces_are_painted():
    by = _by("dayak_gong_rack")
    for c in _components([by["posts"]]):
        assert len(c.V) >= 2 * 12
    paint = by["carving paint"].vertices
    assert paint[:, 1].min() < -0.05 and paint[:, 1].max() > 0.05


# ------------------------------------------------------------------ the Penan hut
def test_penan_lamin_hut_stands_on_crooked_poles_under_a_leaf_roof():
    key = "penan_lamin_hut"
    v = ds.design(key).values()
    by = _by(key)
    assert {"posts", "bearers", "joists", "floor", "lashings", "rafters", "purlins", "leaves", "ladder",
            "hearth", "firewood"} <= set(by)
    F = by["floor"].vertices
    assert F[:, 2].max() == pytest.approx(v["platform"], abs=0.01)
    assert np.ptp(F[:, 0]) == pytest.approx(v["width"], rel=0.02)
    assert np.ptp(F[:, 1]) == pytest.approx(v["depth"], rel=0.02)
    leaves = _pieces(by["leaves"])
    assert leaves >= 150
    assert "ridge" not in by
    gable = _by(key, {"roof": 1, "width": 5.0})
    assert "ridge" in gable and _pieces(gable["leaves"]) > leaves
    posts = by["posts"].vertices
    assert posts[:, 2].min() == pytest.approx(0.0, abs=0.01)
    assert _pieces(by["ladder"]) == 1
    assert _pieces(by["floor"]) >= v["width"] / 0.08  # slats with gaps between them


def test_penan_lamin_hut_lashings_bind_the_posts_tightly():
    by = _by("penan_lamin_hut")
    posts = _components([by["posts"]])
    for c in _components([by["lashings"]]):
        if np.ptp(c.V[:, 2]) < 0.03:  # a flat wrap round an upright post: tight on it
            assert any(_touch(c, p, 0.0015) for p in posts), c.V.mean(0)
            assert np.ptp(c.V[:, 0]) / 2 < 0.055 + 0.016  # the post's radius and the cord round it


# ------------------------------------------------------------------ the Kelirieng
def test_punan_kelirieng_capstone_trunk_is_carved_all_round_under_its_capstone():
    key = "punan_kelirieng_capstone"
    v = ds.design(key).values()
    by = _by(key)
    assert {"mound", "trunk", "rings", "carving", "carving detail", "chamber", "bearers", "capstone",
            "pegs", "edge carving"} <= set(by)
    V = _all(by.values())
    assert V[:, 2].max() == pytest.approx(v["height"], rel=0.01)
    C = by["capstone"].vertices
    assert np.ptp(C[:, 0]) == pytest.approx(v["cap"], rel=0.02) and np.ptp(C[:, 1]) == pytest.approx(v["cap"], rel=0.02)
    T = by["trunk"].vertices
    assert np.ptp(T[:, 0]) == pytest.approx(v["diameter"], rel=0.05)
    K = by["carving"].vertices
    r = np.hypot(K[:, 0], K[:, 1])
    assert r.max() == pytest.approx(v["diameter"] / 2 + v["relief"], rel=0.03)
    ang = np.degrees(np.arctan2(K[:, 1], K[:, 0]))
    assert len(np.unique(np.floor((ang % 360.0) / 30.0) % 12)) == 12  # all the way round
    assert _pieces(by["carving"]) >= 40
    flat = _by(key, {"relief": 0.0})
    assert "carving" not in flat and "carving detail" not in flat
    tall = _by(key, {"height": 12.0, "cap": 3.0})
    assert _all(tall.values())[:, 2].max() == pytest.approx(12.0, rel=0.01)


def test_punan_kelirieng_capstone_carving_is_dense_and_deep():
    """Eight or more interlocking curl units round each tier, two or more tiers a register, a second level of
    relief standing above the first, and the rings' notches cut into them."""
    key = "punan_kelirieng_capstone"
    v = ds.design(key).values()
    by = _by(key)
    R = v["diameter"] / 2
    assert "notches" not in by  # cut into the rings, not painted on
    D = by["carving detail"].vertices
    assert np.hypot(D[:, 0], D[:, 1]).max() >= R + 1.5 * v["relief"]
    tiers = L9.kelirieng_tiers(v)
    assert tiers["units"] >= 8 and tiers["tiers"] >= 2
    eyes = _pieces(by["carving eyes"])
    assert eyes >= tiers["registers"] * tiers["tiers"] * tiers["units"] * 2
    Rg = by["rings"].vertices
    rr = np.hypot(Rg[:, 0], Rg[:, 1])
    outer = rr[rr > R + 0.005]
    assert outer.max() - np.percentile(outer, 5) >= 0.02  # V-notches cut 2 cm or more into the rings
    E = by["edge carving"].vertices
    assert np.abs(E[:, 0]).max() - v["cap"] / 2 >= 0.04  # a deep carved band round the capstone


# ------------------------------------------------------------------ the longboat
def test_river_longboat_hull_and_its_seats():
    key = "river_longboat"
    v = ds.design(key).values()
    by = _by(key)
    assert {"hull", "strakes", "ribs", "gunwales", "seats", "floorboards", "stems", "prow carving",
            "painted bands", "motor", "propeller", "paddles"} <= set(by)
    V = _all(by.values())
    assert np.ptp(V[:, 0]) == pytest.approx(v["length"], rel=0.02)
    assert V[:, 2].min() == pytest.approx(0.0, abs=0.01)
    H = by["hull"].vertices
    assert np.ptp(H[:, 1]) == pytest.approx(v["beam"], rel=0.03)
    assert _pieces(by["seats"]) == 8
    assert "canopy" not in by
    ends = H[np.abs(H[:, 0]) > 0.45 * v["length"]][:, 2].max()
    mid = H[np.abs(H[:, 0]) < 0.1 * v["length"]][:, 2].max()
    assert ends > mid + v["sweep"] * 0.8  # the upswept bow and stern
    big = _by(key, {"seats": 14, "canopy": 1, "length": 20.0})
    assert _pieces(big["seats"]) == 14 and "canopy" in big
    assert np.ptp(_all(big.values())[:, 0]) == pytest.approx(20.0, rel=0.02)
    assert _pieces(by["ribs"]) >= v["length"] / 0.7


@pytest.mark.parametrize("values", ({}, {"length": 22.0, "beam": 2.0, "sweep": 1.2}, {"length": 6.0, "beam": 0.8}))
def test_river_longboat_bow_and_stern_come_to_a_point(values):
    key = "river_longboat"
    v = {**ds.design(key).values(), **values}
    H = _by(key, values)["hull"].vertices
    x0, x1 = H[:, 0].min(), H[:, 0].max()
    for end in (H[H[:, 0] > x1 - 0.02 * (x1 - x0)], H[H[:, 0] < x0 + 0.02 * (x1 - x0)]):
        assert np.ptp(end[:, 1]) < 0.05  # pointed in plan
        assert end[:, 2].min() > 0.5 * v["sweep"]  # raked up from the keel into the stem
    assert x1 - x0 == pytest.approx(v["length"], rel=0.02)


# ------------------------------------------------------------------ the longboat shed
def _shed_measures(values=None):
    by = _by("river_longboat_shed", values)
    P, W, B = by["posts"].vertices, by["wall plates"].vertices, by["bank"].vertices
    return by, P, W, B


def test_river_longboat_shed_stands_level_on_the_bank():
    key = "river_longboat_shed"
    for values in ({}, {"length": 25.0, "slope": 25, "width": 6.0, "eave": 3.5}, {"length": 8.0, "slope": 5}):
        v = {**ds.design(key).values(), **values}
        by, P, W, B = _shed_measures(values)
        assert {"bank", "water", "posts", "wall plates", "tie beams", "rafters", "purlins", "ridge", "runners",
                "rollers"} <= set(by)
        top = B[:, 2].max()  # the bank's level top
        assert top <= 1.3  # a low bank, not a cliff of earth
        assert np.ptp(P[:, 0]) == pytest.approx(v["length"], rel=0.03)
        assert P[:, 0].mean() == pytest.approx(0.0, abs=0.05)  # the model is centred on the shed
        assert P[:, 2].min() == pytest.approx(top - 0.04, abs=0.01)  # every post stands on the bank's top
        assert W[:, 2].max() - top == pytest.approx(v["eave"], abs=0.02)  # the eave above the ground under it
        assert np.ptp(W[:, 2]) < 0.2  # the wall plates are level
        assert np.ptp(by["ridge"].vertices[:, 2]) < 0.2  # and so is the ridge
        assert np.ptp(P[:, 1]) == pytest.approx(v["width"], rel=0.01)  # the shed's width, post face to post face
        Wy = np.unique(np.round(W[:, 1], 3))
        assert Wy.max() - Wy.min() == pytest.approx(v["width"] - 0.03, abs=0.02)


def test_river_longboat_shed_slipway_runs_down_into_the_river():
    key = "river_longboat_shed"
    for values in ({}, {"slope": 5}, {"slope": 25, "length": 25.0}):
        v = {**ds.design(key).values(), **values}
        by = _by(key, values)
        R = by["runners"].vertices
        water = by["water"].vertices
        P = by["posts"].vertices
        assert R[:, 0].max() >= water[:, 0].min() + 0.2  # the runners reach the water
        assert R[:, 0].max() > P[:, 0].max() + 1.0  # past the shed's open river end
        # the rollers lying on the slope (between the bank's edge past the shed and the water) are on its line
        C = np.array([c.V.mean(0) for c in _components([by["rollers"]])])
        on = C[(C[:, 0] > P[:, 0].max() + 0.7) & (C[:, 0] < water[:, 0].min() + 0.3)]
        assert len(on) >= 2
        k = np.polyfit(on[:, 0], on[:, 2], 1)[0]
        assert math.degrees(math.atan(-k)) == pytest.approx(v["slope"], abs=1.5)
        assert _pieces(by["rollers"]) >= v["length"] / 1.2
    zinc = _by(key, {"roof": 1, "boat": 0})
    assert "zinc" in zinc and "atap" not in zinc and not any(k.startswith("boat") for k in zinc)


def test_river_longboat_shed_boat_rests_level_on_the_rollers():
    by = _by("river_longboat_shed")
    hull = _components([by["boat hull"]])[0]
    rollers = _components([by["rollers"]])
    assert np.ptp(hull.V[:, 2]) < 2.0
    assert sum(_touch(hull, r, 0.0015) for r in rollers) >= 1
