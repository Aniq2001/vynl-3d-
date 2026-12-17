"""Longhouse pieces, part 5 (design_sw_long5.py): carved beam and rafter ends, an Orang Ulu carved post, a salong's
painted end panel, a bay of a tall-stilt Orang Ulu longhouse, a rice barn with rat guards, a salong burial vault on
posts, a Kelabit engraved boulder, a dolmen and a standing stone. Each builds at its smallest and largest sizes,
follows its sliders, has named parts, is detailed (many real members) and stays in its triangle budget; and each
shows in the Longhouse kind of the Designs panel."""
import math
import time

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from postterra_sketchmapper import design_sw_long5 as sp
from postterra_sketchmapper import designs as ds

KEYS = ("ou_beam_end_carving", "ou_carved_tiang_post", "ou_salong_end_panel", "ou_tall_stilt_longhouse_bay",
        "ou_rice_barn_lepau", "ou_salong_mausoleum", "kelabit_batuh_narit_boulder", "kelabit_dolmen_batuh_nangan",
        "kelabit_menhir_batuh_sinuped")


def _build(key, **v):
    return ds.build(key, v)


def _word_parts(key, **v) -> dict:
    name = ds.design(key).name
    return {ds.part_word(name, p): p for p in _build(key, **v)}


def _part(key, word, **v):
    return _word_parts(key, **v)[word]


def _all(parts):
    return np.vstack([np.asarray(p.vertices, float) for p in parts])


def _extent(V, axis: int) -> float:
    V = np.asarray(V, float)
    return float(V[:, axis].max() - V[:, axis].min())


def _tris(parts) -> int:
    return sum(len(p.faces) for p in parts)


def _pieces(part) -> int:
    """How many separate closed pieces a part is made of."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[0]


def _front_hits(parts_by_word, xs, z):
    """For points (x, z) along a row: the word of the part first met looking along +y from in front, and the y
    there (nan where nothing is met)."""
    tris, words = [], []
    for w, p in parts_by_word.items():
        T = np.asarray(p.vertices, float)[np.asarray(p.faces)]
        keep = (T[:, :, 2].min(axis=1) <= z) & (T[:, :, 2].max(axis=1) >= z)
        tris.append(T[keep])
        words += [w] * int(keep.sum())
    T = np.vstack(tris)
    words = np.asarray(words)
    a, b, c = T[:, 0][:, [0, 2]], T[:, 1][:, [0, 2]], T[:, 2][:, [0, 2]]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    ok = np.abs(det) > 1e-14
    T, a, b, c, det, words = T[ok], a[ok], b[ok], c[ok], det[ok], words[ok]
    out_w, out_y = [], []
    for x in xs:
        px, pz = x - a[:, 0], z - a[:, 1]
        l1 = (px * (c[:, 1] - a[:, 1]) - pz * (c[:, 0] - a[:, 0])) / det
        l2 = ((b[:, 0] - a[:, 0]) * pz - (b[:, 1] - a[:, 1]) * px) / det
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9)
        if not inside.any():
            out_w.append(None)
            out_y.append(np.nan)
            continue
        y = (1 - l1 - l2) * T[:, 0, 1] + l1 * T[:, 1, 1] + l2 * T[:, 2, 1]
        i = np.flatnonzero(inside)[np.argmin(y[inside])]
        out_w.append(words[i])
        out_y.append(y[i])
    return np.asarray(out_w, object), np.asarray(out_y)


def _surface_distance(points, parts, near: float = 0.3) -> np.ndarray:
    """How far each of *points* is from the surface of *parts* (sampled finely; exact to about a centimetre)."""
    from scipy.spatial import cKDTree

    P = np.asarray(points, float)
    lo, hi = P.min(axis=0) - near, P.max(axis=0) + near
    samples = []
    k = 6
    bary = np.array([(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)])
    for p in parts:
        T = np.asarray(p.vertices, float)[np.asarray(p.faces)]
        keep = ((T.max(axis=1) >= lo) & (T.min(axis=1) <= hi)).all(axis=1)
        T = T[keep]
        samples.append((T[:, None, 0] * (1 - bary.sum(axis=1))[None, :, None] + T[:, None, 1] * bary[None, :, :1]
                        + T[:, None, 2] * bary[None, :, 1:]).reshape(-1, 3))
    return cKDTree(np.vstack(samples)).query(P)[0]


def _lows(key):
    return {p.key: p.lo for p in ds.design(key).params}


def _highs(key):
    return {p.key: p.hi for p in ds.design(key).params}


# ------------------------------------------------------------------ every piece
def test_the_pieces_are_in_the_longhouse_kind():
    assert tuple(d.key for d in sp.DESIGNS) == KEYS
    assert set(KEYS) <= set(ds.BUILDERS)
    for d in sp.DESIGNS:
        assert d.category == "Longhouse" and ds.design(d.key) is d
        assert 2 <= len(d.params) <= 6 and d.tip.strip() and d.name
        for p in d.params:
            assert p.lo <= p.default <= p.hi
            if p.step == 1:
                assert p.unit in ("", "°") and p.decimals == 0
    assert {d.key: d.place for d in sp.DESIGNS} == {
        "ou_beam_end_carving": "facade", "ou_carved_tiang_post": "ground", "ou_salong_end_panel": "facade",
        "ou_tall_stilt_longhouse_bay": "ground", "ou_rice_barn_lepau": "ground", "ou_salong_mausoleum": "ground",
        "kelabit_batuh_narit_boulder": "ground", "kelabit_dolmen_batuh_nangan": "ground",
        "kelabit_menhir_batuh_sinuped": "ground"}


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_builds_named_and_in_budget(key):
    ds.build(key)  # warm (imports, caches)
    t = time.perf_counter()
    parts = ds.build(key)
    assert time.perf_counter() - t < 2.0, key
    assert 3_000 < _tris(parts) < 150_000, (key, _tris(parts))  # detailed, but drawn smoothly
    name = ds.design(key).name
    for p in parts:
        word = ds.part_word(name, p)
        assert word and not word.startswith("part ") and not word[-1].isdigit(), p.name
    for vals in (_lows(key), _highs(key)):
        parts = ds.build(key, vals)
        V = _all(parts)
        assert np.isfinite(V).all() and len(V)
        assert _tris(parts) < 400_000, (key, _tris(parts))
    for k in ds.design(key).params:  # each slider at its top on its own
        assert _tris(ds.build(key, {k.key: k.hi})) < 400_000, (key, k.key)


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_is_the_same_every_time(key):
    a, b = _all(ds.build(key)), _all(ds.build(key))
    assert a.shape == b.shape and np.array_equal(a, b)  # irregularities come from a fixed seed


# ------------------------------------------------------------------ carved beam ends
def test_beam_ends_follow_count_spacing_section_and_projection():
    key = "ou_beam_end_carving"
    v = dict(projection=0.5, section=0.2, width=8.0, count=7)
    words = _word_parts(key, **v)
    V = _all(words.values())
    assert _extent(V, 0) == pytest.approx(8.0, rel=1e-6)  # the row is as long as asked
    E = np.asarray(words["beams"].vertices)
    assert _extent(E, 0) == pytest.approx(8.0 - 2 * sp.PLATE_OVER, rel=1e-6)  # the beams spread evenly over it
    assert V[:, 1].min() == pytest.approx(-0.5, abs=1e-6) and V[:, 1].max() <= 1e-9
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert V[:, 2].max() > (sp.PLATE + 1.0) * 0.2 * 1.25  # the scroll curls up above the beam
    assert {"beams", "carved heads", "curls", "eyes", "pupils", "teeth", "tongue", "relief", "lashings", "pegs",
            "wall plate"} <= set(words)
    assert _pieces(words["beams"]) == 7 and _pieces(words["eyes"]) == 14 and _pieces(words["pegs"]) == 7
    assert _pieces(words["lashings"]) == 7 * sp.WRAPS
    assert _pieces(_part(key, "beams", width=8.0, count=23)) == 23
    assert _pieces(_part(key, "beams", width=2.0, section=0.2, count=40)) == 7  # no closer than 5 cm apart
    # the head scales with the section: a beam twice as thick has a scroll twice as tall
    t1 = _all(_build(key, projection=0.8, section=0.12))[:, 2].max()
    t2 = _all(_build(key, projection=0.8, section=0.24))[:, 2].max()
    assert t2 == pytest.approx(2 * t1, rel=0.02)


def _one_beam(word, **v):
    """The vertices of *word* of the right-hand beam of a row of two (its middle moved to x = 0)."""
    v = {"width": 3.0, "count": 2, **v}
    V = np.asarray(_part("ou_beam_end_carving", word, **v).vertices)
    B = np.asarray(_part("ou_beam_end_carving", "beams", **v).vertices)
    xc = (B[B[:, 0] > 0, 0].max() + B[B[:, 0] > 0, 0].min()) / 2
    V = V[V[:, 0] > 0] - (xc, 0.0, 0.0)
    return V


def test_beam_end_heads_are_carved_in_the_round():
    P, s = 0.6, 0.25
    k = min(s, P / 1.5)
    zb = sp.PLATE * s
    head = _one_beam("carved heads", projection=P, section=s)
    # the snout narrows to its tip: it is shaped across the beam, not one side view pushed straight through
    tip = head[head[:, 1] < -(P - 0.12 * k)]
    back = head[(head[:, 1] > -(P - 0.8 * k)) & (head[:, 1] < -(P - 0.95 * k))]
    assert _extent(tip, 0) < 0.75 * s and _extent(back, 0) > 0.9 * s
    # the curl is a swept, tapering scroll narrower than the beam, rising over its top
    curl = _one_beam("curls", projection=P, section=s)
    assert _extent(curl, 0) < 0.6 * s and curl[:, 2].max() > zb + s + 0.3 * k
    # its cross-sections are round (a tube), so seen from above it is not a full-width cylinder
    assert len(np.unique(np.round(curl[:, 0], 4))) > 20
    # the beam's edges are chamfered: a slice through it has eight corners, not four
    B = _one_beam("beams", projection=P, section=s)
    sl = B[np.isclose(B[:, 1], B[:, 1].max())]
    assert len(np.unique(np.round(sl[:, [0, 2]], 5), axis=0)) >= 8
    # carving on the top (scales over the crown) and at the snout's end (nostril curls), not only on the sides
    R = _one_beam("relief", projection=P, section=s)
    top = R[(R[:, 2] > zb + s - 1e-3) & (np.abs(R[:, 0]) < 0.35 * s) & (R[:, 1] > -(P - 0.5 * k))]
    assert len(top) > 50
    assert len(R[R[:, 1] < -(P - 0.1 * k)]) > 20


def test_beam_ends_draw_a_readable_tile():
    d = ds.design("ou_beam_end_carving")
    v = d.values()
    assert v["width"] <= 4.0 and v["count"] <= 4 and v["section"] >= 0.2  # a few big heads, not a long strip
    parts = ds.build("ou_beam_end_carving", v)
    assert 3_000 < _tris(parts) < 150_000
    assert _tris(ds.build("ou_beam_end_carving", _highs("ou_beam_end_carving"))) < 400_000


# ------------------------------------------------------------------ carved post
def test_the_carved_post_follows_height_diameter_bands_and_facets():
    key = "ou_carved_tiang_post"
    words = _word_parts(key, height=4.0, diameter=0.5, bands=5, facets=8)
    V = _all(words.values())
    assert V[:, 2].max() == pytest.approx(4.0, abs=1e-6) and V[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert {"post", "painted bands", "spiral carving", "band rims", "collar", "bracket head", "head carving", "pegs",
            "rattan wraps", "foot stone"} <= set(words)
    P = np.asarray(words["post"].vertices)
    assert _extent(P, 0) == pytest.approx(0.5 * 1.06, rel=1e-6)  # the flared foot of the shaft
    assert _pieces(words["painted bands"]) == 5 and _pieces(words["band rims"]) == 10
    assert _pieces(words["rattan wraps"]) == 2 * sp.TURNS
    # the carving lies on the post's faces, standing out of them but not floating off
    C = np.asarray(words["spiral carving"].vertices)
    r = np.hypot(C[:, 0], C[:, 1])
    assert r.max() < 0.25 + 0.03 and r.min() > 0.25 * math.cos(math.pi / 8) - 0.01
    for n in (6, 12):
        Q = np.asarray(_part(key, "post", facets=n).vertices)
        rr = np.hypot(Q[:, 0], Q[:, 1])
        angles = np.round(np.degrees(np.arctan2(Q[rr > 1e-6, 1], Q[rr > 1e-6, 0])) % 360, 3)
        assert len(set(angles)) == n
    more = _part(key, "spiral carving", bands=8)
    assert len(more.faces) > len(_part(key, "spiral carving", bands=2).faces)


# ------------------------------------------------------------------ salong end panel
def test_the_end_panel_follows_its_sizes_relief_and_gable():
    key = "ou_salong_end_panel"
    words = _word_parts(key, width=1.4, height=1.6, relief=0.02, rise=0.3)
    V = _all(words.values())
    assert _extent(V, 0) == pytest.approx(1.4, rel=1e-6)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6) and V[:, 2].max() == pytest.approx(1.6, abs=1e-6)
    assert V[:, 1].max() <= 1e-9 and V[:, 1].min() == pytest.approx(-(sp.BOARD + 0.02), abs=1e-6)
    assert {"board", "tenons", "pegs", "border", "black ground", "scrolls", "red details", "pupils"} <= set(words)
    assert _pieces(words["tenons"]) == 2 and _pieces(words["pegs"]) == 2
    S = np.asarray(words["scrolls"].vertices)
    assert S[:, 0].min() == pytest.approx(-S[:, 0].max(), abs=2e-3)  # the scrolls are symmetrical
    assert _pieces(words["scrolls"]) >= 8 and len(words["scrolls"].faces) > 2000  # a full motif, not a cut-out
    for rise in (0.0, 0.3):
        B = np.asarray(_part(key, "board", width=1.4, height=1.6, rise=rise).vertices)
        edge = B[np.isclose(np.abs(B[:, 0]), 0.7)]
        assert edge[:, 2].max() == pytest.approx(1.6 - rise, abs=1e-6)  # the sides stop where the gable starts
    B = np.asarray(_part(key, "board", width=1.4).vertices)
    assert np.isclose(np.abs(B[:, 0]), 0.7 - sp.SLOT).any()  # the slots the wall planks go in
    flat = _all(_build(key, relief=0.0))
    assert flat[:, 1].min() == pytest.approx(-(sp.BOARD + sp.PAINT), abs=1e-6)  # paint shows even with no relief


# ------------------------------------------------------------------ tall-stilt longhouse bay
def test_the_longhouse_bay_follows_bays_width_depth_and_stilts():
    key = "ou_tall_stilt_longhouse_bay"
    v = dict(stilt=4.0, bay=4.0, gallery=6.0, bays=3)
    words = _word_parts(key, **v)
    assert {"posts", "cross beams", "tie beams", "braces", "joists", "floor", "platform", "walls", "wall posts",
            "doors", "door frames", "railing", "rafters", "purlins", "shingle roof", "ridge", "barge boards",
            "finials", "ladder"} <= set(words)
    assert _pieces(words["posts"]) == 4 * sp.ROWS
    assert _pieces(words["doors"]) == 3
    P = np.asarray(words["posts"].vertices)
    assert _extent(P, 0) == pytest.approx(3 * 4.0 + sp.POST, rel=1e-6)
    assert P[:, 2].max() == pytest.approx(4.0, abs=1e-6) and P[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert _extent(words["shingle roof"].vertices, 0) == pytest.approx(3 * 4.0 + 2 * sp.GABLE_OVER, rel=1e-6)
    Fl = np.asarray(words["floor"].vertices)
    assert Fl[:, 2].max() == pytest.approx(4.0 + sp.FLOOR, abs=1e-6)
    assert _extent(Fl, 1) == pytest.approx(6.0 + sp.ROOMS, rel=1e-6)
    assert _extent(words["platform"].vertices, 1) == pytest.approx(sp.PLATFORM, rel=1e-6)
    assert _pieces(words["shingle roof"]) > 2000  # real shingles, one by one
    assert _pieces(_part(key, "posts", bays=12)) == 13 * sp.ROWS
    V = _all(words.values())
    assert V[:, 2].min() >= -0.06 and abs(V[:, 0].mean()) < 0.5  # on the ground, round its middle


# ------------------------------------------------------------------ rice barn
def test_the_rice_barn_has_a_rat_guard_on_each_stilt():
    key = "ou_rice_barn_lepau"
    for length, n in ((2.5, 4), (4.5, 6)):
        words = _word_parts(key, width=2.0, length=length, stilt=1.5, disc=0.7, pitch=45)
        assert {"stilts", "rat guards", "tenons", "floor frame", "floor", "walls", "battens", "wall posts", "door",
                "door frame", "rafters", "purlins", "thatch roof", "ridge", "lashings", "gables",
                "step log"} <= set(words)
        assert _pieces(words["stilts"]) == n and _pieces(words["rat guards"]) == n
        assert np.asarray(words["stilts"].vertices)[:, 2].max() == pytest.approx(1.5, abs=1e-6)
        W = np.asarray(words["walls"].vertices)
        assert _extent(W, 0) == pytest.approx(2.0, rel=1e-6) and _extent(W, 1) == pytest.approx(length, rel=1e-6)
    disc = np.asarray(_part(key, "rat guards", disc=0.8, length=2.0).vertices)
    one = disc[disc[:, 0] < disc[:, 0].min() + 0.85]  # the discs on the left
    assert _extent(one[one[:, 1] < one[:, 1].min() + 0.85], 0) == pytest.approx(0.8, rel=1e-6)
    for pitch in (30, 55):
        R = np.asarray(_part(key, "thatch roof", width=2.0, pitch=pitch).vertices)
        rise = (1.0 + sp.BARN_OVER) * math.tan(math.radians(pitch)) + sp.THATCH_RISE
        assert _extent(R, 2) == pytest.approx(rise, abs=0.02)
    thatch = _part(key, "thatch roof")
    assert _pieces(thatch) >= 2 * 10  # layered rows of thatch on both sides


@pytest.mark.parametrize("pitch", (30, 45, 60))
def test_the_rice_barn_roof_is_layered_frame_purlins_thatch_and_ridge_cap(pitch):
    key = "ou_rice_barn_lepau"
    words = _word_parts(key, width=2.5, length=2.5, pitch=pitch)
    p = math.radians(pitch)
    nrm = np.array([-math.sin(p), 0.0, math.cos(p)])  # the left slope's outward normal

    def side(word, x_max=-0.3):
        V = np.asarray(words[word].vertices)
        return V[V[:, 0] < x_max] @ nrm

    rafters, purlins, thatch = side("rafters"), side("purlins"), side("thatch roof")
    assert rafters.max() <= purlins.max() - 0.02  # the purlins lie on the rafters ...
    assert thatch.min() >= purlins.max() - 1e-6  # ... and the thatch lies on the purlins, nothing poking through
    assert thatch.max() > purlins.max() + 2 * sp.THATCH  # layered rows, growing outwards
    # the ridge cap sits down on the top rows of thatch, not floating over them
    cap = side("ridge", x_max=-0.02)
    top = side("thatch roof", x_max=-0.02)
    assert cap.min() == pytest.approx(top.max(), abs=0.01)


# ------------------------------------------------------------------ salong burial vault
def test_the_salong_follows_posts_length_and_horns():
    key = "ou_salong_mausoleum"
    words = _word_parts(key, height=5.0, posts=3, length=2.5, pitch=50, horn=0.6)
    assert {"posts", "spiral carving", "sill", "vault", "planks", "end panels", "scrolls", "shingle roof", "ridge",
            "horns", "fascia", "eave boards", "barge boards"} <= set(words)
    assert _pieces(words["posts"]) == 3
    assert np.asarray(words["posts"].vertices)[:, 2].max() == pytest.approx(5.0, abs=1e-6)
    assert _extent(words["vault"].vertices, 0) == pytest.approx(2.5, rel=1e-6)
    for n in (1, 2, 4):
        assert _pieces(_part(key, "posts", posts=n)) == n
    top0 = _all(_build(key, horn=0.0))[:, 2].max()
    top1 = _all(_build(key, horn=0.9))[:, 2].max()
    assert top1 - top0 == pytest.approx(0.9, abs=1e-6)  # the horns rise their height over the ridge
    assert "horns" not in _word_parts(key, horn=0.0)
    assert _pieces(words["shingle roof"]) > 300
    # the eaves sweep up at the ends with the horns
    low = np.asarray(_part(key, "fascia", horn=0.0).vertices)
    high = np.asarray(_part(key, "fascia", horn=1.2).vertices)
    assert np.ptp(high[:, 2]) > np.ptp(low[:, 2]) + 0.3


# ------------------------------------------------------------------ engraved boulder
def test_the_boulder_follows_its_sizes_and_the_grooves_are_on_its_face():
    key = "kelabit_batuh_narit_boulder"
    words = _word_parts(key, length=3.0, height=2.0, groove=0.02, carving=1.2)
    assert {"boulder", "grooves", "lichen"} <= set(words)
    V = _all([words["boulder"], words["grooves"]])
    assert _extent(V, 0) == pytest.approx(3.0, rel=1e-6)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6) and V[:, 2].max() == pytest.approx(2.0, rel=1e-6)
    G = np.asarray(words["grooves"].vertices)
    assert _extent(G, 2) == pytest.approx(1.2, rel=0.02)
    assert _pieces(words["grooves"]) >= sp.FIGURE_PIECES
    small = _part(key, "grooves", carving=0.6)
    assert _extent(small.vertices, 2) == pytest.approx(0.6, rel=0.02)


@pytest.mark.parametrize("gd", (0.005, 0.02, 0.04))
def test_the_boulder_grooves_are_cut_into_the_stone_as_deep_as_asked(gd):
    key = "kelabit_batuh_narit_boulder"
    words = _word_parts(key, length=3.0, height=2.0, groove=gd, carving=1.2)
    face = sp.narit_face(3.0, 2.0)
    G = np.asarray(words["grooves"].vertices)
    xs = np.arange(G[:, 0].min(), G[:, 0].max(), 0.004)
    looked = {w: words[w] for w in ("boulder", "carved face", "grooves")}
    n_groove = n_stone = 0
    for f in (0.15, 0.35, 0.55, 0.75, 0.9):
        z = G[:, 2].min() + f * np.ptp(G[:, 2])
        w, y = _front_hits(looked, xs, z)
        depth = y - face(xs, np.full(len(xs), z))  # how far in from the face the eye meets stone
        g, st = w == "grooves", (w == "boulder") | (w == "carved face")
        assert np.allclose(depth[g], gd, atol=1.5e-3), (z, depth[g].min(), depth[g].max())
        assert np.all(np.abs(depth[st]) < 4e-3), (z, np.abs(depth[st]).max())  # the stone round them is whole
        n_groove, n_stone = n_groove + g.sum(), n_stone + st.sum()
    assert n_groove > 40 and n_stone > n_groove  # grooves seen, the stone round them too


def _creases(part, zmin, hidden=None):
    """The angles (degrees) between the faces meeting at each edge of *part* (both faces over *zmin*; none
    behind the part *hidden*, seen from the front)."""
    V, F = np.asarray(part.vertices, float), np.asarray(part.faces)
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15
    c = t.mean(axis=1)
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    fi = np.tile(np.arange(len(F)), 3)
    o = np.lexsort(e.T[::-1])
    e, fi = e[o], fi[o]
    same = (e[1:] == e[:-1]).all(axis=1)
    a, b = fi[:-1][same], fi[1:][same]
    ok = (c[a, 2] > zmin) & (c[b, 2] > zmin)
    if hidden is not None:
        from scipy.spatial import cKDTree

        d = cKDTree(np.asarray(hidden.vertices)[:, [0, 2]]).query(((c[a] + c[b]) / 2)[:, [0, 2]])[0]
        ok &= d > 0.08
    return np.degrees(np.arccos(np.clip((n[a] * n[b]).sum(axis=1), -1.0, 1.0)))[ok]


def test_the_boulder_is_rounded_not_a_box():
    words = _word_parts("kelabit_batuh_narit_boulder", length=3.0, height=2.0)
    V = np.asarray(words["boulder"].vertices)
    x, z = V[:, 0] / 1.5, V[:, 2] - 1.0
    up = z > 0
    assert (np.abs(x[up]) + np.abs(z[up])).max() < 1.6  # its upper corners are rounded off
    # the carved face blends into the rest of the stone: no sharp crease or staircase where they meet
    ang = _creases(words["boulder"], 0.4, words["carved face"])
    assert np.percentile(ang, 99.9) < 20.0 and ang.max() < 35.0, (np.percentile(ang, 99.9), ang.max())


# ------------------------------------------------------------------ dolmen
def test_the_dolmen_follows_supports_capstone_and_tilt():
    key = "kelabit_dolmen_batuh_nangan"
    for n in (2, 3, 4):
        words = _word_parts(key, length=2.8, support=1.2, supports=n, tilt=0)
        assert {"capstone", "supports", "chock stones", "lichen"} <= set(words)
        assert _pieces(words["supports"]) == n
        C = np.asarray(words["capstone"].vertices)
        assert _extent(C, 0) == pytest.approx(2.8, rel=1e-6)
        assert C[:, 2].min() == pytest.approx(1.2 - sp.SEAT, abs=1e-6)
        assert np.asarray(words["supports"].vertices)[:, 2].max() == pytest.approx(1.2, abs=1e-6)
    for tilt in (20, 40):
        C = np.asarray(_part(key, "capstone", length=3.0, tilt=tilt).vertices)
        xz = C[:, [0, 2]] - C[:, [0, 2]].mean(axis=0)
        axis = np.linalg.svd(xz, full_matrices=False)[2][0]
        angle = math.degrees(math.atan2(abs(axis[1]), abs(axis[0])))
        assert angle == pytest.approx(tilt, abs=2.5)
    assert _all(_build(key, tilt=45))[:, 2].min() >= -0.06


def _underside(part, x, y):
    """The lowest z where the vertical line through (x, y) meets *part* (nan if it misses it)."""
    T = np.asarray(part.vertices, float)[np.asarray(part.faces)]
    a, b, c = T[:, 0, :2], T[:, 1, :2], T[:, 2, :2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    ok = np.abs(det) > 1e-14
    T, a, b, c, det = T[ok], a[ok], b[ok], c[ok], det[ok]
    px, py = x - a[:, 0], y - a[:, 1]
    l1 = (px * (c[:, 1] - a[:, 1]) - py * (c[:, 0] - a[:, 0])) / det
    l2 = ((b[:, 0] - a[:, 0]) * py - (b[:, 1] - a[:, 1]) * px) / det
    inside = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
    z = (1 - l1 - l2) * T[:, 0, 2] + l1 * T[:, 1, 2] + l2 * T[:, 2, 2]
    return float(z[inside].min()) if inside.any() else float("nan")


def _support_tops(part):
    """(x, y, top z) of each separate stone of *part*."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    n = len(V)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    out = []
    for i in range(k):
        S = V[lab == i]
        top = S[S[:, 2] > S[:, 2].max() - 0.03]
        out.append((top[:, 0].mean(), top[:, 1].mean(), S[:, 2].max()))
    return out


@pytest.mark.parametrize("tilt", (10, 20, 30, 40))
@pytest.mark.parametrize("n", (2, 3, 4))
def test_the_tilted_dolmen_is_held_at_both_ends(tilt, n):
    key = "kelabit_dolmen_batuh_nangan"
    words = _word_parts(key, length=2.5, support=1.4, supports=n, tilt=tilt)
    C = np.asarray(words["capstone"].vertices)
    tops = _support_tops(words["supports"])
    assert len(tops) == n  # the Supports slider still counts
    for x, y, top in tops:  # each slab's top is under the capstone, and the capstone sits on it
        under = _underside(words["capstone"], x, y)
        assert -0.03 <= top - under <= sp.SEAT + 0.05, (x, top, under)
    # the low end is held: by a support on the low side of the middle, or by the ground itself
    mid = (C[:, 0].max() + C[:, 0].min()) / 2
    assert any(x > mid for x, _y, _t in tops) or C[:, 2].min() < 0.02
    assert C[:, 2].min() >= -0.06


# ------------------------------------------------------------------ standing stone
def test_the_standing_stone_follows_height_width_lean_and_companions():
    key = "kelabit_menhir_batuh_sinuped"
    words = _word_parts(key, height=3.0, width=0.8, lean=0, companions=0)
    assert {"stone", "incised lines", "lichen"} <= set(words) and "companion stones" not in words
    S = np.asarray(words["stone"].vertices)
    assert S[:, 2].max() == pytest.approx(3.0, rel=1e-6) and S[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert _extent(S, 0) == pytest.approx(0.8, rel=1e-6)
    words = _word_parts(key, companions=5)
    assert _pieces(words["companion stones"]) == 5
    for lean in (10, 20):
        S = np.asarray(_part(key, "stone", height=3.0, lean=lean).vertices)
        z = S[:, 2]
        top, foot = S[z > 0.9 * z.max()].mean(axis=0), S[z < 0.1 * z.max()].mean(axis=0)
        angle = math.degrees(math.atan2(top[0] - foot[0], top[2] - foot[2]))
        assert angle == pytest.approx(lean, abs=3.0)
        assert z.min() >= -1e-9


def test_the_standing_stone_lines_are_cut_into_it():
    key = "kelabit_menhir_batuh_sinuped"
    H, w = 3.0, 0.8
    words = _word_parts(key, height=H, width=w, lean=0)
    face = sp.menhir_face(H, w)
    xs = np.linspace(-0.1, 0.1, 101)
    looked = {k: words[k] for k in ("stone", "carved face", "incised lines")}
    z = 0.38 * H  # between two chevrons: only the spine crosses here
    wd, y = _front_hits(looked, xs, z)
    depth = y - face(xs, np.full(len(xs), z))
    g = wd == "incised lines"
    assert g.sum() >= 3 and abs(xs[g]).max() < 0.03  # the spine, down the middle
    assert np.allclose(depth[g], sp.INCISE, atol=1.5e-3)
    st = (wd == "stone") | (wd == "carved face")
    assert st.sum() > 50 and np.all(np.abs(depth[st]) < 4e-3)


@pytest.mark.parametrize("key,stone", (("kelabit_batuh_narit_boulder", ("boulder",)),
                                       ("kelabit_dolmen_batuh_nangan", ("capstone",)),
                                       ("kelabit_menhir_batuh_sinuped", ("stone",))))
def test_lichen_lies_on_the_stone(key, stone):
    for vals in ({}, {"tilt": 30} if "dolmen" in key else {"lean": 15} if "menhir" in key else {"length": 5.0}):
        words = _word_parts(key, **vals)
        L = np.asarray(words["lichen"].vertices)
        d = _surface_distance(L, [words[w] for w in stone])
        assert d.max() < 0.02, (key, vals, d.max())


# ------------------------------------------------------------------ the panel
def test_the_pieces_show_in_the_longhouse_kind_of_the_panel(qapp):
    from postterra_sketchmapper.ui.designs_panel import ICON, _draw_design, tile_text

    shown = [d.key for d in ds.in_category("Longhouse")]
    for key in KEYS:
        assert key in shown
        assert max(len(s) for s in tile_text(ds.design(key).name).split("\n")) <= 16, key
        t = time.perf_counter()
        img = _draw_design(key, ICON, 2.0)
        assert time.perf_counter() - t < 3.0, key
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.04, key  # something is drawn
