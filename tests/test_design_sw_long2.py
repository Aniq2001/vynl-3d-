"""Longhouse pieces, part 2 (design_sw_long2.py): a bamboo fence, a single-log footbridge, the tanju drying deck, a
notched entry ladder with a carved head, a floor hearth with smoking racks, a pantar sleeping platform, a painted
terabai shield, a prop-up roof hatch, a sungkup memorial hut and a ranyai festive pole. Each builds at every size,
follows its main sliders, names its parts and stays within the drawing budget."""
import math
import time

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from postterra_sketchmapper import design_sw_long2 as sl
from postterra_sketchmapper import designs as ds

KEYS = ("dayak_bamboo_fence", "iban_titi_log_bridge", "iban_tanju_platform", "iban_tangga_carved_ladder",
        "iban_bedilang_hearth", "iban_pantar_platform", "iban_terabai_shield", "iban_roof_hatch",
        "iban_sungkup_memorial_hut", "iban_ranyai_pole")


def _all(parts):
    return np.vstack([p.vertices for p in parts])


def _pieces(part) -> int:
    """How many separate closed pieces a part is made of."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[0]


def _labels(part):
    """(welded points, the piece each belongs to) of a part."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    return uniq, connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)),
                                      directed=False)[1]


def _centres(part) -> np.ndarray:
    """The middle of each separate piece of a part."""
    P, lab = _labels(part)
    return np.array([P[lab == k].mean(axis=0) for k in range(lab.max() + 1)])


def _build(key, **given):
    parts = ds.build(key, given)
    name = ds.design(key).name
    return {p.name[len(name) + 1:]: p for p in parts}


def _tris(parts) -> int:
    return sum(len(p.faces) for p in (parts.values() if isinstance(parts, dict) else parts))


def _ends(key, end):
    return {p.key: getattr(p, end) for p in ds.design(key).params}


# ------------------------------------------------------------------ all pieces
def test_the_pieces_are_in_the_longhouse_kind_with_short_names():
    from postterra_sketchmapper.ui.designs_panel import tile_text

    assert tuple(d.key for d in sl.DESIGNS) == KEYS
    for d in sl.DESIGNS:
        assert d.category == "Longhouse" and d.place in ("ground", "facade")
        assert 2 <= len(d.params) <= 6 and d.tip.strip()
        assert max(len(s) for s in tile_text(d.name).split("\n")) <= 16, d.name
        for p in d.params:
            assert p.lo <= p.default <= p.hi
            if p.unit == "":  # a count or a choice
                assert p.step == 1 and p.decimals == 0 and float(p.default).is_integer(), p.key


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_builds_named_and_within_budget(key):
    t = time.perf_counter()
    parts = ds.build(key)
    assert time.perf_counter() - t < 2.0, key
    assert _tris(parts) <= 150_000, (key, _tris(parts))
    assert not [p.name for p in parts if " part " in p.name], "an unnamed part"
    for ends in ("lo", "hi"):
        hi = ds.build(key, _ends(key, ends))
        assert np.isfinite(_all(hi)).all()
        assert _tris(hi) <= 400_000, (key, ends, _tris(hi))


HEAVIEST = {  # each slider pushed the way that makes the most small parts
    "dayak_bamboo_fence": dict(length=80.0, height=2.0, style=0, spacing=1.5, stem=0.05),
    "iban_titi_log_bridge": dict(length=20.0, log=0.6, logs=2, rails=2, slope=25.0),
    "iban_tanju_platform": dict(length=200.0, depth=10.0, height=6.0, slat=0.05, gap=0.0, floor=1),
    "iban_tangga_carved_ladder": dict(height=9.0, angle=50.0, thick=0.45, step=0.2, head=2, rail=1),
    "iban_bedilang_hearth": dict(width=2.5, depth=2.0, tiers=3, top=2.5, count=30),
    "iban_pantar_platform": dict(length=200.0, depth=3.0, height=0.7, back=1.0, slat=0.04),
    "iban_terabai_shield": dict(height=1.5, width=0.6, curve=0.12, motif=1, angle=60.0, tufts=1),
    "iban_roof_hatch": dict(width=2.5, length=2.5, open=60.0, pitch=50.0, prop=1.0, thatch=0.3),
    "iban_sungkup_memorial_hut": dict(length=2.0, width=1.2, height=1.8, openwork=1),
    "iban_ranyai_pole": dict(height=4.0, tiers=8, items=12, fringe=1),
}


@pytest.mark.parametrize("key", KEYS)
def test_the_heaviest_slider_mix_stays_within_budget(key):
    parts = ds.build(key, HEAVIEST[key])
    assert _tris(parts) <= 400_000, (key, _tris(parts))
    V = _all(parts)
    assert np.isfinite(V).all()
    if ds.design(key).place == "ground":
        assert V[:, 2].min() >= -0.06
    else:
        assert V[:, 1].max() <= 1e-6


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_has_its_reference_noted(key):
    import inspect

    src = inspect.getsource(sl)
    fn = sl.BUILDERS[key]
    i = src.index(f"def {fn.__name__}(")
    assert "# Ref:" in src[max(0, i - 900):i], key  # the facts the piece is built from


def test_the_designs_panel_shows_the_pieces(qapp):
    from postterra_sketchmapper.ui.designs_panel import ICON, _draw_design, tile_text

    shown = [d.key for d in ds.in_category("Longhouse")]
    for key in KEYS:
        assert key in shown
        assert max(len(s) for s in tile_text(ds.design(key).name).split("\n")) <= 16
        t = time.perf_counter()
        img = _draw_design(key, ICON, 2.0)
        assert time.perf_counter() - t < 3.0, key
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.04, key  # something is drawn


# ------------------------------------------------------------------ the bamboo fence
def test_the_bamboo_fence_runs_its_length_on_forked_posts():
    p = _build("dayak_bamboo_fence", length=10.0, height=1.2, style=0, spacing=2.0, stem=0.07)
    assert {"posts", "rails", "stems", "battens", "lashings"} <= set(p)
    V = _all(p.values())
    assert np.ptp(V[:, 0]) == pytest.approx(10.0, rel=0.02)
    assert V[:, 2].max() == pytest.approx(1.2, rel=0.02) and V[:, 2].min() >= -1e-9
    n = sl.fence_posts(10.0, 2.0)
    assert n == 6 and _pieces(p["posts"]) == 3 * n  # a trunk and two fork tines each
    assert _pieces(p["stems"]) > 100  # close-set uprights, each with its node rings
    more = _build("dayak_bamboo_fence", length=20.0, spacing=1.5)
    assert _pieces(more["posts"]) == 3 * sl.fence_posts(20.0, 1.5)
    cross = _build("dayak_bamboo_fence", style=1)
    assert "lattice" in cross and "stems" not in cross
    woven = _build("dayak_bamboo_fence", style=2)
    assert {"stakes", "woven strips"} <= set(woven)
    tall = _all(_build("dayak_bamboo_fence", height=2.0).values())
    assert tall[:, 2].max() == pytest.approx(2.0, rel=0.02)


@pytest.mark.parametrize("kind", ["culm", "slanted"])
def test_bamboo_node_rings_are_smooth_bands_round_the_culm(kind):
    m = ds._Mesh()
    rng = np.random.default_rng(1)
    if kind == "culm":
        sl._culm(m, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.04, "stems", rng, n=10)
    else:
        sl._slanted_culm(m, 0.0, 0.0, 1.0, 0.04, "stems", rng, n=10)
    (V, F), = [(np.vstack(vs), np.vstack(fs)) for vs, fs in m.groups.values()]
    stem = V[:22] if kind == "culm" else V[:20]  # the culm: its two rings of ten first
    ring = V[22:] if kind == "culm" else V[22:]
    a_stem = np.round(np.degrees(np.arctan2(stem[:20, 1], stem[:20, 0])) % 360, 3)
    on = np.hypot(ring[:, 0], ring[:, 1]) > 0.043  # the ring's outer points
    a_ring = np.round(np.degrees(np.arctan2(ring[on, 1], ring[on, 0])) % 360, 3)
    assert set(a_ring) == set(a_stem)  # as many sides as the culm, lined up with its facets
    # so the band stands clear of the culm all the way round (no facets cutting in and out)
    assert (np.hypot(ring[on, 0], ring[on, 1]) * math.cos(math.pi / 10) > 0.04).all()


def test_the_fence_tile_shows_a_short_run():
    assert ds.design("dayak_bamboo_fence").params[0].default <= 6.0


# ------------------------------------------------------------------ the log footbridge
def test_the_log_bridge_spans_and_slopes():
    p = _build("iban_titi_log_bridge", length=8.0, log=0.4, logs=1, rails=1, slope=5.0)
    assert {"log", "sills", "handrail", "rail posts", "steps"} <= set(p)
    L = p["log"].vertices
    assert np.ptp(L[:, 0]) == pytest.approx(8.0, rel=0.02)
    assert _pieces(p["log"]) == 1 and _pieces(p["handrail"]) == 1
    # the far end is higher by the slope
    lo = L[L[:, 0] < L[:, 0].min() + 0.3][:, 2].max()
    hi = L[L[:, 0] > L[:, 0].max() - 0.3][:, 2].max()
    assert hi - lo == pytest.approx(8.0 * math.tan(math.radians(5.0)), abs=0.12)
    two = _build("iban_titi_log_bridge", logs=2, rails=2)
    assert _pieces(two["log"]) == 2 and _pieces(two["handrail"]) == 2 and "lashings" in two
    none = _build("iban_titi_log_bridge", rails=0)
    assert "handrail" not in none
    assert len(sl.log_notches(8.0)) >= 15  # foot notches along the flattened top
    # the notches really are cut in the adzed top: count the dips along its top line
    assert "adzed top" in p
    A = p["adzed top"].vertices
    xs = np.unique(np.round(A[:, 0], 6))
    tops = np.array([A[np.isclose(A[:, 0], x, atol=1e-6), 2].max() for x in xs])
    near = 0.5 * (np.interp(xs - 0.12, xs, tops) + np.interp(xs + 0.12, xs, tops))
    deep = tops < near - 0.012  # well below the top just before and after
    dips = int(deep[0]) + int(((~deep[:-1]) & deep[1:]).sum())
    assert dips == len(sl.log_notches(8.0))
    # the handrail runs 0.9 m over the flat top
    R = p["handrail"].vertices
    rise = [R[np.isclose(R[:, 0], x, atol=1e-6), 2].mean() - tops[np.argmin(np.abs(xs - x))]
            for x in np.unique(np.round(R[:, 0], 6))[2:-2]]
    assert np.median(rise) == pytest.approx(0.9, abs=0.02)
    assert ds.design("iban_titi_log_bridge") and p["adzed top"].color != p["log"].color


# ------------------------------------------------------------------ the tanju
def test_the_tanju_deck_stands_on_its_posts_at_its_height():
    p = _build("iban_tanju_platform", length=10.0, depth=4.0, height=3.0, slat=0.08, gap=0.02, floor=0)
    assert {"posts", "beams", "joists", "slats", "edge beam", "rail", "braces", "pegs"} <= set(p)
    V = _all(p.values())
    assert np.ptp(p["slats"].vertices[:, 0]) == pytest.approx(10.0, rel=0.02)
    assert np.ptp(p["slats"].vertices[:, 1]) == pytest.approx(4.0, rel=0.02)
    assert p["slats"].vertices[:, 2].max() == pytest.approx(3.0, abs=1e-6)
    assert V[:, 2].min() >= -1e-9
    nx, ny = sl.tanju_grid(10.0, 4.0)
    assert _pieces(p["posts"]) == nx * ny
    rows = sl.slat_rows(4.0, 0.08, 0.02)
    assert rows == 40
    bamboo = _build("iban_tanju_platform", floor=1)
    assert {"bamboo strips", "planks"} <= set(bamboo) and "slats" not in bamboo
    low = _build("iban_tanju_platform", height=1.5)
    assert _all(low.values())[:, 2].max() < 3.0
    # one rail post each side of the ladder gap, no doubled post beside it
    xr = np.sort(_centres(p["rail posts"])[:, 0])
    assert np.diff(xr).min() > 0.3
    assert _pieces(p["footing stones"]) == nx * ny  # a flat stone under each stilt
    assert p["posts"].vertices[:, 2].min() == pytest.approx(p["footing stones"].vertices[:, 2].max(), abs=1e-6)


# ------------------------------------------------------------------ the notched ladder
def test_the_notched_ladder_reaches_its_height_with_its_notches():
    p = _build("iban_tangga_carved_ladder", height=3.0, angle=60.0, thick=0.3, step=0.28, head=1, rail=1)
    assert {"log", "carving", "stone", "handrail", "rail posts", "lashings"} <= set(p)
    treads = sl.ladder_treads(3.0, 0.28)
    assert len(treads) == 10 and treads[-1] <= 3.0
    L = p["log"].vertices
    for z in treads:
        assert np.isclose(L[:, 2], z, atol=1e-6).sum() >= 4, z  # each tread is a level cut
    run = 3.0 / math.tan(math.radians(60.0))
    assert np.ptp(L[:, 1]) == pytest.approx(run + 0.3 / math.sin(math.radians(60.0)), rel=0.15)
    assert L[:, 2].min() >= -1e-9
    for head in (2, 3, 4, 5):
        h = _build("iban_tangga_carved_ladder", head=head)
        assert _pieces(h["carving"]) >= 3, head  # the head with its raised and cut-in work
    # the squatting figure is carved in relief like the others: flat body, cut-in grooves and raised rims
    fig = _build("iban_tangga_carved_ladder", height=3.0, angle=60.0, thick=0.3, head=3)["carving"].vertices
    th = math.radians(60.0)
    w = np.array([0.0, -math.sin(th), math.cos(th)])  # out of the log's upper face
    _v, counts = np.unique(np.round(fig @ w, 4), return_counts=True)
    assert (counts >= 30).sum() >= 6
    assert "handrail" not in _build("iban_tangga_carved_ladder", rail=0)
    tall = _build("iban_tangga_carved_ladder", height=6.0)
    assert len(sl.ladder_treads(6.0, 0.28)) == 21 and tall["log"].vertices[:, 2].max() > 6.0


# ------------------------------------------------------------------ the hearth
def test_the_hearth_repeats_in_a_row_with_its_racks():
    p = _build("iban_bedilang_hearth", width=1.2, depth=1.0, tiers=2, top=1.8, count=1)
    assert {"box", "clay", "ash", "stones", "firewood", "pot", "posts", "rack rails", "rack slats",
            "lashings"} <= set(p)
    assert np.ptp(p["box"].vertices[:, 0]) == pytest.approx(1.2, rel=0.02)
    assert np.ptp(p["box"].vertices[:, 1]) == pytest.approx(1.0, rel=0.02)
    assert _pieces(p["stones"]) == 3
    assert _pieces(p["rack rails"]) == 2 * 2
    assert p["rack slats"].vertices[:, 2].max() == pytest.approx(1.8, abs=1e-6)
    row = _build("iban_bedilang_hearth", count=4, tiers=3)
    assert _pieces(row["stones"]) == 12 and _pieces(row["rack rails"]) == 4 * 2 * 3
    assert np.ptp(row["box"].vertices[:, 0]) == pytest.approx(4 * 1.2 + 3 * sl.HEARTH_GAP, rel=0.02)
    bare = _build("iban_bedilang_hearth", tiers=0)
    assert "rack slats" not in bare and "posts" not in bare


# ------------------------------------------------------------------ the pantar
def test_the_pantar_is_a_slatted_platform_at_its_height():
    p = _build("iban_pantar_platform", length=5.0, depth=1.8, height=0.4, back=0.6, slat=0.08)
    assert {"posts", "bearers", "edge beam", "slats", "backrest", "mat", "lashings"} <= set(p)
    assert p["slats"].vertices[:, 2].max() == pytest.approx(0.4, abs=1e-6)
    assert np.ptp(p["slats"].vertices[:, 0]) == pytest.approx(5.0, rel=0.02)
    assert np.ptp(_all(p.values())[:, 1]) == pytest.approx(1.8, rel=0.05)
    assert _pieces(p["posts"]) == 2 * sl.pantar_posts(5.0)
    assert p["backrest"].vertices[:, 2].max() == pytest.approx(0.4 + 0.6, rel=0.02)
    assert "backrest" not in _build("iban_pantar_platform", back=0.0)
    # the edge beam's lip lies over the first slat: no gap to see through
    assert p["edge beam"].vertices[:, 1].max() > p["slats"].vertices[:, 1].min() + 0.01
    assert _pieces(p["mat"]) > 20  # plaited strips, not one slab


# ------------------------------------------------------------------ the shield
def test_the_shield_hangs_in_front_of_the_wall_with_its_motif():
    p = _build("iban_terabai_shield", height=1.1, width=0.4, curve=0.06, motif=1, angle=0.0, tufts=0)
    assert {"shield", "carved relief", "rattan bands", "black paint", "white paint", "red paint"} <= set(p)
    V = _all(p.values())
    assert V[:, 1].max() <= 1e-6
    assert np.ptp(p["shield"].vertices[:, 2]) == pytest.approx(1.1, rel=0.02)
    assert np.ptp(p["shield"].vertices[:, 0]) == pytest.approx(0.4, rel=0.02)
    # bowed out, with the middle ridge carved from the board itself
    assert -p["shield"].vertices[:, 1].min() == pytest.approx(0.06 + sl.SHIELD_T + sl.SHIELD_RIDGE, rel=0.05)
    assert _pieces(p["shield"]) == 1 and "ridge" not in p
    plain = _build("iban_terabai_shield", motif=3)
    assert not [k for k in plain if k.endswith("paint")]
    scroll = _build("iban_terabai_shield", motif=2)
    assert {"black paint", "white paint"} <= set(scroll)
    pair = _build("iban_terabai_shield", angle=40.0, tufts=1)
    assert _pieces(pair["shield"]) == 2 and "tufts" in pair
    assert _all(pair.values())[:, 1].max() <= 1e-6


@pytest.mark.parametrize("motif", [1, 2])
def test_the_paint_runs_over_the_ridge_with_nothing_bare_on_top(motif):
    H, W = 1.3, 0.52
    p = _build("iban_terabai_shield", height=H, width=W, curve=0.06, motif=motif, angle=0.0, tufts=0)

    def front(V):  # the frontmost y of the points down the middle of the face
        V = np.asarray(V)
        k = (np.abs(V[:, 0]) < 0.06 * W) & (V[:, 2] > 0.33 * H) & (V[:, 2] < 0.67 * H)
        return V[k, 1].min() if k.any() else np.inf

    paint = min(front(p[k].vertices) for k in p if k.endswith("paint"))
    for k in p:
        if not k.endswith("paint") and k != "rattan bands":
            assert front(p[k].vertices) > paint, k  # no bare strip lies over the painted face


def test_the_spirit_face_has_big_spiral_eyes_long_fangs_and_scroll_fields():
    H, W = 1.3, 0.52
    f = sl._shield_face(H, W)
    mouth = f["mouth"]
    assert len(f["fangs"]) == 4
    for fang in f["fangs"]:  # each fang reaches past the lips, up or down
        assert fang.bounds[1] < mouth.bounds[1] - 0.02 * H or fang.bounds[3] > mouth.bounds[3] + 0.02 * H
        assert fang.area > 0.0006
    for eye in f["eyes"]:
        assert eye.bounds[2] - eye.bounds[0] >= 0.3 * W  # huge round staring eyes
    import shapely
    black = shapely.unary_union(f["black"])
    for z in (0.15 * H, 0.22 * H, 0.78 * H, 0.85 * H):  # aso scrolls fill the board above and below the face
        assert black.intersects(shapely.geometry.box(-0.3 * W, z - 0.02, 0.3 * W, z + 0.02)), z
    p = _build("iban_terabai_shield", height=H, width=W, motif=1)
    assert _pieces(p["black paint"]) >= 40 and _pieces(p["carved relief"]) >= 8
    # the black outlines lie over the colour fills
    assert p["black paint"].vertices[:, 1].min() < p["red paint"].vertices[:, 1].min()
    assert p["black paint"].vertices[:, 1].min() < p["white paint"].vertices[:, 1].min()


# ------------------------------------------------------------------ the roof hatch
def _rise(length, pitch, angle):
    """How far a hatch *length* long, opened *angle* on a roof of *pitch*, lifts its lower edge (in z)."""
    phi, th = math.radians(pitch), math.radians(angle)
    return length * (1 - math.cos(th)) * math.sin(phi) + sl.hatch_lift(length, angle) * math.cos(phi)


def _roof_sn(V, pitch):
    """Points in the roof's own frame: (s up the slope, n out of the roof)."""
    phi = math.radians(pitch)
    V = np.asarray(V, float)
    return V @ (0.0, math.cos(phi), math.sin(phi)), V @ (0.0, -math.sin(phi), math.cos(phi))


def _prop_ends(parts):
    V = parts["prop"].vertices
    assert len(V) == 22  # one round pole: two rings of ten and the two end centres
    return V[20], V[21]


def test_the_roof_hatch_opens_on_its_hinge_with_its_prop():
    p = _build("iban_roof_hatch", width=1.2, length=1.5, open=30.0, pitch=35.0, prop=0.8, thatch=0.1)
    assert {"rafters", "battens", "trimmers", "thatch", "hatch frame", "hatch thatch", "prop", "lashings"} <= set(p)
    F = p["hatch frame"].vertices
    assert np.ptp(F[:, 0]) == pytest.approx(1.2, rel=0.02)
    closed = _build("iban_roof_hatch", open=0.0)
    lift = sl.hatch_lift(1.5, 30.0)
    assert lift == pytest.approx(1.5 * math.sin(math.radians(30.0)))
    assert sl.hatch_prop(1.5, 30.0, 0.8) == (pytest.approx(30.0), pytest.approx(0.8))
    # its lower edge swings up off the roof: (1 - cos) up the slope and the lift out of it
    rise = _rise(1.5, 35.0, 30.0)
    assert F[:, 2].min() - closed["hatch frame"].vertices[:, 2].min() == pytest.approx(rise, abs=0.05)
    assert F[:, 2].max() == pytest.approx(closed["hatch frame"].vertices[:, 2].max(), abs=0.03)  # the hinge stays
    thick = _build("iban_roof_hatch", thatch=0.3)
    assert _pieces(thick["thatch"]) > _pieces(p["thatch"])
    steep = _all(_build("iban_roof_hatch", pitch=50.0).values())
    assert np.ptp(steep[:, 2]) > np.ptp(_all(p.values())[:, 2])
    assert _all(p.values())[:, 2].min() >= -1e-9


@pytest.mark.parametrize("length,open_,prop", [(1.5, 30.0, 0.6), (1.5, 30.0, 0.8), (1.5, 60.0, 0.3),
                                               (1.5, 10.0, 1.0), (2.5, 60.0, 1.0), (0.6, 10.0, 1.0)])
def test_the_roof_hatch_prop_stands_on_the_trimmer_as_long_as_its_slider(length, open_, prop):
    from shapely.geometry import MultiPoint, Point as P2

    p = _build("iban_roof_hatch", width=1.2, length=length, open=open_, pitch=35.0, prop=prop, thatch=0.1)
    angle, plen = sl.hatch_prop(length, open_, prop)
    a, b = _prop_ends(p)
    assert np.linalg.norm(b - a) == pytest.approx(plen, rel=0.02)
    assert angle <= open_ + 1e-9 and plen <= prop + 1e-9
    if length >= 1.5:  # a hatch this long always has room for the whole prop
        assert plen == pytest.approx(prop, rel=0.02)
    # the hatch opens only as far as the prop holds it (it no longer than the slider asks)
    closed = _build("iban_roof_hatch", width=1.2, length=length, open=0.0, pitch=35.0, prop=prop, thatch=0.1)
    up = p["hatch frame"].vertices[:, 2].min() - closed["hatch frame"].vertices[:, 2].min()
    assert up == pytest.approx(_rise(length, 35.0, angle), abs=0.05)
    # its foot stands on the lower trimmer: within 2 cm of the trimmer's section
    T = p["trimmers"].vertices
    end = T[np.isclose(T[:, 0], T[:, 0].min(), atol=1e-6)]
    low = end[end[:, 2] < end[:, 2].mean()]
    sec = MultiPoint([tuple(q) for q in low[:, 1:]]).convex_hull
    assert T[:, 0].min() < a[0] < T[:, 0].max()
    assert sec.distance(P2(a[1], a[2])) <= 0.02, (a, sec.bounds)
    assert b[2] > a[2]  # it leans up to the hatch


def test_a_short_prop_holds_the_hatch_lower_and_the_slider_changes_the_model():
    angle, plen = sl.hatch_prop(1.5, 60.0, 0.3)
    assert angle < 60.0 and plen == pytest.approx(0.3)
    a = _build("iban_roof_hatch", open=60.0, prop=0.3)["hatch frame"].vertices[:, 2].min()
    b = _build("iban_roof_hatch", open=60.0, prop=0.5)["hatch frame"].vertices[:, 2].min()
    assert b > a + 0.05  # a longer prop holds it higher
    shut = _build("iban_roof_hatch", open=0.0, prop=0.7)
    s, n = _roof_sn(_prop_ends(shut)[1] - _prop_ends(shut)[0], 35.0)
    assert math.hypot(s, n) == pytest.approx(0.7, rel=0.02)


@pytest.mark.parametrize("T", [0.05, 0.1, 0.3])
def test_the_hatch_thatch_is_thick_at_the_eave_and_the_flap_edge(T):
    p = _build("iban_roof_hatch", open=0.0, pitch=35.0, thatch=T)
    for part in ("thatch", "hatch thatch"):
        s, n = _roof_sn(p[part].vertices, 35.0)
        edge = s < s.min() + 0.06
        assert np.ptp(n[edge]) >= 0.8 * T, (part, np.ptp(n[edge]))  # a thick ragged butt, not a sheet edge
    # the flap's rows run right up to its hinge
    s_t, _n = _roof_sn(p["hatch thatch"].vertices, 35.0)
    s_f, _n = _roof_sn(p["hatch frame"].vertices, 35.0)
    assert s_t.max() >= s_f.max() - 0.03


# ------------------------------------------------------------------ the sungkup
def test_the_sungkup_is_a_small_carved_hut():
    p = _build("iban_sungkup_memorial_hut", length=1.5, width=0.8, height=1.2, openwork=1)
    assert {"posts", "sills", "plates", "openwork", "rafters", "shingles", "ridge", "barge boards", "finials",
            "yellow paint", "red paint", "blue paint"} <= set(p)
    assert _pieces(p["posts"]) == 4
    assert np.ptp(p["posts"].vertices[:, 0]) == pytest.approx(1.5, rel=0.02)
    assert np.ptp(p["posts"].vertices[:, 1]) == pytest.approx(0.8, rel=0.02)
    assert _all(p.values())[:, 2].max() == pytest.approx(1.2, rel=0.02)
    assert _pieces(p["shingles"]) >= 40
    # the shingles' butts wander a little along each row (from a fixed seed)
    P, lab = _labels(p["shingles"])
    keep = [k for k in range(lab.max() + 1) if P[lab == k][:, 1].mean() > 0]  # one side of the roof
    butts = np.sort([P[lab == k][:, 2].min() for k in keep])
    rows = np.split(butts, np.nonzero(np.diff(butts) > 0.02)[0] + 1)  # rows are about 9 cm apart
    assert len(rows) >= 3 and min(np.ptp(r_) for r_ in rows if len(r_) > 5) > 0.003
    lo = [p["shingles"].vertices[:, 2].min() for p in (p, _build("iban_sungkup_memorial_hut", length=1.5))]
    assert lo[0] == lo[1]  # the same every time
    plain = _build("iban_sungkup_memorial_hut", openwork=0)
    assert "openwork" not in plain and "planks" in plain


# ------------------------------------------------------------------ the ranyai
def test_the_ranyai_pole_hangs_its_tiers_of_gifts():
    p = _build("iban_ranyai_pole", height=3.0, tiers=4, items=6, fringe=1)
    assert {"pole", "foot", "arms", "cords", "fringe", "lashings"} <= set(p)
    assert _all(p.values())[:, 2].max() == pytest.approx(3.0, rel=0.02)
    assert _pieces(p["arms"]) == 4 * 2
    assert _pieces(p["cords"]) == 4 * 6
    q = _build("iban_ranyai_pole", tiers=6, items=10, fringe=0)
    assert _pieces(q["cords"]) == 60 and "fringe" not in q
    kinds = {"bottles", "cakes", "ornaments", "tassels", "cloth", "cloth fringe"}
    assert kinds <= set(p)
    for q in (p, q, _build("iban_ranyai_pole", items=12, tiers=8)):  # every gift hangs clear of the fringe
        c = _centres(q["cords"])
        assert np.hypot(c[:, 0], c[:, 1]).min() >= 0.17
    assert _pieces(p["ornaments"]) >= 20  # each diamond plaited with crossing strips
