"""Longhouse pieces, part 1 (design_sw_long1.py): a Berawan lijeng burial post with its jar niche, a Bidayuh awah
verandah, a bamboo trestle bridge, a raised bamboo walkway, a bamboo water pipe with its spout, a baruk hearth and
seat ring, a halved-bamboo tile roof, a bamboo hanging bridge, a bubu fish trap and a Dayak longhouse-roof gateway.
Each builds at its defaults and at every slider's ends, follows its sliders, has its named parts and the counts that
make it read as the real thing, and stays inside the triangle budget (detailed, but still smooth to draw)."""
import math
import time

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from postterra_sketchmapper import design_sw_long1 as sl
from postterra_sketchmapper import designs as ds

KEYS = ("berawan_lijeng_pole", "bidayuh_awah_deck", "bidayuh_bamboo_trestle_bridge", "bidayuh_bamboo_walkway",
        "bidayuh_bamboo_water_pipe", "bidayuh_baruk_hearth_ring", "bidayuh_half_bamboo_roof", "bidayuh_hanging_bridge",
        "river_bubu_trap", "longhouse_roof_gateway")
BUDGET, BUDGET_HIGH = 150_000, 400_000  # triangles at the defaults, at the sliders' high ends


def _all(parts):
    return np.vstack([p.vertices for p in parts])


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


def _inside(part, point) -> bool:
    """Whether *point* is inside the closed part (a ray cast along a slanted direction, crossings counted)."""
    V, F = np.asarray(part.vertices, float), np.asarray(part.faces)
    o, d = np.asarray(point, float), np.array([0.5773, 0.6123, 0.5401])
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - a
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
    return bool(hit.sum() % 2)


def _by(key, values=None) -> dict:
    """The parts of a piece's model by their word ("posts", "thatch")."""
    d = ds.design(key)
    return {ds.part_word(d.name, p): p for p in ds.build(key, values)}


def _ends(key):
    d = ds.design(key)
    return {p.key: p.lo for p in d.params}, {p.key: p.hi for p in d.params}


# ------------------------------------------------------------------ all of them
def test_every_piece_is_in_the_longhouse_kind_with_good_sliders():
    assert tuple(d.key for d in sl.DESIGNS) == KEYS
    for key in KEYS:
        d = ds.design(key)
        assert d.category == "Longhouse" and d.place == "ground" and key in ds.BUILDERS
        assert 2 <= len(d.params) <= 6, key
        for p in d.params:
            assert p.lo <= p.default <= p.hi, (key, p.key)
            if p.step == 1 and p.unit == "":
                assert p.decimals == 0
        assert d.tip.endswith(".") and len(d.tip) > 30 and d.tip.count(". ") == 0, key  # one plain sentence


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_builds_at_its_ends_and_stays_in_budget(key):
    t = time.perf_counter()
    parts = ds.build(key)
    assert time.perf_counter() - t < 2.0, key
    assert _tris(parts) < BUDGET, (key, _tris(parts))
    names = [ds.part_word(ds.design(key).name, p) for p in parts]
    assert all(n and not n.startswith("part ") for n in names), names
    assert len(names) == len(set(names)), names
    lo, hi = _ends(key)
    for vals in (lo, hi):
        ps = ds.build(key, vals)
        V = _all(ps)
        assert np.isfinite(V).all() and V[:, 2].min() >= -0.06, (key, vals)
        assert _tris(ps) < BUDGET_HIGH, (key, _tris(ps))
    for p in ds.design(key).params:  # each slider alone at its high end
        assert _tris(ds.build(key, {p.key: p.hi})) < BUDGET_HIGH, (key, p.key)


def test_the_designs_panel_shows_the_longhouse_pieces(qapp):
    from postterra_sketchmapper.ui.designs_panel import design_pixmap, tile_text

    shown = [d.key for d in ds.in_category("Longhouse")]
    for key in KEYS:
        assert key in shown
        assert max(len(s) for s in tile_text(ds.design(key).name).split("\n")) <= 16, key
        t = time.perf_counter()
        img = design_pixmap(key).toImage()
        assert time.perf_counter() - t < 3.0, key
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.08, key  # something is drawn, as much as the panel test asks


# ------------------------------------------------------------------ the lijeng burial post
def test_the_lijeng_is_a_tall_carved_post_with_a_jar_in_its_niche():
    v = {"height": 7.0, "diameter": 0.8, "niche": 1.2, "overhang": 0.3}
    by = _by("berawan_lijeng_pole", v)
    assert {"post", "carving", "carving detail", "collars", "jar", "jar lid", "cap", "shingles",
            "footing stones"} <= set(by)
    V = _all(by.values())
    assert V[:, 2].min() >= -0.06 and V[:, 2].max() == pytest.approx(7.0)
    assert np.ptp(V[:, 0]) == pytest.approx(0.8 + 2 * 0.3, rel=0.02)  # the cap overhangs the post
    z0, z1, s, yb = sl.lijeng_niche(ds.design("berawan_lijeng_pole").values(v))
    assert z1 == pytest.approx(7.0 - sl.LIJENG_CAP - 1.2)  # the niche's top, *niche* under the post's top
    post, mid = by["post"], (z0 + z1) / 2
    assert not _inside(post, (0.0, -0.2, mid)) and not _inside(post, (0.0, yb - 0.03, mid))  # cut in from the front
    assert _inside(post, (0.0, yb + 0.03, mid)) and _inside(post, (0.0, 0.0, z0 - 0.1))  # its back wall, its floor
    assert _inside(post, (s / 2 + 0.03, 0.0, mid))  # and its sides
    J = by["jar"].vertices
    assert J[:, 2].min() == pytest.approx(z0, abs=1e-6) and by["jar lid"].vertices[:, 2].max() < z1
    assert np.abs(J[:, 0]).max() < s / 2 and J[:, 1].max() < yb
    # the carved bands are stacked up the trunk: a taller post has more of them
    short = _pieces(_by("berawan_lijeng_pole", dict(v, height=4.0))["collars"])
    tall = _pieces(_by("berawan_lijeng_pole", dict(v, height=12.0))["collars"])
    assert tall > short >= 2
    bands = sl.lijeng_bands(ds.design("berawan_lijeng_pole").values(v))
    assert len(bands) >= 4 and _pieces(by["carving"]) >= 4 * len(bands)  # motifs on all four sides of each band
    assert _pieces(by["carving detail"]) >= 8 * len(bands)  # eyes, teeth and curl ends stand out further
    wide = _by("berawan_lijeng_pole", dict(v, diameter=1.2, overhang=0.0))["cap"].vertices
    assert np.ptp(wide[:, 0]) == pytest.approx(1.2 + 2 * 0.05, rel=0.02)  # a cap just over the carving
    assert _pieces(by["shingles"]) >= 40


# ------------------------------------------------------------------ the awah verandah
def test_the_awah_repeats_its_stilts_slats_and_benches_per_unit():
    v = {"units": 3, "unit": 5.0, "depth": 3.5, "floor": 2.0}
    by = _by("bidayuh_awah_deck", v)
    assert {"stilts", "bearers", "joists", "floor slats", "battens", "lashings", "roof posts", "wall plates",
            "rafters", "purlins", "thatch", "benches", "ladder"} <= set(by)
    V = _all(by.values())
    assert np.ptp(V[:, 0]) == pytest.approx(3 * 5.0 + 2 * sl.AWAH_EAVE, rel=0.02)
    assert V[:, 1].max() == pytest.approx(3.5, rel=0.02)
    assert by["floor slats"].vertices[:, 2].max() == pytest.approx(2.0)
    assert by["stilts"].vertices[:, 2].min() == pytest.approx(0.0, abs=1e-9)
    assert _pieces(by["stilts"]) == 3 * (2 * 3 + 1)
    assert _pieces(by["benches"]) >= 3 * 4  # a bench per unit: legs, rails and seat culms
    five = _by("bidayuh_awah_deck", dict(v, units=5))
    assert _pieces(five["stilts"]) == 3 * (2 * 5 + 1)
    assert _pieces(five["floor slats"]) == 5 * _pieces(by["floor slats"]) // 3
    assert _pieces(by["floor slats"]) >= 3 * 30  # 8 cm strips with gaps between them
    assert _pieces(by["thatch"]) >= 10  # overlapping rows of atap
    high = _all(ds.build("bidayuh_awah_deck", dict(v, floor=3.5)))
    assert high[:, 2].max() == pytest.approx(V[:, 2].max() + 1.5)


# ------------------------------------------------------------------ the bamboo trestle bridge
def test_the_trestle_bridge_has_crossed_poles_every_few_metres():
    v = {"span": 15.0, "width": 0.6, "height": 2.5, "spacing": 3.0}
    by = _by("bidayuh_bamboo_trestle_bridge", v)
    assert {"trestles", "ledgers", "deck", "handrails", "lashings"} <= set(by)
    V = _all(by.values())
    assert np.ptp(V[:, 0]) == pytest.approx(15.0 + 2 * sl.TRESTLE_DECK_OVER, rel=0.01)
    assert by["deck"].vertices[:, 2].min() == pytest.approx(2.5, rel=0.02)
    D = by["deck"].vertices
    assert np.ptp(D[:, 1]) == pytest.approx(0.6, rel=0.03)
    n = sl.trestle_count(15.0, 3.0)
    assert n == 6 and _pieces(by["trestles"]) == 2 * n  # each trestle two poles crossed in an X
    T = by["trestles"].vertices
    assert T[:, 2].min() == pytest.approx(0.0, abs=0.03)
    assert _pieces(by["lashings"]) >= 4 * n  # tied at the crossing, the ledger and the rails
    longer = _by("bidayuh_bamboo_trestle_bridge", dict(v, span=30.0))
    assert _pieces(longer["trestles"]) == 2 * sl.trestle_count(30.0, 3.0) > 2 * n
    taller = _all(ds.build("bidayuh_bamboo_trestle_bridge", dict(v, height=4.0)))
    assert taller[:, 2].max() == pytest.approx(V[:, 2].max() + 1.5, rel=0.02)


# ------------------------------------------------------------------ the raised bamboo walkway
def test_the_walkway_has_posts_slats_and_handrails_on_the_sides_asked():
    v = {"length": 10.0, "width": 1.0, "height": 1.5, "spacing": 1.8, "rails": 1}
    by = _by("bidayuh_bamboo_walkway", v)
    assert {"posts", "post forks", "cross beams", "joists", "slats", "lashings", "handrail"} <= set(by)
    V = _all(by.values())
    assert np.ptp(V[:, 0]) == pytest.approx(10.0, rel=0.02)
    S = by["slats"].vertices
    assert S[:, 2].max() == pytest.approx(1.5) and np.ptp(S[:, 1]) == pytest.approx(1.0, rel=0.02)
    npos = math.ceil(10.0 / 1.8) + 1
    assert _pieces(by["posts"]) == 2 * npos and _pieces(by["post forks"]) == 4 * npos  # a fork of two prongs
    assert _pieces(by["slats"]) == sl.walkway_slats(10.0) >= 90
    assert by["handrail"].vertices[:, 1].min() > 0  # one side only
    both = _by("bidayuh_bamboo_walkway", dict(v, rails=2))["handrail"].vertices[:, 1]
    assert both.min() < 0 < both.max()
    assert "handrail" not in _by("bidayuh_bamboo_walkway", dict(v, rails=0))
    assert V[:, 2].max() == pytest.approx(1.5 + 0.9, abs=0.05)  # a handrail at 0.9 m


# ------------------------------------------------------------------ the bamboo water pipe
def test_the_water_pipe_drops_along_its_supports_to_a_spout():
    v = {"length": 12.0, "diameter": 0.12, "spacing": 2.0, "drop": 1.5}
    by = _by("bidayuh_bamboo_water_pipe", v)
    assert {"pipe", "joints", "supports", "lashings", "spout", "bathing stone", "screen", "screen posts"} <= set(by)
    P = by["pipe"].vertices
    assert np.ptp(P[:, 0]) == pytest.approx(12.0, rel=0.02)
    z_hi, z_lo = sl.pipe_heights(ds.design("bidayuh_bamboo_water_pipe").values(v))
    assert z_hi - z_lo == pytest.approx(1.5)
    assert np.ptp(P[:, 2]) == pytest.approx(1.5 + 0.12 * sl.NODE_BULGE, abs=0.05)
    assert P[np.argmax(P[:, 2]), 0] < 0 < by["spout"].vertices[:, 0].min()  # high at the start, spout at the end
    assert sl.pipe_supports(12.0, 2.0) == math.ceil(12.0 / 2.0)
    assert _pieces(by["supports"]) == 2 * sl.pipe_supports(12.0, 2.0)  # two sticks crossed under the pipe
    assert _pieces(by["pipe"]) == sl.pipe_culms(12.0) == 3  # culms joined end to end
    flat = _by("bidayuh_bamboo_water_pipe", dict(v, drop=0.0))["pipe"].vertices
    assert np.ptp(flat[:, 2]) == pytest.approx(0.12 * sl.NODE_BULGE, abs=0.02)
    thick = _by("bidayuh_bamboo_water_pipe", dict(v, diameter=0.2))["pipe"].vertices
    assert np.ptp(thick[:, 1]) == pytest.approx(0.2 * sl.NODE_BULGE, rel=0.05)  # its nodes stand a little proud


# ------------------------------------------------------------------ the baruk hearth and seats
def test_the_baruk_ring_follows_the_many_sided_wall_round_a_hearth():
    v = {"diameter": 9.0, "sides": 8, "hearth": 1.4, "depth": 1.8}
    by = _by("bidayuh_baruk_hearth_ring", v)
    assert {"bearers", "legs", "planks", "fascia", "mats", "hearth", "earth", "hearth stones", "firewood",
            "smoke rack", "hangers", "tie beam"} <= set(by)
    V = _all(by.values())
    assert np.hypot(V[:, 0], V[:, 1]).max() == pytest.approx(4.5, rel=0.01)
    P = by["planks"].vertices
    assert P[:, 2].max() == pytest.approx(sl.BARUK_SEAT)
    c = math.cos(math.pi / 8)
    r_in = np.hypot(P[:, 0], P[:, 1]).min()
    assert r_in * c == pytest.approx(4.5 * c - 1.8, rel=0.02)  # deep as asked, measured square on
    assert _pieces(by["legs"]) == 2 * 8
    assert _pieces(_by("bidayuh_baruk_hearth_ring", dict(v, sides=12))["legs"]) == 2 * 12
    assert _pieces(by["planks"]) >= 8 * 6  # planks with gaps on every side
    H = by["hearth"].vertices
    assert np.ptp(H[:, 0]) == pytest.approx(1.4) and np.ptp(H[:, 1]) == pytest.approx(1.4)
    assert _pieces(by["hearth stones"]) == 3  # the three stones a pot stands on
    R = by["smoke rack"].vertices
    assert R[:, 2].min() > 1.5 and np.abs(R[:, :2]).max() < 1.4  # hung over the fire


# ------------------------------------------------------------------ the halved-bamboo roof
def test_the_bamboo_roof_lays_channels_and_caps_like_spanish_tiles():
    v = {"length": 6.0, "width": 4.0, "pitch": 35, "culm": 0.10, "style": 0}
    by = _by("bidayuh_half_bamboo_roof", v)
    assert {"channels", "caps", "ridge cap", "purlins", "rafters", "ridge beam", "wall plates", "lashings"} <= set(by)
    V = _all(by.values())
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-9)
    assert np.ptp(V[:, 0]) == pytest.approx(6.0, rel=0.02)
    assert np.ptp(V[:, 1]) == pytest.approx(4.0, rel=0.03)
    n = sl.roof_columns(6.0, 0.10)
    assert n == 60
    assert _pieces(by["channels"]) == 2 * n and _pieces(by["caps"]) == 2 * (n - 1)
    C = by["caps"].vertices  # caps lie over the channels' joints, hump up
    assert C[:, 2].max() > by["channels"].vertices[:, 2].max()
    steep = _all(ds.build("bidayuh_half_bamboo_roof", dict(v, pitch=50)))
    d = ds.design("bidayuh_half_bamboo_roof")
    run35, run50 = sl.roof_run(d.values(v)), sl.roof_run(d.values(dict(v, pitch=50)))
    assert 1.7 < run50 < run35 < 2.0  # the slope starts a little in from the eave edge, more on a steeper roof
    rise = run50 * math.tan(math.radians(50)) - run35 * math.tan(math.radians(35))
    assert np.ptp(steep[:, 2]) - np.ptp(V[:, 2]) == pytest.approx(rise, abs=0.12)  # and its layers look thicker
    lean = _by("bidayuh_half_bamboo_roof", dict(v, style=1))
    assert _pieces(lean["channels"]) == n and "ridge cap" not in lean
    L = _all(lean.values())
    assert np.ptp(L[:, 1]) == pytest.approx(4.0, rel=0.03)
    assert np.ptp(L[:, 2]) - np.ptp(V[:, 2]) == pytest.approx(2.0 * math.tan(math.radians(35)), abs=0.25)
    fat = sl.roof_columns(6.0, 0.15)
    assert _pieces(_by("bidayuh_half_bamboo_roof", dict(v, culm=0.15))["channels"]) == 2 * fat < 2 * n


# ------------------------------------------------------------------ the hanging bridge
def test_the_hanging_bridge_sags_between_its_towers_on_hangers():
    v = {"span": 40.0, "sag": 3.0, "width": 0.8, "tower": 5.0, "spacing": 1.5}
    by = _by("bidayuh_hanging_bridge", v)
    assert {"towers", "cables", "stays", "anchors", "hangers", "cross beams", "stringers", "deck", "netting",
            "lashings", "landings", "landing posts", "landing rails", "ladders"} <= set(by)
    C = by["cables"].vertices
    mid = C[np.abs(C[:, 0]) < 0.5]
    assert mid[:, 2].min() == pytest.approx(5.0 - 3.0 - sl.CABLE_R, abs=0.03)
    T = by["towers"].vertices
    assert np.ptp(T[:, 0]) == pytest.approx(40.0, abs=0.5) and T[:, 2].max() == pytest.approx(5.0, abs=0.1)
    xs = sl.hanger_xs(40.0, 1.5)
    n = len(xs)
    assert n == round(40.0 / 1.5) - 1
    assert _pieces(by["hangers"]) == 2 * n  # one each side at each cross beam
    assert _pieces(by["cross beams"]) == n
    H = by["hangers"].vertices
    H = H[H[:, 1] > 0]
    lengths = [np.ptp(H[np.abs(H[:, 0] - x) < 0.03, 2]) for x in (xs[0], xs[n // 2])]
    assert lengths[0] > lengths[1] + 1.0  # each hanger its own length: long by the towers, short in the middle
    D = by["deck"].vertices
    assert np.ptp(D[:, 1]) == pytest.approx(0.8, rel=0.03) and D[:, 2].min() > 0.2
    assert _pieces(by["deck"]) >= 40.0 / 0.15  # slats across the stringers
    deep = _by("bidayuh_hanging_bridge", dict(v, sag=8.0, tower=3.0))
    assert deep["deck"].vertices[:, 2].min() > 0.2  # the sag is kept short of the ground


# ------------------------------------------------------------------ the bubu fish trap
def test_the_bubu_is_a_cone_of_strips_bound_with_rings():
    v = {"length": 1.2, "mouth": 0.45, "strips": 32, "rings": 6}
    by = _by("river_bubu_trap", v)
    assert {"strips", "rings", "weave", "funnel", "rim", "tail tie"} <= set(by)
    V = _all(by.values())
    assert np.ptp(V[:, 0]) == pytest.approx(1.2, rel=0.02)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-9) and V[:, 2].max() == pytest.approx(0.45, rel=0.02)
    assert _pieces(by["strips"]) == 32 and _pieces(by["rings"]) == 6
    more = _by("river_bubu_trap", dict(v, strips=64, rings=12))
    assert _pieces(more["strips"]) == 64 and _pieces(more["rings"]) == 12
    F = by["funnel"].vertices  # the funnel points inwards from the mouth
    assert F[:, 0].min() == pytest.approx(V[:, 0].min(), abs=0.03) and F[:, 0].max() < 0.0
    assert _pieces(by["funnel"]) >= 16


# ------------------------------------------------------------------ the longhouse-roof gateway
def test_the_gateway_has_posts_a_steep_roof_horns_and_motif_boards():
    v = {"width": 8.0, "height": 7.0, "horns": 1.2, "pitch": 50, "posts": 2}
    by = _by("longhouse_roof_gateway", v)
    assert {"posts", "plinths", "tie beam", "braces", "rafters", "purlins", "thatch", "ridge", "horns",
            "motif board", "carving", "gable boards", "white paint", "black paint", "yellow paint",
            "red paint"} <= set(by)
    P = by["posts"].vertices
    assert np.ptp(P[:, 0]) == pytest.approx(8.0)
    assert _pieces(by["posts"]) == 2
    assert _pieces(_by("longhouse_roof_gateway", dict(v, posts=4))["posts"]) == 4
    flat = _by("longhouse_roof_gateway", dict(v, horns=0.0))
    assert "horns" not in flat
    assert _all(flat.values())[:, 2].max() == pytest.approx(7.0)
    assert _all(by.values())[:, 2].max() > 7.0 + 0.5  # the horns stand up over the ridge
    assert _pieces(by["horns"]) >= 4  # a crossed pair at each ridge end
    R = by["thatch"].vertices
    assert _pieces(by["thatch"]) >= 16  # overlapping rows each side
    steep = _by("longhouse_roof_gateway", dict(v, pitch=65))["thatch"].vertices
    assert np.ptp(steep[:, 2]) > np.ptp(R[:, 2])  # a steeper roof
    assert np.ptp(R[:, 0]) > 8.0 + 1.0  # long overhangs
    tall = _all(_by("longhouse_roof_gateway", dict(v, horns=0.0, height=11.0)).values())
    assert tall[:, 2].max() == pytest.approx(11.0)
