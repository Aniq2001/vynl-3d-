"""Longhouse pieces, part 1 (design_sw_long1.py): a Berawan lijeng burial post with its jar niche, a Bidayuh awah
verandah, a bamboo trestle bridge, a raised bamboo walkway, a bamboo water pipe with its spout, a baruk hearth and
seat ring, a halved-bamboo tile roof, a bamboo hanging bridge, a bubu fish trap and a Dayak longhouse-roof gateway.
Each builds at its defaults and at every slider's ends, follows its sliders, has its named parts and the counts that
make it read as the real thing, and stays inside the triangle budget (detailed, but still smooth to draw)."""
import math
import time
from collections import Counter

import numpy as np
import pytest
from scipy.sparse import coo_matrix
import shapely
from scipy.sparse.csgraph import connected_components
from shapely.geometry import box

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


def _weld(V, F):
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    return uniq, inv.ravel()[F]


def _closed_and_outwards(key, parts):
    """Every part closed (each edge met by one turned the other way) and each of its pieces of positive volume."""
    for p in parts:
        V, F = _weld(np.asarray(p.vertices, float), np.asarray(p.faces))
        edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
        word = ds.part_word(ds.design(key).name, p)
        assert all(edges[(b, a)] == k for (a, b), k in edges.items()), (key, word, "open or turned edges")
        n = len(V)
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
        k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        t = V[F]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6
        assert (np.bincount(lab[F[:, 0]], weights=vol, minlength=k) > 0).all(), (key, word, "a piece faces inwards")


def _piece_list(part) -> list:
    """The vertices of each separate piece of a part."""
    V, F = _weld(np.asarray(part.vertices, float), np.asarray(part.faces))
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(V)
    k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    return [V[lab == i] for i in range(k)]


def _fewest_sides(part) -> int:
    """The fewest sides any long round piece of a part has: the vertices on the end ring of each piece, found
    square to its length (its main axis)."""
    fewest = 10 ** 6
    for P in _piece_list(part):
        c = P - P.mean(axis=0)
        w, vecs = np.linalg.eigh(c.T @ c)
        d = vecs[:, -1]
        t = c @ d
        fewest = min(fewest, int((t < t.min() + 1e-5).sum()))
    return fewest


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
        _closed_and_outwards(key, ps)
        V = _all(ps)
        assert np.isfinite(V).all() and V[:, 2].min() >= -0.06, (key, vals)
        assert _tris(ps) < BUDGET_HIGH, (key, _tris(ps))
    for p in ds.design(key).params:  # each slider alone at its high end
        assert _tris(ds.build(key, {p.key: p.hi})) < BUDGET_HIGH, (key, p.key)


def test_the_designs_panel_shows_the_longhouse_pieces(qapp):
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
    assert len(bands) >= 4 and _pieces(by["carving"]) >= len(bands)  # a band of carving cut round the trunk each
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
    assert {"bearers", "legs", "planks", "edge boards", "mats", "hearth", "earth", "hearth stones", "firewood",
            "smoke rack", "hangers", "tie beam"} <= set(by)
    V = _all(by.values())
    assert np.hypot(V[:, 0], V[:, 1]).max() == pytest.approx(4.5, rel=0.01)
    P = by["planks"].vertices
    assert P[:, 2].max() == pytest.approx(sl.BARUK_SEAT)
    c = math.cos(math.pi / 8)
    r_in = np.hypot(P[:, 0], P[:, 1]).min()
    assert r_in * c == pytest.approx(4.5 * c - 1.8, rel=0.02)  # deep as asked, measured square on
    assert _pieces(by["legs"]) == 3 * 8
    assert _pieces(_by("bidayuh_baruk_hearth_ring", dict(v, sides=12))["legs"]) == 3 * 12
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
    lengths = [np.ptp(P[:, 2]) for P in _piece_list(by["hangers"])]
    assert np.ptp(lengths) < 0.15  # the deck hangs from the hand cables and sags with them: hangers all alike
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


# ------------------------------------------------------------------ what the review found
def test_the_lijeng_carving_is_cut_round_the_trunk_and_carried_on_above_the_niche():
    v = {"height": 7.0, "diameter": 0.8, "niche": 1.2, "overhang": 0.3}
    by = _by("berawan_lijeng_pole", v)
    r = 0.4
    z0, z1, s, yb = sl.lijeng_niche(ds.design("berawan_lijeng_pole").values(v))
    for word in ("carving", "carving detail", "niche frame"):
        V = by[word].vertices
        rad = np.hypot(V[:, 0], V[:, 1])
        assert rad.max() <= r + 0.05 and rad.min() >= r - 0.06, word  # relief on the round trunk, no square plaques
    C = by["carving"].vertices
    band = C[(C[:, 2] > 1.0) & (C[:, 2] < 1.5)]
    ang = np.arctan2(band[:, 1], band[:, 0])
    assert len(np.unique(np.floor((ang + math.pi) / (2 * math.pi) * 36) % 36)) == 36  # all the way round the post
    top = 7.0 - sl.LIJENG_CAP
    above = C[C[:, 2] > z1 + 0.15]
    assert len(above) and np.ptp(above[:, 2]) > 0.5 * (top - z1 - 0.15)  # carved on up above the niche
    F = by["niche frame"].vertices  # its corner scrolls kept inside the frame
    assert np.abs(F[:, 0]).max() <= s / 2 + 0.065 and z0 - 0.065 <= F[:, 2].min() and F[:, 2].max() <= z1 + 0.065


@pytest.mark.parametrize("W,H", [(0.63, 0.57), (1.5, 0.7), (0.3, 0.5)])
def test_the_aso_face_fills_its_whole_panel_with_scrollwork(W, H):
    m = sl.aso_motif(W, H)
    u = min(W, H)
    fr = 0.06 * u
    field = box(-W / 2 + fr, fr, W / 2 - fr, H - fr).difference(m["low"].union(m["high"]))
    biggest = max(shapely.length(shapely.maximum_inscribed_circle(p)) for p in shapely.get_parts(field))
    assert biggest < 0.08 * u, biggest / u  # no large empty background
    assert len(shapely.get_parts(m["high"])) >= 24  # pupils, eye rings, teeth, fang tips and every curl's end


def test_the_gateway_posts_are_carved_up_their_height_on_every_face():
    v = {"width": 8.0, "height": 7.0, "horns": 1.2, "pitch": 50, "posts": 2}
    by = _by("longhouse_roof_gateway", v)
    sp = min(0.5, 0.28 + 0.015 * 8.0)
    P = by["posts"].vertices
    C, D = by["post carving"].vertices, by["post carving detail"].vertices
    shown = by["motif board"].vertices[:, 2].min() - P[:, 2].min()  # the post's face under the motif board
    assert np.ptp(C[:, 2]) >= 0.85 * shown  # carved up most of it
    xm = P[:, 0].min() + sp / 2  # the first post's middle
    one = C[np.abs(C[:, 0] - xm) < sp]
    for col, mid in ((0, xm), (1, 0.0)):
        for sgn in (-1.0, 1.0):
            assert (sgn * (one[:, col] - mid)).max() >= sp / 2 + 0.04 - 1e-6  # 4-6 cm proud on each face
    assert (np.abs(D[:, 1]) - sp / 2).max() <= 0.065
    assert _pieces(by["post carving detail"]) >= 2 * 4 * 60  # many cells: eyes, teeth, curl ends


@pytest.mark.parametrize("sides", [8, 7])
def test_the_baruk_tie_beam_rests_on_wall_posts_and_the_platform_on_legs(sides):
    v = {"diameter": 9.0, "sides": sides, "hearth": 1.4, "depth": 1.8}
    by = _by("bidayuh_baruk_hearth_ring", v)
    assert {"wall posts", "wall plate", "edge boards", "pegs", "bamboo floor", "rack", "mats"} <= set(by)
    assert _pieces(by["wall posts"]) == 2 * sides  # at every corner of the wall and the middle of every side
    W = by["wall plate"].vertices
    T = by["tie beam"].vertices
    assert T[:, 2].min() == pytest.approx(W[:, 2].max(), abs=0.01)  # the tie beam sits on the wall plate
    posts = _piece_list(by["wall posts"])
    ax = int(np.argmax(np.ptp(T[:, :2], axis=0)))  # along its length
    for end in (T[np.argmin(T[:, ax])], T[np.argmax(T[:, ax])]):
        under = [P for P in posts if np.hypot(*(P[:, :2].mean(axis=0) - end[:2])) < 0.3]
        assert under and under[0][:, 2].max() == pytest.approx(W[:, 2].min(), abs=0.01)  # on a post under the plate
    legs = _piece_list(by["legs"])
    assert len(legs) == 3 * sides
    apo = 4.5 * math.cos(math.pi / sides)
    assert sum(np.hypot(*P[:, :2].mean(axis=0)) > apo - 0.3 for P in legs) == sides  # under the outer ring beam
    assert min(len(P) for P in _piece_list(by["planks"])) >= 12  # chamfered planks
    assert _tris(by.values()) >= 15_000


@pytest.mark.parametrize("key,words,least", [
    ("bidayuh_awah_deck", ("joists", "rafters", "purlins"), 12), ("bidayuh_awah_deck", ("benches",), 10),
    ("longhouse_roof_gateway", ("purlins",), 12), ("bidayuh_half_bamboo_roof", ("purlins", "rafters"), 12),
    ("bidayuh_bamboo_walkway", ("post forks",), 10), ("bidayuh_bamboo_water_pipe", ("supports",), 12)])
def test_round_members_are_truly_round(key, words, least):
    by = _by(key)
    for w in words:
        assert _fewest_sides(by[w]) >= least, (key, w, _fewest_sides(by[w]))


@pytest.mark.parametrize("key,words", [
    ("bidayuh_awah_deck", ("thatch", "purlins", "rafters", "wall plates", "bearers")),
    ("bidayuh_half_bamboo_roof", ("channels", "caps", "ridge cap", "purlins", "rafters", "wall plates", "ridge beam",
                                  "verges")),
    ("longhouse_roof_gateway", ("thatch", "ridge roll", "purlins", "rafters", "wall plates", "ridge", "tie beam"))])
def test_roofs_are_cut_into_short_pieces_so_their_tiles_draw_cleanly(key, words):
    by = _by(key)
    for w in words:
        t = by[w].vertices[by[w].faces]
        longest = np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2).max()
        assert longest <= 1.6, (key, w, longest)  # the tile draws far to near by triangle: long ones sort badly


def test_the_hanging_bridge_deck_sags_with_its_hand_cables():
    d = ds.design("bidayuh_hanging_bridge")
    # a longer, deeper default than before, kept short enough that its tile still shows the towers and deck
    assert d.values()["span"] == 20.0 and d.values()["sag"] == 1.5 and d.params[1].hi == 8.0
    v = {"span": 40.0, "sag": 3.0, "width": 0.8, "tower": 5.0, "spacing": 1.5}
    by = _by("bidayuh_hanging_bridge", v)
    assert "deck cables" in by
    C, D = by["cables"].vertices, by["deck"].vertices
    for x in (-19.0, -10.0, 0.0, 10.0, 19.0):
        cz = C[np.abs(C[:, 0] - x) < 0.3][:, 2].mean()
        dz = D[np.abs(D[:, 0] - x) < 0.1][:, 2].max()
        assert 0.8 <= cz - dz <= 1.3, x  # the hand cable about 1 m over the deck all the way across
    for sx in (-1.0, 1.0):  # the landings meet the deck's ends
        Lv = by["landings"].vertices
        Lv = Lv[np.sign(Lv[:, 0]) == sx]
        end = D[np.argmax(sx * D[:, 0])]
        assert Lv[:, 2].max() == pytest.approx(end[2], abs=0.06)


def test_the_water_pipe_stands_on_short_sticks_down_a_sloping_bank():
    v = {"length": 12.0, "diameter": 0.12, "spacing": 2.0, "drop": 1.5}
    for drop in (1.5, 5.0):
        by = _by("bidayuh_bamboo_water_pipe", dict(v, drop=drop))
        assert max(np.ptp(P[:, 2]) for P in _piece_list(by["supports"])) <= 1.6  # forked sticks 0.5-1.5 m high
        assert by["bank"].vertices[:, 2].max() == pytest.approx(drop, abs=0.08)  # the ground falls instead
