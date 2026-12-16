"""Longhouse pieces, part 10 (design_sw_long10.py): an Iban longhouse section (family rooms on belian stilts, the
covered ruai, the open tanju of split bamboo, a notched log ladder and one long atap roof on its full frame), an
atap thatch roof, a Bidayuh round head house (baruk) and an Orang Ulu painted aso panel. Each builds at its sizes'
ends, follows its sliders, is made of its real members (posts, joists, planks, slats, thatch courses, lashings)
and stays in its triangle budget, and shows in the Designs panel's Longhouse kind."""
import math
import time

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely import affinity

from postterra_sketchmapper import design_sarawak as sw
from postterra_sketchmapper import design_sw_long10 as lg
from postterra_sketchmapper import designs as ds

KEYS = ("longhouse_section", "roof_atap", "baruk", "panel_aso")


def _all(parts):
    return np.vstack([p.vertices for p in parts])


def _tris(parts) -> int:
    return sum(len(p.faces) for p in parts)


def _part(parts, word):
    """The part named for *word* ("posts", "ridge ties")."""
    return next(p for p in parts if p.name.endswith(" " + word))


def _words(key, parts) -> set:
    name = ds.design(key).name
    return {ds.part_word(name, p) for p in parts}


def _components(part) -> list:
    """The vertices of each separate closed piece of a part."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    return [uniq[lab == i] for i in range(k)]


def _pieces(part) -> int:
    """How many separate closed pieces a part is made of."""
    return len(_components(part))


# ------------------------------------------------------------------ the catalogue
def test_the_pieces_are_in_the_longhouse_kind():
    assert tuple(d.key for d in lg.DESIGNS) == KEYS
    for d in lg.DESIGNS:
        assert d.category == "Longhouse" and ds.design(d.key) is d and d.key in ds.BUILDERS
        assert 2 <= len(d.params) <= 6 and d.tip and d.name
        for p in d.params:
            assert p.lo <= p.default <= p.hi
    assert ds.design("panel_aso").place == "facade"
    assert all(ds.design(k).place == "ground" for k in KEYS[:3])
    assert "rumah panjai" in ds.design("longhouse_section").tip and "baruk" in ds.design("baruk").tip
    assert "aso" in ds.design("panel_aso").tip and "nipa" in ds.design("roof_atap").tip


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_builds_at_its_ends_and_stays_in_budget(key):
    d = ds.design(key)
    low = {p.key: p.lo for p in d.params}
    high = {p.key: p.hi for p in d.params}
    ds.build(key)  # warm up (imports, caches)
    t = time.perf_counter()
    parts = ds.build(key)
    assert time.perf_counter() - t < 2.0, key
    assert _tris(parts) < 150_000, (key, _tris(parts))
    assert not any(" part " in p.name for p in parts)  # every part is named for what it is
    for vals in (low, high, *({**d.values(), p.key: p.hi} for p in d.params)):
        parts = ds.build(key, vals)
        V = _all(parts)
        assert np.isfinite(V).all() and len(V)
        assert _tris(parts) < 400_000, (key, vals, _tris(parts))
        if d.place == "facade":
            assert V[:, 1].max() <= 1e-9
        else:
            assert V[:, 2].min() >= -0.06


def test_the_same_sizes_build_the_same_model():
    for key in KEYS:
        a, b = _all(ds.build(key)), _all(ds.build(key))
        assert a.shape == b.shape and np.array_equal(a, b), key  # the irregularities come from a fixed seed


# ------------------------------------------------------------------ the notched log ladder
def test_the_notched_ladder_has_a_notch_for_each_step():
    for h in (1.2, 2.5, 4.7):
        n = lg.ladder_notches(h)
        assert n == max(2, round(h / lg.NOTCH_STEP))
        m = ds._Mesh()
        lg._notched_ladder(m, h, top_y=-1.0)
        parts = m.parts("L")
        log = _part(parts, "ladder")
        V = np.asarray(log.vertices)
        assert V[:, 2].min() == pytest.approx(0.0, abs=1e-9) and V[:, 2].max() == pytest.approx(h, abs=0.15)
        assert len(lg.notch_levels(h)) == n  # a tread cut every step
        assert all(0.0 < z < h for z in lg.notch_levels(h))
        assert V[:, 1].max() <= -1.0 + 1e-9  # it leans on the deck's edge, in front of it
        levels = np.unique(np.round(V[:, 2], 4))
        assert len(levels) >= 2 * n  # a tread and the top of its back cut for every notch
    assert lg.ladder_notches(4.7) > lg.ladder_notches(1.2)


# ------------------------------------------------------------------ the longhouse section
LONG_WORDS = {"posts", "beams", "joists", "floor", "tanju slats", "tanju joists", "walls", "wall frame", "doors",
              "door frames", "thresholds", "rail", "gable", "hearths", "hearth frames", "hearth stones", "drying racks",
              "loft",
              "roof frame", "ridge beam", "rafters", "battens", "thatch", "eave fringe", "ridge cap", "ridge ties",
              "lashings", "ladder"}


def test_the_longhouse_section_has_its_rooms_stilts_ruai_tanju_and_roof():
    v = ds.design("longhouse_section").values()
    assert v == {"rooms": 4, "room_w": 4.5, "depth": 15.0, "stilt": 2.8, "pitch": 42.0}
    parts = ds.build("longhouse_section")
    assert _words("longhouse_section", parts) == LONG_WORDS
    floor = _all([_part(parts, "floor")])
    assert np.ptp(floor[:, 0]) == pytest.approx(4 * 4.5, rel=0.02)  # the rooms side by side
    assert floor[:, 2].max() == pytest.approx(2.8)  # the floor on its stilts
    deck = _all([_part(parts, "floor"), _part(parts, "tanju slats")])
    assert np.ptp(deck[:, 1]) == pytest.approx(15.0, rel=0.02)  # tanju + ruai + bilik
    assert _pieces(_part(parts, "posts")) == (4 + 1) * lg.POST_LINES  # a line of stilts at every room's side
    assert _pieces(_part(parts, "doors")) == 4  # a door from the ruai into each bilik
    assert _pieces(_part(parts, "hearths")) == 4  # a hearth in each bilik
    assert _pieces(_part(parts, "tanju slats")) == lg.tanju_slats(4 * 4.5)
    assert _pieces(_part(parts, "floor")) > 40  # planks, not one slab
    slats = _all([_part(parts, "tanju slats")])
    assert slats[:, 2].max() == pytest.approx(2.8 - lg.TANJU_DROP, abs=0.01)  # a step down onto the tanju
    ladder = _all([_part(parts, "ladder")])
    assert ladder[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert ladder[:, 2].max() == pytest.approx(2.8 - lg.TANJU_DROP, abs=0.15)  # up to the tanju
    assert ladder[:, 1].max() <= deck[:, 1].min() + 0.3  # in front of the tanju
    roof = _all([_part(parts, "thatch")])
    assert roof[:, 1].min() > deck[:, 1].min() + 0.5  # the tanju is open to the sky
    # each hearth is a timber box filled with earth, the fill a little below the box's rim
    assert _pieces(_part(parts, "hearth frames")) == 4 * 4
    assert tuple(_part(parts, "hearth frames").color) == sw.BELIAN
    rim = _all([_part(parts, "hearth frames")])[:, 2].max()
    assert _all([_part(parts, "hearths")])[:, 2].max() < rim


def test_the_longhouse_rooms_have_their_real_depths():
    """Tanju about 3 m, ruai 4-5 m, bilik about 6-7 m (Sather; Sarawak Cultural Village); the tall main posts stand
    under the ridge beam."""
    yf, y1, y2, y3 = lg.longhouse_lines(15.0)
    assert y3 - yf == pytest.approx(15.0)
    assert y1 - yf == pytest.approx(3.0, abs=0.1)
    assert 4.0 <= y2 - y1 <= 5.2
    assert 6.0 <= y3 - y2 <= 7.5
    parts = ds.build("longhouse_section")
    rail = _all([_part(parts, "rail")])
    assert rail[:, 1].mean() == pytest.approx(y1, abs=0.1)  # the rail along the ruai's front
    sill = _all([_part(parts, "thresholds")])
    assert sill[:, 1].min() < y2 < sill[:, 1].max() + 0.1  # the doors in the wall between ruai and bilik
    tall = max(_components(_part(parts, "posts")), key=lambda v: v[:, 2].max())
    beam = _all([_part(parts, "ridge beam")])
    assert tall[:, 1].mean() == pytest.approx(beam[:, 1].mean(), abs=0.02)  # the main posts carry the ridge beam


def test_the_longhouse_section_follows_its_sliders():
    a = ds.build("longhouse_section", {"rooms": 9, "room_w": 5.0, "stilt": 4.0, "pitch": 50.0})
    floor = _all([_part(a, "floor")])
    assert np.ptp(floor[:, 0]) == pytest.approx(45.0, rel=0.02)
    assert floor[:, 2].max() == pytest.approx(4.0)
    assert _pieces(_part(a, "posts")) == 10 * lg.POST_LINES
    assert _pieces(_part(a, "doors")) == 9
    assert _pieces(_part(a, "tanju slats")) == lg.tanju_slats(45.0)
    low = _all(ds.build("longhouse_section", {"pitch": 30.0}))[:, 2].max()
    high = _all(ds.build("longhouse_section", {"pitch": 55.0}))[:, 2].max()
    assert high > low + 3.0  # a steeper roof stands taller
    deep = ds.build("longhouse_section", {"depth": 20.0})
    deck = _all([_part(deep, "floor"), _part(deep, "tanju slats")])
    assert np.ptp(deck[:, 1]) == pytest.approx(20.0, rel=0.02)
    assert lg.tanju_slats(120.0) <= lg.MAX_SLATS and lg.tanju_slats(18.0) > 150  # 7-8 cm slats


# ------------------------------------------------------------------ the atap roof
ROOF_WORDS = {"wall plates", "ridge beam", "rafters", "battens", "thatch", "eave fringe", "ridge cap", "ridge ties",
              "barge boards", "lashings"}


def test_the_atap_roof_follows_its_sizes():
    v = ds.design("roof_atap").values()
    assert v == {"length": 10.0, "width": 8.0, "pitch": 45.0, "overhang": 1.0}
    parts = ds.build("roof_atap")
    assert _words("roof_atap", parts) == ROOF_WORDS
    V = _all(parts)
    assert np.ptp(V[:, 0]) == pytest.approx(10.0, rel=0.02)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert np.ptp(V[:, 1]) == pytest.approx(8.0 + 2 * 1.0, abs=0.12)
    plates = _all([_part(parts, "wall plates")])
    assert np.ptp(plates[:, 1]) == pytest.approx(8.0, abs=0.01)  # the walls it sits on
    rise = (4.0 + 1.0) * math.tan(math.radians(45.0))
    assert rise + 0.1 < V[:, 2].max() < rise + 0.9  # the thatch's thickness and the ridge cap on top
    big = _all(ds.build("roof_atap", {"length": 30.0, "width": 12.0, "pitch": 60.0, "overhang": 2.0}))
    assert np.ptp(big[:, 0]) == pytest.approx(30.0, rel=0.02)
    assert np.ptp(big[:, 1]) == pytest.approx(16.0, abs=0.12)
    assert big[:, 2].max() > (8.0 * math.tan(math.radians(60.0)))


def test_the_atap_roof_is_laid_in_courses_with_ties_and_a_ragged_eave():
    for length in (2.0, 10.0, 60.0):
        parts = ds.build("roof_atap", {"length": length})
        assert _pieces(_part(parts, "ridge ties")) == lg.ridge_ties(length)
        assert _pieces(_part(parts, "eave fringe")) == 2  # one thick ragged edge each side
        assert _pieces(_part(parts, "rafters")) == 2 * lg.rafter_pairs(length)
    assert lg.ridge_ties(60.0) > lg.ridge_ties(10.0) > lg.ridge_ties(2.0) >= 2
    parts = ds.build("roof_atap")
    slope = 5.0 / math.cos(math.radians(45.0))
    assert _pieces(_part(parts, "thatch")) == 2 * lg.thatch_courses(slope)  # overlapping rows each side
    assert _pieces(_part(parts, "battens")) == 2 * lg.thatch_courses(slope)  # a batten under every row
    fringe = _part(parts, "eave fringe")
    assert len(fringe.vertices) > 8 * lg.fringe_teeth(10.0)  # a tassel of leaf tips every hand-width
    assert lg.fringe_teeth(60.0) <= lg.MAX_TEETH
    assert lg.thatch_courses(40.0) <= lg.MAX_COURSES and lg.thatch_courses(6.0) >= 15

    assert "eave" in ds.design("roof_atap").tip  # it says it rests on its eave tips


def _rows_down_the_slope(parts, pitch):
    """Each row of thatch on the +y slope as (s, h) of its vertices: s down the slope, h off it."""
    p = math.radians(pitch)
    et = np.array([0.0, math.cos(p), -math.sin(p)])
    en = np.array([0.0, math.sin(p), math.cos(p)])
    rows = [v for v in _components(_part(parts, "thatch")) if v[:, 1].mean() > 0.0]
    rows = [(v @ et, v @ en) for v in rows]
    return sorted(rows, key=lambda r: r[0].max())


@pytest.mark.parametrize("pitch", (45.0, 30.0, 60.0))
def test_the_atap_rows_overlap_and_step_down_at_every_butt(pitch):
    parts = ds.build("roof_atap", {"pitch": pitch})
    rows = _rows_down_the_slope(parts, pitch)
    slope = 5.0 / math.cos(math.radians(pitch))
    assert len(rows) == lg.thatch_courses(slope)
    drops = []
    for (s_up, h_up), (s_lo, h_lo) in zip(rows[:-1], rows[1:]):
        butt = s_up.max()  # the upper row's lowest leaf tip
        assert s_lo.min() < butt - 0.2  # the row below starts well under the row over it (they overlap)
        top_up = h_up[s_up > butt - 0.12].max()  # the upper row's top at its thick butt
        key = np.round(s_lo, 3)  # the row below's top: its highest point at each line across it, in between flat
        ks = np.unique(key)
        top_lo = np.array([h_lo[key == k].max() for k in ks])
        drops.append(top_up - np.interp(butt + 0.03, ks, top_lo))  # down onto the row below, just past the butt
    assert min(drops) > 0.05, np.round(drops, 3)  # a sawtooth: one clear step per course


def test_the_atap_battens_are_tied_to_the_rafters():
    for length, cap in ((10.0, lg.ROOF_TIES), (60.0, lg.ROOF_TIES)):
        parts = ds.build("roof_atap", {"length": length})
        C = lg.thatch_courses(5.0 / math.cos(math.radians(45.0)))
        nr = lg.rafter_pairs(length)
        ties = lg.batten_ties(C, nr, cap)
        assert ties <= cap and ties >= min(2 * C * nr, cap) // 2
        # a ring at each rafter's foot, two over the ridge, and the batten ties
        assert _pieces(_part(parts, "lashings")) == 4 * nr + ties
    assert lg.batten_ties(21, 17, lg.ROOF_TIES) == 2 * 21 * 17  # a small roof: every crossing tied


# ------------------------------------------------------------------ the baruk
BARUK_WORDS = {"posts", "joists", "ring beams", "floor", "walls", "wall bands", "wall plate", "door", "door frame",
               "shutters", "railing", "rafters", "battens", "thatch", "eave fringe", "hatch", "hatch frame", "finial",
               "hornbill", "ladder", "lashings", "hearth", "hearth frame", "hearth stones"}


def test_the_baruk_stands_round_on_its_posts():
    v = ds.design("baruk").values()
    assert v == {"diameter": 8.0, "stilt": 2.5, "roof_h": 7.0}
    parts = ds.build("baruk")
    assert _words("baruk", parts) == BARUK_WORDS
    floor = _all([_part(parts, "floor")])
    assert np.ptp(floor[:, 0]) == pytest.approx(8.0, rel=0.02) and np.ptp(floor[:, 1]) == pytest.approx(8.0, rel=0.02)
    assert floor[:, 2].max() == pytest.approx(2.5)
    assert _pieces(_part(parts, "floor")) > 60  # split bamboo slats
    thatch = _all([_part(parts, "thatch")])
    assert thatch[:, 2].max() == pytest.approx(2.5 + lg.BARUK_WALL + 7.0, abs=0.05)  # the cone's tip
    top = _all(parts)[:, 2].max()
    assert top == pytest.approx(2.5 + lg.BARUK_WALL + 7.0 + lg.FINIAL, abs=0.05)  # the finial on top
    assert _pieces(_part(parts, "posts")) == lg.baruk_posts(8.0) + 1  # the ring and the middle post
    assert _pieces(_part(parts, "joists")) == lg.baruk_posts(8.0)  # one joist out to each ring post
    assert _pieces(_part(parts, "rafters")) == lg.baruk_rafters(8.0)
    r = np.hypot(thatch[:, 0], thatch[:, 1])
    assert r.max() > 4.0 - 0.6  # the eaves reach out over the gallery
    ladder = _all([_part(parts, "ladder")])
    assert ladder[:, 1].max() <= -4.0 + 0.3 and ladder[:, 2].max() == pytest.approx(2.5, abs=0.15)
    walls = _all([_part(parts, "walls")])
    assert np.hypot(walls[:, 0], walls[:, 1]).max() < 4.0 - 0.5  # a gallery ring round the walls


@pytest.mark.parametrize("vals", ({}, {"diameter": 5.0, "stilt": 1.5, "roof_h": 4.0},
                                  {"diameter": 12.0, "stilt": 4.0, "roof_h": 12.0}))
def test_the_baruk_hatch_opens_a_hole_in_the_thatch(vals):
    v = {**ds.design("baruk").values(), **vals}
    parts = ds.build("baruk", v)
    z_top, z_bot, a_h, half = lg.baruk_hatch(v["diameter"], v["stilt"], v["roof_h"])
    th = _all([_part(parts, "thatch")])
    ang = np.abs(np.arctan2(th[:, 1], th[:, 0]) - a_h)
    r = np.hypot(th[:, 0], th[:, 1])
    hole = (ang * r < 0.6 * half) & (th[:, 2] < z_top - 0.05) & (th[:, 2] > z_bot + 0.05)
    assert not hole.any()  # no thatch over the opening
    ring = (ang * r > 2.0 * half) & (th[:, 2] < z_top - 0.05) & (th[:, 2] > z_bot + 0.05)
    assert ring.any()  # but all round the rest of the cone
    # the hatch: its own short rows of thatch on a bamboo frame, propped open
    assert _pieces(_part(parts, "hatch")) >= 3
    assert tuple(_part(parts, "hatch").color) == sw.ATAP
    assert _pieces(_part(parts, "hatch frame")) >= 5  # two rails, two bars and the prop
    assert tuple(_part(parts, "hatch frame").color) == sw.BAMBOO
    for b in _components(_part(parts, "battens")):  # every batten is a hoop round the cone, not the prop
        assert abs(b[:, 0].mean()) < 0.05 and abs(b[:, 1].mean()) < 0.05
    hv = _all([_part(parts, "hatch")])
    assert hv[:, 2].min() > z_bot - 0.6 and hv[:, 2].max() < z_top + 0.4
    # the hearth: a belian box frame filled with earth
    assert _pieces(_part(parts, "hearth frame")) == 4
    assert _all([_part(parts, "hearth")])[:, 2].max() < _all([_part(parts, "hearth frame")])[:, 2].max()


def test_the_hornbill_perches_beside_the_spire_not_through_it():
    parts = ds.build("baruk")
    bird = _all([_part(parts, "hornbill")])
    assert np.hypot(bird[:, 0], bird[:, 1]).min() > 0.14  # clear of the spire and its collars
    fin = _all([_part(parts, "finial")])
    assert np.hypot(fin[:, 0], fin[:, 1]).max() > 0.45  # a perch reaches out to its feet


def test_the_baruk_follows_its_sliders():
    assert lg.baruk_posts(12.0) > lg.baruk_posts(8.0) > lg.baruk_posts(5.0) >= 6
    for D, s, r in ((5.0, 1.5, 4.0), (12.0, 4.0, 12.0)):
        parts = ds.build("baruk", {"diameter": D, "stilt": s, "roof_h": r})
        floor = _all([_part(parts, "floor")])
        assert np.ptp(floor[:, 0]) == pytest.approx(D, rel=0.02) and floor[:, 2].max() == pytest.approx(s)
        assert _all([_part(parts, "thatch")])[:, 2].max() == pytest.approx(s + lg.BARUK_WALL + r, abs=0.05)
        assert _pieces(_part(parts, "posts")) == lg.baruk_posts(D) + 1


# ------------------------------------------------------------------ the aso panel
ASO_WORDS = {"board", "border", "fills", "outlines", "grooves", "accents", "red line"}


def test_the_aso_panel_hangs_on_the_wall_symmetric():
    v = ds.design("panel_aso").values()
    assert v == {"width": 3.0, "height": 1.2, "relief": 0.03, "ground": 0}
    parts = ds.build("panel_aso")
    assert _words("panel_aso", parts) == ASO_WORDS
    V = _all(parts)
    assert np.ptp(V[:, 0]) == pytest.approx(3.0, rel=0.02) and np.ptp(V[:, 2]) == pytest.approx(1.2, rel=0.02)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6) and V[:, 0].min() == pytest.approx(-1.5, rel=0.02)
    assert V[:, 1].max() <= 1e-9 and V[:, 1].min() == pytest.approx(-(lg.BOARD + 0.03 + lg.PROUD), abs=1e-6)
    lines = _all([_part(parts, "outlines")])
    assert lines[:, 0].max() == pytest.approx(-lines[:, 0].min(), abs=0.02)  # symmetric about the middle
    # several depths: the grooves sit below the fills, the outlines stand proud of them
    depth = {w: -_all([_part(parts, w)])[:, 1].min() for w in ("board", "grooves", "fills", "outlines")}
    assert depth["board"] < depth["grooves"] < depth["fills"] < depth["outlines"]
    assert _pieces(_part(parts, "board")) >= 3  # a few planks
    board = _part(parts, "board")
    assert tuple(board.color) == sw.MOTIF_WHITE
    assert tuple(_part(parts, "fills").color) == sw.MOTIF_YELLOW
    yellow = ds.build("panel_aso", {"ground": 1})
    assert tuple(_part(yellow, "board").color) == sw.MOTIF_YELLOW
    assert tuple(_part(yellow, "fills").color) == sw.MOTIF_WHITE
    assert tuple(_part(parts, "outlines").color) == sw.MOTIF_BLACK
    assert tuple(_part(parts, "accents").color) == sw.MOTIF_RED


def test_the_aso_head_has_its_eye_teeth_and_curls():
    s = lg.aso_shapes(3.0, 1.2)
    assert {"fills", "outlines", "grooves", "accents"} <= set(s)
    assert len(s["teeth"].geoms if hasattr(s["teeth"], "geoms") else [s["teeth"]]) >= 2 * lg.TEETH
    assert s["fills"].area > 0.12 * 3.0 * 1.2  # a full motif, not a stick figure
    eyes = s["eyes"]
    assert len(eyes.geoms) == 2  # a pair, one each side
    xs = sorted(g.centroid.x for g in eyes.geoms)
    assert xs[0] == pytest.approx(-xs[1], abs=1e-6) and xs[1] > 0.05
    assert s["accents"].intersection(s["teeth"]).area < 1e-7  # the tongue stays between the teeth


SIZES = ((3.0, 1.2), (0.8, 3.0), (8.0, 0.4), (1.5, 1.2), (2.0, 1.0), (8.0, 3.0), (0.8, 0.4), (1.0, 1.2))


@pytest.mark.parametrize("W,H", SIZES)
def test_the_aso_painting_covers_the_whole_board(W, H):
    """No big empty ground: the motif fills the board both ways and curly kelawit fill what it leaves."""
    s = lg.aso_shapes(W, H)
    least = 0.35 if (W, H) in SIZES[:3] else 0.32  # the default and the two far ends, then the rest
    assert s["fills"].area / (W * H) > least, s["fills"].area / (W * H)
    x0, z0, x1, z1 = s["fills"].bounds
    b = lg._aso_margins(W, H)[0]
    assert x1 - x0 > 0.85 * (W - 2 * b) and z1 - z0 > 0.85 * (H - 2 * b)
    assert 0.85 <= s["fx"] <= 1.2  # the curls stay round, not stretched into ovals
    kel = s["kelawit"]
    assert len(getattr(kel, "geoms", [kel])) >= 4  # curls in the empty spaces
    assert kel.intersection(s["border"]).area < 1e-9
    mirrored = affinity.scale(s["fills"], -1.0, 1.0, origin=(0, 0))
    assert s["fills"].symmetric_difference(mirrored).area < 0.01 * s["fills"].area  # the same both sides


def test_the_aso_layers_do_not_share_faces_and_paint_stays_thin():
    parts = ds.build("panel_aso")
    border = _all([_part(parts, "border")])
    board = _all([_part(parts, "board")])
    b = lg._aso_margins(3.0, 1.2)[0]
    assert np.abs(border[:, 0]).max() == pytest.approx(1.5) and border[:, 1].max() == pytest.approx(0.0)
    # the planks sit inside the frame: no face of the frame lies on a plank's end, top or bottom face
    assert np.abs(board[:, 0]).max() == pytest.approx(1.5 - b)
    assert board[:, 2].min() == pytest.approx(b) and board[:, 2].max() == pytest.approx(1.2 - b)
    assert border[:, 1].min() < board[:, 1].min() - 0.01  # and it stands proud of their front
    line = _all([_part(parts, "red line")])
    assert tuple(_part(parts, "red line").color) == sw.MOTIF_RED
    assert -line[:, 1].min() - lg.BOARD <= 0.003  # painted on, not a rail
    fills = -_all([_part(parts, "fills")])[:, 1].min()
    outl = -_all([_part(parts, "outlines")])[:, 1].min()
    assert 0.002 <= outl - fills <= 0.005  # the black outlines barely stand off the fills


def test_the_aso_panel_repeats_its_scrolls_along_its_width():
    assert lg.aso_units(8.0, 1.2) > lg.aso_units(3.0, 1.2) >= lg.aso_units(1.0, 1.2) >= 0
    assert lg.aso_units(8.0, 0.4) <= lg.MAX_UNITS
    wide = ds.build("panel_aso", {"width": 8.0, "height": 1.0, "relief": 0.04})
    V = _all(wide)
    assert np.ptp(V[:, 0]) == pytest.approx(8.0, rel=0.02) and np.ptp(V[:, 2]) == pytest.approx(1.0, rel=0.02)
    assert V[:, 1].min() == pytest.approx(-(lg.BOARD + 0.04 + lg.PROUD), abs=1e-6)
    narrow = ds.build("panel_aso", {"width": 3.0})
    assert _pieces(_part(wide, "accents")) > _pieces(_part(narrow, "accents"))  # more scrolls, more red eyes


# ------------------------------------------------------------------ the panel
def test_the_designs_panel_shows_the_pieces(qapp):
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
