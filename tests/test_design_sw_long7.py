"""Longhouse pieces, part 7 (design_sw_long7.py): an openwork tree-of-life panel, crossed gable horns, an openwork
verandah balustrade, an openwork vent board, an aso guardian post, a kelawit tendril frieze, a beadwork panel, an
earth crocodile mound, Melanau jalur starch troughs and a Melanau jerunei burial pole. Each builds at its defaults
and at the ends of its sliders, keeps to its sizes and the triangle budget, is built of its real parts in detail
and shows its telling details."""
import time

import numpy as np
import pytest
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from postterra_sketchmapper import design_sarawak as sw
from postterra_sketchmapper import design_sw_long7 as l7
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.solid import _polygons

KEYS = ("kenyah_relief_tree_panel", "ou_gable_crossed_horns", "ou_openwork_balustrade", "ou_openwork_vent_panel",
        "ou_aso_guardian_post", "ou_kelawit_scroll_frieze", "ou_bead_mosaic_panel", "dayak_earth_crocodile_effigy",
        "melanau_jalur_trough", "melanau_jerunei")
BUDGET, BUDGET_HIGH = 150_000, 400_000  # triangles at the defaults, and at any slider's high end


def _all(parts):
    return np.vstack([p.vertices for p in parts])


def _part(parts, word):
    hit = [p for p in parts if p.name.endswith(" " + word)]
    assert hit, (word, [p.name for p in parts])
    return hit[0]


def _words(key, parts):
    name = ds.design(key).name
    return {ds.part_word(name, p) for p in parts}


def _pieces(part) -> int:
    """How many separate closed pieces a part is made of."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[0]


def _volume(part) -> float:
    t = np.asarray(part.vertices)[np.asarray(part.faces)]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


def _tris(parts) -> int:
    return sum(len(p.faces) for p in parts)


def _one_piece(*geoms) -> int:
    """How many separate pieces of wood the drawn shapes make together (1: all cut from one plank)."""
    whole = shapely.union_all([g.buffer(1e-4) for g in geoms if not g.is_empty])
    return len(_polygons(whole, 1e-7))


def _own_pixels(img) -> float:
    """The share of a tile's pixels drawn in the piece's own colours (not empty, not the wall behind it)."""
    own = n = 0
    for x in range(0, img.width(), 3):
        for y in range(0, img.height(), 3):
            c = img.pixelColor(x, y)
            n += 1
            if c.alpha() < 128:
                continue
            r, g, b = c.red(), c.green(), c.blue()
            wall = r / max(b, 1) < 1.25 and r > 90  # the wall's light grey-beige (shaded)
            own += not wall
    return own / n


def _ends(key):
    d = ds.design(key)
    return {p.key: p.lo for p in d.params}, {p.key: p.hi for p in d.params}


# ------------------------------------------------------------------ the kind
def test_the_pieces_are_longhouse_pieces_in_the_catalogue_order():
    assert tuple(d.key for d in l7.DESIGNS) == KEYS
    assert l7.KIND == "Longhouse" and all(d.category == "Longhouse" for d in l7.DESIGNS)
    longhouse = [d.key for d in ds.in_category("Longhouse")]
    assert all(k in longhouse for k in KEYS)
    assert set(KEYS) <= set(ds.BUILDERS)
    for d in l7.DESIGNS:
        assert 2 <= len(d.params) <= 6, d.key
        for p in d.params:
            assert p.lo <= p.default <= p.hi, (d.key, p.key)
            if p.unit == "" and p.decimals == 0:
                assert p.step == 1, (d.key, p.key)  # a count or a choice
        assert d.place in ("ground", "facade", "wall"), d.key
        assert d.tip and d.tip.strip()[-1] not in ".;,", d.key
        if d.place == "wall":
            assert {"width", "height", "depth"} <= {p.key for p in d.params}
            assert [p.label for p in d.params if p.key == "depth"] == ["Push in"]
        if d.place == "facade":
            assert "width" in {p.key for p in d.params}


@pytest.mark.parametrize("key", [k for k in KEYS if ds.design(k).place == "facade"])
def test_a_facade_piece_stays_light_enough_for_its_tile_to_sort_behind_the_wall(key):
    # the tile drawing cuts the wall behind into small pieces (so it sorts behind the piece) only while the whole
    # drawing is under 60,000 triangles; over that, the wall draws over the piece in stripes
    assert _tris(ds.build(key)) < 58_000, (key, _tris(ds.build(key)))


@pytest.mark.parametrize("key", KEYS)
def test_every_piece_builds_named_in_budget_at_every_end(key):
    t0 = time.perf_counter()
    parts = ds.build(key)
    assert time.perf_counter() - t0 < 2.0, key
    assert _tris(parts) < BUDGET, (key, _tris(parts))
    assert not any(" part " in p.name for p in parts)
    assert len({p.name for p in parts}) == len(parts)
    for vals in _ends(key):
        p = ds.build(key, vals)
        assert np.isfinite(_all(p)).all()
        assert _tris(p) < BUDGET_HIGH, (key, _tris(p))
    for p in ds.design(key).params:  # each slider's own high end too (the rest at defaults)
        assert _tris(ds.build(key, {p.key: p.hi})) < BUDGET_HIGH, (key, p.key)


@pytest.mark.parametrize("key", KEYS)
def test_every_piece_is_closed_at_its_ends_too(key):
    from collections import Counter

    for vals in _ends(key):
        for p in ds.build(key, vals):
            V, F = np.asarray(p.vertices), np.asarray(p.faces)
            uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
            F = inv.ravel()[F]
            F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
            edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
            assert all(edges[(b, a)] == k for (a, b), k in edges.items()), (key, p.name)
            assert _volume(p) > 0, (key, p.name)


@pytest.mark.parametrize("key", KEYS)
def test_facade_pieces_hang_in_front_and_models_stand_on_the_ground(key):
    d = ds.design(key)
    for vals in (None, *_ends(key)):
        V = _all(ds.build(key, vals))
        if d.place == "facade":
            assert V[:, 1].max() <= 1e-6, key
        elif d.place == "wall":
            assert V[:, 1].min() >= -1e-6 and V[:, 1].max() <= d.values(vals)["depth"] + 1e-6
        else:
            assert V[:, 2].min() >= -0.06, key


@pytest.mark.parametrize("key", KEYS)
def test_the_same_sizes_build_the_same_model(key):
    a, b = ds.build(key), ds.build(key)
    assert [p.name for p in a] == [p.name for p in b]
    assert all(np.array_equal(p.vertices, q.vertices) for p, q in zip(a, b))  # small irregularities from a fixed seed


def test_the_designs_panel_shows_the_pieces(qapp):
    from postterra_sketchmapper.ui.designs_panel import ICON, _draw_design, tile_text

    shown = [d.key for d in ds.in_category("Longhouse")]
    for key in KEYS:
        assert key in shown
        assert max(len(s) for s in tile_text(ds.design(key).name).split("\n")) <= 16, key
        t0 = time.thread_time()  # its own work: a busy PC counts for less
        img = _draw_design(key, ICON, 2.0)
        assert time.thread_time() - t0 < 4.0, key
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.04, key  # something is drawn
        if ds.design(key).place in ("facade", "wall"):  # and the piece itself shows, not just the wall behind it
            assert _own_pixels(img) > 0.04, (key, _own_pixels(img))
    img = _draw_design("ou_kelawit_scroll_frieze", ICON, 2.0)  # the frieze's motifs read against its dark ground
    px = [img.pixelColor(x, y) for x in range(0, img.width(), 2) for y in range(0, img.height(), 2)]
    px = [(c.red(), c.green(), c.blue()) for c in px if c.alpha() > 128]
    wood = sum(r / max(b, 1) > 1.6 and r > 30 for r, g, b in px) / len(px)
    stain = sum(r / max(b, 1) < 1.2 and r < 45 for r, g, b in px) / len(px)
    assert wood > 0.03 and stain > 0.03, (wood, stain)


def test_new_colours_have_words():
    for c in (l7.BEAD_BLUE, l7.BEAD_GREEN, l7.GRASS, l7.EARTH, l7.STARCH, l7.RATTAN):
        assert ds.COLOUR_WORDS[c]


def test_the_module_registers_through_the_sarawak_groundwork():
    assert "design_sw_long7" in sw.GROUPS
    assert all(ds.BY_KEY[k] is d for k, d in zip(KEYS, l7.DESIGNS))


# ------------------------------------------------------------------ shared carving tools
def test_a_tendril_curls_into_a_spiral_with_side_hooks():
    one = l7.kelawit((0.0, 0.0), 0.0, 1.0, style=0)
    assert one.is_valid and len(_polygons(one, 1e-9)) == 1  # stem, curl and hooks are one piece of wood
    short = l7.kelawit((0.0, 0.0), 0.0, 1.0, style=2)
    assert one.area > short.area and one.length > short.length  # Kenyah long curls, Berawan short thorns
    mirrored = l7.kelawit((0.0, 0.0), 0.0, 1.0, style=0, hand=-1)
    assert mirrored.bounds[0] == pytest.approx(-one.bounds[2], abs=1e-6)


def test_a_carving_has_raised_edges_round_a_sunk_middle():
    from shapely.geometry import box

    m = ds._Mesh()
    l7.carve(m, sw.BELIAN, box(-0.5, 0.0, 0.5, 0.2), -0.05, 0.0, "board", "carving", edge=0.02, sink=0.01)
    parts = {p.name: p for p in m.parts("x")}
    board, rims = parts["x board"], parts["x carving"]
    assert board.vertices[:, 1].min() == pytest.approx(-0.04) and rims.vertices[:, 1].min() == pytest.approx(-0.05)
    assert _volume(rims) == pytest.approx((1.0 * 0.2 - 0.96 * 0.16) * 0.01, rel=0.02)


def test_a_swept_tube_is_round_and_closed():
    t = np.linspace(0, np.pi, 30)
    V, F = l7.sweep(np.column_stack([np.cos(t), np.zeros_like(t), np.sin(t)]), np.full(30, 0.1), n=16)
    tri = V[F]
    vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    assert vol == pytest.approx(np.pi * 0.1 ** 2 * np.pi, rel=0.05)


# ------------------------------------------------------------------ the openwork tree-of-life panel
def test_the_tree_panel_is_a_pierced_board_with_a_tree_and_two_hornbills():
    key = "kenyah_relief_tree_panel"
    v = ds.design(key).values({"width": 2.0, "height": 1.4, "thick": 0.06})
    parts = ds.build(key, v)
    assert {"frame", "tree", "tendrils", "hornbills", "carving", "pegs"} <= _words(key, parts)
    V = _all(parts)
    assert np.ptp(V[:, 0]) == pytest.approx(2.0, rel=0.02) and V[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert V[:, 2].max() == pytest.approx(1.4, rel=0.02) and np.ptp(V[:, 1]) == pytest.approx(0.06, rel=0.02)
    assert V[:, 0].max() == pytest.approx(-V[:, 0].min(), abs=1e-6)  # mirrored about its middle
    shapes = l7.tree_panel_shapes(v)
    assert len(_polygons(shapes["hornbills"], 1e-9)) == 2
    assert all(len(p.interiors) >= 1 for p in _polygons(shapes["hornbills"], 1e-9))  # an eye cut right through
    solid = sum(_volume(p) for p in parts)
    assert 0.25 * 2.0 * 1.4 * 0.06 < solid < 0.8 * 2.0 * 1.4 * 0.06  # cut right through
    lo = sum(_volume(p) for p in ds.build(key, dict(v, density=0.2)))
    hi = sum(_volume(p) for p in ds.build(key, dict(v, density=0.8)))
    assert hi < lo  # more holes, less wood
    many = l7.tree_panel_shapes(dict(v, density=0.8))["curls"]
    few = l7.tree_panel_shapes(dict(v, density=0.2))["curls"]
    assert many > few >= 6  # and more tendrils
    assert len(_part(parts, "carving").faces) > 4 * len(_part(parts, "frame").faces)  # the carving is the detail


@pytest.mark.parametrize("which", ["defaults", "low", "high"])
def test_the_tree_panel_is_cut_from_one_plank(which):
    """Openwork is cut from one plank: the hornbills, every tendril and the tree all join the frame."""
    key = "kenyah_relief_tree_panel"
    lo, hi = _ends(key)
    v = ds.design(key).values({"defaults": None, "low": lo, "high": hi}[which])
    s = l7.tree_panel_shapes(v)
    assert _one_piece(s["frame"], s["tree"], s["tendrils"], s["hornbills"]) == 1


# ------------------------------------------------------------------ the crossed gable horns
def test_the_gable_horns_follow_the_pitch_and_cross_at_the_top():
    key = "ou_gable_crossed_horns"
    v = ds.design(key).values({"width": 8.0, "pitch": 40, "horn": 1.0, "board": 0.35, "turns": 1.5})
    parts = ds.build(key, v)
    assert {"bargeboards", "horns", "scroll relief", "pegs"} <= _words(key, parts)
    boards = _part(parts, "bargeboards").vertices
    assert np.ptp(boards[:, 0]) == pytest.approx(8.0, rel=0.02) and boards[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    apex = 4.0 * np.tan(np.radians(40))
    assert l7.gable_apex(v) == pytest.approx(apex + 0.35 / np.cos(np.radians(40)))
    assert boards[:, 2].max() > apex  # they run on past the apex, crossing
    horns = _part(parts, "horns")
    assert _pieces(horns) == 2
    top = _all(parts)[:, 2].max()
    assert top > apex + 0.3 * 1.0
    longer = _all(ds.build(key, dict(v, horn=2.0)))[:, 2].max()
    assert longer > top + 0.3
    steep = _part(ds.build(key, dict(v, pitch=60)), "bargeboards").vertices[:, 2].max()
    assert steep > boards[:, 2].max() + 2.0
    plain = _part(ds.build(key, dict(v, turns=0)), "horns")
    curly = _part(ds.build(key, dict(v, turns=3)), "horns")
    assert len(curly.faces) > len(plain.faces)  # the spirals at the ends
    assert _pieces(_part(parts, "pegs")) >= 6  # pegged to the purlin ends down each board
    assert _all(parts)[:, 1].max() <= 1e-6
    assert "horn carving" in _words(key, parts)


@pytest.mark.parametrize("vals", [{}, {"board": 0.2, "turns": 0}, {"board": 0.6, "pitch": 60, "turns": 3}])
def test_the_gable_horns_run_out_of_the_boards_and_the_boards_are_carved_all_along(vals):
    key = "ou_gable_crossed_horns"
    v = ds.design(key).values(vals)
    s = l7.gable_shapes(v)
    board, horn = s["board"], s["horn"]
    assert board.intersection(horn).area < 1e-4 * board.area
    joint = board.boundary.intersection(horn.buffer(1e-5)).length
    assert joint == pytest.approx(v["board"], rel=0.05)  # the horn springs from the board's whole end: no step
    assert s["relief"].intersection(board).area > 0.3 * board.area  # a running scroll all along, not a thin line
    assert s["horn relief"].area > 0.25 * horn.area  # the horn's face is carved too


# ------------------------------------------------------------------ the openwork balustrade
def test_the_balustrade_has_a_post_between_each_two_panels():
    key = "ou_openwork_balustrade"
    v = ds.design(key).values({"width": 8.0, "height": 0.9, "panel": 1.0, "rail": 0.08})
    parts = ds.build(key, v)
    assert {"handrail", "bottom rail", "posts", "post caps", "panels", "carving", "pegs"} <= _words(key, parts)
    V = _all(parts)
    assert np.ptp(V[:, 0]) == pytest.approx(8.0, rel=0.02) and V[:, 2].max() == pytest.approx(0.9, rel=0.02)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert _pieces(_part(parts, "posts")) == 9  # 8 panels
    assert _pieces(_part(parts, "post caps")) == 9
    assert _pieces(_part(parts, "panels")) >= 8
    assert _pieces(_part(ds.build(key, dict(v, panel=0.5)), "posts")) == 17
    long = ds.build(key, {"width": 40.0, "panel": 0.5})
    assert _pieces(_part(long, "posts")) == l7.MAX_PANELS + 1  # capped, the panels stretch
    assert np.ptp(_all(long)[:, 0]) == pytest.approx(40.0, rel=0.02)
    thick = _part(ds.build(key, dict(v, rail=0.15)), "handrail").vertices
    assert np.ptp(thick[:, 1]) > np.ptp(_part(parts, "handrail").vertices[:, 1]) + 0.05


@pytest.mark.parametrize("size", [(0.85, 0.6), (0.4, 0.35), (1.3, 0.9)])
def test_a_balustrade_panel_is_one_plank_mostly_wood(size):
    """The aso heads grow out of the scrolls (nothing hangs loose), the field is mostly wood with narrow holes, and
    there is no plain upright spine down the middle."""
    pw, ph = size
    s = l7.balustrade_panel_shapes(pw, ph)
    assert _one_piece(s["border"], s["motif"]) == 1
    field = s["field"]
    assert s["motif"].intersection(field).area > 0.45 * field.area
    x0, z0, x1, z1 = field.bounds
    strip = shapely.geometry.box(-0.002, z0, 0.002, z1)
    assert s["motif"].intersection(strip).area < 0.8 * strip.area  # no plain mullion


# ------------------------------------------------------------------ the openwork vent
def test_the_vent_board_is_pierced_and_fits_its_opening():
    key = "ou_openwork_vent_panel"
    assert key not in ds.DOORLIKE and key not in ds.ROUND
    v = ds.design(key).values({"width": 2.0, "height": 0.4, "depth": 0.12, "density": 0.5, "thick": 0.04})
    parts = ds.build(key, v)
    assert {"frame", "scrolls", "hornbill", "carving"} <= _words(key, parts)
    V = _all(parts)
    assert np.ptp(V[:, 0]) == pytest.approx(2.0, rel=0.02) and np.ptp(V[:, 2]) == pytest.approx(0.4, rel=0.02)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert V[:, 0].max() == pytest.approx(-V[:, 0].min(), abs=1e-6)
    assert _pieces(_part(parts, "hornbill")) == 1
    board = sum(_volume(p) for p in parts if not p.name.endswith("frame"))
    assert board < 0.75 * 2.0 * 0.4 * 0.04
    assert l7.vent_shapes(dict(v, density=0.8))["curls"] > l7.vent_shapes(v)["curls"]
    more = len(_part(ds.build(key, dict(v, density=0.8)), "scrolls").faces)
    assert more > len(_part(parts, "scrolls").faces)


@pytest.mark.parametrize("which", ["defaults", "low", "high"])
def test_the_vent_board_is_one_plank_mostly_wood(which):
    key = "ou_openwork_vent_panel"
    lo, hi = _ends(key)
    v = ds.design(key).values({"defaults": None, "low": lo, "high": hi}[which])
    s = l7.vent_shapes(v)
    assert _one_piece(s["border"], s["hornbill"], s["scrolls"]) == 1  # the hornbill joins the scrolls
    wood = shapely.union_all([s["hornbill"], s["scrolls"]]).intersection(s["field"]).area
    if which == "defaults":
        assert wood > 0.45 * s["field"].area, wood / s["field"].area
    dense = l7.vent_shapes(dict(v, density=0.8))
    sparse = l7.vent_shapes(dict(v, density=0.2))
    wd = shapely.union_all([dense["hornbill"], dense["scrolls"]]).area
    ws = shapely.union_all([sparse["hornbill"], sparse["scrolls"]]).area
    assert wd < ws  # more holes, less wood


# ------------------------------------------------------------------ the aso guardian post
def test_the_aso_post_has_a_shaft_under_a_curling_aso():
    key = "ou_aso_guardian_post"
    v = ds.design(key).values({"height": 2.2, "diameter": 0.3, "share": 0.5, "curl": 0.6})
    parts = ds.build(key, v)
    words = _words(key, parts)
    assert {"shaft", "bands", "aso", "curls", "fangs", "teeth", "eyes", "tongue", "scales", "legs", "crest",
            "scroll relief", "shaft carving"} <= words
    assert "pupils" not in words and _part(parts, "eyes").color == sw.BELIAN  # carved ringed eyes, not googly eyes
    shaft_top = _part(parts, "shaft").vertices[:, 2].max()
    assert _part(parts, "aso").vertices[:, 2].min() <= shaft_top  # the haunches sit on the post top
    assert len(_part(parts, "scroll relief").faces) > 4000  # kelawit scrolls carved all over the body and neck
    assert len(_part(parts, "shaft").faces) + len(_part(parts, "shaft carving").faces) > 3000
    V = _all(parts)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6) and V[:, 2].max() == pytest.approx(2.2, rel=0.02)
    shaft = _part(parts, "shaft").vertices
    assert np.ptp(shaft[shaft[:, 2] < 0.8 * shaft[:, 2].max(), 0]) == pytest.approx(0.3, rel=0.02)
    assert np.ptp(shaft[:, 0]) > 1.1 * 0.3  # its top flares into the disc the aso sits on
    assert shaft[:, 2].max() == pytest.approx(2.2 * 0.5, rel=0.03)
    assert _pieces(_part(parts, "fangs")) == 4
    assert _pieces(_part(parts, "legs")) == 4
    assert np.ptp(_part(parts, "aso").vertices[:, 0]) > 1.5 * 0.3  # the figure is broader than its post
    for vals in _ends(key):
        ps = ds.build(key, vals)
        assert _part(ps, "aso").vertices[:, 2].min() <= _part(ps, "shaft").vertices[:, 2].max() + 1e-9
    tall = ds.build(key, dict(v, share=0.8))
    assert _part(tall, "shaft").vertices[:, 2].max() == pytest.approx(2.2 * 0.2, rel=0.03)
    flat = len(_part(ds.build(key, dict(v, curl=0.0)), "curls").faces)
    assert len(_part(ds.build(key, dict(v, curl=1.0)), "curls").faces) > flat


# ------------------------------------------------------------------ the kelawit frieze
def test_the_frieze_repeats_its_tendrils_along_its_length():
    key = "ou_kelawit_scroll_frieze"
    v = ds.design(key).values({"width": 3.0, "height": 0.4, "repeat": 0.6, "style": 0, "relief": 0.01})
    parts = ds.build(key, v)
    assert {"board", "stem", "tendrils", "border", "carving"} <= _words(key, parts)
    V = _all(parts)
    assert np.ptp(V[:, 0]) == pytest.approx(3.0, rel=0.02) and V[:, 2].max() == pytest.approx(0.4, rel=0.02)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert _pieces(_part(parts, "tendrils")) >= 2 * 5  # 3 m at 0.6 m a repeat, two big kelawit in each
    assert _pieces(_part(ds.build(key, dict(v, repeat=0.3)), "tendrils")) >= 2 * 10
    deep = _all(ds.build(key, dict(v, relief=0.03)))[:, 1].min()
    assert deep < V[:, 1].min() - 0.015  # the carving stands out further
    sizes = [_volume(_part(ds.build(key, dict(v, style=s)), "tendrils")) for s in (0, 1, 2)]
    assert sizes[0] > sizes[2] and len(set(np.round(sizes, 9))) == 3  # Kenyah long curls, Berawan short thorns
    ten = _pieces(_part(ds.build(key, {"width": 3.0, "repeat": 0.3}), "tendrils"))  # 10 repeats
    capped = _pieces(_part(ds.build(key, {"width": 20.0, "repeat": 0.3}), "tendrils"))
    assert capped == pytest.approx(ten * l7.MAX_REPEATS / 10, rel=0.05)  # 40 repeats, not the 67 asked for
    assert _part(parts, "tendrils").color == sw.BELIAN  # carved in the wood
    assert "stained ground" in _words(key, parts)  # the cut-back ground between the motifs, stained dark
    painted = ds.build(key, dict(v, relief=0.0))  # painted flat: black tendrils outlined in white
    assert _part(painted, "tendrils").color == sw.MOTIF_BLACK and "white outline" in _words(key, painted)


@pytest.mark.parametrize("style", [0, 1, 2])
def test_a_running_scroll_fills_its_band_and_its_tendrils_spring_from_the_stem(style):
    """A kelawit band is densely filled (two or three big kelawit and hooks a repeat), and every tendril springs
    from inside the stem (no square-ended stub sticking out past it)."""
    stem, tendrils, roots = l7.running_scroll(3.0, 0.32, 5, style)
    motif = shapely.union_all([stem] + tendrils)
    assert motif.area > 0.35 * 3.0 * 0.32, motif.area / (3.0 * 0.32)
    assert len(tendrils) >= 2 * 5 and len(roots) == len(tendrils)
    for x, z, hw in roots:
        assert stem.buffer(-0.98 * hw).contains(shapely.geometry.Point(x, z)), (x, z, hw)


# ------------------------------------------------------------------ the beadwork panel
GRID = {"black beads", "yellow beads", "white beads", "red beads", "blue beads", "green beads"}


def _beads(parts) -> int:
    return sum(_pieces(p) for p in parts if p.name.split(" ", 4)[-1] in GRID or p.name.endswith(tuple(GRID)))


def test_the_bead_panel_is_a_grid_of_beads_making_a_motif():
    key = "ou_bead_mosaic_panel"
    v = ds.design(key).values({"width": 1.2, "height": 0.8, "bead": 0.006, "motif": 0, "fringe": 0.2})
    parts = ds.build(key, v)
    words = _words(key, parts)
    assert {"backing", "binding", "fringe", "fringe beads", "black beads", "yellow beads", "white beads",
            "red beads"} <= words
    V = _all(parts)
    assert np.ptp(V[:, 0]) == pytest.approx(1.2, rel=0.02)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6) and V[:, 2].max() == pytest.approx(0.8 + 0.2, rel=0.02)
    grid = l7.bead_grid(v)
    assert grid["pitch"] == pytest.approx(0.006)  # real 6 mm beads at the defaults
    assert grid["cols"] * grid["rows"] == pytest.approx(1.2 * 0.8 / 0.006 ** 2, rel=0.05)
    fronts = sum(len(p.faces) for p in parts if ds.part_word(ds.design(key).name, p) in GRID)
    assert fronts >= 4 * grid["cols"] * grid["rows"]  # every bead modelled
    counts = []
    for motif in range(4):
        ps = ds.build(key, dict(v, motif=motif))
        counts.append(tuple(sorted((ds.part_word(ds.design(key).name, p), len(p.faces)) for p in ps
                                   if ds.part_word(ds.design(key).name, p) in GRID)))
    assert len(set(counts)) == 4  # each motif its own pattern
    bare = ds.build(key, dict(v, fringe=0.0))
    assert "fringe" not in _words(key, bare) and _all(bare)[:, 2].max() == pytest.approx(0.8, rel=0.02)
    pattern = l7.bead_pattern(0, 40, 30)
    assert pattern.shape == (30, 40) and len(set(pattern.ravel())) >= 4
    assert np.array_equal(pattern, pattern[:, ::-1])  # mirrored about its middle


def test_the_bead_size_slider_sets_the_bead_size():
    key = "ou_bead_mosaic_panel"
    d = ds.design(key)
    assert [p.label for p in d.params if p.key == "bead"] == ["Bead size (min)"]  # a huge panel gets bigger beads
    for b in (0.004, 0.006, 0.008, 0.01):
        assert l7.bead_grid(d.values({"bead": b}))["pitch"] == pytest.approx(b), b
    big = l7.bead_grid(d.values({"width": 4.0, "height": 3.0, "bead": 0.004}))
    assert big["pitch"] > 0.004 and big["cols"] * big["rows"] <= l7.MAX_BEADS
    small = ds.build(key, d.values({"width": 0.4, "height": 0.3, "bead": 0.004}))
    big_beads = ds.build(key, d.values({"width": 0.4, "height": 0.3, "bead": 0.01}))
    fr = lambda ps: sum(len(p.faces) for p in ps if ds.part_word(d.name, p) in GRID)  # noqa: E731
    assert fr(small) > 4 * fr(big_beads)


# ------------------------------------------------------------------ the earth crocodile
def test_the_earth_crocodile_is_a_long_low_mound_with_legs_and_humps():
    key = "dayak_earth_crocodile_effigy"
    v = ds.design(key).values({"length": 12.0, "width": 2.5, "height": 0.6, "tail": 0.4, "pole": 0})
    parts = ds.build(key, v)
    assert {"body", "legs", "toes", "back humps", "lower jaw", "teeth", "eyes", "grass", "skirt", "lumps",
            "bare earth"} <= _words(key, parts)
    assert "pole" not in _words(key, parts)
    V = _all(parts)
    assert np.ptp(V[:, 1]) == pytest.approx(12.0, rel=0.02) and np.ptp(V[:, 0]) == pytest.approx(2.5, rel=0.02)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6) and V[:, 2].max() == pytest.approx(0.6, rel=0.02)
    body = _part(parts, "body").vertices
    assert body[:, 1].min() < V[:, 1].min() + 0.05 * 12.0  # its head (part of the one lofted body) to the front
    # the head runs smoothly out of the body: no step in the mound's height or width along its front half
    y0 = body[:, 1].min()
    bins = np.arange(y0, y0 + 0.5 * 12.0, 0.02 * 12.0)
    tops, sides = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        sel = body[(body[:, 1] >= a) & (body[:, 1] < b)]
        if len(sel):
            tops.append(sel[:, 2].max())
            sides.append(np.abs(sel[:, 0]).max())
    assert np.abs(np.diff(tops)).max() < 0.08 * 0.6 * 2, np.abs(np.diff(tops)).max()
    assert np.abs(np.diff(sides)).max() < 0.06 * 2.5, np.abs(np.diff(sides)).max()
    assert _pieces(_part(parts, "lumps")) >= 12 and _pieces(_part(parts, "bare earth")) >= 4
    assert _pieces(_part(parts, "legs")) == 4
    assert _pieces(_part(parts, "toes")) == 4 * 4
    assert _pieces(_part(parts, "back humps")) >= 5
    assert _pieces(_part(parts, "grass")) >= 350  # dense grass tufts all over the mound
    straight = _part(ds.build(key, dict(v, tail=0.0)), "body").vertices
    wavy = _part(ds.build(key, dict(v, tail=1.0)), "body").vertices
    tail = lambda B: B[B[:, 1] > 2.0]  # noqa: E731
    assert np.abs(tail(wavy)[:, 0]).max() > np.abs(tail(straight)[:, 0]).max() + 0.2
    with_pole = ds.build(key, dict(v, pole=1))
    assert {"pole", "lashing"} <= _words(key, with_pole) and _all(with_pole)[:, 2].max() > 2.0
    assert np.ptp(_all(ds.build(key, dict(v, length=17.0)))[:, 1]) == pytest.approx(17.0, rel=0.02)


# ------------------------------------------------------------------ the jalur troughs
def test_the_jalur_troughs_are_hollow_logs_in_a_chain():
    key = "melanau_jalur_trough"
    v = ds.design(key).values({"length": 4.0, "width": 0.6, "count": 2, "wall": 0.06})
    parts = ds.build(key, v)
    assert {"troughs", "blocks", "wedges", "bamboo gutter", "gutter stands", "lashing", "sago starch",
            "water", "bark", "spout lashing"} <= _words(key, parts)
    V = _all(parts)
    assert (V[:, 1].min() + V[:, 1].max()) / 2 == pytest.approx(0.0, abs=0.01)  # centred on its origin
    assert abs((V[:, 0].min() + V[:, 0].max()) / 2) < 0.05
    assert _part(parts, "gutter stands").vertices[:, 2].min() == pytest.approx(0.0, abs=1e-6)  # legs on the ground
    assert _pieces(_part(parts, "spout lashing")) == 1  # one joint between two troughs
    assert _pieces(_part(ds.build(key, dict(v, count=4)), "spout lashing")) == 3
    assert len(_part(parts, "troughs").faces) > 1500  # adze-hewn facets, not a smooth tube
    tr = _part(parts, "troughs")
    assert _pieces(tr) == 2
    T = tr.vertices
    assert np.ptp(T[:, 0]) == pytest.approx(0.6, rel=0.02)
    assert _all(parts)[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    first = T[T[:, 1] >= T[:, 1].max() - 4.0 - 1e-6]  # the chain runs from the gutter at the back to the front
    assert np.ptp(first[:, 1]) == pytest.approx(4.0, rel=0.02)
    assert _part(parts, "bamboo gutter").vertices[:, 1].max() > T[:, 1].max()
    assert _pieces(_part(ds.build(key, dict(v, count=5)), "troughs")) == 5
    assert _pieces(_part(parts, "blocks")) == 2 * 2
    # hollow: down the middle of the first trough nothing stands above its floor, a wall thick over its bottom
    zb = first[:, 2].min()
    mid = first[(np.abs(first[:, 1] - first[:, 1].mean()) < 0.4 * 4.0) & (np.abs(first[:, 0]) < 0.05)]
    assert len(mid) and mid[:, 2].max() < zb + 0.06 + 0.01
    assert np.isclose(mid[:, 2], zb + 0.06, atol=0.005).any()  # its floor
    thin, thick = (_volume(_part(ds.build(key, dict(v, count=1, wall=w)), "troughs")) for w in (0.03, 0.12))
    assert thick > 2.0 * thin  # the rounded ends stay solid
    assert _pieces(_part(parts, "bamboo nodes")) >= 3  # the split bamboo has its node rings
    starch = _part(parts, "sago starch").vertices
    assert starch[:, 2].min() > zb + 0.06 - 1e-6 and starch[:, 2].max() < T[:, 2].max()  # settled in the hollow


# ------------------------------------------------------------------ the jerunei pole
def test_the_jerunei_is_a_tall_carved_pole_with_a_chamber_and_a_cap():
    key = "melanau_jerunei"
    v = ds.design(key).values({"height": 10.0, "diameter": 0.8, "bands": 4, "chamber": 1.2})
    parts = ds.build(key, v)
    assert {"pole", "bands", "carving", "chamber door", "door frame", "pegs", "ledge", "cap roof",
            "cap posts"} <= _words(key, parts)
    V = _all(parts)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6) and V[:, 2].max() == pytest.approx(10.0, rel=0.01)
    pole = _part(parts, "pole").vertices
    assert np.ptp(pole[:, 0]) == pytest.approx(0.8, rel=0.03)
    assert _pieces(_part(parts, "bands")) == 4
    assert _pieces(_part(ds.build(key, dict(v, bands=8)), "bands")) == 8
    door = _part(parts, "chamber door").vertices
    assert np.ptp(door[:, 2]) == pytest.approx(1.2, rel=0.05) and door[:, 1].min() < -0.4  # on the front
    door = _part(ds.build(key, dict(v, chamber=2.0)), "chamber door").vertices
    assert np.ptp(door[:, 2]) == pytest.approx(2.0, rel=0.05)
    assert _all(ds.build(key, dict(v, height=15.0)))[:, 2].max() == pytest.approx(15.0, rel=0.01)
    assert _pieces(_part(parts, "cap roof")) >= 24  # the cap's roof is shingled
    carving = _part(parts, "carving").vertices  # wrapped round the pole, not flat on its front
    assert carving[:, 1].max() > 0.2 and carving[:, 1].min() < -0.2
