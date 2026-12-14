"""Longhouse pieces, part 6 (design_sw_long6.py): a Kelabit ridge cutting, a stone mound, the Kelabit open longhouse
with its hearth row, a salt-boiling hut, wet padi fields with bunds, a stone jar urn-dolmen, a Kenyah tree-of-life
mural, a belawing hornbill pole, a twin-aso roof finial and a carved chief's door: each builds at its defaults and at
the ends of its sliders, keeps its sizes, has its named parts and its own telling feature, and stays small enough."""
import time

import numpy as np
import pytest
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon

from postterra_sketchmapper import design_church as dc
from postterra_sketchmapper import design_sw_long6 as sl
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project

KEYS = ("kelabit_nabang_ridge_cut", "kelabit_perupun_stone_mound", "kelabit_ruma_kadang_gallery",
        "kelabit_salt_spring_hut", "kelabit_padi_field_bunds", "kelabit_stone_urn_dolmen",
        "kenyah_tree_of_life_mural", "kenyah_belawing_pole", "kenyah_aso_roof_finial", "kenyah_chief_door")


def _all(parts):
    return np.vstack([p.vertices for p in parts])


def _tris(parts) -> int:
    return sum(len(p.faces) for p in parts)


def _part(parts, key, word):
    name = f"{ds.design(key).name} {word}"
    found = [p for p in parts if p.name == name]
    assert found, f"{name} not in {[p.name for p in parts]}"
    return found[0]


def _pieces(part) -> int:
    """How many separate closed pieces a part is made of."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[0]


def _ends(key):
    d = ds.design(key)
    return {p.key: p.lo for p in d.params}, {p.key: p.hi for p in d.params}


# ------------------------------------------------------------------ every piece
def test_the_pieces_are_in_the_longhouse_kind():
    assert tuple(d.key for d in sl.DESIGNS) == KEYS
    for d in sl.DESIGNS:
        assert d.category == "Longhouse" and ds.design(d.key) is d and d.key in ds.BUILDERS
        assert 2 <= len(d.params) <= 6 and d.tip.endswith(".")
        for p in d.params:
            assert p.lo <= p.default <= p.hi
            if p.unit == "":
                assert p.step == 1 and p.decimals == 0
    assert ds.design("kenyah_chief_door").place == "wall"
    assert ds.design("kenyah_tree_of_life_mural").place == "facade"
    assert "kenyah_aso_roof_finial" in dc.ON_RIDGE


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_builds_names_its_parts_and_stays_small(key):
    t = time.perf_counter()
    parts = ds.build(key)
    assert time.perf_counter() - t < 2.0, "too slow to build"
    assert 3_000 < _tris(parts) < 150_000  # detailed, but the app still draws it smoothly
    for p in parts:
        word = ds.part_word(ds.design(key).name, p)
        assert word and not word.startswith("part"), p.name
    lo, hi = _ends(key)
    for vals in (lo, hi):
        parts = ds.build(key, vals)
        assert parts and np.isfinite(_all(parts)).all()
    assert _tris(ds.build(key, hi)) < 400_000


@pytest.mark.parametrize("key", KEYS)
def test_each_tile_name_fits(key):
    from postterra_sketchmapper.ui.designs_panel import tile_text

    assert all(len(line) <= 16 for line in tile_text(ds.design(key).name).split("\n"))


def test_the_designs_panel_shows_the_pieces(qapp):
    from postterra_sketchmapper.ui.designs_panel import design_pixmap, tile_text

    shown = [d.key for d in ds.in_category("Longhouse")]
    for key in KEYS:
        assert key in shown
        assert all(len(line) <= 16 for line in tile_text(ds.design(key).name).split("\n"))
        t = time.perf_counter()
        img = design_pixmap(key).toImage()
        assert time.perf_counter() - t < 3.0, f"{key}: its tile is too slow to draw"
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.04, key  # something is drawn


# ------------------------------------------------------------------ the ridge cutting
def test_the_ridge_cutting_has_its_width_depth_and_length():
    key = "kelabit_nabang_ridge_cut"
    for v in ({}, {"top_w": 8.0, "depth": 1.0, "length": 30.0, "slope": 30.0}, _ends(key)[0], _ends(key)[1]):
        v = ds.design(key).values(v)
        parts = ds.build(key, v)
        assert {"grass", "soil", "trench floor", "path", "grass tufts", "ferns"} <= {ds.part_word(ds.design(key).name, p) for p in parts}
        floor = _part(parts, key, "trench floor").vertices
        assert np.ptp(floor[:, 1]) == pytest.approx(v["length"], rel=0.02)  # the cutting runs front to back
        grass = _part(parts, key, "grass").vertices
        crest = grass[:, 2].max()
        mid = grass[np.abs(grass[:, 1]) < 1e-6]
        top = mid[mid[:, 2] > crest - 1e-6]  # the ridge's crest either side of the cutting
        assert np.abs(top[:, 0]).min() == pytest.approx(v["top_w"] / 2, rel=0.02)
        assert crest - floor[:, 2].min() == pytest.approx(v["depth"], rel=0.02)
        assert np.ptp(floor[:, 0]) < v["top_w"]  # narrower at the bottom
        assert _pieces(_part(parts, key, "trunks")) == 8


def test_a_gentle_cutting_has_a_flat_bottom_and_a_steep_one_is_a_v():
    key = "kelabit_nabang_ridge_cut"
    u = ds.build(key, {"top_w": 8.0, "depth": 1.0, "slope": 30.0})
    v = ds.build(key, {"top_w": 2.0, "depth": 4.0, "slope": 30.0})
    assert np.ptp(_part(u, key, "trench floor").vertices[:, 0]) > 3.0
    assert np.ptp(_part(v, key, "trench floor").vertices[:, 0]) < 0.5


# ------------------------------------------------------------------ the stone mound
def test_the_stone_mound_is_its_size_and_made_of_many_stones():
    key = "kelabit_perupun_stone_mound"
    for v in ({}, _ends(key)[0], _ends(key)[1]):
        v = ds.design(key).values(v)
        parts = ds.build(key, v)
        V = _all(parts)
        assert np.ptp(V[:, 0]) == pytest.approx(v["diameter"], rel=0.02)
        assert np.ptp(V[:, 1]) == pytest.approx(v["diameter"], rel=0.02)
        assert V[:, 2].max() == pytest.approx(v["height"], rel=0.02)
        stones = _pieces(_part(parts, key, "stones"))
        assert stones == sl.mound_stone_count(v["diameter"], v["height"], v["stone"], v["flat"])
        assert stones >= 60
        assert _pieces(_part(parts, key, "kerb")) >= 12
        assert {"ferns", "moss"} <= {ds.part_word(ds.design(key).name, p) for p in parts}
    small = ds.build(key, {"stone": 0.2})
    big = ds.build(key, {"stone": 0.6})
    assert _pieces(_part(small, key, "stones")) > 2 * _pieces(_part(big, key, "stones"))  # smaller stones, more


def test_a_flatter_mound_has_a_wider_top():
    key = "kelabit_perupun_stone_mound"

    def top_area(f):
        core = _part(ds.build(key, {"flat": f}), key, "mound").vertices
        high = core[core[:, 2] > core[:, 2].max() - 1e-6]
        return np.hypot(high[:, 0], high[:, 1]).max()

    assert top_area(1.0) > top_area(0.0) + 1.0


# ------------------------------------------------------------------ the Kelabit open longhouse
def test_the_kelabit_longhouse_has_a_hearth_and_a_hatch_for_each_family():
    key = "kelabit_ruma_kadang_gallery"
    for v in ({}, {"length": 20.0, "families": 5}, _ends(key)[0], _ends(key)[1]):
        v = ds.design(key).values(v)
        parts = ds.build(key, v)
        floor = _part(parts, key, "floor").vertices
        assert np.ptp(floor[:, 0]) == pytest.approx(v["length"], rel=0.02)
        assert np.ptp(floor[:, 1]) == pytest.approx(v["width"], rel=0.02)
        assert floor[:, 2].min() == pytest.approx(v["stilt"], rel=0.02)  # raised on its stilts
        n = int(v["families"])
        assert _pieces(_part(parts, key, "hearths")) == n
        assert _pieces(_part(parts, key, "hatches")) == n
        posts = _part(parts, key, "stilts").vertices
        assert posts[:, 2].min() == pytest.approx(0.0) and posts[:, 2].max() == pytest.approx(v["stilt"])
        names = {ds.part_word(ds.design(key).name, p) for p in parts}
        assert {"roof", "racks", "verandah", "walls", "ladder", "rafters", "joists", "hearth stones",
                "firewood", "lashings"} <= names
        assert _pieces(_part(parts, key, "floor")) == sl.floor_planks(v["length"])  # plank by plank, gaps between
        assert _pieces(_part(parts, key, "rafters")) == 2 * sl.rafter_count(v["length"])


# ------------------------------------------------------------------ the salt-boiling hut
def test_the_salt_hut_has_its_pans_pipe_and_racks():
    key = "kelabit_salt_spring_hut"
    for v in ({}, {"pans": 7, "pipe": 25.0, "racks": 2}, {"racks": 0}, _ends(key)[0], _ends(key)[1]):
        v = ds.design(key).values(v)
        parts = ds.build(key, v)
        posts = _part(parts, key, "posts").vertices
        assert np.ptp(posts[:, 0]) == pytest.approx(v["length"], rel=0.02)
        assert np.ptp(posts[:, 1]) == pytest.approx(v["width"], rel=0.02)
        assert _pieces(_part(parts, key, "pans")) == int(v["pans"])  # each halved drum one piece: shell, ends, rim
        assert _pieces(_part(parts, key, "brine")) == int(v["pans"])
        pipe = _part(parts, key, "bamboo pipe").vertices
        assert np.ptp(pipe[:, 0]) == pytest.approx(v["pipe"], rel=0.02)
        names = {ds.part_word(ds.design(key).name, p) for p in parts}
        assert {"shingles", "rafters", "hearth", "spring well", "water", "firewood", "pipe supports",
                "lashings"} <= names
        if v["racks"] >= 1:
            assert _pieces(_part(parts, key, "rack posts")) == 4 * int(v["racks"])
            assert _pieces(_part(parts, key, "salt tubes")) == int(v["racks"]) * sl.TUBES_PER_RACK
        else:
            assert "rack posts" not in names and "salt tubes" not in names
        assert _pieces(_part(parts, key, "shingles")) >= 400  # a real shingle roof, shingle by shingle


# ------------------------------------------------------------------ the padi field
def test_the_padi_field_has_flooded_plots_between_bunds():
    key = "kelabit_padi_field_bunds"
    for v in ({}, {"area": 60.0, "plot": 20.0, "step": 0.0}, _ends(key)[0], _ends(key)[1]):
        v = ds.design(key).values(v)
        parts = ds.build(key, v)
        n = sl.plots_across(v["area"], v["plot"])
        water = _part(parts, key, "water")
        assert _pieces(water) == n * n
        bunds = _part(parts, key, "bunds").vertices
        assert np.ptp(bunds[:, 0]) == pytest.approx(v["area"], rel=0.02)
        assert bunds[:, 2].max() - bunds[:, 2].min() == pytest.approx((n - 1) * v["step"] + sl.BUND_H, rel=0.02)
        assert water.vertices[:, 2].max() < bunds[:, 2].max()  # the water lies below the bund tops
        assert _pieces(_part(parts, key, "water gates")) == n
        names = {ds.part_word(ds.design(key).name, p) for p in parts}
        assert {"channel", "channel water", "planks", "rice", "grass"} <= names
        assert ("terraces" in names) == (n > 1 and v["step"] > 0)  # stepped terraces only when there is a step
        assert ("hut roof" in names) == (v["hut"] >= 1)


# ------------------------------------------------------------------ the urn-dolmen
def test_the_urn_dolmen_jar_sits_on_stones_under_its_lid():
    key = "kelabit_stone_urn_dolmen"
    for v in ({}, {"stones": 3}, _ends(key)[0], _ends(key)[1]):
        v = ds.design(key).values(v)
        parts = ds.build(key, v)
        jar = _part(parts, key, "jar").vertices
        assert np.ptp(jar[:, 2]) == pytest.approx(v["jar_h"], rel=0.02)
        assert np.ptp(jar[:, 0]) == pytest.approx(v["jar_d"], rel=0.04)  # roughly carved
        lid = _part(parts, key, "lid").vertices
        assert np.ptp(lid[:, 0]) == pytest.approx(v["lid_w"], rel=0.02)
        assert lid[:, 2].min() == pytest.approx(jar[:, 2].max(), abs=0.01)  # resting on the rim
        stones = _part(parts, key, "stones")
        assert _pieces(stones) == int(v["stones"])
        assert jar[:, 2].min() > 0.05 and jar[:, 2].min() < stones.vertices[:, 2].max()  # up on its stones
        assert {"moss", "ferns", "pebbles"} <= {ds.part_word(ds.design(key).name, p) for p in parts}


# ------------------------------------------------------------------ the tree-of-life mural
def test_the_mural_tree_is_symmetrical_with_a_pair_of_branches_each_level():
    for levels in (2, 4, 7):
        s = sl.tree_shapes(4.0, 3.0, levels, 0.6)
        assert len(s["branches"]) == 2 * levels
        tree = shapely.unary_union([s["trunk"], *s["branches"]])
        mirrored = shapely.affinity.scale(tree, -1.0, 1.0, origin=(0, 0))
        assert mirrored.symmetric_difference(tree).area < 0.01 * tree.area
        bird = shapely.unary_union(list(s["hornbill"].values()))
        assert bird.bounds[3] <= 3.0 and bird.bounds[1] > 1.5  # the hornbill on top
        assert len(s["ends"]) == 2 * levels  # a red dot in each spiral's eye


def test_the_mural_hangs_on_the_wall_at_its_size():
    key = "kenyah_tree_of_life_mural"
    for v in ({}, _ends(key)[0], _ends(key)[1]):
        v = ds.design(key).values(v)
        parts = ds.build(key, v)
        V = _all(parts)
        assert V[:, 1].max() <= 1e-9
        assert np.ptp(V[:, 0]) == pytest.approx(v["width"], rel=0.02)
        assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6) and V[:, 2].max() == pytest.approx(v["height"], rel=0.02)
        names = {ds.part_word(ds.design(key).name, p) for p in parts}
        assert {"boards", "tree", "hornbill", "aso figures", "border", "ground paint", "tree inlay",
                "accents"} <= names
    curly = sl.tree_shapes(4.0, 3.0, 4, 1.0)["branches"][0]
    plain = sl.tree_shapes(4.0, 3.0, 4, 0.0)["branches"][0]
    assert curly.length > plain.length  # the tendrils curl round further


# ------------------------------------------------------------------ the belawing pole
def test_the_belawing_pole_has_its_segments_and_a_hornbill_on_top():
    key = "kenyah_belawing_pole"
    for v in ({}, {"segments": 7}, _ends(key)[0], _ends(key)[1]):
        v = ds.design(key).values(v)
        parts = ds.build(key, v)
        V = _all(parts)
        assert V[:, 2].max() == pytest.approx(v["height"], rel=0.02)
        pole = _part(parts, key, "pole").vertices
        assert np.ptp(pole[:, 0]) == pytest.approx(v["diameter"], rel=0.02)
        wings = _part(parts, key, "wings").vertices
        assert np.ptp(wings[:, 0]) == pytest.approx(v["wingspan"], rel=0.02)
        assert _pieces(_part(parts, key, "rings")) == int(v["segments"]) + 1
        assert _pieces(_part(parts, key, "carving")) >= 4 * int(v["segments"])
        assert {"hornbill", "casque", "beak", "tail", "feather paint", "base stones", "hooks"} <= {ds.part_word(ds.design(key).name, p) for p in parts}


# ------------------------------------------------------------------ the twin-aso finial
def test_the_finial_is_two_mirrored_aso_in_openwork():
    shape = sl.finial_shape(0.8, 1.4, 0.6)
    x0, z0, x1, z1 = shape.bounds
    assert (x1 - x0, z1 - z0) == (pytest.approx(0.8), pytest.approx(1.4)) and x0 == pytest.approx(-0.4)
    mirrored = shapely.affinity.scale(shape, -1.0, 1.0, origin=(0, 0))
    assert mirrored.symmetric_difference(shape).area < 0.01 * shape.area
    holes = sum(len(p.interiors) for p in getattr(shape, "geoms", [shape]))
    assert holes >= 2  # cut through: openwork
    assert not shape.contains(shapely.Point(0.0, 0.01))  # the notch that slots over the ridge
    key = "kenyah_aso_roof_finial"
    for v in ({}, _ends(key)[0], _ends(key)[1]):
        v = ds.design(key).values(v)
        V = _all(ds.build(key, v))
        assert np.ptp(V[:, 0]) == pytest.approx(v["width"], rel=0.02)
        assert np.ptp(V[:, 2]) == pytest.approx(v["height"], rel=0.02) and V[:, 2].min() == pytest.approx(0.0)
        assert np.ptp(V[:, 1]) == pytest.approx(v["thick"], rel=0.02)
        assert {"relief", "pegs"} <= {ds.part_word(ds.design(key).name, p) for p in ds.build(key, v)}
    loose = sl.finial_shape(0.8, 1.4, 0.0)
    assert shape.length > loose.length  # more curl, longer outline


# ------------------------------------------------------------------ the chief's door
def test_the_chief_door_fills_its_opening_with_a_carved_leaf():
    key = "kenyah_chief_door"
    for v in ({}, _ends(key)[0], _ends(key)[1]):
        v = ds.design(key).values(v)
        ring = ds.opening_outline(key, v["width"], v["height"])
        assert Polygon(ring).area == pytest.approx(v["width"] * v["height"])
        assert ring[:, 1].min() == pytest.approx(sl.SILL)  # off the wall's very bottom, as a door stands
        parts = ds.build(key, v)
        frame = _part(parts, key, "frame").vertices
        assert np.ptp(frame[:, 0]) == pytest.approx(v["width"] + 2 * v["frame"], rel=0.02)
        leaf = _part(parts, key, "leaf").vertices
        assert leaf[:, 2].min() == pytest.approx(sl.SILL + max(v["threshold"], 0.0) + sl.GAP, abs=0.005)
        assert leaf[:, 1].min() >= 0.0 and leaf[:, 1].max() <= v["depth"]  # inside the opening
        assert _all(parts)[:, 2].min() >= -1e-9
        names = {ds.part_word(ds.design(key).name, p) for p in parts}
        assert {"carving", "lintel", "pivot pins", "latch", "frame carving"} <= names
        assert ("threshold" in names) == (v["threshold"] > 0.01)
    carving = _part(ds.build(key), key, "carving")
    assert _pieces(carving) >= 6


def test_the_chief_door_is_pushed_into_a_wall():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (12, 0), (12, 8), (0, 8)]), 9.0)
    b2, g, m = ds.place_in_wall(prj, "kenyah_chief_door", b.id, (6.0, 0.0, 1.6), (0.0, -1.0, 0.0))
    v = ds.design("kenyah_chief_door").values()
    assert b2.solid.is_closed()
    assert b2.solid.volume() == pytest.approx(12 * 8 * 9 - v["width"] * v["height"] * v["depth"], abs=1e-3)
    assert m.source == "design:kenyah_chief_door"
