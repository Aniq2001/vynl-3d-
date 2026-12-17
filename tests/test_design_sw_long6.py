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


def _components(part) -> list:
    """The vertices of each separate closed piece of a part."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    _k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    used = np.unique(F)
    return [uniq[used[lab[used] == c]] for c in np.unique(lab[used])]


def _words(key, parts) -> set:
    return {ds.part_word(ds.design(key).name, p) for p in parts}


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
        assert not word.split()[-1].isdigit(), f"two parts share the name {word.rsplit(' ', 1)[0]!r}"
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
    from postterra_sketchmapper.ui.designs_panel import ICON, _draw_design, tile_text

    shown = [d.key for d in ds.in_category("Longhouse")]
    for key in KEYS:
        assert key in shown
        assert all(len(line) <= 16 for line in tile_text(ds.design(key).name).split("\n"))
        t = time.perf_counter()
        img = _draw_design(key, ICON, 2.0)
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


def test_the_side_slope_slider_shapes_the_cutting_at_its_defaults():
    key = "kelabit_nabang_ridge_cut"
    v = ds.design(key).values()
    sections = {}
    for slope in (35.0, 40.0, 50.0, 60.0):
        sec = np.asarray(sl.cut_section(v["top_w"], v["depth"], slope))
        assert sec[0, 1] == pytest.approx(0.0) and sec[-1, 0] == pytest.approx(v["top_w"] / 2)
        assert sec[-1, 1] == pytest.approx(v["depth"])  # from the floor up to the lip
        lower = np.degrees(np.arctan2(*(sec[2] - sec[1])[::-1]))  # the side's lower face rises at the slider
        assert lower == pytest.approx(slope, abs=0.5)
        assert (np.diff(sec[:, 0]) >= -1e-9).all() and (np.diff(sec[:, 1]) >= -1e-9).all()
        sections[slope] = sec
    a, b = sections[40.0], sections[50.0]
    assert a.shape != b.shape or np.abs(a - b).max() > 0.1  # the slider changes the default cutting
    floor_w = {k: 2 * s_[1, 0] for k, s_ in sections.items()}
    assert floor_w[50.0] > floor_w[40.0] + 0.1  # steeper sides leave a wider floor
    parts40 = ds.build(key, {"slope": 40.0})
    parts50 = ds.build(key, {"slope": 50.0})
    w40 = np.ptp(_part(parts40, key, "trench floor").vertices[:, 0])
    w50 = np.ptp(_part(parts50, key, "trench floor").vertices[:, 0])
    assert w50 > w40 + 0.1


def test_the_cutting_shows_bare_earth_on_its_faces_and_real_trees():
    key = "kelabit_nabang_ridge_cut"
    parts = ds.build(key)
    faces = _part(parts, key, "cut faces")
    assert tuple(faces.color) != tuple(_part(parts, key, "grass").color)  # the trench reads against the hill
    v = ds.design(key).values()
    y = np.abs(faces.vertices[:, 0])  # (turned: the cutting runs along y, its sides across x)
    assert y.max() <= v["top_w"] / 2 + 0.05
    assert _pieces(_part(parts, key, "branches")) >= 8 * 4  # each tree branches out
    assert _pieces(_part(parts, key, "crowns")) >= 8 * 12  # layered leafy crowns, not three balls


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


def test_the_mound_is_a_jumbled_heap_not_neat_rings():
    key = "kelabit_perupun_stone_mound"
    v = ds.design(key).values()
    stones = sl.mound_stones(v["diameter"], v["height"], v["stone"], v["flat"])
    assert len(stones) == sl.mound_stone_count(v["diameter"], v["height"], v["stone"], v["flat"])
    layer = np.array([s_[5] for s_ in stones])
    assert (layer == 1).sum() >= 0.3 * len(stones)  # a second layer filling the gaps of the first
    size = np.array([s_[3] for s_ in stones])
    assert size.max() / size.min() > 2.2  # small and big stones mixed
    tilt = np.array([s_[4] for s_ in stones])
    assert np.ptp(tilt) > 0.5  # tipped every way, not all lying flat
    z = np.round(np.array([s_[2] for s_ in stones]), 4)
    assert len(np.unique(z)) > 0.9 * len(stones)  # no rings of stones at one height
    parts = ds.build(key)
    core = _part(parts, key, "mound")
    assert sum(core.color) < sum(_part(parts, key, "stones").color)  # a darker core: the gaps read as shadow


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


def _roof_plane(v):
    """The longhouse roof's underside height over y (the floor centred on y = 0)."""
    W = v["width"]
    zw = sl.roof_at_walls(v["stilt"])
    t = np.tan(sl.LH_PITCH)
    return lambda y: zw + (W / 2 - np.abs(y)) * t


@pytest.mark.parametrize("vals", [{}, {"width": 8.0, "stilt": 1.0}, {"width": 18.0, "stilt": 3.0, "length": 80.0}])
def test_the_longhouse_is_centred_and_its_frame_stays_under_the_roof(vals):
    key = "kelabit_ruma_kadang_gallery"
    v = ds.design(key).values(vals)
    parts = ds.build(key, v)
    floor = _part(parts, key, "floor").vertices
    assert (floor[:, 1].min() + floor[:, 1].max()) / 2 == pytest.approx(0.0, abs=1e-6)
    assert (floor[:, 0].min() + floor[:, 0].max()) / 2 == pytest.approx(0.0, abs=1e-6)
    V = _all([p for p in parts if ds.part_word(ds.design(key).name, p) not in ("ladder", "handrail", "landing",
                                                                                "landing planks")])
    assert (V[:, 0].min() + V[:, 0].max()) / 2 == pytest.approx(0.0, abs=0.02)  # nothing sticks out one end only
    plane = _roof_plane(v)
    roof = _part(parts, key, "roof").vertices
    assert roof[:, 2].min() >= plane(roof[:, 1]).min() - 1.0  # (the sheets lie on the plane down to the eaves)
    for word in ("wall plates", "tie beams", "rafters", "purlins", "posts", "ridge beam", "walls"):
        V = _part(parts, key, word).vertices
        inside = np.abs(V[:, 1]) <= v["width"] / 2 + 0.81
        assert (V[inside, 2] <= plane(V[inside, 1]) + 1e-6).all(), f"{word} pokes through the roof"


def test_the_longhouse_shows_its_hearth_row_through_wide_windows():
    key = "kelabit_ruma_kadang_gallery"
    v = ds.design(key).values()
    parts = ds.build(key, v)
    seg = v["length"] / v["families"]
    windows = _components(_part(parts, key, "windows"))
    widths = sorted(np.ptp(c[:, 0]) for c in windows)
    assert widths[-1] >= 0.55 * seg  # a wide opening by each family's hearth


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


@pytest.mark.parametrize("vals", [{}, {"pans": 8, "length": 3.0}, {"pans": 2, "length": 8.0, "width": 6.0}])
def test_the_salt_pans_stand_on_top_of_the_hearth(vals):
    key = "kelabit_salt_spring_hut"
    v = ds.design(key).values(vals)
    parts = ds.build(key, v)
    hearth_top = _part(parts, key, "hearth").vertices[:, 2].max()
    pans = _components(_part(parts, key, "pans"))
    assert len(pans) == int(v["pans"])
    for pan in pans:
        assert pan[:, 2].max() >= hearth_top + 0.1  # the half drum's shell shows over the clay
        assert pan[:, 2].min() < hearth_top  # and sits down in it, over the fire
    rim = max(p[:, 2].max() for p in pans)
    brine = _part(parts, key, "brine").vertices
    assert rim - 0.06 <= brine[:, 2].max() < rim  # brimming, just under the rim
    salt = _part(parts, key, "salt crust").vertices
    assert salt[:, 2].max() > hearth_top + 0.05


def test_the_salt_hut_pipe_runs_down_from_the_spring_into_a_trough():
    key = "kelabit_salt_spring_hut"
    for vals in ({}, {"pipe": 2.0}, {"pipe": 40.0}):
        v = ds.design(key).values(vals)
        parts = ds.build(key, v)
        pipe = _part(parts, key, "bamboo pipe").vertices
        lo_end = pipe[pipe[:, 0] > pipe[:, 0].max() - 0.2]
        hi_end = pipe[pipe[:, 0] < pipe[:, 0].min() + 0.2]
        assert hi_end[:, 2].mean() > lo_end[:, 2].mean() + 0.1  # it falls towards the hut
        spring = _part(parts, key, "water").vertices
        assert spring[:, 2].max() > hi_end[:, 2].max()  # the spring's water stands higher than the pipe's mouth
        tank_water = _part(parts, key, "tank water").vertices
        trough = _part(parts, key, "header tank").vertices
        assert tank_water[:, 2].max() < trough[:, 2].max()  # water inside the trough
        assert lo_end[:, 2].min() > tank_water[:, 2].max() - 0.05  # the pipe pours into it
        assert _pieces(_part(parts, key, "header tank")) >= 5  # a trough of boards, not one block
        assert _all(parts)[:, 2].min() >= -0.06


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


def test_the_padi_field_stays_on_the_ground_with_its_hut():
    key = "kelabit_padi_field_bunds"
    for vals in ({"hut": 1}, {"hut": 1, "area": 30.0, "plot": 10.0}, {**_ends(key)[1]}):
        parts = ds.build(key, vals)
        assert _all(parts)[:, 2].min() >= -0.06


def test_the_padi_rice_is_clumps_of_seedlings_and_the_bunds_are_rounded():
    key = "kelabit_padi_field_bunds"
    sec = np.asarray(sl.bund_section(0.45, sl.BUND_H))
    assert len(sec) >= 6
    top = sec[sec[:, 1] > sl.BUND_H - 0.02]
    assert np.ptp(top[:, 0]) < 0.5 * 0.45  # a rounded crown, narrower than its foot
    assert np.ptp(sec[:, 0]) == pytest.approx(0.45)
    for vals in ({}, {"area": 30.0, "plot": 10.0}, _ends(key)[1]):
        v = ds.design(key).values(vals)
        parts = ds.build(key, v)
        clumps = _components(_part(parts, key, "seedlings"))
        assert 50 <= len(clumps) <= sl.RICE_CLUMPS
        for c in clumps[:50]:
            assert np.ptp(c[:, 0]) < 0.4 and np.ptp(c[:, 1]) < 0.4  # each a small clump, not a long fin
        rice = _components(_part(parts, key, "rice"))
        assert max(np.ptp(c[:, 2]) for c in rice) < 0.6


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


def test_the_urn_is_roughly_pecked_stone_not_a_smooth_vase():
    key = "kelabit_stone_urn_dolmen"
    v = ds.design(key).values()
    jar = _part(ds.build(key), key, "jar").vertices
    z0 = jar[:, 2].min()
    band = jar[np.abs(jar[:, 2] - (z0 + 0.47 * v["jar_h"])) < 0.03 * v["jar_h"]]
    r = np.hypot(band[:, 0], band[:, 1])
    r = r[r > 0.8 * r.max()]
    assert np.std(r) / np.mean(r) > 0.015  # pecked by hand: bumpy all round
    rim = jar[jar[:, 2] > jar[:, 2].max() - 0.02 * v["jar_h"]]
    assert np.ptp(rim[:, 2]) > 0.01  # a lopsided rim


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


def test_the_mural_is_densely_filled_and_stands_proud_of_the_wall():
    key = "kenyah_tree_of_life_mural"
    v = ds.design(key).values()
    s_ = sl.tree_shapes(v["width"], v["height"], int(v["levels"]), v["curl"])
    painted = shapely.unary_union([s_["trunk"], *s_["branches"], *s_["tendrils"]] +
                                  [g["head"] for g in s_["aso"]])
    assert painted.intersection(s_["field"]).area > 0.3 * s_["field"].area  # packed with curls, little bare black
    assert len(s_["tendrils"]) >= 4 * int(v["levels"])  # secondary tendrils off every branch
    parts = ds.build(key)
    paint = _part(parts, key, "tree").vertices
    assert paint[:, 1].min() < -0.09  # mounted proud of the wall on battens (the tile draws it cleanly)
    outs = sorted({round(float(p.vertices[:, 1].min()), 4) for p in parts
                   if ds.part_word(ds.design(key).name, p) in ("ground paint", "tree", "tree inlay", "accents")})
    assert min(np.diff(outs)) >= 0.005  # each paint layer clearly over the one below
    assert "battens" in _words(key, parts)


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


@pytest.mark.parametrize("vals", [{}, {"segments": 1}, {"segments": 8, "height": 6.0}, {"height": 18.0}])
def test_the_belawing_is_carved_over_most_of_its_height(vals):
    key = "kenyah_belawing_pole"
    v = ds.design(key).values(vals)
    parts = ds.build(key, v)
    carving = _part(parts, key, "carving").vertices
    pole = _part(parts, key, "pole").vertices
    assert np.ptp(carving[:, 2]) >= 0.7 * pole[:, 2].max()
    ground = _part(parts, key, "sunk ground").vertices  # the ground cut back into the pole round the figures
    assert np.ptp(ground[:, 2]) >= 0.6 * pole[:, 2].max()
    assert "carving fill" in _words(key, parts)  # low kelawit fill between the figures: a third depth


def test_the_belawing_hornbill_is_carved_in_scrolls_with_a_fan_tail():
    key = "kenyah_belawing_pole"
    parts = ds.build(key)
    assert _pieces(_part(parts, key, "tail")) >= 5  # a fan of tail feathers
    assert _pieces(_part(parts, key, "wings")) >= 6  # layered feather rows
    assert "casque scroll" in _words(key, parts)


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
    assert loose.symmetric_difference(shape).area > 0.02 * shape.area  # the curl slider winds its hooks and tail


@pytest.mark.parametrize("args", [(0.8, 1.4, 0.6), (0.4, 0.6, 0.0), (1.5, 2.5, 1.0), (0.4, 2.5, 0.5), (1.5, 0.6, 0.3)])
def test_the_finial_is_one_plank_with_full_aso_bodies(args):
    W, H, curl = args
    shape = sl.finial_shape(W, H, curl)
    assert shape.geom_type == "Polygon"  # one piece of plank: the two aso hold each other
    assert shape.area > 0.36 * W * H  # thick coiling bodies, not thin stalks
    biggest_hole = max((Polygon(r).area for r in shape.interiors), default=0.0)
    assert biggest_hole < 0.06 * W * H  # the middle filled with kelawit hooks, no big empty hole
    key = "kenyah_aso_roof_finial"
    relief = _part(ds.build(key, {"width": W, "height": H, "curl": curl}), key, "relief")
    assert _pieces(relief) <= 3  # the plank (and the eyes' raised pupils)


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


def test_the_chief_door_leaf_is_covered_in_aso_scrollwork():
    key = "kenyah_chief_door"
    v = ds.design(key).values()
    lw, lh = v["width"] - 2 * sl.GAP, v["height"] - v["threshold"] - 2 * sl.GAP
    face = sl.aso_face(lw, lh)
    carved = shapely.unary_union([face["raised"], face["rims"]])
    assert carved.area > 0.45 * lw * lh  # dense all over, not a sparse face on a plain plank
    upper = carved.intersection(shapely.box(-lw / 2, 0.75 * lh, lw / 2, lh)).area
    lower = carved.intersection(shapely.box(-lw / 2, 0.0, lw / 2, 0.3 * lh)).area
    assert upper > 0.35 * lw * 0.25 * lh and lower > 0.35 * lw * 0.3 * lh  # filled top and bottom too
    parts = ds.build(key)
    names = _words(key, parts)
    assert {"carving", "carving rims", "white paint", "black paint", "eye paint"} <= names
    depth = {w: _part(parts, key, w).vertices[:, 1].min() for w in ("leaf", "carving", "carving rims")}
    assert depth["carving rims"] < depth["carving"] - 0.005 < depth["leaf"] - 0.01  # three depths
    latch = _part(parts, key, "latch").vertices
    leaf = _part(parts, key, "leaf").vertices
    assert latch[:, 1].min() >= leaf[:, 1].max() - 1e-6  # the latch on the inside face, off the carving


def test_the_chief_door_is_pushed_into_a_wall():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (12, 0), (12, 8), (0, 8)]), 9.0)
    b2, g, m = ds.place_in_wall(prj, "kenyah_chief_door", b.id, (6.0, 0.0, 1.6), (0.0, -1.0, 0.0))
    v = ds.design("kenyah_chief_door").values()
    assert b2.solid.is_closed()
    assert b2.solid.volume() == pytest.approx(12 * 8 * 9 - v["width"] * v["height"] * v["depth"], abs=1e-3)
    assert m.source == "design:kenyah_chief_door"
