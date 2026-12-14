"""Longhouse pieces, part 9 (design_sw_long9.py): a Seraheng offering stand, a Tibou giant swing, a Terendak hat
roof, a plaza paving medallion, a lamp post with a Dayak motif, a gong rack with its gongs, a Penan forest hut, a
Kelirieng with its capstone slab, a Sarawak longboat and a longboat shed with its slipway. Each builds at its
defaults and at the ends of its sliders, follows its sliders, has its parts named for what they are, is drawn in
real detail (every post, slat, leaf, tassel and curl its own piece) and stays within what the app draws smoothly."""
import math
import time

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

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


# ------------------------------------------------------------------ every piece
def test_the_pieces_are_in_the_longhouse_kind():
    assert tuple(d.key for d in L9.DESIGNS) == KEYS
    for d in L9.DESIGNS:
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


def test_the_panel_shows_every_piece(qapp):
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
        assert (alpha > 0).mean() > 0.04, key  # something is drawn


# ------------------------------------------------------------------ the Seraheng offering stand
def test_the_seraheng_tray_sits_on_its_pole_with_a_ring_of_tassels():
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


# ------------------------------------------------------------------ the Tibou giant swing
def test_the_tibou_swing_stands_on_two_a_frames_with_a_launch_platform():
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


# ------------------------------------------------------------------ the Terendak hat roof
def test_the_terendak_roof_is_a_flared_cone_on_a_ring_of_columns():
    key = "terendak_cone_roof"
    v = ds.design(key).values()
    by = _by(key)
    assert {"floor", "columns", "capitals", "ring beam", "rafters", "purlins", "roof", "bands", "band motifs",
            "rim", "apex knob"} <= set(by)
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


# ------------------------------------------------------------------ the paving medallion
def test_the_paving_medallion_is_round_flat_and_in_its_colours():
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


# ------------------------------------------------------------------ the lamp post
def test_the_lamp_post_has_a_lantern_on_each_arm_and_a_motif_band():
    key = "dayak_motif_lamp_post"
    v = ds.design(key).values()
    by = _by(key)
    assert {"base", "door", "post", "collars", "motif band", "arms", "hornbill heads", "lantern frames",
            "lantern glass", "lamps", "finial"} <= set(by)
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


# ------------------------------------------------------------------ the gong rack
def test_the_gong_rack_hangs_its_gongs_on_rattan_loops():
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
    assert np.ptp(G[:, 2]) <= v["largest"] + 0.05
    eight = _by(key, {"gongs": 8, "length": 4.0})
    assert _pieces(eight["gong bosses"]) == 8
    assert np.ptp(_all(eight.values())[:, 0]) == pytest.approx(4.0, rel=0.02)
    one = _by(key, {"gongs": 1})
    assert _pieces(one["gong bosses"]) == 1


# ------------------------------------------------------------------ the Penan hut
def test_the_penan_hut_stands_on_crooked_poles_under_a_leaf_roof():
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


# ------------------------------------------------------------------ the Kelirieng
def test_the_kelirieng_trunk_is_carved_all_round_under_its_capstone():
    key = "punan_kelirieng_capstone"
    v = ds.design(key).values()
    by = _by(key)
    assert {"mound", "trunk", "rings", "notches", "carving", "carving detail", "chamber", "bearers", "capstone",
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
    assert len(np.unique(np.floor(ang / 30.0))) == 12  # all the way round
    assert _pieces(by["carving"]) >= 40
    flat = _by(key, {"relief": 0.0})
    assert "carving" not in flat and "carving detail" not in flat
    tall = _by(key, {"height": 12.0, "cap": 3.0})
    assert _all(tall.values())[:, 2].max() == pytest.approx(12.0, rel=0.01)


# ------------------------------------------------------------------ the longboat
def test_the_longboat_hull_and_its_seats():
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


# ------------------------------------------------------------------ the longboat shed
def test_the_longboat_shed_runs_down_its_slipway_into_the_river():
    key = "river_longboat_shed"
    v = ds.design(key).values()
    by = _by(key)
    assert {"bank", "water", "posts", "wall plates", "tie beams", "rafters", "purlins", "atap", "ridge", "runners",
            "rollers", "boat hull"} <= set(by)
    P = by["posts"].vertices
    assert np.ptp(P[:, 0]) == pytest.approx(v["length"], rel=0.03)
    R = by["runners"].vertices
    top = R[R[:, 2] > 0.3]
    slope = math.degrees(math.atan2(np.ptp(top[:, 2]), np.ptp(top[:, 0])))
    assert slope == pytest.approx(v["slope"], abs=1.0)
    assert _pieces(by["rollers"]) >= v["length"] / 1.2
    zinc = _by(key, {"roof": 1, "boat": 0})
    assert "zinc" in zinc and "atap" not in zinc and not any(k.startswith("boat") for k in zinc)
    assert L9.shed_eave_height(ds.design(key).values()) == pytest.approx(v["eave"], abs=0.02)
