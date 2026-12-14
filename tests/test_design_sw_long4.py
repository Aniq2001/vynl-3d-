"""Longhouse pieces, part 4 (design_sw_long4.py): a sadau loft with its notched pole ladder, a split bamboo floor,
a longhouse's stilt frame, a tibang bark rice bin, a gong ensemble, a log raft landing with its bath hut, a modern
longhouse gable with motifs, a pua backstrap loom, a pua kumbu cloth hanging and a rattan floor mat (tikai). Each
builds at every size, follows its sliders, has its parts named for what they are and stays in its triangle budget."""
import math
import time

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from postterra_sketchmapper import design_sw_long4 as sw4
from postterra_sketchmapper import designs as ds

KEYS = ("iban_sadau_loft", "iban_split_bamboo_floor", "iban_stilt_frame", "iban_tibang_rice_bin", "iban_gong_set",
        "iban_pengkalan_landing", "iban_longhouse_gable_front", "iban_backstrap_loom", "iban_pua_kumbu_hanging",
        "iban_tikai_mat")


def _parts(key, **vals) -> dict:
    """The model's parts by the word they are named by ("posts", "floor")."""
    name = ds.design(key).name
    return {ds.part_word(name, p): p for p in ds.build(key, vals)}


def _span(*parts):
    V = np.vstack([np.asarray(p.vertices) for p in parts])
    return V.min(axis=0), V.max(axis=0)


def _size(*parts):
    lo, hi = _span(*parts)
    return hi - lo


def _pieces(part) -> int:
    """How many separate closed pieces a part is made of."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[0]


def _tris(key, vals=None) -> int:
    return sum(len(p.faces) for p in ds.build(key, vals))


def _ends(key, end) -> dict:
    return {p.key: getattr(p, end) for p in ds.design(key).params}


# ------------------------------------------------------------------ every piece
def test_the_pieces_are_in_the_longhouse_kind():
    assert tuple(d.key for d in sw4.DESIGNS) == KEYS
    for d in sw4.DESIGNS:
        assert ds.design(d.key) is d and d.category == "Longhouse" and d.key in ds.BUILDERS
        assert d.place in ("ground", "facade"), d.key
        assert 2 <= len(d.params) <= 6, d.key
        for p in d.params:
            assert p.lo <= p.default <= p.hi, (d.key, p.key)
            if p.step == 1:
                assert p.unit == "" and p.decimals == 0, (d.key, p.key)
        assert d.tip.endswith(".") and len(d.tip) > 30, d.key


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_builds_at_every_size_within_its_budget(key):
    for vals in (None, _ends(key, "lo"), _ends(key, "hi")):
        parts = ds.build(key, vals)
        assert parts, key
        V = np.vstack([p.vertices for p in parts])
        assert np.isfinite(V).all()
        for p in parts:
            word = ds.part_word(ds.design(key).name, p)
            assert word and not word.startswith("part "), (key, p.name)
            assert not word.split()[-1].isdigit(), (key, p.name)  # one name per part, none numbered
    assert _tris(key) < 150_000, key  # detailed, yet smooth to draw
    assert _tris(key, _ends(key, "hi")) < 400_000, key
    ds.build(key)
    t = time.perf_counter()
    ds.build(key)
    assert time.perf_counter() - t < 2.0, key


# ------------------------------------------------------------------ the sadau loft
def test_the_sadau_loft_sits_at_its_height_with_its_ladder():
    p = _parts("iban_sadau_loft")
    assert {"posts", "beams", "joists", "floor", "nodes", "floor ties", "edge beam", "ladder", "ladder head",
            "ladder lashing", "lashings", "rice bins", "bin hoops"} <= set(p)
    lo, hi = _span(p["floor"])
    assert hi[0] - lo[0] == pytest.approx(5.0, rel=0.02) and hi[1] - lo[1] == pytest.approx(8.0, rel=0.02)
    assert hi[2] == pytest.approx(2.4, abs=1e-6)  # the loft's floor is at its height
    assert _pieces(p["joists"]) == math.ceil(5.0 / 0.6) + 1
    assert _pieces(_parts("iban_sadau_loft", length=8.0)["joists"]) == math.ceil(8.0 / 0.6) + 1
    # the posts stand back from the front edge by the overhang over the ruai
    for over in (0.0, 2.5, 4.0):
        q = _parts("iban_sadau_loft", overhang=over)
        front = _span(q["floor"])[0][1]
        assert _span(q["posts"])[0][1] == pytest.approx(front + over - 0.075, abs=0.01)
    # the notched pole ladder stands on the floor in front and reaches the loft
    lo, hi = _span(p["ladder"])
    assert lo[2] == pytest.approx(0.0, abs=1e-6) and 2.4 <= hi[2] <= 2.4 + 0.4
    assert lo[1] < _span(p["floor"])[0][1]
    for h in (2.0, 2.4, 3.2):
        lad = _parts("iban_sadau_loft", height=h)["ladder"]
        assert _steps(lad) == sw4.ladder_notches(h) + 1  # a flat step per notch, and the pole's top
    assert sw4.ladder_notches(3.2) > sw4.ladder_notches(2.0)
    # or a two-rail ladder: two rails and a rung per notch, lashed at each end
    r = _parts("iban_sadau_loft", ladder=1)
    assert _pieces(r["ladder"]) == 2 + sw4.ladder_notches(2.4) and "ladder head" not in r
    assert _pieces(r["ladder lashing"]) >= 2 * sw4.ladder_notches(2.4)


def _steps(part) -> int:
    """How many heights an upward-facing flat face is at (the notches' steps and the top of a pole)."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    up = n[:, 2] > 0.999 * np.linalg.norm(n, axis=1)
    return len(np.unique(np.round(t[up][:, 0, 2], 4)))


# ------------------------------------------------------------------ the split bamboo floor
def test_the_split_bamboo_floor_is_strips_over_joists_tied_at_each_crossing():
    p = _parts("iban_split_bamboo_floor")
    assert {"joists", "strips", "nodes", "ties", "battens"} <= set(p)
    s = _size(p["strips"])
    assert s[0] == pytest.approx(5.0, rel=0.02) and s[1] == pytest.approx(4.0, rel=0.02)
    strips, joists = round(5.0 / 0.12), round(4.0 / 0.6) + 1
    assert _pieces(p["strips"]) == strips and _pieces(p["joists"]) == joists
    assert _pieces(p["ties"]) == strips * joists
    assert _pieces(p["nodes"]) >= strips * 4  # node rings every 0.3-0.5 m along each strip
    q = _parts("iban_split_bamboo_floor", length=3.0, strip=0.2, spacing=0.3, width=3.0)
    assert _pieces(q["strips"]) == 15 and _pieces(q["joists"]) == 11
    poles = _parts("iban_split_bamboo_floor", poles=1)
    assert "poles" in poles and "strips" not in poles and "nodes" not in poles
    assert _size(poles["poles"])[0] == pytest.approx(5.0, rel=0.02)
    big = dict(_ends("iban_split_bamboo_floor", "hi"), poles=0)
    assert _tris("iban_split_bamboo_floor", big) < 400_000  # the split strips at their biggest too
    assert _tris("iban_split_bamboo_floor", dict(big, strip=0.06)) < 400_000


# ------------------------------------------------------------------ the stilt frame
def test_the_stilt_frame_has_a_post_grid_that_follows_its_bays():
    p = _parts("iban_stilt_frame")
    assert {"footing stones", "posts", "post forks", "pegs", "beams", "joists", "joist lashings", "tie beams",
            "braces"} <= set(p)
    assert _pieces(p["posts"]) == (4 + 1) * 4  # four rows across the depth, one post per bay line
    lo, hi = _span(*p.values())
    assert hi[0] - lo[0] == pytest.approx(4 * 5.0 + 0.2, rel=0.01)
    assert hi[1] - lo[1] == pytest.approx(15.0 + 0.2, rel=0.01)
    assert hi[2] == pytest.approx(3.0) and lo[2] == pytest.approx(0.0)
    q = _parts("iban_stilt_frame", bays=10, bay=4.0, height=5.0, post=0.3, braces=0)
    assert _pieces(q["posts"]) == 11 * 4 and "braces" not in q
    assert _size(*q.values())[0] == pytest.approx(40.3, rel=0.01) and _span(*q.values())[1][2] == pytest.approx(5.0)
    joists = _parts("iban_stilt_frame", depth=22.0)["joists"]
    assert _pieces(joists) >= 22.0 / 0.6  # joists 0.5-0.6 m apart


# ------------------------------------------------------------------ the tibang rice bin
def test_the_tibang_is_a_rolled_bark_bin_with_hoops():
    p = _parts("iban_tibang_rice_bin")
    assert {"base", "bark", "seam", "stitches", "hoops", "bindings", "padi", "scoop"} <= set(p) and "lid" not in p
    s = _size(*p.values())
    assert s[0] == pytest.approx(1.2, rel=0.02) and s[1] == pytest.approx(1.2, rel=0.02)
    assert _span(*p.values())[1][2] == pytest.approx(1.2, rel=0.02)
    assert _pieces(p["hoops"]) == 3
    assert _pieces(p["stitches"]) >= 8  # stitched up the seam
    q = _parts("iban_tibang_rice_bin", hoops=6, lid=1, diameter=1.8, height=1.5)
    assert _pieces(q["hoops"]) == 6 and "lid" in q
    assert _size(*q.values())[0] == pytest.approx(1.8, rel=0.02)
    assert _span(q["lid"])[1][2] > 1.5  # the lid sits on top


# ------------------------------------------------------------------ the gong ensemble
def test_the_gong_ensemble_has_its_gongs_on_cords_and_in_the_frame():
    p = _parts("iban_gong_set")
    assert {"trough", "carving", "cords", "small gongs", "frame", "big gongs", "hangers", "beaters"} <= set(p)
    assert _pieces(p["small gongs"]) == 6 and _pieces(p["big gongs"]) == 1
    assert _size(p["trough"])[0] == pytest.approx(1.5, rel=0.02)
    assert _size(p["big gongs"])[0] == pytest.approx(0.6, rel=0.02)
    q = _parts("iban_gong_set", small=10, big=3, big_d=0.8, rack=2.5)
    assert _pieces(q["small gongs"]) == 10 and _pieces(q["big gongs"]) == 3
    lo, hi = _span(q["small gongs"])
    t_lo, t_hi = _span(q["trough"])
    assert lo[0] >= t_lo[0] and hi[0] <= t_hi[0]  # the small gongs sit in the rack
    assert 1.2 <= _span(q["frame"])[1][2] <= 1.7  # the frame is 1.2-1.6 m high
    none = _parts("iban_gong_set", big=0)
    assert "big gongs" not in none and "frame" not in none and _pieces(none["small gongs"]) == 6


# ------------------------------------------------------------------ the log raft landing
def test_the_log_raft_landing_has_its_logs_walkway_and_bath_hut():
    p = _parts("iban_pengkalan_landing")
    assert {"logs", "cross poles", "lashings", "deck", "walkway", "handrail", "bank", "stones", "mooring posts", "boat",
            "hut posts", "hut screen", "hut floor", "hut rafters", "hut roof", "jar"} <= set(p)
    s = _size(p["logs"])
    assert s[0] == pytest.approx(8.0, rel=0.02) and s[1] == pytest.approx(3.0, rel=0.02)
    assert _pieces(p["logs"]) == 6  # half-metre logs side by side
    assert _span(p["walkway"])[1][2] == pytest.approx(3.0, abs=0.05)  # up to the top of the bank
    q = _parts("iban_pengkalan_landing", width=6.0, bank=0.0, hut=0, walkway=10.0, length=14.0)
    assert _pieces(q["logs"]) == 12 and "bank" not in q and not {"hut posts", "hut roof"} & set(q)
    assert _size(q["logs"])[0] == pytest.approx(14.0, rel=0.02)
    assert _size(q["walkway"])[1] == pytest.approx(10.0, rel=0.05)


# ------------------------------------------------------------------ the gable with motifs
def test_the_longhouse_gable_follows_its_width_and_pitch():
    p = _parts("iban_longhouse_gable_front")
    assert {"infill", "motifs", "red motifs", "bargeboards", "board relief", "tie beam", "king post", "vent",
            "hornbill", "hornbill casque", "hornbill feathers"} <= set(p)
    lo, hi = _span(p["infill"])
    assert hi[0] - lo[0] == pytest.approx(12.0, rel=0.02)
    assert hi[2] == pytest.approx(6.0 * math.tan(math.radians(35)), rel=0.02)
    assert _span(p["hornbill"])[0][2] >= hi[2] - 0.3  # the hornbill stands on the apex
    q = _parts("iban_longhouse_gable_front", width=20.0, pitch=20, hornbill=0)
    assert not [w for w in q if w.startswith("hornbill")]
    assert _span(q["infill"])[1][2] == pytest.approx(10.0 * math.tan(math.radians(20)), rel=0.02)
    assert _pieces(q["motifs"]) > _pieces(_parts("iban_longhouse_gable_front", width=6.0)["motifs"])
    # deeper bargeboards
    deep = _parts("iban_longhouse_gable_front", board=0.6)["bargeboards"]
    assert _size(deep)[2] > _size(p["bargeboards"])[2]


# ------------------------------------------------------------------ the backstrap loom
def test_the_backstrap_loom_has_its_warps_sticks_and_part_woven_cloth():
    p = _parts("iban_backstrap_loom")
    assert {"post", "warp beam", "breast beam", "backstrap", "warps", "cloth", "cloth motif", "shed stick",
            "heddle rod", "heddle loops", "lease sticks", "beater sword", "shuttle", "ties"} <= set(p)
    assert _pieces(p["warps"]) == 60  # 6 every 10 cm over 1 m
    s = _size(p["warps"])
    assert s[0] == pytest.approx(1.0, rel=0.02) and s[1] == pytest.approx(2.4, rel=0.02)
    q = _parts("iban_backstrap_loom", density=12, width=1.4, woven=0.8)
    assert _pieces(q["warps"]) == 168
    assert _size(q["cloth"])[1] > 1.8 * _size(p["cloth"])[1]  # more of it woven
    assert "cloth" not in _parts("iban_backstrap_loom", woven=0.0)
    assert _span(*p.values())[1][2] < 1.5  # low to the floor (the post is the tallest)


# ------------------------------------------------------------------ the pua kumbu hanging
def test_the_pua_kumbu_hangs_from_its_pole_with_motifs():
    p = _parts("iban_pua_kumbu_hanging")
    assert {"pole", "nodes", "pegs", "hanging loops", "cloth", "borders", "border teeth", "outlines", "motif fill",
            "motif lines", "fillers", "fringe"} <= set(p)
    lo, hi = _span(p["cloth"])
    assert hi[0] - lo[0] == pytest.approx(1.2, rel=0.02)
    assert hi[2] - lo[2] == pytest.approx(2.2 + 0.05, rel=0.02)  # its length, and its sag
    pole = np.asarray(p["pole"].vertices)
    mid = pole[np.abs(pole[:, 0]) < 0.05][:, 2].min()
    end = pole[np.abs(pole[:, 0]) > 0.6][:, 2].min()
    assert end - mid == pytest.approx(0.05, abs=0.01)  # the pole sags
    flat = _parts("iban_pua_kumbu_hanging", sag=0.0, length=3.0)
    assert _size(flat["cloth"])[2] == pytest.approx(3.0, rel=0.02)
    assert _pieces(p["fringe"]) >= 30
    shapes = set()
    for motif in (1, 2, 3, 4):
        one = _pieces(_parts("iban_pua_kumbu_hanging", motif=motif, repeats=1)["outlines"])
        four = _pieces(_parts("iban_pua_kumbu_hanging", motif=motif, repeats=4)["outlines"])
        assert four > one, motif  # more repeats, more motifs
        shapes.add(len(_parts("iban_pua_kumbu_hanging", motif=motif)["outlines"].faces))
    assert len(shapes) == 4  # four different motifs


# ------------------------------------------------------------------ the tikai mat
def test_the_tikai_mat_has_its_pattern_and_rolled_end():
    p = _parts("iban_tikai_mat")
    assert {"mat", "pattern", "border", "edge binding"} <= set(p) and "roll" not in p
    s = _size(*p.values())
    assert s[0] == pytest.approx(2.4, rel=0.02) and s[1] == pytest.approx(1.8, rel=0.02) and s[2] < 0.02
    plain = _parts("iban_tikai_mat", pattern=4)
    assert "pattern" not in plain and "border" in plain
    looks = {len(_parts("iban_tikai_mat", pattern=k)["pattern"].faces) for k in (1, 2, 3)}
    assert len(looks) == 3
    assert _pieces(_parts("iban_tikai_mat", length=4.0, width=3.0)["pattern"]) > _pieces(p["pattern"])
    r = _parts("iban_tikai_mat", rolled=1.0)
    assert "roll" in r and _size(r["mat"])[0] == pytest.approx(1.4, rel=0.02)
    assert _size(r["roll"])[1] == pytest.approx(1.8, rel=0.02) and _size(r["roll"])[2] > 0.05


# ------------------------------------------------------------------ the panel
def test_the_pieces_show_in_the_designs_panel(qapp):
    from postterra_sketchmapper.ui.designs_panel import design_pixmap, tile_text

    shown = [d.key for d in ds.in_category("Longhouse")]
    for key in KEYS:
        assert key in shown, key
        for line in tile_text(ds.design(key).name).split("\n"):
            assert len(line) <= 16, (key, line)
        t = time.perf_counter()
        img = design_pixmap(key).toImage()
        assert time.perf_counter() - t < 3.0, key
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.04, key  # something is drawn
