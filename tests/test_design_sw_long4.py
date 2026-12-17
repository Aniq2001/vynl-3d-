"""Longhouse pieces, part 4 (design_sw_long4.py): a sadau loft with its notched pole ladder, a split bamboo floor,
a longhouse's stilt frame, a tibang bark rice bin, a gong ensemble, a log raft landing with its bath hut, a modern
longhouse gable with motifs, a pua backstrap loom, a pua kumbu cloth hanging and a rattan floor mat (tikai). Each
builds at every size, follows its sliders, has its parts named for what they are and stays in its triangle budget."""
import math
import time

import numpy as np
import pytest
import shapely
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


def _bits(part) -> list:
    """The vertices of each separate closed piece of a part (one array per piece)."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    return [uniq[lab == i] for i in range(k)]


def _normal_spread(part) -> float:
    """How thick a roughly flat part is across its own plane (its points' spread along the plane's normal)."""
    V = np.asarray(part.vertices, float)
    V = V - V.mean(axis=0)
    n = np.linalg.svd(V, full_matrices=False)[2][-1]
    d = V @ n
    return float(d.max() - d.min())


def _tris(key, vals=None) -> int:
    return sum(len(p.faces) for p in ds.build(key, vals))


def _ends(key, end) -> dict:
    return {p.key: getattr(p, end) for p in ds.design(key).params}


# ------------------------------------------------------------------ every piece
@pytest.mark.parametrize("key", KEYS)
def test_each_piece_is_in_the_longhouse_kind(key):
    assert tuple(d.key for d in sw4.DESIGNS) == KEYS
    d = ds.design(key)
    assert d in sw4.DESIGNS and d.category == "Longhouse" and d.key in ds.BUILDERS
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
def test_iban_sadau_loft_sits_at_its_height_with_its_ladder():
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
def test_iban_split_bamboo_floor_is_strips_over_joists_tied_at_each_crossing():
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
def test_iban_stilt_frame_has_a_post_grid_that_follows_its_bays():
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
def test_iban_tibang_rice_bin_is_rolled_bark_with_hoops():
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
def test_iban_gong_set_has_its_gongs_on_cords_and_in_the_frame():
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
def test_iban_pengkalan_landing_has_its_logs_walkway_and_bath_hut():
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
def test_iban_longhouse_gable_front_follows_its_width_and_pitch():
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
def test_iban_backstrap_loom_has_its_warps_sticks_and_part_woven_cloth():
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
def test_iban_pua_kumbu_hanging_hangs_from_its_pole_with_motifs():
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
def test_iban_tikai_mat_has_its_pattern_and_rolled_end():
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


# ------------------------------------------------------------------ the details: lashings wrap, hoops touch
def test_iban_split_bamboo_floor_ties_wrap_round_strip_and_joist():
    p = _parts("iban_split_bamboo_floor")
    joist_mid = 0.05  # the joists are 10 cm round poles on the ground
    strip_top = _span(p["strips"])[1][2]
    for v in _bits(p["ties"]):  # each tie goes over the strip and down under the joist's middle
        assert v[:, 2].min() < joist_mid - 0.04 and v[:, 2].max() > strip_top - 0.004
    poles = _parts("iban_split_bamboo_floor", poles=1)
    pole_top = _span(poles["poles"])[1][2]
    for v in _bits(poles["ties"]):
        assert v[:, 2].min() < joist_mid - 0.04 and v[:, 2].max() >= pole_top - 0.01
        assert np.ptp(v[:, 1]) > 0.1  # round the joist on both sides, not a peg through it
    big = _parts("iban_split_bamboo_floor", length=30.0, width=12.0, strip=0.06, spacing=0.3)
    assert 0 < _pieces(big["ties"]) < 30 * 12 / 0.06 / 0.3  # tied on fewer joists on the biggest floors


def test_iban_sadau_loft_ties_wrap_its_joists_and_the_ladder_bears_on_the_edge():
    p = _parts("iban_sadau_loft")
    lo, hi = _span(p["joists"])
    zj = (lo[2] + hi[2]) / 2  # the joists' middle under the slats
    for v in _bits(p["floor ties"]):  # round under the joist (5 cm round), over the slat
        assert v[:, 2].min() < zj - 0.04 and v[:, 2].max() > 2.4
    front = _span(p["floor"])[0][1]
    assert _span(p["ladder"])[1][1] >= front  # the pole's top leans on the floor's edge beam
    # the rice bins are small tibangs: bark, seam, stitches and hoops
    assert {"rice bins", "bin hoops", "bin seam", "bin stitches"} <= set(p)


TIBANG_R = 0.6


def _radius(V):
    return np.hypot(V[:, 0], V[:, 1])


def test_iban_tibang_rice_bin_bark_has_relief_and_hoops_bear_on_it():
    p = _parts("iban_tibang_rice_bin")
    bark = np.asarray(p["bark"].vertices)
    ang = np.degrees(np.arctan2(bark[:, 1], bark[:, 0]))
    seam = sw4.TIBANG_SEAM_DEG
    away = np.abs((ang - seam + 180) % 360 - 180) > 45  # away from the seam's overlap
    r = _radius(bark)
    outer = r > np.median(r[away])
    relief = []
    for a0 in range(-180, 180, 5):  # in each 5 degree slice, the bark's ridges stand out 3-8 mm
        sl = away & outer & (ang >= a0) & (ang < a0 + 5)
        if sl.sum() > 4:
            relief.append(np.ptp(r[sl]))
    assert np.median(relief) >= 0.003
    bark_out = np.percentile(r[away & outer], 90)
    for v in _bits(p["hoops"]):
        inner = _radius(v).min()
        assert bark_out - 0.008 <= inner <= bark_out + 0.001  # each hoop bears on the bark, no gap
    # the seam faces the front, where the tile and the default view see it
    c = np.asarray(p["seam"].vertices).mean(axis=0)
    assert c[1] < -0.4 * TIBANG_R
    # the stitches cross over the batten (an X across its width), not dots inside it
    seam_out = _radius(np.asarray(p["seam"].vertices)).max()
    sts = _bits(p["stitches"])
    assert len(sts) >= 16
    for v in sts:
        assert _radius(v).max() > seam_out
        t = np.array([-c[1], c[0], 0.0]) / np.hypot(c[0], c[1])
        assert np.ptp(v @ t) >= 0.025  # across the 3 cm batten
    assert "rim" in p  # the bark's rolled top edge


def test_iban_pengkalan_landing_lashings_wrap_pole_and_log():
    p = _parts("iban_pengkalan_landing")
    pole_top = _span(p["cross poles"])[1][2]
    log_mid = _span(p["logs"])[1][2] / 2
    bits = _bits(p["lashings"])
    assert len(bits) >= 2 * 6 * 5  # two turns or more at each of the 6 logs x 5 poles
    for v in bits:
        assert v[:, 2].max() > pole_top and v[:, 2].min() < log_mid


def test_iban_pengkalan_landing_bank_is_a_shaped_slope_with_steps_roots_and_grass():
    p = _parts("iban_pengkalan_landing")
    assert {"bank", "bank steps", "roots", "grass", "stones"} <= set(p)
    bank = np.asarray(p["bank"].vertices)
    assert len(p["bank"].faces) > 500
    top = bank[bank[:, 2] > 1.0]
    # the top edge is uneven: along x, the bank's top height wanders
    xs = np.round(top[:, 0], 1)
    tops = [top[xs == x, 2].max() for x in np.unique(xs)]
    assert np.ptp(tops) > 0.05
    assert _span(p["bank"])[1][2] <= 3.0 + 0.15
    assert _pieces(p["bank steps"]) >= 4  # notched log steps up the worn path


def test_iban_pengkalan_landing_hut_roof_is_thick_layered_atap():
    p = _parts("iban_pengkalan_landing")
    assert {"hut roof", "hut battens", "hut rafters"} <= set(p)
    assert _normal_spread(p["hut roof"]) >= 0.07  # thick butts and overlapping courses, not a board
    assert _pieces(p["hut roof"]) >= 8


def test_iban_longhouse_gable_front_motifs_fill_the_infill():
    p = _parts("iban_longhouse_gable_front")
    Hg = 6.0 * math.tan(math.radians(35))
    motif = [p[w] for w in ("motifs", "red motifs", "black motifs", "yellow motifs") if w in p]
    V = np.vstack([np.asarray(m.vertices) for m in motif])
    assert np.ptp(V[:, 2]) >= 0.7 * Hg  # the motifs climb most of the gable, not a band at its foot
    from scipy.spatial import cKDTree

    tree = cKDTree(V[:, [0, 2]])
    xs, zs = np.meshgrid(np.linspace(-6, 6, 60), np.linspace(0.45 * Hg, 0.8 * Hg, 20))
    pts = np.column_stack([xs.ravel(), zs.ravel()])
    inside = np.abs(pts[:, 0]) < (Hg - pts[:, 1]) / math.tan(math.radians(35)) - 0.4
    d, _ = tree.query(pts[inside])
    assert (d < 0.35).mean() > 0.6  # the upper half is painted too
    # the boards keep within the gable's width and stand on its foot; a backing board closes the plank gaps
    lo, hi = _span(*p.values())
    assert hi[0] - lo[0] == pytest.approx(12.0, abs=0.05) and lo[2] >= -1e-6
    assert "backing" in p and _size(p["backing"])[0] == pytest.approx(12.0, rel=0.02)


def test_iban_pua_kumbu_hanging_field_is_packed_and_starts_at_the_floor():
    for motif in (1, 2, 3, 4):
        outs, fills, inner, fillers = sw4._pua_field(1.0, 1.8, motif, 2, 0.0, 0.0)
        area = shapely.unary_union([outs, fills, fillers]).area
        assert area >= 0.4 * 1.0 * 1.8, motif
    croc = sw4.crocodile_parts(wings=True)
    assert croc["wings"].intersection(croc["legs"]).area < 1e-6  # the wings spring from the back, clear of the legs
    p = _parts("iban_pua_kumbu_hanging")
    assert _span(*p.values())[0][2] == pytest.approx(0.0, abs=0.003)  # the fringe's ends at the origin
    assert "flying crocodile" in ds.design("iban_pua_kumbu_hanging").tip
    sword = _parts("iban_backstrap_loom")["beater sword"]
    assert len(sword.faces) > 100 and _size(sword)[0] > 1.0 + 0.3  # a bevelled blade with a handle


def test_iban_tikai_mat_is_plaited_on_the_diagonal_with_hooks_and_a_hem():
    p = _parts("iban_tikai_mat")
    assert {"strips", "pattern", "border", "hem"} <= set(p)
    for w in ("strips", "pattern"):  # the floats run at 45 degrees both ways (a 2/2 twill on the bias)
        V, F = np.asarray(p[w].vertices), np.asarray(p[w].faces)
        t = V[F]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None]
        side = np.abs(n[:, 2]) < 0.3
        diag = np.abs(np.abs(n[side, 0]) - np.abs(n[side, 1])) < 0.1
        assert diag.mean() > 0.8, w
        assert (n[side, 0] * n[side, 1] > 0.1).any() and (n[side, 0] * n[side, 1] < -0.1).any(), w
    # the hem is a folded band 1-2 cm wide along the edge
    hem = np.asarray(p["hem"].vertices)
    long_edge = hem[(hem[:, 1] < -0.8) & (np.abs(hem[:, 0]) < 0.8)]
    assert 0.01 <= np.ptp(long_edge[:, 1]) <= 0.03
    # pattern 3 draws hooks: curls that wrap round a cell on all four sides
    n = 48
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    mask = sw4.tikai_pattern(3, I, J, n, n)
    curled = 0
    for i in range(3, n - 3):
        for j in range(3, n - 3):
            if not mask[i, j] and mask[i + 1:i + 4, j].any() and mask[i - 3:i, j].any() and \
                    mask[i, j + 1:j + 4].any() and mask[i, j - 3:j].any():
                curled += 1
    assert curled >= 8


# ------------------------------------------------------------------ the panel
@pytest.mark.parametrize("key", KEYS)
def test_each_piece_shows_in_the_designs_panel(qapp, key):
    from postterra_sketchmapper.ui.designs_panel import ICON, _draw_design, tile_text

    assert key in [d.key for d in ds.in_category("Longhouse")], key
    for line in tile_text(ds.design(key).name).split("\n"):
        assert len(line) <= 16, (key, line)
    t = time.perf_counter()
    img = _draw_design(key, ICON, 2.0)
    assert time.perf_counter() - t < 3.0, key
    alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                      for y in range(0, img.height(), 4)])
    assert (alpha > 0).mean() > 0.04, key  # something is drawn
