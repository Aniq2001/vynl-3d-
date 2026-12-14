"""Longhouse pieces, part 3 (design_sw_long3.py): a Kenyalang festival pole with its carved hornbill, an engkeramba
guardian post, a pua motif relief panel, a pandong festival altar, a langkau farm hut, bark wall sheets, a bilik door
with a high threshold, a bamboo drying rack, a log rice mortar with its pestles and an exposed longhouse roof frame.
Each builds at its defaults and at its sliders' ends, its size follows its sliders, its parts have real names, its
characteristic pieces are there in the right number, and it stays inside the triangle budget."""
import math
import time

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from postterra_sketchmapper import design_sw_long3 as l3
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project
from shapely.geometry import Polygon

KEYS = ("iban_kenyalang_pole", "iban_engkeramba_guardian_post", "iban_pua_motif_relief_panel", "iban_pandong_altar",
        "iban_langkau_farm_hut", "iban_bark_wall", "iban_bilik_door", "iban_drying_rack", "iban_lesung_mortar",
        "iban_longhouse_roof_frame")


def _build(key, **given):
    return ds.build(key, ds.design(key).values(given))


def _all(parts):
    return np.vstack([p.vertices for p in parts])


def _by_word(key, parts) -> dict:
    name = ds.design(key).name
    return {ds.part_word(name, p): p for p in parts}


def _pieces(part) -> int:
    """How many separate closed pieces a part is made of."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[0]


def _tris(parts) -> int:
    return sum(len(p.faces) for p in parts)


# the fewest triangles each piece has at its defaults: modelled in detail, not a simple stand-in
DETAIL = {"iban_kenyalang_pole": 20000, "iban_engkeramba_guardian_post": 8000, "iban_pua_motif_relief_panel": 8000,
          "iban_pandong_altar": 15000, "iban_langkau_farm_hut": 25000, "iban_bark_wall": 8000,
          "iban_bilik_door": 6000, "iban_drying_rack": 8000, "iban_lesung_mortar": 6000,
          "iban_longhouse_roof_frame": 20000}


def _ends(key):
    d = ds.design(key)
    lo = {p.key: p.lo for p in d.params}
    hi = {p.key: p.hi for p in d.params}
    return lo, hi


# ------------------------------------------------------------------ every piece
def test_the_pieces_are_in_the_longhouse_kind_in_order():
    assert l3.KIND == "Longhouse"
    assert tuple(d.key for d in l3.DESIGNS) == KEYS
    shown = [d.key for d in ds.in_category("Longhouse")]
    assert all(k in shown for k in KEYS)
    assert [k for k in shown if k in KEYS] == list(KEYS)
    for d in l3.DESIGNS:
        assert d.category == "Longhouse" and d.key in ds.BUILDERS
        assert 2 <= len(d.params) <= 6, d.key
        assert d.tip and "\n" not in d.tip  # one plain sentence
        for p in d.params:
            assert p.lo <= p.default <= p.hi, (d.key, p.key)
            if p.decimals == 0 and p.unit == "":
                assert p.step == 1, (d.key, p.key)
    # a wall piece placed like a window (designs.opening_place cannot yet stand a DOORLIKE piece of another kind on
    # a wall that starts at z = 0: it rounds the threshold away), so it is not registered as DOORLIKE
    assert ds.design("iban_bilik_door").place == "wall"
    assert {ds.design(k).place for k in ("iban_pua_motif_relief_panel", "iban_bark_wall")} == {"facade"}


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_builds_at_its_ends_inside_the_budget(key):
    lo, hi = _ends(key)
    t0 = time.perf_counter()
    parts = _build(key)
    took = time.perf_counter() - t0
    assert took < 2.0, f"{key} took {took:.2f} s"
    assert DETAIL[key] <= _tris(parts) <= 150000, _tris(parts)  # detailed, but smooth to draw
    for vals in (lo, hi):
        parts = ds.build(key, vals)
        assert np.isfinite(_all(parts)).all() and _tris(parts) <= 400000, (key, vals, _tris(parts))
    d = ds.design(key)
    for p in d.params:  # each slider at its high end on its own
        parts = ds.build(key, dict(d.values(), **{p.key: p.hi}))
        assert _tris(parts) <= 400000, (key, p.key, _tris(parts))
    for vals in (None, lo, hi):
        for p in ds.build(key, vals):
            word = ds.part_word(d.name, p)
            assert word and not word.startswith("part "), (key, p.name)


def test_the_same_sizes_give_the_same_model():
    for key in KEYS:  # irregular pieces come from a fixed seed
        a, b = _build(key), _build(key)
        assert len(a) == len(b) and all(np.array_equal(p.vertices, q.vertices) for p, q in zip(a, b)), key


def test_the_names_fit_their_tiles():
    from postterra_sketchmapper.ui.designs_panel import tile_text

    for d in l3.DESIGNS:
        assert max(len(s) for s in tile_text(d.name).split("\n")) <= 16, d.name


def test_the_panel_shows_the_pieces(qapp):
    from postterra_sketchmapper.ui.designs_panel import design_pixmap, tile_text

    shown = [d.key for d in ds.in_category("Longhouse")]
    for key in KEYS:
        assert key in shown
        assert max(len(s) for s in tile_text(ds.design(key).name).split("\n")) <= 16
        t0 = time.perf_counter()
        img = design_pixmap(key).toImage()
        took = time.perf_counter() - t0
        assert took < 3.0, f"{key}'s tile took {took:.2f} s"
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.04, key  # something is drawn


# ------------------------------------------------------------------ the Kenyalang pole
def test_the_kenyalang_pole_carries_its_hornbill_on_top():
    key = "iban_kenyalang_pole"
    parts = _build(key, height=8.0, bird=1.5, poles=1, platform=1)
    w = _by_word(key, parts)
    bird_words = ("bird", "beak", "casque", "tail", "wings", "scrolls")
    assert {"stand", "pole", "rattan ties", "offering platform", "offerings", "ornaments", "perch", "feet", "eyes",
            "pupils", "feather carving", "red paint", "black paint", "white paint", *bird_words} <= set(w)
    assert w["pole"].vertices[:, 2].max() == pytest.approx(8.0, abs=1e-6)
    bird = _all([w[k] for k in bird_words])
    assert np.ptp(bird[:, 0]) == pytest.approx(1.5, rel=0.02)
    assert bird[:, 2].min() >= 8.0 - 0.05  # the bird sits on the pole's top
    assert _all(parts)[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    plat = w["offering platform"].vertices
    assert 8.0 - 2.0 < plat[:, 2].max() < 8.0  # just below the bird
    assert _pieces(w["pole"]) == 1
    assert _pieces(w["scrolls"]) >= 6  # openwork scrolls on the back, the belly and behind the head
    assert _pieces(w["tail"]) == 1 and _pieces(w["wings"]) >= 2
    assert np.ptp(w["pole"].vertices[:, 0]) > 0.12  # a real pole, 0.1-0.2 m thick
    three = _by_word(key, _build(key, poles=3, platform=0))
    assert _pieces(three["pole"]) == 3 and "offering platform" not in three
    tall = _by_word(key, _build(key, height=12.0, bird=2.0))
    assert tall["pole"].vertices[:, 2].max() == pytest.approx(12.0, abs=1e-6)
    big = _all([tall[k] for k in bird_words])
    assert np.ptp(big[:, 0]) == pytest.approx(2.0, rel=0.02)


# ------------------------------------------------------------------ the engkeramba
def test_the_engkeramba_is_a_post_with_a_stylised_figure_on_top():
    key = "iban_engkeramba_guardian_post"
    parts = _build(key, height=1.8, thick=0.25, figure=0.5, style=1)
    w = _by_word(key, parts)
    assert {"post", "figure", "legs", "arms", "headdress"} <= set(w)
    V = _all(parts)
    assert V[:, 2].max() == pytest.approx(1.8, rel=0.01) and V[:, 2].min() >= -0.06
    carved = _all([w[k] for k in ("post", "figure", "legs", "arms", "headdress")])
    assert np.ptp(carved[:, 0]) == pytest.approx(0.25, rel=0.02)
    assert w["post"].vertices[:, 2].max() == pytest.approx(1.8 * (1 - 0.5), abs=1e-6)
    assert w["legs"].vertices[:, 2].min() == pytest.approx(0.9, abs=1e-6)
    assert _pieces(w["legs"]) == 2  # two legs with a gap between
    tall = _by_word(key, _build(key, height=2.5, figure=0.7))
    assert tall["post"].vertices[:, 2].max() == pytest.approx(2.5 * 0.3, abs=1e-6)
    blocky = _build(key, style=1)
    rounded = _build(key, style=2)
    assert len(_all(rounded)) > len(_all(blocky))  # rounded corners and a round head


# ------------------------------------------------------------------ the pua motif panel
def test_the_pua_panel_is_a_board_with_raised_motifs():
    key = "iban_pua_motif_relief_panel"
    parts = _build(key, width=2.4, height=0.6, relief=0.02, motif=1, repeats=3, border=0)
    w = _by_word(key, parts)
    assert {"board", "frame", "motif"} <= set(w) and "border" not in w
    V = _all(parts)
    assert np.ptp(V[:, 0]) == pytest.approx(2.4, rel=1e-3) and V[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert V[:, 2].max() == pytest.approx(0.6, abs=1e-6)
    assert V[:, 1].max() <= 1e-9  # it hangs in front of the wall
    assert w["motif"].vertices[:, 1].min() == pytest.approx(-(l3.BOARD + 0.02), abs=1e-6)
    flat = _by_word(key, _build(key, relief=0.0))
    assert flat["motif"].vertices[:, 1].min() == pytest.approx(-(l3.BOARD + l3.PAINT), abs=1e-6)  # painted on
    assert len(l3.pua_cells(2.4, 0.6, 1, 3, 0)) == 3
    assert len(l3.pua_cells(2.4, 0.6, 1, 6, 0)) == 6
    assert len(l3.pua_cells(1.0, 4.0, 2, 2, 0)) > 2  # a tall panel gets rows too
    bands = l3.pua_cells(3.0, 2.0, 5, 4, 0)
    assert len({round(c[1], 6) for c in bands}) == 4  # stepped warp bands: one row a band
    border = _by_word(key, _build(key, border=1))
    assert "border" in border and _pieces(border["border"]) >= 2  # tumpal triangles top and bottom
    for motif in (1, 2, 3, 4, 5):  # the pattern repeats and mirrors: an even count is symmetric about the middle
        m = _by_word(key, _build(key, motif=motif, repeats=2))["motif"].vertices
        pts = {(round(x, 4), round(z, 4)) for x, _y, z in m}
        mirrored = {(round(-x, 4) + 0.0, z) for x, z in pts}
        assert len(pts & mirrored) > 0.95 * len(pts), motif
    shapes = [len(_by_word(key, _build(key, motif=k))["motif"].vertices) for k in (1, 2, 3, 4, 5)]
    assert len(set(shapes)) == 5  # five different motifs


# ------------------------------------------------------------------ the pandong altar
def test_the_pandong_is_tied_bamboo_poles_with_frayed_tops():
    key = "iban_pandong_altar"
    parts = _build(key, height=2.6, width=1.2, poles=4, cloth=1)
    w = _by_word(key, parts)
    assert {"bamboo poles", "crossbars", "frayed tops", "rattan ties", "pua cloth", "offering tray",
            "ornaments"} <= set(w)
    V = _all(parts)
    assert V[:, 2].max() == pytest.approx(2.6, rel=0.01) and V[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    P = w["bamboo poles"].vertices
    assert np.ptp(P[:, 0]) == pytest.approx(1.2, rel=0.02) and np.ptp(P[:, 1]) == pytest.approx(1.2, rel=0.02)
    assert _pieces(w["bamboo poles"]) == 4
    assert _pieces(w["frayed tops"]) == 4 * l3.FRAY
    six = _by_word(key, _build(key, poles=6, cloth=0, width=1.6))
    assert _pieces(six["bamboo poles"]) == 6 and "pua cloth" not in six
    assert np.ptp(six["bamboo poles"].vertices[:, 0]) == pytest.approx(1.6, rel=0.02)


# ------------------------------------------------------------------ the langkau
def test_the_langkau_stands_on_stilts_under_a_steep_atap_roof():
    key = "iban_langkau_farm_hut"
    v = dict(length=4.0, width=3.5, stilts=1.5, pitch=45, platform=1.2)
    w = _by_word(key, _build(key, **v))
    assert {"stilts", "floor beams", "bamboo floor", "bark walls", "atap roof", "ridge", "platform",
            "ladder"} <= set(w)
    F = w["bamboo floor"].vertices
    assert np.ptp(F[:, 0]) == pytest.approx(4.0, rel=0.02) and np.ptp(F[:, 1]) == pytest.approx(3.5, rel=0.02)
    assert F[:, 2].max() == pytest.approx(1.5 + l3.FLOOR_T, abs=1e-6)
    top = 1.5 + l3.FLOOR_T + l3.WALL_H + (3.5 / 2 + l3.EAVE) * math.tan(math.radians(45))
    assert w["atap roof"].vertices[:, 2].max() == pytest.approx(top, rel=0.02)
    steep = _by_word(key, _build(key, **dict(v, pitch=60)))
    top60 = 1.5 + l3.FLOOR_T + l3.WALL_H + (3.5 / 2 + l3.EAVE) * math.tan(math.radians(60))
    assert steep["atap roof"].vertices[:, 2].max() == pytest.approx(top60, rel=0.02)
    assert _pieces(w["stilts"]) == l3.hut_stilts(4.0, 3.5, 1.2)
    assert l3.hut_stilts(6.0, 3.5, 1.2) > l3.hut_stilts(3.0, 3.5, 1.2)
    plat = w["platform"].vertices
    assert plat[:, 1].min() == pytest.approx(-3.5 / 2 - 1.2, abs=0.02)  # out in front of the hut
    assert _pieces(w["ladder"]) == 1
    assert l3.ladder_notches(1.5) >= 4 and l3.ladder_notches(2.5) > l3.ladder_notches(0.5)
    none = _by_word(key, _build(key, **dict(v, platform=0.0)))
    assert "platform" not in none and "ladder" in none
    assert _all(_build(key, **v))[:, 2].min() >= -0.06


# ------------------------------------------------------------------ the bark wall
def test_bark_sheets_overlap_under_tied_battens():
    key = "iban_bark_wall"
    w = _by_word(key, _build(key, width=4.0, height=2.4, sheet=0.8, batten=0.5))
    assert {"bark sheets", "battens", "rattan ties"} <= set(w)
    V = _all(w.values())
    assert np.ptp(V[:, 0]) == pytest.approx(4.0, rel=0.02) and V[:, 1].max() <= 1e-9
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6) and V[:, 2].max() == pytest.approx(2.4, rel=0.01)
    n, rows, battens = l3.bark_layout(4.0, 2.4, 0.8, 0.5)
    assert (n, rows) == (5, 1) and battens == 4
    assert _pieces(w["bark sheets"]) == n * rows
    assert _pieces(w["battens"]) == battens
    tall = l3.bark_layout(6.0, 4.0, 0.6, 0.4)
    assert tall[0] == 10 and tall[1] == 2  # sheets over 2.5 m tall come in two rows
    b = _by_word(key, _build(key, width=6.0, height=4.0, sheet=0.6, batten=0.4))
    assert _pieces(b["bark sheets"]) == tall[0] * tall[1] and _pieces(b["battens"]) == tall[2]
    # the sheets curl: they are not flat boards
    S = w["bark sheets"].vertices
    assert np.ptp(S[:, 1]) > 0.03


# ------------------------------------------------------------------ the bilik door
def test_the_bilik_door_has_its_high_threshold_and_motif():
    key = "iban_bilik_door"
    v = dict(width=0.8, height=2.2, threshold=0.2, depth=0.15, motif=1)
    w = _by_word(key, _build(key, **v))
    assert {"frame", "threshold", "door planks", "latch bar", "motif panel", "motif"} <= set(w)
    V = _all(w.values())
    assert np.ptp(V[:, 0]) == pytest.approx(0.8, rel=1e-3)
    assert V[:, 2].min() == pytest.approx(0.0, abs=1e-6) and V[:, 2].max() == pytest.approx(2.2, abs=1e-6)
    assert V[:, 1].min() >= -1e-9 and V[:, 1].max() <= 0.15 + 1e-9  # inside the opening
    assert w["threshold"].vertices[:, 2].max() == pytest.approx(0.2, abs=1e-6)
    assert w["door planks"].vertices[:, 2].min() >= 0.2 - 1e-6  # the door is above its threshold
    assert _pieces(w["door planks"]) >= 4  # separate planks
    plain = _by_word(key, _build(key, **dict(v, motif=0, threshold=0.0)))
    assert "motif" not in plain and "threshold" not in plain
    looks = {len(_by_word(key, _build(key, **dict(v, motif=k)))["motif"].vertices) for k in (1, 2, 3, 4)}
    assert len(looks) == 4
    ring = ds.opening_outline(key, 0.8, 2.2)
    assert np.ptp(ring[:, 0]) == pytest.approx(0.8) and np.ptp(ring[:, 1]) == pytest.approx(2.2)
    prj = Project()
    prj.new_scene()
    bid = prj.add_building(Polygon([(0, 0), (8, 0), (8, 6), (0, 6)]), 4.0).id
    b, g, _m = ds.place_in_wall(prj, key, bid, (4.0, 0.0, 1.2), (0.0, -1.0, 0.0))
    assert b.solid.is_closed() and abs(g.matrix[1, 3]) < 1e-9  # it is pushed into the wall


# ------------------------------------------------------------------ the drying rack
def test_the_drying_rack_is_a_row_of_a_frames_carrying_rails():
    key = "iban_drying_rack"
    w = _by_word(key, _build(key, length=6.0, height=1.6, rails=2, spacing=1.8))
    assert {"uprights", "rails", "rattan ties"} <= set(w)
    V = _all(w.values())
    assert np.ptp(V[:, 0]) == pytest.approx(6.0, rel=0.02)
    assert V[:, 2].max() == pytest.approx(1.6, rel=0.02) and V[:, 2].min() >= -0.06
    frames = l3.rack_frames(6.0, 1.8)
    assert frames == 4
    assert _pieces(w["uprights"]) == 2 * frames  # two crossed legs each
    assert _pieces(w["rails"]) == 2
    long = _by_word(key, _build(key, length=12.0, rails=4, spacing=1.5))
    assert _pieces(long["uprights"]) == 2 * l3.rack_frames(12.0, 1.5) and _pieces(long["rails"]) == 4


# ------------------------------------------------------------------ the lesung
def test_the_lesung_is_a_waisted_log_with_a_bowl_and_leaning_pestles():
    key = "iban_lesung_mortar"
    w = _by_word(key, _build(key, height=0.6, diameter=0.5, pestles=2, length=1.8))
    assert {"mortar", "pestles"} <= set(w)
    M = w["mortar"].vertices
    assert M[:, 2].max() == pytest.approx(0.6, abs=1e-6) and np.ptp(M[:, 0]) == pytest.approx(0.5, rel=0.02)
    mid = M[np.abs(M[:, 2] - 0.3) < 0.04]
    assert np.hypot(mid[:, 0], mid[:, 1]).max() < 0.8 * 0.25  # waisted like an hourglass
    axis = M[np.hypot(M[:, 0], M[:, 1]) < 1e-6]
    assert axis[:, 2].max() < 0.6 - 0.1  # a bowl is hollowed in the top
    assert _pieces(w["pestles"]) == 2
    P = w["pestles"].vertices
    assert P[:, 2].max() > 0.6  # they lean on the mortar, standing above it
    one = _by_word(key, _build(key, pestles=1, length=2.0))["pestles"].vertices
    span = np.linalg.norm(one[:, None, :] - one[None, :, :], axis=2).max()
    assert span == pytest.approx(2.0, rel=0.02)
    assert "pestles" not in _by_word(key, _build(key, pestles=0))


# ------------------------------------------------------------------ the roof frame
def test_the_roof_frame_repeats_bay_after_bay():
    key = "iban_longhouse_roof_frame"
    v = dict(length=20.0, span=12.0, pitch=35, bay=5.0, rafter=0.6)
    w = _by_word(key, _build(key, **v))
    assert {"posts", "tie beams", "wall plates", "purlins", "ridge beam", "rafters"} <= set(w)
    V = _all(w.values())
    assert np.ptp(V[:, 0]) == pytest.approx(20.0, rel=0.02)
    assert np.ptp(V[:, 1]) == pytest.approx(12.0 + 2 * l3.FRAME_EAVE, rel=0.02)
    ridge = l3.FRAME_WALL_H + 6.0 * math.tan(math.radians(35))
    assert w["ridge beam"].vertices[:, 2].max() == pytest.approx(ridge, rel=0.02)
    bays, per_side = l3.frame_layout(20.0, 5.0, 0.6)
    assert bays == 4 and per_side == 34
    assert _pieces(w["tie beams"]) == bays + 1  # one across each post row
    assert _pieces(w["posts"]) == 3 * (bays + 1)  # the middle post and one under each wall plate
    assert _pieces(w["rafters"]) == 2 * per_side
    steep = _by_word(key, _build(key, **dict(v, pitch=50)))
    assert steep["ridge beam"].vertices[:, 2].max() == pytest.approx(
        l3.FRAME_WALL_H + 6.0 * math.tan(math.radians(50)), rel=0.02)
    long = l3.frame_layout(200.0, 3.0, 0.4)
    assert long[1] <= l3.MAX_RAFTERS
