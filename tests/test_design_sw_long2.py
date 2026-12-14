"""Longhouse pieces, part 2 (design_sw_long2.py): a bamboo fence, a single-log footbridge, the tanju drying deck, a
notched entry ladder with a carved head, a floor hearth with smoking racks, a pantar sleeping platform, a painted
terabai shield, a prop-up roof hatch, a sungkup memorial hut and a ranyai festive pole. Each builds at every size,
follows its main sliders, names its parts and stays within the drawing budget."""
import math
import time

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from postterra_sketchmapper import design_sw_long2 as sl
from postterra_sketchmapper import designs as ds

KEYS = ("dayak_bamboo_fence", "iban_titi_log_bridge", "iban_tanju_platform", "iban_tangga_carved_ladder",
        "iban_bedilang_hearth", "iban_pantar_platform", "iban_terabai_shield", "iban_roof_hatch",
        "iban_sungkup_memorial_hut", "iban_ranyai_pole")


def _all(parts):
    return np.vstack([p.vertices for p in parts])


def _pieces(part) -> int:
    """How many separate closed pieces a part is made of."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[0]


def _build(key, **given):
    parts = ds.build(key, given)
    name = ds.design(key).name
    return {p.name[len(name) + 1:]: p for p in parts}


def _tris(parts) -> int:
    return sum(len(p.faces) for p in (parts.values() if isinstance(parts, dict) else parts))


def _ends(key, end):
    return {p.key: getattr(p, end) for p in ds.design(key).params}


# ------------------------------------------------------------------ all pieces
def test_the_pieces_are_in_the_longhouse_kind_with_short_names():
    from postterra_sketchmapper.ui.designs_panel import tile_text

    assert tuple(d.key for d in sl.DESIGNS) == KEYS
    for d in sl.DESIGNS:
        assert d.category == "Longhouse" and d.place in ("ground", "facade")
        assert 2 <= len(d.params) <= 6 and d.tip.strip()
        assert max(len(s) for s in tile_text(d.name).split("\n")) <= 16, d.name
        for p in d.params:
            assert p.lo <= p.default <= p.hi
            if p.unit == "":  # a count or a choice
                assert p.step == 1 and p.decimals == 0 and float(p.default).is_integer(), p.key


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_builds_named_and_within_budget(key):
    t = time.perf_counter()
    parts = ds.build(key)
    assert time.perf_counter() - t < 2.0, key
    assert _tris(parts) <= 150_000, (key, _tris(parts))
    assert not [p.name for p in parts if " part " in p.name], "an unnamed part"
    for ends in ("lo", "hi"):
        hi = ds.build(key, _ends(key, ends))
        assert np.isfinite(_all(hi)).all()
        assert _tris(hi) <= 400_000, (key, ends, _tris(hi))


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_has_its_reference_noted(key):
    import inspect

    src = inspect.getsource(sl)
    fn = sl.BUILDERS[key]
    i = src.index(f"def {fn.__name__}(")
    assert "# Ref:" in src[max(0, i - 900):i], key  # the facts the piece is built from


def test_the_designs_panel_shows_the_pieces(qapp):
    from postterra_sketchmapper.ui.designs_panel import design_pixmap, tile_text

    shown = [d.key for d in ds.in_category("Longhouse")]
    for key in KEYS:
        assert key in shown
        assert max(len(s) for s in tile_text(ds.design(key).name).split("\n")) <= 16
        t = time.perf_counter()
        img = design_pixmap(key).toImage()
        assert time.perf_counter() - t < 3.0, key
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.04, key  # something is drawn


# ------------------------------------------------------------------ the bamboo fence
def test_the_bamboo_fence_runs_its_length_on_forked_posts():
    p = _build("dayak_bamboo_fence", length=10.0, height=1.2, style=0, spacing=2.0, stem=0.07)
    assert {"posts", "rails", "stems", "battens", "lashings"} <= set(p)
    V = _all(p.values())
    assert np.ptp(V[:, 0]) == pytest.approx(10.0, rel=0.02)
    assert V[:, 2].max() == pytest.approx(1.2, rel=0.02) and V[:, 2].min() >= -1e-9
    n = sl.fence_posts(10.0, 2.0)
    assert n == 6 and _pieces(p["posts"]) == 3 * n  # a trunk and two fork tines each
    assert _pieces(p["stems"]) > 100  # close-set uprights, each with its node rings
    more = _build("dayak_bamboo_fence", length=20.0, spacing=1.5)
    assert _pieces(more["posts"]) == 3 * sl.fence_posts(20.0, 1.5)
    cross = _build("dayak_bamboo_fence", style=1)
    assert "lattice" in cross and "stems" not in cross
    woven = _build("dayak_bamboo_fence", style=2)
    assert {"stakes", "woven strips"} <= set(woven)
    tall = _all(_build("dayak_bamboo_fence", height=2.0).values())
    assert tall[:, 2].max() == pytest.approx(2.0, rel=0.02)


# ------------------------------------------------------------------ the log footbridge
def test_the_log_bridge_spans_and_slopes():
    p = _build("iban_titi_log_bridge", length=8.0, log=0.4, logs=1, rails=1, slope=5.0)
    assert {"log", "sills", "handrail", "rail posts", "steps"} <= set(p)
    L = p["log"].vertices
    assert np.ptp(L[:, 0]) == pytest.approx(8.0, rel=0.02)
    assert _pieces(p["log"]) == 1 and _pieces(p["handrail"]) == 1
    # the far end is higher by the slope
    lo = L[L[:, 0] < L[:, 0].min() + 0.3][:, 2].max()
    hi = L[L[:, 0] > L[:, 0].max() - 0.3][:, 2].max()
    assert hi - lo == pytest.approx(8.0 * math.tan(math.radians(5.0)), abs=0.12)
    two = _build("iban_titi_log_bridge", logs=2, rails=2)
    assert _pieces(two["log"]) == 2 and _pieces(two["handrail"]) == 2 and "lashings" in two
    none = _build("iban_titi_log_bridge", rails=0)
    assert "handrail" not in none
    assert len(sl.log_notches(8.0)) >= 15  # foot notches along the flattened top


# ------------------------------------------------------------------ the tanju
def test_the_tanju_deck_stands_on_its_posts_at_its_height():
    p = _build("iban_tanju_platform", length=10.0, depth=4.0, height=3.0, slat=0.08, gap=0.02, floor=0)
    assert {"posts", "beams", "joists", "slats", "edge beam", "rail", "braces", "pegs"} <= set(p)
    V = _all(p.values())
    assert np.ptp(p["slats"].vertices[:, 0]) == pytest.approx(10.0, rel=0.02)
    assert np.ptp(p["slats"].vertices[:, 1]) == pytest.approx(4.0, rel=0.02)
    assert p["slats"].vertices[:, 2].max() == pytest.approx(3.0, abs=1e-6)
    assert V[:, 2].min() >= -1e-9
    nx, ny = sl.tanju_grid(10.0, 4.0)
    assert _pieces(p["posts"]) == nx * ny
    rows = sl.slat_rows(4.0, 0.08, 0.02)
    assert rows == 40
    bamboo = _build("iban_tanju_platform", floor=1)
    assert {"bamboo strips", "planks"} <= set(bamboo) and "slats" not in bamboo
    low = _build("iban_tanju_platform", height=1.5)
    assert _all(low.values())[:, 2].max() < 3.0


# ------------------------------------------------------------------ the notched ladder
def test_the_notched_ladder_reaches_its_height_with_its_notches():
    p = _build("iban_tangga_carved_ladder", height=3.0, angle=60.0, thick=0.3, step=0.28, head=1, rail=1)
    assert {"log", "carving", "stone", "handrail", "rail posts", "lashings"} <= set(p)
    treads = sl.ladder_treads(3.0, 0.28)
    assert len(treads) == 10 and treads[-1] <= 3.0
    L = p["log"].vertices
    for z in treads:
        assert np.isclose(L[:, 2], z, atol=1e-6).sum() >= 4, z  # each tread is a level cut
    run = 3.0 / math.tan(math.radians(60.0))
    assert np.ptp(L[:, 1]) == pytest.approx(run + 0.3 / math.sin(math.radians(60.0)), rel=0.15)
    assert L[:, 2].min() >= -1e-9
    for head in (2, 3, 4, 5):
        h = _build("iban_tangga_carved_ladder", head=head)
        assert _pieces(h["carving"]) >= 3, head  # the head with its raised and cut-in work
    assert "handrail" not in _build("iban_tangga_carved_ladder", rail=0)
    tall = _build("iban_tangga_carved_ladder", height=6.0)
    assert len(sl.ladder_treads(6.0, 0.28)) == 21 and tall["log"].vertices[:, 2].max() > 6.0


# ------------------------------------------------------------------ the hearth
def test_the_hearth_repeats_in_a_row_with_its_racks():
    p = _build("iban_bedilang_hearth", width=1.2, depth=1.0, tiers=2, top=1.8, count=1)
    assert {"box", "clay", "ash", "stones", "firewood", "pot", "posts", "rack rails", "rack slats",
            "lashings"} <= set(p)
    assert np.ptp(p["box"].vertices[:, 0]) == pytest.approx(1.2, rel=0.02)
    assert np.ptp(p["box"].vertices[:, 1]) == pytest.approx(1.0, rel=0.02)
    assert _pieces(p["stones"]) == 3
    assert _pieces(p["rack rails"]) == 2 * 2
    assert p["rack slats"].vertices[:, 2].max() == pytest.approx(1.8, abs=1e-6)
    row = _build("iban_bedilang_hearth", count=4, tiers=3)
    assert _pieces(row["stones"]) == 12 and _pieces(row["rack rails"]) == 4 * 2 * 3
    assert np.ptp(row["box"].vertices[:, 0]) == pytest.approx(4 * 1.2 + 3 * sl.HEARTH_GAP, rel=0.02)
    bare = _build("iban_bedilang_hearth", tiers=0)
    assert "rack slats" not in bare and "posts" not in bare


# ------------------------------------------------------------------ the pantar
def test_the_pantar_is_a_slatted_platform_at_its_height():
    p = _build("iban_pantar_platform", length=5.0, depth=1.8, height=0.4, back=0.6, slat=0.08)
    assert {"posts", "bearers", "edge beam", "slats", "backrest", "mat", "lashings"} <= set(p)
    assert p["slats"].vertices[:, 2].max() == pytest.approx(0.4, abs=1e-6)
    assert np.ptp(p["slats"].vertices[:, 0]) == pytest.approx(5.0, rel=0.02)
    assert np.ptp(_all(p.values())[:, 1]) == pytest.approx(1.8, rel=0.05)
    assert _pieces(p["posts"]) == 2 * sl.pantar_posts(5.0)
    assert p["backrest"].vertices[:, 2].max() == pytest.approx(0.4 + 0.6, rel=0.02)
    assert "backrest" not in _build("iban_pantar_platform", back=0.0)


# ------------------------------------------------------------------ the shield
def test_the_shield_hangs_in_front_of_the_wall_with_its_motif():
    p = _build("iban_terabai_shield", height=1.1, width=0.4, curve=0.06, motif=1, angle=0.0, tufts=0)
    assert {"shield", "ridge", "rattan bands", "black paint", "white paint", "red paint"} <= set(p)
    V = _all(p.values())
    assert V[:, 1].max() <= 1e-6
    assert np.ptp(p["shield"].vertices[:, 2]) == pytest.approx(1.1, rel=0.02)
    assert np.ptp(p["shield"].vertices[:, 0]) == pytest.approx(0.4, rel=0.02)
    assert -p["shield"].vertices[:, 1].min() == pytest.approx(0.06 + sl.SHIELD_T, rel=0.05)  # bowed out
    assert _pieces(p["shield"]) == 1
    plain = _build("iban_terabai_shield", motif=3)
    assert not [k for k in plain if k.endswith("paint")]
    scroll = _build("iban_terabai_shield", motif=2)
    assert {"black paint", "white paint"} <= set(scroll)
    pair = _build("iban_terabai_shield", angle=40.0, tufts=1)
    assert _pieces(pair["shield"]) == 2 and "tufts" in pair
    assert _all(pair.values())[:, 1].max() <= 1e-6


# ------------------------------------------------------------------ the roof hatch
def test_the_roof_hatch_opens_on_its_hinge_with_its_prop():
    p = _build("iban_roof_hatch", width=1.2, length=1.5, open=30.0, pitch=35.0, prop=0.6, thatch=0.1)
    assert {"rafters", "battens", "thatch", "hatch frame", "hatch thatch", "prop", "lashings"} <= set(p)
    F = p["hatch frame"].vertices
    assert np.ptp(F[:, 0]) == pytest.approx(1.2, rel=0.02)
    closed = _build("iban_roof_hatch", open=0.0)
    lift = sl.hatch_lift(1.5, 30.0)
    assert lift == pytest.approx(1.5 * math.sin(math.radians(30.0)))
    # its lower edge swings up off the roof: (1 - cos) up the slope and the lift out of it
    phi, th = math.radians(35.0), math.radians(30.0)
    rise = 1.5 * (1 - math.cos(th)) * math.sin(phi) + lift * math.cos(phi)
    assert F[:, 2].min() - closed["hatch frame"].vertices[:, 2].min() == pytest.approx(rise, abs=0.05)
    assert F[:, 2].max() == pytest.approx(closed["hatch frame"].vertices[:, 2].max(), abs=0.03)  # the hinge stays
    thick = _build("iban_roof_hatch", thatch=0.3)
    assert _pieces(thick["thatch"]) > _pieces(p["thatch"])
    steep = _all(_build("iban_roof_hatch", pitch=50.0).values())
    assert np.ptp(steep[:, 2]) > np.ptp(_all(p.values())[:, 2])
    assert _all(p.values())[:, 2].min() >= -1e-9


# ------------------------------------------------------------------ the sungkup
def test_the_sungkup_is_a_small_carved_hut():
    p = _build("iban_sungkup_memorial_hut", length=1.5, width=0.8, height=1.2, openwork=1)
    assert {"posts", "sills", "plates", "openwork", "rafters", "shingles", "ridge", "barge boards", "finials",
            "yellow paint", "red paint", "blue paint"} <= set(p)
    assert _pieces(p["posts"]) == 4
    assert np.ptp(p["posts"].vertices[:, 0]) == pytest.approx(1.5, rel=0.02)
    assert np.ptp(p["posts"].vertices[:, 1]) == pytest.approx(0.8, rel=0.02)
    assert _all(p.values())[:, 2].max() == pytest.approx(1.2, rel=0.02)
    assert _pieces(p["shingles"]) >= 40
    plain = _build("iban_sungkup_memorial_hut", openwork=0)
    assert "openwork" not in plain and "planks" in plain


# ------------------------------------------------------------------ the ranyai
def test_the_ranyai_pole_hangs_its_tiers_of_gifts():
    p = _build("iban_ranyai_pole", height=3.0, tiers=4, items=6, fringe=1)
    assert {"pole", "foot", "arms", "cords", "fringe", "lashings"} <= set(p)
    assert _all(p.values())[:, 2].max() == pytest.approx(3.0, rel=0.02)
    assert _pieces(p["arms"]) == 4 * 2
    assert _pieces(p["cords"]) == 4 * 6
    q = _build("iban_ranyai_pole", tiers=6, items=10, fringe=0)
    assert _pieces(q["cords"]) == 60 and "fringe" not in q
    kinds = {"bottles", "cakes", "ornaments", "tassels", "cloth"}
    assert kinds <= set(p)
