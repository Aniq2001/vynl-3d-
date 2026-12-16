"""Tests for all 59 new Church pieces across design_sw_church1..3."""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon

from postterra_sketchmapper import design_church as dc
from postterra_sketchmapper import design_sw_church1 as ch1
from postterra_sketchmapper import design_sw_church2 as ch2
from postterra_sketchmapper import design_sw_church3 as ch3
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project

ALL_DESIGNS = ch1.DESIGNS + ch2.DESIGNS + ch3.DESIGNS
ALL_KEYS = tuple(d.key for d in ALL_DESIGNS)
GROUND_KEYS = tuple(d.key for d in ALL_DESIGNS if d.place == "ground")
FACADE_KEYS = tuple(d.key for d in ALL_DESIGNS if d.place == "facade")
WALL_KEYS = tuple(d.key for d in ALL_DESIGNS if d.place == "wall")


def _block(w: float = 12.0, d: float = 8.0, h: float = 9.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), h)
    return prj, b.id


def _weld(V, F):
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    return uniq, inv.ravel()[F]


def _closed_and_outwards(key: str, parts, tag: str = "default"):
    """Every part is closed (every directed edge matched) and every component has positive volume."""
    assert len(parts) >= 2, (key, tag, "expected multi-part geometry")
    for p in parts:
        V, F = _weld(np.asarray(p.vertices, float), np.asarray(p.faces, np.int64))
        assert np.isfinite(V).all(), (key, tag, p.name, "non-finite vertices")
        edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
        word = ds.part_word(ds.design(key).name, p)
        assert all(edges[(b, a)] == k for (a, b), k in edges.items()), (key, tag, word, "open or flipped edges")
        n = len(V)
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
        k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        t = V[F]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
        assert (np.bincount(lab[F[:, 0]], weights=vol, minlength=k) > 0).all(), (key, tag, word, "inward component")


def _ends(key: str):
    d = ds.design(key)
    return {p.key: p.lo for p in d.params}, {p.key: p.hi for p in d.params}


# ------------------------------------------------------------------ metadata & registration
def test_exact_count_keys_category_and_registrations():
    assert len(ch1.DESIGNS) == 20
    assert len(ch2.DESIGNS) == 20
    assert len(ch3.DESIGNS) == 19
    assert len(ALL_DESIGNS) == 59
    assert len(set(ALL_KEYS)) == 59
    for d in ALL_DESIGNS:
        assert d.category == "Church", d.key
        assert d.key in ds.BY_KEY and d.key in ds.BUILDERS, d.key
        assert d.place in ("ground", "facade", "wall"), d.key
    assert {"window_flower_six", "window_flower_twelve", "window_star"} <= ds.ROUND
    assert {"cross_latin", "cross_celtic", "cross_maltese", "cross_motif"} <= dc.ON_RIDGE
    assert {"ch_chancel_arch", "ch_gothic_double_door", "ch_fluted_porch", "ch_timber_porch"} <= ds.DOORLIKE
    assert {"ch_chancel_arch", "ch_tracery_window", "ch_gothic_double_door"} <= set(ds.OUTLINES)


def test_captions_tips_and_params_for_all_59_pieces():
    from postterra_sketchmapper.ui.designs_panel import tile_text

    for d in ALL_DESIGNS:
        wrapped = tile_text(d.name)
        lines = wrapped.split("\n")
        assert max(len(line) for line in lines) <= 14, (d.key, d.name, lines)
        assert d.tip.endswith(".") and len(d.tip) > 30 and ". " not in d.tip, (d.key, d.tip)
        assert 2 <= len(d.params) <= 6, (d.key, len(d.params))
        by_k = {p.key: p for p in d.params}
        for p in d.params:
            assert p.lo <= p.default <= p.hi, (d.key, p.key)
            if p.step == 1 and p.unit == "":
                assert p.decimals == 0, (d.key, p.key)
        if d.place == "facade":
            assert "width" in by_k and by_k["width"].default >= 0.8, (d.key, by_k.get("width"))
        if d.place == "wall":
            assert {"width", "height", "depth"} <= set(by_k), (d.key, set(by_k))
            assert by_k["width"].default <= 5.5 and by_k["height"].default <= 5.5, (d.key, by_k)


# ------------------------------------------------------------------ geometry & manifold checks
@pytest.mark.parametrize("key", ALL_KEYS)
def test_manifold_parts_and_bounds_at_default_lo_hi(key):
    d = ds.design(key)
    lo, hi = _ends(key)
    for tag, vals in (("default", None), ("lo", lo), ("hi", hi)):
        parts = ds.build(key, vals)
        _closed_and_outwards(key, parts, tag)
        names = [ds.part_word(d.name, p) for p in parts]
        assert all(n and not n.startswith("part ") for n in names), (key, tag, names)
        assert len(names) == len(set(names)), (key, tag, names)
        V = np.vstack([p.vertices for p in parts])
        if d.place == "ground":
            assert V[:, 2].min() >= -0.06, (key, tag, float(V[:, 2].min()))
        if d.place == "facade":
            assert V[:, 1].max() <= 1e-6, (key, tag, float(V[:, 1].max()))


# ------------------------------------------------------------------ facade placement
@pytest.mark.parametrize("key", FACADE_KEYS)
def test_facade_pieces_place_on_wall_and_reject_narrow_wall(key):
    prj, bid = _block(12.0, 8.0, 9.0)
    g_obj, _m = ds.place_on_wall(prj, key, bid, (6.0, 0.0, 3.0), (0.0, -1.0, 0.0))
    assert g_obj is not None
    prj_narrow, bid_narrow = _block(0.5, 4.0, 9.0)
    with pytest.raises(ValueError):
        ds.place_on_wall(prj_narrow, key, bid_narrow, (0.25, 0.0, 3.0), (0.0, -1.0, 0.0))


# ------------------------------------------------------------------ wall opening cuts
@pytest.mark.parametrize("key", WALL_KEYS)
def test_wall_pieces_cut_closed_solid_in_test_building(key):
    prj, bid = _block(12.0, 8.0, 9.0)
    z_click = 0.2 if ds.stands_on_floor(ds.design(key)) else 4.0
    b, _g, _m = ds.place_in_wall(prj, key, bid, (6.0, 0.0, z_click), (0.0, -1.0, 0.0))
    assert len(ds.openings_on(prj, bid)) == 1, key
    assert b.solid.is_closed(), key


# ------------------------------------------------------------------ tile rendering
@pytest.mark.parametrize("key", ALL_KEYS)
def test_tile_pixmap_renders_fast_with_good_coverage(qapp, key):
    from postterra_sketchmapper.ui.designs_panel import ICON, _draw_design

    t0 = time.perf_counter()
    img = _draw_design(key, ICON, 2.0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5, (key, elapsed)
    alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                      for y in range(0, img.height(), 4)])
    cov = float((alpha > 0).mean())
    assert cov > 0.08, (key, cov)
