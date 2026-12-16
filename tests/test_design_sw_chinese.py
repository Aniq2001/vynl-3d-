"""Tests for all 96 Chinese pieces across design_sw_chinese1..5.

Verifies exact count == 96, unique keys, category == "Chinese", tile captions (<= 14 chars/line), tips, param ranges
and decimals, closed outward-facing manifold meshes at default/lo/hi, ground min_z >= -0.06, facade y <= 1e-6 and
place_on_wall (succeeds on wide wall, fails on 0.5m narrow wall), wall place_in_wall cutting a closed solid on a
12x8x9 building, and tile rendering coverage > 0.08 in under 1s."""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon

from postterra_sketchmapper import design_sw_chinese1 as c1
from postterra_sketchmapper import design_sw_chinese2 as c2
from postterra_sketchmapper import design_sw_chinese3 as c3
from postterra_sketchmapper import design_sw_chinese4 as c4
from postterra_sketchmapper import design_sw_chinese5 as c5
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project

MODULES = (c1, c2, c3, c4, c5)
ALL_DESIGNS = tuple(d for mod in MODULES for d in mod.DESIGNS)
ALL_KEYS = tuple(d.key for d in ALL_DESIGNS)
PLANNED_KEYS = ("roof_temple", "gate_temple", "moon_gate", "window_lattice", "shophouse_front")


def _block(w=12.0, d=8.0, h=9.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), h)
    return prj, b.id


def _all_verts(parts):
    return np.vstack([p.vertices for p in parts])


def _weld(V, F):
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    return uniq, inv.ravel()[F]


def _closed_and_outward(key, parts, tag="default"):
    assert len(parts) >= 1, (key, tag, "no mesh parts produced")
    for p in parts:
        V, F = _weld(np.asarray(p.vertices, float), np.asarray(p.faces, np.int64))
        assert np.isfinite(V).all(), (key, tag, p.name, "non-finite vertices")
        assert len(F) >= 4, (key, tag, p.name, "degenerate part")
        edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
        word = ds.part_word(ds.design(key).name, p)
        assert all(edges[(b, a)] == k for (a, b), k in edges.items()), (key, tag, word, "open or turned edges")
        n = len(V)
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
        k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        t = V[F]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
        assert (np.bincount(lab[F[:, 0]], weights=vol, minlength=k) > 0).all(), (
            key, tag, word, "inward-facing component"
        )


def test_exact_count_keys_category_params_and_tips():
    from postterra_sketchmapper.ui.designs_panel import tile_text

    assert len(ALL_DESIGNS) == 96
    assert len(set(ALL_KEYS)) == 96
    assert tuple(len(m.DESIGNS) for m in MODULES) == (19, 19, 19, 19, 20)
    for k in PLANNED_KEYS:
        assert k in ALL_KEYS
    for k in ALL_KEYS:
        if k not in PLANNED_KEYS:
            assert k.startswith("cn_"), k

    for d in ALL_DESIGNS:
        assert d.category == "Chinese", d.key
        assert d.key in ds.BY_KEY and d.key in ds.BUILDERS, d.key
        # Captions wrap cleanly with every line <= 14 characters
        wrapped = tile_text(d.name)
        lines = wrapped.split("\n")
        assert max(len(line) for line in lines) <= 14, (d.key, d.name, lines)
        # Tip is a single plain sentence > 30 chars
        assert d.tip.endswith(".") and len(d.tip) > 30 and ". " not in d.tip, (d.key, d.tip)
        # Params: 2 to 6, valid bounds, integer counts have decimals == 0
        assert 2 <= len(d.params) <= 6, (d.key, len(d.params))
        for p in d.params:
            assert p.lo <= p.default <= p.hi, (d.key, p.key)
            if p.step == 1 and p.unit == "":
                assert p.decimals == 0, (d.key, p.key)
        if d.place == "facade":
            p_map = {p.key: p for p in d.params}
            assert "width" in p_map and p_map["width"].default >= 0.8, (d.key, p_map.get("width"))
        if d.place == "wall":
            p_map = {p.key: p for p in d.params}
            assert {"width", "height", "depth"} <= set(p_map), (d.key, set(p_map))
            assert p_map["width"].default <= 4.5 and p_map["height"].default <= 4.5, d.key


def test_moon_gate_matches_spec():
    d = ds.design("moon_gate")
    assert d.place == "wall" and ds.stands_on_floor(d)
    vals = d.values()
    assert vals["width"] == pytest.approx(2.2)
    assert vals["height"] == pytest.approx(2.2)
    assert vals["depth"] == pytest.approx(0.3)
    outline = ds.opening_outline("moon_gate", 2.2, 2.2)
    assert len(outline) >= 12


@pytest.mark.parametrize("key", ALL_KEYS)
def test_closed_outward_manifold_and_part_names_at_default_lo_hi(key):
    d = ds.design(key)
    lo = {p.key: p.lo for p in d.params}
    hi = {p.key: p.hi for p in d.params}
    for tag, vals in (("default", None), ("lo", lo), ("hi", hi)):
        parts = ds.build(key, vals)
        _closed_and_outward(key, parts, tag)
        words = [ds.part_word(d.name, p) for p in parts]
        assert all(w and not w.startswith("part ") for w in words), (key, tag, words)
        assert len(words) == len(set(words)), (key, tag, words)
        V = _all_verts(parts)
        if d.place == "ground":
            assert V[:, 2].min() >= -0.06, (key, tag, V[:, 2].min())
        if d.place == "facade":
            assert V[:, 1].max() <= 1e-6, (key, tag, V[:, 1].max())


FACADE_KEYS = tuple(d.key for d in ALL_DESIGNS if d.place == "facade")
WALL_KEYS = tuple(d.key for d in ALL_DESIGNS if d.place == "wall")


@pytest.mark.parametrize("key", FACADE_KEYS)
def test_facade_place_on_wall_and_reject_narrow_wall(key):
    prj, bid = _block(12.0, 8.0, 9.0)
    g_obj, model = ds.place_on_wall(prj, key, bid, (6.0, 0.0, 4.0), (0.0, -1.0, 0.0))
    assert g_obj is not None and len(model.parts) >= 1
    # Narrow 0.5m wall must fail because facade default width >= 0.8 > 0.5
    prj_narrow, bid_narrow = _block(0.5, 4.0, 9.0)
    with pytest.raises(ValueError):
        ds.place_on_wall(prj_narrow, key, bid_narrow, (0.25, 0.0, 4.0), (0.0, -1.0, 0.0))


@pytest.mark.parametrize("key", WALL_KEYS)
def test_wall_place_in_wall_cuts_closed_solid(key):
    prj, bid = _block(12.0, 8.0, 9.0)
    d = ds.design(key)
    z_click = 1.5 if ds.stands_on_floor(d) else 4.5
    b, g_obj, model = ds.place_in_wall(prj, key, bid, (6.0, 0.0, z_click), (0.0, -1.0, 0.0))
    assert g_obj is not None and len(model.parts) >= 1
    assert b.solid.is_closed(), key
    assert len(ds.openings_on(prj, bid)) == 1, key


def test_all_96_tiles_render_fast_and_visible(qapp):
    from postterra_sketchmapper.ui.designs_panel import ICON, _draw_design

    for key in ALL_KEYS:
        t0 = time.thread_time()  # its own work: a busy PC does not count
        img = _draw_design(key, ICON, 2.0)
        elapsed = time.thread_time() - t0
        assert elapsed < 1.0, (key, f"tile render took {elapsed:.2f}s")
        alpha = np.array([
            img.pixelColor(x, y).alpha()
            for x in range(0, img.width(), 4)
            for y in range(0, img.height(), 4)
        ])
        coverage = float((alpha > 0).mean())
        assert coverage > 0.08, (key, f"alpha coverage {coverage:.3f}")
