"""Tests for all 98 Mosque & Malay design pieces across design_sw_malay1..5."""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon

from postterra_sketchmapper import design_church as dc
from postterra_sketchmapper import design_sw_malay1 as m1
from postterra_sketchmapper import design_sw_malay2 as m2
from postterra_sketchmapper import design_sw_malay3 as m3
from postterra_sketchmapper import design_sw_malay4 as m4
from postterra_sketchmapper import design_sw_malay5 as m5
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project

MODULES = (m1, m2, m3, m4, m5)
ALL_DESIGNS = tuple(d for mod in MODULES for d in mod.DESIGNS)
ALL_KEYS = tuple(d.key for d in ALL_DESIGNS)
PLANNED_KEYS = {
    "fascia_carved", "panel_kerawang", "verandah_valance", "window_louvre_shutter", "house_malay",
    "dome_onion", "minaret", "roof_tiered", "finial_crescent",
}


def _weld(V, F):
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    return uniq, inv.ravel()[F]


def _closed_and_outwards(key: str, parts):
    assert len(parts) >= 2, (key, "expected multi-part geometry")
    for p in parts:
        V, F = _weld(np.asarray(p.vertices, float), np.asarray(p.faces, np.int64))
        assert len(V) and len(F), (key, p.name, "empty mesh")
        assert np.isfinite(V).all(), (key, p.name, "non-finite vertices")
        edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
        word = ds.part_word(ds.design(key).name, p)
        assert all(edges[(b, a)] == k for (a, b), k in edges.items()), (key, word, "open or turned edges")
        n = len(V)
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
        k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        t = V[F]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
        assert (np.bincount(lab[F[:, 0]], weights=vol, minlength=k) > 0).all(), (key, word, "inward-facing component")


def _ends(key: str):
    d = ds.design(key)
    return {p.key: p.lo for p in d.params}, {p.key: p.hi for p in d.params}


def _block(w=12.0, d=8.0, h=9.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), h)
    return prj, b.id


def test_catalogue_count_keys_category_and_metadata():
    from postterra_sketchmapper.ui.designs_panel import tile_text

    assert len(ALL_DESIGNS) == 98
    assert len(set(ALL_KEYS)) == 98
    assert PLANNED_KEYS <= set(ALL_KEYS)
    for key in ALL_KEYS:
        if key not in PLANNED_KEYS:
            assert key.startswith("ml_"), key
        d = ds.design(key)
        assert d.category == "Mosque & Malay", key
        assert key in ds.BUILDERS, key
        assert 2 <= len(d.params) <= 6, (key, len(d.params))
        for p in d.params:
            assert p.lo <= p.default <= p.hi, (key, p.key)
            if p.step == 1 and p.unit == "":
                assert p.decimals == 0, (key, p.key)
        # Caption wraps cleanly with EVERY line <= 14 chars
        lines = tile_text(d.name).split("\n")
        assert all(len(s) <= 14 for s in lines), (key, d.name, lines)
        # Plain single-sentence tooltip
        assert d.tip.endswith(".") and len(d.tip) > 30 and ". " not in d.tip, (key, d.tip)

    assert "finial_crescent" in dc.ON_RIDGE
    assert {"ml_perabung_ridge", "ml_sulur_bayung", "ml_alem_finial", "ml_mustaka_finial"} <= dc.ON_RIDGE


@pytest.mark.parametrize("key", ALL_KEYS)
def test_mesh_closed_manifold_parts_and_bounds(key: str):
    d = ds.design(key)
    lo, hi = _ends(key)
    for label, vals in (("default", None), ("lo", lo), ("hi", hi)):
        parts = ds.build(key, vals)
        _closed_and_outwards(key, parts)
        if label == "default":
            names = [ds.part_word(d.name, p) for p in parts]
            assert all(n and not n.startswith("part ") and not n[-1].isdigit() for n in names), (key, names)
            assert len(names) == len(set(names)), (key, names)
        V = np.vstack([p.vertices for p in parts])
        if d.place == "ground":
            assert V[:, 2].min() >= -0.06, (key, label, V[:, 2].min())
        elif d.place == "facade":
            assert V[:, 1].max() <= 1e-6, (key, label, V[:, 1].max())


@pytest.mark.parametrize("key", [d.key for d in ALL_DESIGNS if d.place == "facade"])
def test_facade_placement_on_wall(key: str):
    d = ds.design(key)
    p_by_key = {p.key: p for p in d.params}
    assert "width" in p_by_key and p_by_key["width"].default >= 0.8, key

    prj, bid = _block(12.0, 8.0, 9.0)
    grp, model = ds.place_on_wall(prj, key, bid, (6.0, 0.0, 4.0), (0.0, -1.0, 0.0))
    assert grp is not None and model is not None

    narrow, nbid = _block(0.5, 4.0, 6.0)
    with pytest.raises(ValueError):
        ds.place_on_wall(narrow, key, nbid, (0.25, 0.0, 3.0), (0.0, -1.0, 0.0))


@pytest.mark.parametrize("key", [d.key for d in ALL_DESIGNS if d.place == "wall"])
def test_wall_placement_cuts_closed_solid(key: str):
    d = ds.design(key)
    p_by_key = {p.key: p for p in d.params}
    for req in ("width", "height", "depth"):
        assert req in p_by_key, (key, req)
    assert p_by_key["width"].default <= 4.5 and p_by_key["height"].default <= 4.5, key

    prj, bid = _block(12.0, 8.0, 9.0)
    z_click = 1.0 if ds.stands_on_floor(d) else 3.5
    b, grp, model = ds.place_in_wall(prj, key, bid, (6.0, 0.0, z_click), (0.0, -1.0, 0.0))
    assert grp is not None and model is not None
    V, F, _ = b.solid.triangles()
    edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
    assert all(edges[(v1, v0)] == k for (v0, v1), k in edges.items()), (key, "cut solid not closed")


def test_all_98_tiles_render_fast_and_visible(qapp):
    from postterra_sketchmapper.ui.designs_panel import ICON, _draw_design

    for key in ALL_KEYS:
        t0 = time.thread_time()  # its own work: a busy PC does not count
        img = _draw_design(key, ICON, 2.0)
        dt = time.thread_time() - t0
        assert dt < 1.0, (key, dt)
        alpha = np.array([
            img.pixelColor(x, y).alpha()
            for x in range(0, img.width(), 4)
            for y in range(0, img.height(), 4)
        ])
        cov = float((alpha > 0).mean())
        assert cov > 0.08, (key, cov)
