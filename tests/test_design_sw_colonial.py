"""All 41 Colonial pieces (design_sw_colonial1.py & design_sw_colonial2.py):
exact count, metadata, captions, tips, params, named parts, watertight outward-facing manifold
meshes at default/lo/hi sliders, facade wall-hanging & narrow-wall rejection, wall opening cuts,
and fast high-fill tile previews."""
from collections import Counter
import time

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon, box

from postterra_sketchmapper import design_sw_colonial1 as c1
from postterra_sketchmapper import design_sw_colonial2 as c2
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project

KEYS_1 = tuple(d.key for d in c1.DESIGNS)
KEYS_2 = tuple(d.key for d in c2.DESIGNS)
ALL_KEYS = KEYS_1 + KEYS_2
FACADE_KEYS = tuple(k for k in ALL_KEYS if ds.design(k).place == "facade")
WALL_KEYS = tuple(k for k in ALL_KEYS if ds.design(k).place == "wall")
GROUND_KEYS = tuple(k for k in ALL_KEYS if ds.design(k).place == "ground")


def _block(w=12.0, d=8.0, h=9.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), h)
    return prj, b.id


def _weld(V, F):
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return uniq, F[keep]


def _check_closed_outward(key, parts):
    assert parts, f"{key}: no parts built"
    for p in parts:
        V, F = _weld(np.asarray(p.vertices, float), np.asarray(p.faces, np.int64))
        assert len(V) and len(F), f"{key} {p.name}: empty mesh"
        assert np.isfinite(V).all(), f"{key} {p.name}: non-finite vertex"
        edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
        assert all(edges[(b, a)] == k for (a, b), k in edges.items()), f"{key} {p.name}: open or inverted edges"
        n = len(V)
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
        k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        t = V[F]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
        assert (np.bincount(lab[F[:, 0]], weights=vol, minlength=k) > 0).all(), f"{key} {p.name}: inward component"


def test_colonial_catalogue_count_keys_and_metadata():
    from postterra_sketchmapper.ui.designs_panel import tile_text

    assert len(KEYS_1) == 20
    assert len(KEYS_2) == 21
    assert len(ALL_KEYS) == 41
    assert len(set(ALL_KEYS)) == 41
    assert {"battlement", "clock_tower", "bracket_timber"} <= set(KEYS_2)
    for k in ALL_KEYS:
        d = ds.design(k)
        assert d.category == "Colonial", k
        assert d.place in ("ground", "facade", "wall"), (k, d.place)
        assert k in ds.BUILDERS, k
        # caption wraps cleanly <= 14 chars per line
        lines = tile_text(d.name).split("\n")
        assert max(len(s) for s in lines) <= 14, (k, d.name, lines)
        # tip is one plain sentence > 30 chars
        assert d.tip.endswith(".") and len(d.tip) > 30 and ". " not in d.tip, (k, d.tip)
        # 2 to 6 params with valid ranges & integer decimals
        assert 2 <= len(d.params) <= 6, (k, len(d.params))
        for p in d.params:
            assert p.lo <= p.default <= p.hi, (k, p.key)
            if p.step == 1 and p.unit == "":
                assert p.decimals == 0, (k, p.key)
        if d.place == "facade":
            assert "width" in d.values() and d.values()["width"] >= 0.8, (k, d.values())
        if d.place == "wall":
            vals = d.values()
            assert {"width", "height", "depth"} <= set(vals), (k, vals)
            assert vals["width"] <= 4.5 and vals["height"] <= 4.5, (k, vals)
    assert ds.stands_on_floor(ds.design("co_fort_gateway"))


@pytest.mark.parametrize("key", ALL_KEYS)
def test_colonial_mesh_manifold_named_and_bounds(key):
    d = ds.design(key)
    lo_vals = {p.key: p.lo for p in d.params}
    hi_vals = {p.key: p.hi for p in d.params}
    for label, vals in (("default", None), ("lo", lo_vals), ("hi", hi_vals)):
        parts = ds.build(key, vals)
        _check_closed_outward(f"{key}[{label}]", parts)
        names = [ds.part_word(d.name, p) for p in parts]
        assert all(n and not n.startswith("part ") for n in names), (key, label, names)
        assert len(names) == len(set(names)), (key, label, names)
        V = np.vstack([p.vertices for p in parts])
        if d.place == "facade":
            assert V[:, 1].max() <= 1e-6, (key, label, V[:, 1].max())
        else:
            assert V[:, 2].min() >= -0.06, (key, label, V[:, 2].min())


@pytest.mark.parametrize("key", FACADE_KEYS)
def test_colonial_facade_places_on_wall_and_rejects_narrow(key):
    prj, bid = _block()
    g, m = ds.place_on_wall(prj, key, bid, (6.0, 0.0, 4.0), (0.0, -1.0, 0.0))
    assert m.source == f"design:{key}" and prj.building(bid).solid is None
    V = np.vstack([p.vertices for p in m.parts]) @ m.matrix[:3, :3].T + m.matrix[:3, 3]
    assert V[:, 1].max() <= 1e-6, (key, V[:, 1].max())
    w = ds.design(key).values()["width"]
    g2, _m2 = ds.place_on_wall(prj, key, bid, (11.95, 0.0, 4.0), (0.0, -1.0, 0.0))
    assert g2.matrix[0, 3] + w / 2 <= 12.0 + 1e-6 and g2.definition == g.definition
    narrow = prj.add_building(box(30, 0, 30.5, 3), 6.0)
    with pytest.raises(ValueError, match="no room"):
        ds.place_on_wall(prj, key, narrow.id, (30.25, 0.0, 4.0), (0.0, -1.0, 0.0))


@pytest.mark.parametrize("key", WALL_KEYS)
def test_colonial_wall_cuts_clean_opening(key):
    prj, bid = _block()
    b, _g, m = ds.place_in_wall(prj, key, bid, (6.0, 0.0, 2.2), (0.0, -1.0, 0.0))
    v = ds.design(key).values()
    s = b.solid
    hole = Polygon(ds.opening_outline(key, v["width"], v["height"])).area
    assert s.is_closed(), key
    assert s.volume() == pytest.approx(12.0 * 8.0 * 9.0 - hole * v["depth"], abs=1e-3), key
    assert m.source == f"design:{key}"


def test_colonial_tile_pixmaps_render_fast_and_full(qapp):
    from postterra_sketchmapper.ui.designs_panel import ICON, design_pixmap

    for key in ALL_KEYS:
        t0 = time.perf_counter()
        pm = design_pixmap(key)
        dt = time.perf_counter() - t0
        assert dt < 1.5, (key, f"{dt:.2f}s")
        img = pm.toImage()
        assert pm.width() == ICON * 2 and not img.isNull(), key
        alpha = np.array([img.pixelColor(x, y).alpha()
                          for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        fill = float((alpha > 0).mean())
        assert fill > 0.08, (key, f"alpha fill {fill:.3f} <= 0.08")
