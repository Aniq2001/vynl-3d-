"""Verification suite for all 32 Modern Sarawak pieces (design_sw_modern1 + design_sw_modern2):
exact count (32), unique md_* keys, Modern category, tile caption line wrapping (<= 14 chars),
one-sentence tips, valid params, unique named parts, watertight outward-facing manifold meshes
at default/lo/hi slider extremes, ground min_z, facade y <= 0 + place_on_wall, wall place_in_wall
cutting a closed solid on a 12x8x9 block, and fast tile rendering with > 8% pixel coverage."""
from collections import Counter
import time

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon, box

from postterra_sketchmapper import design_sw_modern1 as m1
from postterra_sketchmapper import design_sw_modern2 as m2
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project

ALL_DESIGNS = tuple(m1.DESIGNS) + tuple(m2.DESIGNS)
KEYS = tuple(d.key for d in ALL_DESIGNS)
GROUND_KEYS = tuple(d.key for d in ALL_DESIGNS if d.place == "ground")
FACADE_KEYS = tuple(d.key for d in ALL_DESIGNS if d.place == "facade")
WALL_KEYS = tuple(d.key for d in ALL_DESIGNS if d.place == "wall")


def _block(w=12.0, d=8.0, h=9.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), h)
    return prj, b.id


def _weld(V, F):
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return uniq, F


def _closed_and_outwards(key, parts):
    assert parts, (key, "no parts built")
    for p in parts:
        V, F = _weld(np.asarray(p.vertices, float), np.asarray(p.faces, np.int64))
        word = ds.part_word(ds.design(key).name, p)
        assert len(F) > 0, (key, word, "empty faces")
        assert np.isfinite(V).all(), (key, word, "non-finite vertices")
        edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
        assert all(edges[(b, a)] == k for (a, b), k in edges.items()), (key, word, "open or turned edges")
        n = len(V)
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
        k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        t = V[F]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
        comp_vols = np.bincount(lab[F[:, 0]], weights=vol, minlength=k)
        assert (comp_vols > 0).all(), (key, word, f"inward or zero-vol component: min={comp_vols.min()}")


def _ends(key):
    d = ds.design(key)
    return {p.key: p.lo for p in d.params}, {p.key: p.hi for p in d.params}


def test_modern_catalogue_count_keys_category_and_metadata():
    from postterra_sketchmapper.ui.designs_panel import tile_text

    assert len(m1.DESIGNS) == 16 and len(m2.DESIGNS) == 16
    assert len(ALL_DESIGNS) == 32
    assert len(set(KEYS)) == 32
    assert set(KEYS) == {d.key for d in ds.in_category("Modern")}

    for d in ALL_DESIGNS:
        assert d.key.startswith("md_"), d.key
        assert d.category == "Modern", d.key
        assert d.key in ds.BUILDERS, d.key
        # Tile caption wrapping: every line <= 14 chars
        lines = tile_text(d.name).split("\n")
        assert all(len(s) <= 14 for s in lines), (d.key, d.name, lines)
        # Tip: one plain sentence > 30 chars
        assert d.tip.endswith(".") and len(d.tip) > 30 and ". " not in d.tip, (d.key, d.tip)
        # Params: 2 to 6, lo <= default <= hi, integer counts decimals=0
        assert 2 <= len(d.params) <= 6, (d.key, len(d.params))
        for p in d.params:
            assert p.lo <= p.default <= p.hi, (d.key, p.key)
            if p.step == 1 and p.unit == "":
                assert p.decimals == 0, (d.key, p.key)

    assert len(FACADE_KEYS) == 2
    assert len(WALL_KEYS) == 1 and WALL_KEYS == ("md_makara_doorway",)
    assert ds.stands_on_floor(ds.design("md_makara_doorway"))


@pytest.mark.parametrize("key", KEYS)
def test_every_modern_piece_is_watertight_manifold_and_named(key):
    d = ds.design(key)
    t0 = time.thread_time()  # its own work: a busy PC does not count
    parts = ds.build(key)
    assert time.thread_time() - t0 < 1.5, key
    _closed_and_outwards(key, parts)

    # Unique descriptive part names (no "part N", no duplicates)
    names = [ds.part_word(d.name, p) for p in parts]
    assert all(n and not n.startswith("part ") for n in names), (key, names)
    assert len(names) == len(set(names)), (key, names)

    lo, hi = _ends(key)
    for label, vals in (("default", None), ("lo", lo), ("hi", hi)):
        ps = parts if vals is None else ds.build(key, vals)
        _closed_and_outwards(key, ps)
        V = np.vstack([p.vertices for p in ps])
        if d.place == "ground":
            assert V[:, 2].min() >= -0.06, (key, label, V[:, 2].min())
        elif d.place == "facade":
            assert V[:, 1].max() <= 1e-6, (key, label, V[:, 1].max())


@pytest.mark.parametrize("key", FACADE_KEYS)
def test_modern_facade_pieces_hang_on_wall_and_refuse_narrow_wall(key):
    d = ds.design(key)
    vals = d.values()
    assert "width" in vals and vals["width"] >= 0.8

    prj, bid = _block()
    g_inst, model = ds.place_on_wall(prj, key, bid, (6.0, 0.0, 3.0), (0.0, -1.0, 0.0))
    assert model.source == f"design:{key}"
    V = np.vstack([p.vertices for p in model.parts]) @ model.matrix[:3, :3].T + model.matrix[:3, 3]
    assert V[:, 1].max() <= 1e-6, (key, V[:, 1].max())

    narrow = prj.add_building(box(30.0, 0.0, 30.5, 3.0), 6.0)
    with pytest.raises(ValueError, match="no room"):
        ds.place_on_wall(prj, key, narrow.id, (30.25, 0.0, 3.0), (0.0, -1.0, 0.0))


@pytest.mark.parametrize("key", WALL_KEYS)
def test_modern_wall_pieces_cut_cleanly_into_12x8x9_building(key):
    d = ds.design(key)
    v = d.values()
    assert {"width", "height", "depth"} <= set(v)
    assert v["width"] <= 4.5 and v["height"] <= 4.5

    prj, bid = _block(12.0, 8.0, 9.0)
    b, g_inst, model = ds.place_in_wall(prj, key, bid, (6.0, 0.0, 1.6), (0.0, -1.0, 0.0))
    s = b.solid
    hole = Polygon(ds.opening_outline(key, v["width"], v["height"])).area
    assert s.is_closed() and s.volume() == pytest.approx(12.0 * 8.0 * 9.0 - hole * v["depth"], abs=1e-3)
    assert model.source == f"design:{key}"
    assert g_inst.matrix[2, 3] == pytest.approx(ds.THRESHOLD)


@pytest.mark.parametrize("key", KEYS)
def test_modern_tile_rendering_speed_and_coverage(qapp, key):
    from postterra_sketchmapper.ui.designs_panel import ICON, _draw_design

    t0 = time.thread_time()  # its own work: a busy PC does not count
    pm = _draw_design(key, ICON, 2.0)
    dt = time.thread_time() - t0
    assert dt < 2.0, (key, f"slow tile render: {dt:.3f}s")  # the slowest takes 0.9 s, more on a busy PC
    img = pm
    assert not img.isNull(), key
    alpha = np.array([img.pixelColor(x, y).alpha()
                      for x in range(0, img.width(), 4)
                      for y in range(0, img.height(), 4)])
    cov = float((alpha > 0).mean())
    assert cov > 0.08, (key, f"low tile coverage: {cov:.4f}")
