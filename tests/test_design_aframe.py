"""Tests for the A-Frame Cabin & Galvanized Steel C-Purlin Framing design library (design_aframe.py):
registration, closed outward-facing manifold meshes, positive signed volume per component, bounding boxes matching
parameters (default, custom, and extremes), thin-walled C-purlin and hollow steel profiles, real textures
(standing-seam metal and galvanized steel), placement onto a Project, and offscreen tile scene rendering."""
from collections import Counter
import time

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from postterra_sketchmapper import design_aframe as af
from postterra_sketchmapper import design_materials as dm
from postterra_sketchmapper import design_sarawak as sw
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project

KEYS = (
    "aframe_frame",
    "aframe_cabin",
    "aframe_truss",
    "steel_cpurlin",
    "steel_hollow",
    "pier_deck_grid",
)


def _weld(V, F):
    uniq, inv = np.unique(np.round(np.asarray(V, float), 6), axis=0, return_inverse=True)
    F = inv.ravel()[np.asarray(F, np.int64)]
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return uniq, F[keep]


def _check_closed_outward(parts, label=""):
    assert parts, f"{label}: no parts built"
    total_vol = 0.0
    for p in parts:
        V, F = _weld(p.vertices, p.faces)
        assert len(V) > 0 and len(F) > 0, f"{label} {p.name}: empty mesh"
        assert np.isfinite(V).all(), f"{label} {p.name}: non-finite vertices"
        edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
        assert all(edges[(b, a)] == k for (a, b), k in edges.items()), f"{label} {p.name}: open or turned edges"
        n = len(V)
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
        k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        t = V[F]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
        comp_vols = np.bincount(lab[F[:, 0]], weights=vol, minlength=k)
        assert (comp_vols > 0).all(), f"{label} {p.name}: inward-facing or zero-volume component"
        total_vol += float(comp_vols.sum())
    return total_vol


def _bounds(parts):
    V = np.vstack([np.asarray(p.vertices, float) for p in parts])
    return V.min(axis=0), V.max(axis=0)


def _part_words(key, parts):
    name = ds.design(key).name
    return {ds.part_word(name, p) for p in parts}


# ------------------------------------------------------------------ registration & catalogue
def test_all_six_aframe_designs_are_registered():
    assert af.KIND == "A-Frame & Framing"
    assert af.KIND in ds.CATEGORIES
    assert "design_aframe.py" in sw.FILES
    assert tuple(d.key for d in af.DESIGNS) == KEYS
    cat_keys = [d.key for d in ds.in_category(af.KIND)]
    assert cat_keys == list(KEYS)
    for k in KEYS:
        d = ds.BY_KEY[k]
        assert d.category == af.KIND
        assert d.place == "ground"
        assert k in ds.BUILDERS
        assert d.name and d.tip
        for p in d.params:
            assert p.lo <= p.default <= p.hi


# ------------------------------------------------------------------ closed outward meshes & extremes
@pytest.mark.parametrize("key", KEYS)
def test_each_design_builds_closed_outward_mesh_at_default_and_extremes(key):
    d = ds.design(key)
    t0 = time.perf_counter()
    parts = ds.build(key)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"{key} took {elapsed:.2f}s"

    vol = _check_closed_outward(parts, key)
    assert vol > 0.0

    # Unique, explicit part names (no generic "part N" fallback)
    names = [p.name for p in parts]
    assert len(set(names)) == len(names)
    assert not any(" part " in n for n in names)

    lo, hi = _bounds(parts)
    assert lo[2] >= -1e-6, f"{key} dips below ground: {lo[2]}"
    assert np.isfinite(lo).all() and np.isfinite(hi).all()

    # Verify parameter extremes (all low, all high, and individual high values)
    low = {p.key: p.lo for p in d.params}
    high = {p.key: p.hi for p in d.params}
    for label, vals in (("low", low), ("high", high)):
        ext_parts = ds.build(key, vals)
        ext_vol = _check_closed_outward(ext_parts, f"{key}:{label}")
        assert ext_vol > 0.0
        elo, _ehi = _bounds(ext_parts)
        assert elo[2] >= -1e-6


def test_tricky_cross_extreme_parameter_combinations():
    # Low peak height + tall piers on both cabin stages
    for key in ("aframe_frame", "aframe_cabin"):
        vals = {"width": 3.0, "length": 3.0, "peak_height": 3.5, "deck_depth": 0.0, "pier_height": 1.5}
        parts = ds.build(key, vals)
        assert _check_closed_outward(parts, f"{key}:compact") > 0.0
        lo, hi = _bounds(parts)
        assert lo[2] >= -1e-6 and hi[2] >= 3.5 - 1e-4

    # Low peak height + high requested collar height on truss
    parts = ds.build("aframe_truss", {"width": 2.4, "peak_height": 2.5, "collar_height": 6.0, "member_depth": 0.25})
    assert _check_closed_outward(parts, "aframe_truss:clamped_collar") > 0.0

    # Thick wall on small C-purlin
    parts = ds.build("steel_cpurlin", {"length": 1.0, "depth": 0.05, "width": 0.03, "thick": 0.01})
    assert _check_closed_outward(parts, "steel_cpurlin:thick_small") > 0.0


# ------------------------------------------------------------------ bounding boxes & structural accuracy
def test_aframe_frame_geometry_and_parameters():
    parts = ds.build("aframe_frame")
    words = _part_words("aframe_frame", parts)
    assert {"piers", "sill beams", "floor joists", "decking", "rafters", "collar ties", "ridge beam", "purlins"} <= words

    lo, hi = _bounds(parts)
    assert hi[0] - lo[0] == pytest.approx(6.3, abs=0.12)
    assert lo[1] == pytest.approx(0.0, abs=1e-6)
    assert hi[1] == pytest.approx(6.3 + 2.6, abs=0.05)
    assert lo[2] == pytest.approx(0.0, abs=1e-6)
    assert hi[2] == pytest.approx(7.4, abs=0.05)

    # Custom dimensions & spacing
    custom = ds.build("aframe_frame", {"width": 8.0, "length": 10.0, "peak_height": 9.0, "deck_depth": 0.0,
                                       "spacing": 1.2, "pier_height": 0.8})
    clo, chi = _bounds(custom)
    assert chi[0] - clo[0] == pytest.approx(8.0, abs=0.12)
    assert chi[1] - clo[1] == pytest.approx(10.0, abs=0.05)
    assert chi[2] == pytest.approx(9.0, abs=0.05)

    # Tighter spacing adds more rafters and joists
    dense = ds.build("aframe_frame", {"spacing": 0.45})
    sparse = ds.build("aframe_frame", {"spacing": 1.2})
    dense_tris = sum(len(p.faces) for p in dense)
    sparse_tris = sum(len(p.faces) for p in sparse)
    assert dense_tris > sparse_tris


def test_aframe_cabin_geometry_and_parameters():
    parts = ds.build("aframe_cabin")
    words = _part_words("aframe_cabin", parts)
    assert {"piers", "decking", "standing seam roof", "standing seams", "ridge cap",
            "gable trim", "glazing", "window frames", "door frames", "hardware"} <= words

    lo, hi = _bounds(parts)
    assert hi[0] - lo[0] == pytest.approx(6.3, abs=0.12)
    assert lo[1] == pytest.approx(0.0, abs=1e-6)
    assert hi[1] == pytest.approx(6.3 + 2.6 + 0.20, abs=0.05)
    assert lo[2] == pytest.approx(0.0, abs=1e-6)
    assert hi[2] == pytest.approx(7.4 + 0.048, abs=0.05)

    # Verify matte black standing-seam metal and glass colors are present
    colours = {p.color for p in parts}
    assert sw.MATTE_BLACK in colours
    assert ds.GLASS in colours
    assert sw.TIMBER_LIGHT in colours

    # Custom size
    custom = ds.build("aframe_cabin", {"width": 5.0, "length": 8.0, "peak_height": 6.2, "deck_depth": 1.5})
    clo, chi = _bounds(custom)
    assert chi[0] - clo[0] == pytest.approx(5.0, abs=0.12)
    assert chi[1] - clo[1] == pytest.approx(8.0 + 1.5 + 0.20, abs=0.05)
    assert chi[2] == pytest.approx(6.2 + 0.048, abs=0.05)


def test_aframe_truss_geometry_and_parameters():
    parts = ds.build("aframe_truss")
    words = _part_words("aframe_truss", parts)
    assert {"bottom chord", "rafters", "collar tie", "gusset plates"} <= words
    lo, hi = _bounds(parts)
    assert hi[0] - lo[0] == pytest.approx(6.3, abs=1e-4)
    assert lo[2] == pytest.approx(0.0, abs=1e-6)
    assert hi[2] == pytest.approx(7.4, abs=1e-4)

    custom = ds.build("aframe_truss", {"width": 9.0, "peak_height": 5.5, "collar_height": 2.4, "member_depth": 0.16})
    clo, chi = _bounds(custom)
    assert chi[0] - clo[0] == pytest.approx(9.0, abs=1e-4)
    assert chi[2] == pytest.approx(5.5, abs=1e-4)


def test_steel_cpurlin_is_true_lipped_c_channel():
    L, D, W, t = 6.0, 0.10, 0.05, 0.003
    parts = ds.build("steel_cpurlin", {"length": L, "depth": D, "width": W, "thick": t})
    assert len(parts) == 1 and parts[0].color == sw.GALV_STEEL
    lo, hi = _bounds(parts)
    assert hi[0] - lo[0] == pytest.approx(W, abs=0.004)  # includes subtle web rib
    assert hi[1] - lo[1] == pytest.approx(L, abs=1e-6)
    assert lo[2] == pytest.approx(0.0, abs=1e-6)
    assert hi[2] == pytest.approx(D, abs=1e-6)

    # Thin-walled volume is far smaller than a solid W*D*L block
    vol = _check_closed_outward(parts, "steel_cpurlin")
    solid_vol = W * D * L
    assert 0.05 * solid_vol < vol < 0.35 * solid_vol


def test_steel_hollow_is_true_hollow_rhs():
    L, D, W = 6.0, 0.075, 0.038
    parts = ds.build("steel_hollow", {"length": L, "depth": D, "width": W})
    assert len(parts) == 1 and parts[0].color == sw.GALV_STEEL
    lo, hi = _bounds(parts)
    assert hi[0] - lo[0] == pytest.approx(W, abs=1e-6)
    assert hi[1] - lo[1] == pytest.approx(L, abs=1e-6)
    assert lo[2] == pytest.approx(0.0, abs=1e-6)
    assert hi[2] == pytest.approx(D, abs=1e-6)

    t = 0.003
    expected_vol = (W * D - (W - 2 * t) * (D - 2 * t)) * L
    vol = _check_closed_outward(parts, "steel_hollow")
    assert vol == pytest.approx(expected_vol, rel=0.02)


def test_pier_deck_grid_geometry_and_spacing():
    parts = ds.build("pier_deck_grid")
    words = _part_words("pier_deck_grid", parts)
    assert {"piers", "base plates", "C-purlin bearers", "steel joists"} <= words
    lo, hi = _bounds(parts)
    assert hi[0] - lo[0] == pytest.approx(6.0, abs=0.05)
    assert hi[1] - lo[1] == pytest.approx(6.0, abs=0.05)
    assert lo[2] == pytest.approx(0.0, abs=1e-6)
    assert hi[2] == pytest.approx(0.45 + 0.012 + 0.10 + 0.075, abs=0.005)

    dense = ds.build("pier_deck_grid", {"spacing": 0.45})
    sparse = ds.build("pier_deck_grid", {"spacing": 1.2})
    assert sum(len(p.faces) for p in dense) > sum(len(p.faces) for p in sparse)


# ------------------------------------------------------------------ real textures & materials
@pytest.mark.parametrize("role", ("standing_seam", "galvanized"))
def test_new_metal_material_patterns_tile_and_have_detail(role):
    p = dm.pattern(role)
    assert p.ndim == 3 and p.shape[0] == p.shape[1] >= 512 and p.shape[2] in (1, 3)
    assert np.isfinite(p).all() and 0.75 < float(p.mean()) < 1.25
    assert float(p.std()) > 0.03
    assert role in dm.NAMES and role in dm.TILE
    for axis in (0, 1):
        inside = np.abs(np.diff(p, axis=axis)).mean(axis=tuple(a for a in range(p.ndim) if a != axis))
        seam = np.abs(np.take(p, 0, axis=axis) - np.take(p, -1, axis=axis)).mean()
        assert seam <= 1.05 * inside.max() + 0.02, (role, axis)


@pytest.mark.parametrize("key", KEYS)
def test_real_textures_apply_to_all_aframe_designs(key):
    parts = ds.build(key)
    tex = dm.textured(parts)
    assert len(tex) == len(parts)
    assert all(p.image is not None and p.uv is not None for p in tex)


# ------------------------------------------------------------------ project placement & offscreen rendering
@pytest.mark.parametrize("key", KEYS)
def test_place_on_ground_onto_project_and_undo(key):
    prj = Project()
    prj.new_scene()
    n_undo = len(prj._undo)
    g, m = ds.place_model(prj, key, (10.0, 5.0, 0.0))
    assert len(prj._undo) == n_undo + 1
    assert m.source == f"design:{key}"
    assert np.allclose(g.matrix[:3, 3], (10.0, 5.0, 0.0))
    assert any(p.image is not None for p in m.parts)
    assert prj.undo() and not prj.models


@pytest.mark.parametrize("key", KEYS)
def test_offscreen_scene_and_tile_render(qapp, key):
    from postterra_sketchmapper.ui import designs_panel as dp

    tris, cols = dp._scene(key)
    assert len(tris) > 0 and tris.shape[1:] == (3, 3)
    assert cols.shape == (len(tris), 3)
    assert np.isfinite(tris).all()
    img = dp.mesh_image(tris, cols, size=64, dpr=2.0)
    assert not img.isNull() and img.width() == 128 and img.height() == 128
    # Confirm non-blank rendered pixels (alpha channel > 0)
    buf = img.constBits()
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(img.height(), img.width(), 4)
    assert int((arr[:, :, 3] > 0).sum()) > 100
