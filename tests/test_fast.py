"""The Rust speed-ups (postterra_sketchmapper/_core) give the same answers as the NumPy code they replace."""
import os
import subprocess
import sys

import numpy as np
import pytest

from postterra_sketchmapper import fast

rust = pytest.mark.skipif(not fast.available(), reason="the Rust module is not built (python tools/build_rust.py)")


def numpy_only(monkeypatch):
    monkeypatch.setattr(fast, "_core", None)


@pytest.fixture
def cloud():
    rng = np.random.default_rng(7)
    xy = rng.uniform(-50, 150, size=(200_000, 2))
    z = rng.normal(10, 3, size=len(xy))
    return xy, z


GRID = dict(origin=(-55.0, -55.0), cell=0.5, shape=(410, 410))


@rust
def test_grid_index_matches_numpy(cloud, monkeypatch):
    xy, _ = cloud
    xy = np.vstack([xy, [[-1e6, -1e6], [1e6, 1e6]]])  # far outside: held at the grid's edge
    a = fast.grid_index(xy, **GRID)
    numpy_only(monkeypatch)
    assert np.array_equal(a, fast.grid_index(xy, **GRID))
    assert a.min() == 0 and a.max() == 409


@rust
@pytest.mark.parametrize("which", ["grid_min", "grid_max"])
def test_grid_min_and_max_match_numpy(cloud, monkeypatch, which):
    xy, z = cloud
    a = getattr(fast, which)(xy, z, **GRID)
    numpy_only(monkeypatch)
    b = getattr(fast, which)(xy, z, **GRID)
    assert np.array_equal(a, b)  # same values, and the same +-inf in empty cells


@rust
def test_surface_variation_matches_numpy(monkeypatch):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(3)
    roof = np.column_stack([rng.uniform(0, 10, 3000), rng.uniform(0, 10, 3000), np.full(3000, 8.0)])
    tree_crown = rng.normal((20, 5, 6), 2.0, size=(3000, 3))
    pts = np.vstack([roof, tree_crown])
    _, nb = cKDTree(pts).query(pts[::7], k=12)
    a = fast.surface_variation(pts, nb)
    numpy_only(monkeypatch)
    b = fast.surface_variation(pts, nb)
    assert np.allclose(a, b, atol=1e-9)
    flat, leafy = a[: len(roof[::7])], a[len(roof[::7]):]
    assert flat.max() < 1e-6 and np.median(leafy) > 0.1  # flat roofs ~0, tree crowns well above


@rust
def test_bad_input_is_a_clear_error():
    with pytest.raises(ValueError, match="cell size"):
        fast.grid_min(np.zeros((3, 2)), np.zeros(3), (0, 0), 0.0, (4, 4))
    with pytest.raises(ValueError, match="neighbour index"):
        fast.surface_variation(np.zeros((5, 3)), np.array([[0, 9]]))


def test_outlines_are_the_same_with_and_without_rust():
    """The whole outline search, once with the Rust module and once with NumPy only (a separate Python)."""
    code = ("import json; from postterra_sketchmapper import demo_data; "
            "from postterra_sketchmapper.loaders import PointCloud; "
            "from postterra_sketchmapper.outlines import outlines_from_points; "
            "pts, *_ = demo_data.make_point_cloud(demo_data.demo_footprints(), trees=demo_data.DEMO_TREES); "
            "b = outlines_from_points(PointCloud(points=pts)); "
            "print(json.dumps(sorted([round(x.polygon.area, 6), round(x.roof_z, 6)] for x in b)))")
    runs = []
    for no_rust in ("", "1"):
        env = dict(os.environ, POSTTERRA_NO_RUST=no_rust)
        env.pop("POSTTERRA_NO_RUST") if not no_rust else None
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=os.getcwd())
        assert r.returncode == 0, r.stderr
        runs.append(r.stdout.strip())
    assert runs[0] == runs[1] and runs[0].count("[") == 4  # 3 buildings, same areas and heights
