"""The number-crunching parts of finding outlines, in Rust when it is built, otherwise in NumPy.

The Rust module (rust/, built into postterra_sketchmapper/_core.pyd by ``python tools/build_rust.py``) and the NumPy
code below give the same answers; Rust is just faster on big scans (gridding millions of points, and the "flat
surfaces" test that drops trees, which it runs on every CPU core). Set POSTTERRA_NO_RUST=1 to use NumPy anyway.
"""
from __future__ import annotations

import os

import numpy as np

try:
    if os.environ.get("POSTTERRA_NO_RUST"):
        raise ImportError("switched off with POSTTERRA_NO_RUST")
    from . import _core
except ImportError:
    _core = None


def available() -> bool:
    """True when the Rust speed-ups are in use."""
    return _core is not None


def _xy(xy) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(xy, dtype=np.float64)[:, :2])


# ---------------------------------------------------------------------------------------------- grids
def grid_index(xy, origin, cell, shape) -> np.ndarray:
    """(N, 2) int64 grid cell of every point: floor((p - origin) / cell), kept inside the grid."""
    xy = _xy(xy)
    nx, ny = int(shape[0]), int(shape[1])
    if _core is not None:
        return _core.grid_index(xy, float(origin[0]), float(origin[1]), float(cell), nx, ny)
    idx = np.floor((xy - np.asarray(origin, float)) / float(cell)).astype(np.int64)
    idx[:, 0] = np.clip(idx[:, 0], 0, nx - 1)
    idx[:, 1] = np.clip(idx[:, 1], 0, ny - 1)
    return idx


def grid_min(xy, z, origin, cell, shape) -> np.ndarray:
    """Lowest z per grid cell; +inf where a cell has no points."""
    return _reduce(xy, z, origin, cell, shape, lowest=True)


def grid_max(xy, z, origin, cell, shape) -> np.ndarray:
    """Highest z per grid cell; -inf where a cell has no points."""
    return _reduce(xy, z, origin, cell, shape, lowest=False)


def _reduce(xy, z, origin, cell, shape, lowest: bool) -> np.ndarray:
    """Reduce points into a grid, in parallel when the Rust extension is available."""
    xy = _xy(xy)
    z = np.ascontiguousarray(np.asarray(z, dtype=np.float64))
    nx, ny = int(shape[0]), int(shape[1])
    if _core is not None:
        fn = _core.grid_min if lowest else _core.grid_max
        return fn(xy, z, float(origin[0]), float(origin[1]), float(cell), nx, ny)
    idx = grid_index(xy, origin, cell, shape)
    out = np.full((nx, ny), np.inf if lowest else -np.inf)
    (np.minimum if lowest else np.maximum).at(out, (idx[:, 0], idx[:, 1]), z)
    return out


# ---------------------------------------------------------------------------------------------- roughness
def surface_variation(points, neighbours) -> np.ndarray:
    """Smallest eigenvalue / sum of eigenvalues of each sample's neighbourhood covariance: about 0 on flat roofs
    and walls, up to 1/3 in tree crowns. *neighbours* is (samples, k) indices into *points*."""
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64)[:, :3])
    nb = np.ascontiguousarray(np.asarray(neighbours, dtype=np.int64))
    if nb.ndim == 1:
        nb = nb[:, None]
    if _core is not None:
        return _core.surface_variation(pts, nb)
    k = nb.shape[1]
    sets = pts[nb]
    sets = sets - sets.mean(axis=1, keepdims=True)
    cov = np.einsum("ski,skj->sij", sets, sets) / k
    ev = np.linalg.eigvalsh(cov)
    return np.maximum(ev[:, 0], 0.0) / np.maximum(ev.sum(axis=1), 1e-12)
