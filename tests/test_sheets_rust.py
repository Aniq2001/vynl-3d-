"""The Rust twin of the hidden-line engine (rust/src/draft/, ``_core.hidden_spans``) draws what the NumPy engine draws.

The core under test is ``POSTTERRA_TEST_CORE`` (the path of a freshly built ``_core.pyd``) when set, else this copy's
own ``_core`` when it has ``hidden_spans``; without either the Rust tests skip. It reaches ``linework`` through
``linework._rust_fn``, the same door the app uses.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import time
import types

import numpy as np
import pytest

from postterra_sketchmapper import fast
from postterra_sketchmapper.sheets import linework
from postterra_sketchmapper.sheets.linework import Projection, hidden_spans, spans_numpy
from postterra_sketchmapper.sheets.scene import default_cut_height, gather
from sheets_fixtures import (box_mesh, design_box, design_courtyard, design_gable, design_l_shape,
                             design_two_buildings, design_wall_with_windows, design_with_door, stpeter_or_skip)

TOL_MM = 0.1   # per edge, the seen length and the hidden length on the paper agree this closely
_LOADED: dict = {}


def _core_or_skip():
    path = os.environ.get("POSTTERRA_TEST_CORE")
    if path:
        if path not in _LOADED:
            loader = importlib.machinery.ExtensionFileLoader("_core", path)
            spec = importlib.util.spec_from_file_location("_core", path, loader=loader)
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            _LOADED[path] = mod
        core = _LOADED[path]
        assert hasattr(core, "hidden_spans"), f"{path} has no hidden_spans"
        return core
    if getattr(fast._core, "hidden_spans", None) is not None:
        return fast._core
    pytest.skip("this copy's _core has no hidden_spans (run python tools/build_rust.py, or set POSTTERRA_TEST_CORE)")


def _use_rust(monkeypatch, core, cover=True):
    """Route linework's Rust path to *core* (with the cover grid on or off: the answer must not change)."""
    def fn(*args, **kw):
        kw["cover"] = cover
        return core.hidden_spans(*args, **kw)

    monkeypatch.delenv("POSTTERRA_NO_RUST", raising=False)
    monkeypatch.setattr(linework, "_rust_fn", lambda: fn)


def _edges(es) -> np.ndarray:
    return np.stack([es.a, es.b], axis=1) if len(es) else np.zeros((0, 2, 3))


def _frame(proj, tris, E, pad=10.0) -> tuple:
    v = proj.to_view(np.concatenate([tris.reshape(-1, 3), E.reshape(-1, 3)]))
    lo, hi = v.min(0) - pad, v.max(0) + pad
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def _views(scene, scale=50):
    """The plan cut at the default height and the four elevations, as (name, projection, clip)."""
    lo, hi = scene.bounds()
    mid = (lo + hi) / 2
    z = default_cut_height(scene)
    yield "plan", Projection.plan((mid[0], mid[1], z), scale), ((0.0, 0.0, z), (0.0, 0.0, -1.0))
    for name, look in (("north", (0, -1)), ("south", (0, 1)), ("east", (-1, 0)), ("west", (1, 0))):
        yield name, Projection.side((mid[0], mid[1], scene.lowest_base), look, scale), None


def _lengths(rows, E, proj):
    """Per edge, the seen and the hidden length on the paper (mm)."""
    full = np.hypot(*(proj.to_view(E[:, 1]) - proj.to_view(E[:, 0])).T)
    i = rows[:, 0].astype(np.int64)
    ln = (rows[:, 2] - rows[:, 1]) * full[i]
    seen = rows[:, 3] == 1
    return (np.bincount(i[seen], ln[seen], minlength=len(E)), np.bincount(i[~seen], ln[~seen], minlength=len(E)))


def _assert_same(got, want, E, proj, what):
    assert got.dtype == np.float64 and got.ndim == 2 and got.shape[1] == 4, what
    assert np.array_equal(np.lexsort((got[:, 1], got[:, 0])), np.arange(len(got))), f"{what}: not by edge, then g0"
    (vr, hr), (vn, hn) = _lengths(got, E, proj), _lengths(want, E, proj)
    worst = max(np.abs(vr - vn).max(initial=0.0), np.abs(hr - hn).max(initial=0.0))
    assert worst <= TOL_MM, f"{what}: an edge's seen or hidden length differs by {worst:.3f} mm"
    return vn.sum(), hn.sum()


_DESIGNS = [design_box, design_l_shape, design_courtyard, design_gable, design_wall_with_windows,
            design_two_buildings, design_with_door]


@pytest.mark.parametrize("cover", [True, False])
def test_rust_matches_numpy_on_the_typed_set(cover, monkeypatch):
    core = _core_or_skip()
    _use_rust(monkeypatch, core, cover)
    seen = hidden = 0.0
    for design in _DESIGNS:
        scene = gather(design())
        tris, E = scene.tris(), _edges(scene.edges())
        for name, proj, clip in _views(scene):
            rect = _frame(proj, tris, E)
            want = spans_numpy(tris, E, proj, rect, clip)
            got = hidden_spans(tris, E, proj, rect, clip, engine="rust")
            s, h = _assert_same(got, want, E, proj, f"{design.__name__} {name}")
            seen, hidden = seen + s, hidden + h
    assert seen > 1000 and hidden > 100      # the set exercises both


def _random_boxes(seed, n, spread=30.0):
    rng = np.random.default_rng(seed)
    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    pairs = np.array([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)])
    tris, edges = [], []
    for _ in range(n):
        lo = rng.uniform([0, 0, 0], [spread, spread, 4])
        V = lo + corners * rng.uniform([1, 1, 1], [6, 6, 8])
        tris.append(V[faces])
        edges.append(V[pairs])
    return np.concatenate(tris), np.concatenate(edges)


def test_rust_matches_numpy_on_random_boxes(monkeypatch):
    core = _core_or_skip()
    tris, E = _random_boxes(7, 30)
    views = [("north", Projection.side((15, 15, 4), (0, 1), 100), None),
             ("east-ish", Projection.side((15, 15, 4), (1, 0.3), 100), None),
             ("south 1:20", Projection.side((15, 15, 4), (0, -1), 20), None),
             ("plan cut", Projection.plan((15, 15, 3), 100), ((0, 0, 3.0), (0, 0, -1))),
             ("section", Projection.side((15, 15, 0), (1, 0), 50), ((15, 0, 0), (1, 0, 0)))]
    for cover in (True, False):
        _use_rust(monkeypatch, core, cover)
        for name, proj, clip in views:
            for rect in (_frame(proj, tris, E), (-120.0, -40.0, 90.0, 60.0)):   # all of it, and a frame cutting edges
                want = spans_numpy(tris, E, proj, rect, clip)
                got = hidden_spans(tris, E, proj, rect, clip)
                _assert_same(got, want, E, proj, f"{name} {rect} cover={cover}")


@pytest.mark.parametrize("scale", [100, 20])
def test_rust_matches_numpy_far_from_the_origin(scale, monkeypatch):
    # a 10 x 6 x 6 box turned 30 degrees, cut 1.2 m up, at the origin and 10, 100 and 500 km out: both engines work
    # anchor-relative, so they agree exactly and the walls' feet stay whole wherever the design is
    core = _core_or_skip()
    _use_rust(monkeypatch, core)
    V, F = box_mesh(-5, -3, 0, 5, 3, 6)
    turn = np.radians(30)
    R = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    pairs = np.array([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)])
    rect, clip = (-400.0, -400.0, 400.0, 400.0), ((0.0, 0.0, 1.2), (0.0, 0.0, -1.0))
    for off in (0.0, 1e4, 1e5, 5e5):
        shift = np.array([off, 0.6 * off, 0.0])
        W = V @ R.T + shift
        proj = Projection.plan(shift + (0, 0, 1.2), scale)
        want = spans_numpy(W[F], W[pairs], proj, rect, clip)
        got = hidden_spans(W[F], W[pairs], proj, rect, clip, engine="rust")
        assert np.array_equal(got, want), off
        for i in range(4):                                       # the walls' feet: seen whole, in one piece
            assert np.allclose(got[got[:, 0] == i], [[i, 0, 1, 1]]), (off, got[got[:, 0] == i])


def test_rust_checks_its_input():
    core = _core_or_skip()
    proj = Projection.side((0, 0, 0), (0, 1), 100)
    args = (proj.anchor, proj.right, proj.up, proj.look)
    with pytest.raises(ValueError):
        core.hidden_spans(np.zeros((1, 8)), np.zeros((1, 6)), *args, proj.k, (-1, -1, 1, 1))
    with pytest.raises(ValueError):
        core.hidden_spans(np.zeros((1, 9)), np.zeros((1, 5)), *args, proj.k, (-1, -1, 1, 1))
    for k in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            core.hidden_spans(np.zeros((1, 9)), np.zeros((1, 6)), *args, k, (-1, -1, 1, 1))
    out = core.hidden_spans(np.zeros((0, 9)), np.zeros((0, 6)), *args, proj.k, (-1, -1, 1, 1))
    assert out.shape == (0, 4) and out.dtype == np.float64
    # a non-finite view value is refused
    rect, clip = [-1.0, -1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    for which in range(6):
        for bad in (float("nan"), float("inf")):
            a = [list(v) for v in args] + [list(rect), list(clip)]
            a[which][which % 3] = bad
            with pytest.raises(ValueError):
                core.hidden_spans(np.zeros((1, 9)), np.zeros((1, 6)), *a[:4], proj.k, a[4], clip=a[5])
    # an absurd frame (a cover grid of more cells than there are numbers) still answers
    tris, edges = np.array([[0, 1, 0, 1, 1, 0, 0, 1, 1.0]]), np.array([[-1, 2, 0, 1, 2, 0.0]])
    out = core.hidden_spans(tris, edges, *args, proj.k, (-1.0, -1e-300, 1e300, 1e-300))
    assert out.shape[1] == 4


def test_old_core_without_hidden_spans_uses_numpy(monkeypatch):
    monkeypatch.delenv("POSTTERRA_NO_RUST", raising=False)
    monkeypatch.setattr(fast, "_core", types.SimpleNamespace())   # an installed copy built before hidden_spans
    T, E = _random_boxes(3, 10)
    proj = Projection.side((15, 15, 4), (0, 1), 100)
    rect = _frame(proj, T, E)
    assert linework._rust_fn() is None
    assert np.allclose(hidden_spans(T, E, proj, rect), spans_numpy(T, E, proj, rect))
    with pytest.raises(RuntimeError):
        hidden_spans(T, E, proj, rect, engine="rust")
    monkeypatch.setattr(fast, "_core", None)                     # no Rust module at all
    assert linework._rust_fn() is None
    assert np.allclose(hidden_spans(T, E, proj, rect), spans_numpy(T, E, proj, rect))


def test_no_rust_switch_uses_numpy(monkeypatch):
    calls = []

    def recording(*args, **kw):
        calls.append(1)
        return spans_numpy(args[0].reshape(-1, 3, 3), args[1].reshape(-1, 2, 3), proj, rect)

    monkeypatch.setattr(fast, "_core", types.SimpleNamespace(hidden_spans=recording))   # a core that has it
    T, E = _random_boxes(4, 10)
    proj = Projection.side((15, 15, 4), (0, 1), 100)
    rect = _frame(proj, T, E)
    want = spans_numpy(T, E, proj, rect)
    monkeypatch.delenv("POSTTERRA_NO_RUST", raising=False)
    assert linework._rust_fn() is recording
    assert np.array_equal(hidden_spans(T, E, proj, rect), want) and len(calls) == 1
    monkeypatch.setenv("POSTTERRA_NO_RUST", "1")
    assert linework._rust_fn() is None
    assert np.array_equal(hidden_spans(T, E, proj, rect), want) and len(calls) == 1


def _best_of(n, fn):
    best = float("inf")
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def test_rust_is_faster(monkeypatch):
    core = _core_or_skip()
    _use_rust(monkeypatch, core)
    T, E = _random_boxes(11, 200, spread=80.0)
    proj = Projection.side((40, 40, 4), (0, 1), 200)
    rect = _frame(proj, T, E)
    hidden_spans(T, E, proj, rect)    # warm up
    t_rust = _best_of(3, lambda: hidden_spans(T, E, proj, rect))
    t_numpy = _best_of(2, lambda: spans_numpy(T, E, proj, rect))
    print(f"200 boxes, elevation: Rust {t_rust * 1000:.1f} ms, NumPy {t_numpy * 1000:.1f} ms")
    assert t_rust <= t_numpy / 3


def test_rust_matches_numpy_on_st_peter(monkeypatch):
    prj = stpeter_or_skip()
    core = _core_or_skip()
    _use_rust(monkeypatch, core)
    scene = gather(prj)
    tris, E = scene.tris(), _edges(scene.edges())
    views = {name: (proj, clip) for name, proj, clip in _views(scene, scale=100)}
    for name in ("plan", "south"):
        proj, clip = views[name]
        rect = _frame(proj, tris, E)
        t0 = time.perf_counter()
        want = spans_numpy(tris, E, proj, rect, clip)
        t1 = time.perf_counter()
        got = hidden_spans(tris, E, proj, rect, clip)
        t2 = time.perf_counter()
        print(f"St Peter {name}: {len(tris)} triangles, {len(E)} edges, NumPy {t1 - t0:.2f} s, Rust {t2 - t1:.2f} s")
        seen, hidden = _assert_same(got, want, E, proj, f"St Peter {name}")
        assert seen > 0 and (hidden > 0 or name == "plan")
