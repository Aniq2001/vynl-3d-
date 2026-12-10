"""The Solid Tools engine (csg.py): union, subtract and intersect of closed triangle meshes, with UV and tags carried
through every split. The Python twin and the Rust engine (_core.csg) run the same cases."""
import numpy as np
import pytest

from postterra_sketchmapper import csg


def _area(V, F) -> float:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2.0)


def _cube(x=0.0, tag=0, size=1.0):
    return csg.box_mesh((x, 0.0, 0.0), (x + size, size, size), tag=tag)


def test_box_mesh_is_a_closed_unit_volume():
    V, F, UV, tag = _cube()
    assert csg.mesh_volume(V, F) == pytest.approx(1.0) and csg.open_edges(F) == 0
    assert UV is None and len(tag) == 12


@pytest.mark.parametrize("op, volume", [("union", 1.5), ("subtract", 0.5), ("intersect", 0.5)])
def test_overlapping_cubes(op, volume):
    V, F, _uv, _tag = csg.csg(op, _cube(), _cube(0.5), engine="python")
    assert csg.mesh_volume(V, F) == pytest.approx(volume, abs=1e-9)


@pytest.mark.parametrize("op", ["union", "subtract", "intersect"])
def test_results_are_closed(op):
    V, F, _uv, _tag = csg.csg(op, _cube(), _cube(0.5), engine="python")
    assert csg.open_edges(F) == 0


def test_union_of_touching_blocks_is_one_closed_box():
    V, F, _uv, _tag = csg.csg("union", _cube(), _cube(1.0), engine="python")
    assert csg.mesh_volume(V, F) == pytest.approx(2.0) and _area(V, F) == pytest.approx(10.0)


def test_tags_and_uv_survive_splits():
    V, F, _uv, _t = _cube(tag=7)
    a = (V, F, np.stack([V[:, 0] * 0.5, V[:, 1] * 0.25], 1), np.full(len(F), 7))
    b = _cube(0.5, tag=9)
    V2, F2, UV2, tag2 = csg.csg("subtract", a, b, engine="python")
    assert set(tag2.tolist()) == {7, 9}
    from_a = np.unique(F2[tag2 == 7])
    assert np.allclose(UV2[from_a], np.stack([V2[from_a, 0] * 0.5, V2[from_a, 1] * 0.25], 1))
    assert any(abs(V2[i, 0] - 0.5) < 1e-12 for i in from_a)  # a split point, with its UV mixed


def test_disjoint_union_keeps_both_untouched():
    V, F, _uv, tag = csg.csg("union", _cube(tag=1), _cube(5.0, tag=2), engine="python")
    assert len(V) == 16 and len(F) == 24 and sorted(set(tag.tolist())) == [1, 2]
    assert csg.mesh_volume(V, F) == pytest.approx(2.0)
    V, F, _uv, _tag = csg.csg("intersect", _cube(), _cube(5.0), engine="python")
    assert len(F) == 0
    V, F, _uv, _tag = csg.csg("subtract", _cube(), _cube(5.0), engine="python")
    assert len(F) == 12 and csg.mesh_volume(V, F) == pytest.approx(1.0)


def test_twin_refuses_too_big(monkeypatch):
    monkeypatch.setattr(csg, "TWIN_LIMIT", 10)
    with pytest.raises(csg.TooBig):
        csg.csg("union", _cube(), _cube(0.5), engine="python")


def _turned_box(rng, tag):
    lo = rng.uniform(-1.0, 1.0, 3)
    size = rng.uniform(0.5, 2.0, 3)
    V, F, _uv, t = csg.box_mesh(lo, lo + size, tag=tag)
    a = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return V @ R.T, F, None, t


@pytest.mark.parametrize("seed", range(12))
def test_volumes_add_up_on_random_boxes(seed):
    rng = np.random.default_rng(seed)
    a, b = _turned_box(rng, 1), _turned_box(rng, 2)
    va, vb = csg.mesh_volume(a[0], a[1]), csg.mesh_volume(b[0], b[1])
    out = {op: csg.csg(op, a, b, engine="python") for op in csg.OPS}
    vol = {op: csg.mesh_volume(m[0], m[1]) for op, m in out.items()}
    assert vol["union"] + vol["intersect"] == pytest.approx(va + vb, abs=1e-9)
    assert vol["subtract"] == pytest.approx(va - vol["intersect"], abs=1e-9)
    for m in out.values():
        assert csg.open_edges(m[1]) == 0
