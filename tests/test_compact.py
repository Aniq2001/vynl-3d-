"""Compact models (compact.py): packing, simplifying with locked textures, compact copies and compacting in place."""
import io
import zipfile

import numpy as np
import pytest
import pyvista as pv
from PIL import Image
from shapely.geometry import box

from postterra_sketchmapper import compact
from postterra_sketchmapper.compact import CompactOptions
from postterra_sketchmapper.groups import ComponentDef
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project


def grid_plane(n=101, size=10.0, z=0.0):
    """A flat square of n x n points (2 (n-1)^2 triangles) with texture positions from 0 to 1."""
    xs = np.linspace(0, size, n)
    X, Y = np.meshgrid(xs, xs)
    V = np.column_stack([X.ravel(), Y.ravel(), np.full(n * n, z)])
    UV = np.column_stack([X.ravel() / size, Y.ravel() / size])
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel()
    F = np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    return V, F, UV


def sphere(res=160, radius=5.0):
    s = pv.Sphere(radius=radius, theta_resolution=res, phi_resolution=res).triangulate().clean()
    V = np.asarray(s.points, float)
    F = np.asarray(s.faces).reshape(-1, 4)[:, 1:]
    UV = np.column_stack([np.arctan2(V[:, 1], V[:, 0]) / (2 * np.pi) + 0.5, V[:, 2] / (2 * radius) + 0.5])
    return V, F, UV


def open_edges(V, F) -> int:
    """Edges used by one triangle only, once points at the same place are merged (a crack adds some)."""
    key = np.round(np.asarray(V) / 1e-6).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    f = np.asarray(inv).ravel()[F]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum())


def texture(w=256, h=128, alpha=False, seed=1):
    img = np.random.default_rng(seed).integers(0, 256, (h, w, 4 if alpha else 3), dtype=np.uint8)
    if alpha:
        img[..., 3] = np.where(np.arange(w) < w // 2, 255, 80)
    return img


def scene_with_model(tmp_path=None):
    prj = Project()
    prj.add_building(box(0, 0, 10, 8), 6.0)
    V, F, UV = sphere()
    part = MeshPart(vertices=V, faces=F, uv=UV, image=texture(), name="skin")
    prj.models.append(ModelObject(id=1, name="Globe", parts=[part], matrix=np.eye(4)))
    return prj


# ---------------------------------------------------------------------------------------------- geometry
def test_weld_merges_exact_duplicates_but_keeps_texture_seams():
    V, F, UV = grid_plane(n=3)
    soup_V, soup_UV = V[F].reshape(-1, 3), UV[F].reshape(-1, 2)  # every triangle with its own three points
    soup_F = np.arange(len(soup_V)).reshape(-1, 3)
    v, f, uv = compact.weld(soup_V, soup_F, soup_UV)
    assert len(v) == 9 and len(f) == len(F)
    assert np.allclose(v[f], soup_V[soup_F]) and np.allclose(uv[f], soup_UV[soup_F])
    seam_UV = soup_UV.copy()
    seam_UV[: len(seam_UV) // 2] += 0.5  # half the triangles from another piece of the texture: a seam
    v, f, uv = compact.weld(soup_V, soup_F, seam_UV)
    assert len(v) > 9 and np.allclose(uv[f], seam_UV[soup_F])


def test_pack_round_trip_within_a_quarter_millimetre():
    V, F, UV = sphere(res=60)
    V = V + (512_345.678, 6_123_456.789, 31.4)  # map coordinates far from the origin
    arrays = compact.pack_part(V, F, UV, 0)
    assert {"h0", "o0", "q0", "c0", "t0"} <= set(arrays)
    v, f, uv = compact.part_arrays(arrays, 0)
    assert len(f) == len(F)
    assert np.abs(v[f] - V[F]).max() <= compact.GRID / 2 + 1e-9  # the same triangles, in the same order
    assert np.abs(uv[f] - UV[F]).max() < 1e-6
    v2, f2, _ = compact.part_arrays(compact.pack_part(v, f, uv, 0), 0)  # packing again changes nothing
    assert np.array_equal(f2, f) and np.abs(v2 - v).max() < 1e-9


def test_packing_is_much_smaller():
    V, F, UV = sphere(res=200)

    def size(arrays):
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        return len(buf.getvalue())

    plain = size({"v0": V, "f0": F.astype(np.int64), "uv0": UV})
    assert size(compact.pack_part(V, F, UV, 0)) < 0.6 * plain


def test_simplify_only_takes_points_away_so_textures_stay_put():
    V, F, UV = grid_plane(n=101)
    v, f, uv = compact.simplify(V, F, UV, keep=0.25, tolerance=0.01)
    assert len(f) <= 0.3 * len(F)
    # every point left is one of the original points, with its own texture position
    key = {tuple(np.round(p, 9)): tuple(t) for p, t in zip(V, UV)}
    assert all(key[tuple(np.round(p, 9))] == tuple(t) for p, t in zip(v, uv))
    assert np.allclose(v[:, 2], 0.0)  # still flat
    assert np.allclose(v.min(0), V.min(0)) and np.allclose(v.max(0), V.max(0))  # the edges stay where they were


def test_simplify_opens_no_cracks_and_the_guard_keeps_the_shape():
    V, F, UV = sphere()
    v, f, uv = compact.simplify(V, F, UV, keep=0.5, tolerance=0.05)
    assert len(f) <= 0.6 * len(F) and open_edges(v, f) == 0
    assert np.abs(np.linalg.norm(v, axis=1) - 5.0).max() < 1e-6  # points on the sphere: none moved
    strict = compact.simplify(V, F, UV, keep=0.1, tolerance=1e-6)[1]
    assert len(strict) > 0.8 * len(F)  # a tiny tolerance keeps nearly everything on a curved surface


def test_small_parts_are_left_alone():
    V, F, UV = grid_plane(n=11)  # 200 triangles
    v, f, uv = compact.simplify(V, F, UV, keep=0.1, tolerance=1.0)
    assert len(f) == len(F)


# ---------------------------------------------------------------------------------------------- pictures
@pytest.mark.parametrize("alpha", [False, True])
def test_locked_textures_come_back_pixel_for_pixel(alpha):
    img = texture(alpha=alpha)
    data, ext = compact.image_bytes(img, {"lock_textures": True, "texture_size": 64})
    assert ext == ".png"
    back = np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))
    assert np.array_equal(back[..., :3], img[..., :3])
    assert np.array_equal(back[..., 3], img[..., 3] if alpha else np.full(img.shape[:2], 255))


def test_unlocked_textures_shrink():
    data, ext = compact.image_bytes(texture(w=4096, h=1024), {"lock_textures": False, "texture_size": 1024})
    assert ext == ".jpg" and Image.open(io.BytesIO(data)).size == (1024, 256)
    data, ext = compact.image_bytes(texture(w=2048, h=512, alpha=True), {"lock_textures": False, "texture_size": 1024})
    assert ext == ".png" and Image.open(io.BytesIO(data)).size == (1024, 256)  # see-through parts stay PNG


# ---------------------------------------------------------------------------------------------- projects
def test_compact_copy_is_smaller_and_keeps_the_texture(tmp_path):
    prj = scene_with_model()
    prj.source = str(tmp_path / "scan.las")
    full, small = tmp_path / "full.ptsm", tmp_path / "small.ptsm"
    prj.save(full)
    parts_before = list(prj.models[0].parts)
    report = compact.save_compact_copy(prj, small, CompactOptions.level("medium"))
    assert prj.models[0].parts == parts_before and prj.compact is None  # the open project is left as it is
    assert small.stat().st_size < 0.6 * full.stat().st_size
    assert report.triangles_after < report.triangles_before and report.textures == 1
    assert report.file_size == small.stat().st_size
    back = Project.open(small)
    assert back.source is None  # opens without the scan
    assert back.compact == {"lock_textures": True, "texture_size": 2048}
    part = back.models[0].parts[0]
    assert np.array_equal(part.image[..., :3], prj.models[0].parts[0].image)  # the texture: pixel for pixel
    assert len(part.faces) == report.triangles_after and part.uv is not None
    assert len(back.buildings) == 1
    again = tmp_path / "again.ptsm"
    back.save(again)  # a compact project stays compact
    with zipfile.ZipFile(again) as z:
        names = z.namelist()
        assert any(n.endswith(".npz") for n in names)
        npz = next(n for n in names if n.endswith(".npz"))
        with np.load(io.BytesIO(z.read(npz))) as d:
            assert "h0" in d.files


def test_unlocked_copy_shrinks_textures(tmp_path):
    prj = scene_with_model()
    prj.models[0].parts[0].image = texture(w=2048, h=2048)
    compact.save_compact_copy(prj, tmp_path / "s.ptsm",
                              CompactOptions(simplify=False, lock_textures=False, texture_size=1024))
    part = Project.open(tmp_path / "s.ptsm").models[0].parts[0]
    assert part.image.shape[:2] == (1024, 1024)


def test_compact_in_place_is_one_undo_step(tmp_path):
    prj = scene_with_model()
    before = compact.model_triangles(prj)
    options = CompactOptions.level("strong")
    report = compact.apply(prj, options, compact.plan(prj, options))
    assert report.triangles_after == compact.model_triangles(prj) < before
    assert prj.compact == options.saving()
    prj.undo()
    assert compact.model_triangles(prj) == before and prj.compact is None  # saves are full again


def test_unused_components_are_left_out():
    prj = scene_with_model()
    d, _g = prj.make_component([], [1], "Globe", "", "none", False, False, True)
    prj.definitions.append(ComponentDef(name="Spare"))
    clone, report = compact.compact_copy(prj, CompactOptions(simplify=False))
    assert [x.name for x in clone.definitions] == [d.name] and report.components_left_out == 1
    assert len(prj.definitions) == 2  # the open project keeps it
