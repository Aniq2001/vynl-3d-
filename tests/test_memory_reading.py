"""Opening a file takes no more memory than the design needs: a picture is kept once however many parts show it, and
nothing of the reader stays behind ("its consume alot of rams", the owner, 22 December)."""
import gc
import io
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest
from PIL import Image

from postterra_sketchmapper import loaders, photo_ground
from postterra_sketchmapper.loaders import MeshPart, drop_back_twins


@pytest.fixture
def no_gc():
    """Python's own full collection comes by the number of objects, not by their size: here it never comes."""
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def left_behind(package):
    return [o for o in gc.get_objects() if str(getattr(type(o), "__module__", "")).startswith(package)]


def picture(seed, size=32):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 255, (size, size, 3), np.uint8))


def parts_file(path, looks):
    """A GLB of squares side by side, 2 m apart, each with a picture of its own object from *looks* (None: plain)."""
    import trimesh
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    scene = trimesh.Scene()
    for i, look in enumerate(looks):
        m = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]], process=False)
        if look is not None:
            m.visual = TextureVisuals(uv=[[0, 0], [1, 0], [1, 1], [0, 1]], material=PBRMaterial(
                baseColorTexture=look.copy(), baseColorFactor=[250, 240, 230 - i, 255], name=f"m{i}"))
        scene.add_geometry(m, node_name=f"n{i}", transform=trimesh.transformations.translation_matrix([2 * i, 0, 0]))
    path.write_bytes(scene.export(file_type="glb"))
    return path


# ------------------------------------------------------------------------------------------------ GLB, OBJ, DAE, KMZ
def test_parts_with_the_same_picture_share_one(tmp_path):
    a, b = picture(1), picture(2)
    got = loaders.load_mesh(parts_file(tmp_path / "x.glb", [a, b, a, None, a, b])).parts
    order = np.argsort([p.vertices[:, 0].min() for p in got])
    got = [got[i] for i in order]
    assert [p.image is not None for p in got] == [True, True, True, False, True, True]
    assert got[0].image is got[2].image is got[4].image and got[1].image is got[5].image
    assert np.array_equal(got[0].image[..., :3], np.asarray(a)) and np.array_equal(got[1].image[..., :3], np.asarray(b))
    assert len({p.color for p in got if p.image is not None}) == 5  # the colours stay each part's own
    assert all(p.uv is not None and p.uv.shape == (4, 2) for p in got if p.image is not None) and got[3].uv is None


@pytest.mark.parametrize("kind", ("glb", "obj"))
def test_nothing_of_the_reader_stays_after_opening(tmp_path, no_gc, kind):
    import trimesh

    if kind == "glb":
        path = parts_file(tmp_path / "x.glb", [picture(1), picture(2), None])
    else:
        path = tmp_path / "x.obj"
        path.write_text(trimesh.creation.box().export(file_type="obj"))
    gc.collect()
    had = {id(o) for o in left_behind("trimesh")}
    model = loaders.load_mesh(path)
    heavy = [o for o in left_behind("trimesh") if id(o) not in had and getattr(o, "vertices", None) is not None]
    assert model.parts and not heavy


def test_a_sketchup_file_is_read_without_the_library_for_other_files(tmp_path):
    from test_skp_native import Ids, polygon_entities, square, write_skp

    path = write_skp(tmp_path / "a.skp", polygon_entities(Ids(), 1, [square(0, 0, 40)]))
    code = ("import sys; from postterra_sketchmapper.loaders import load_mesh; m = load_mesh(sys.argv[1]); "
            "print(len(m.parts), 'trimesh' in sys.modules, 'scipy' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=120)
    assert out.stdout.split() == ["1", "False", "False"], out.stderr


# ------------------------------------------------------------------------------------------------ faces that come twice
def plain_twins(parts):
    """What drop_back_twins keeps, worked out face by face: {(part's name, face)}."""
    rows = [(p, f) for p in parts for f in range(len(p.faces))]
    corners = np.vstack([p.vertices[p.faces].reshape(-1, 3) for p in parts if len(p.faces)])
    size, centre = np.linalg.norm(corners.max(0) - corners.min(0)) or 1.0, corners.mean(0)
    best = {}
    for p, f in rows:
        T = p.vertices[p.faces[f]]
        key = tuple(sorted(map(tuple, np.round((T - centre) / (size * 1e-6)).astype(int).tolist())))
        out = np.cross(T[1] - T[0], T[2] - T[0]) @ (T.mean(0) - centre) >= 0
        score = (2 if p.image is not None and p.uv is not None else 0) + out
        if key not in best or score > best[key][0]:
            best[key] = score, p.name, tuple(p.faces[f])
    return sorted((n, tuple(int(i) for i in f)) for _s, n, f in best.values())


@pytest.mark.parametrize("seed", range(12))
def test_each_face_is_kept_once_the_right_copy_of_it(seed):
    r = np.random.default_rng(seed)
    V = r.integers(0, 5, (30, 3)).astype(float) + r.integers(0, 2) * 1000.0
    F = r.integers(0, 30, (60, 3))
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    img = np.zeros((2, 2, 3), np.uint8)
    parts = []
    for i in range(3):
        f = np.vstack([F[r.random(len(F)) < .5], F[r.random(len(F)) < .4][:, ::-1], F[r.random(len(F)) < .2][:, [1, 2, 0]]])
        look = {} if i == 1 else {"uv": np.zeros((30, 2)), "image": img}
        parts.append(MeshPart(vertices=V, faces=f, name=f"p{i}", **look))
    got = sorted((p.name, tuple(int(i) for i in f)) for p in drop_back_twins(parts) for f in p.faces)
    assert got == plain_twins(parts)


def test_looking_for_faces_that_come_twice_takes_little_memory():
    n = 500
    x, y = np.meshgrid(np.arange(n + 1.0), np.arange(n + 1.0))
    V = np.column_stack([x.ravel(), y.ravel(), np.sin(x.ravel() * .1)])
    a = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    F = np.vstack([np.column_stack([a, a + 1, a + n + 2]), np.column_stack([a, a + n + 2, a + n + 1])])
    parts = [MeshPart(vertices=V, faces=F, name="sheet")]
    tracemalloc.start()
    out = drop_back_twins(parts)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(out[0].faces) == len(F)
    assert peak / len(F) < 160  # bytes a face; it was over 600


# ------------------------------------------------------------------------------------------------ SketchUp
def test_the_quick_sketchup_reader_lets_the_file_go(tmp_path, no_gc):
    from postterra_sketchmapper import skp_native
    from test_skp_native import Ids, placement, polygon_entities, square, write_skp

    ids = Ids()
    chair = polygon_entities(ids, 1, [square(0, 0, 10)])
    model = polygon_entities(ids, 2, [square(0, 0, 40)], placements=placement(ids, 1, origin=(50, 0, 0)))
    path = write_skp(tmp_path / "a.skp", model, [("chair", chair)])
    gc.collect()
    had = {id(o) for o in gc.get_objects()}
    parts = skp_native.load(path).parts
    assert sum(len(p.faces) for p in parts) == 4
    assert not [o for o in gc.get_objects() if id(o) not in had and type(o) is skp_native._Entities]


def test_the_textured_sketchup_reader_lets_the_file_go_before_it_makes_the_parts(tmp_path, monkeypatch):
    from postterra_sketchmapper import skp_open
    from test_skp_open import _textured_file

    usual, held = skp_open._Assembler.parts, []

    def parts(self):
        held.append(self.model)
        out = usual(self)
        held.append((len(self.triangles), len(self.groups), len(self.out)))
        return out

    monkeypatch.setattr(skp_open._Assembler, "parts", parts)
    assert skp_open.load(_textured_file(tmp_path)).parts
    assert held == [None, (0, 0, 0)]


# ------------------------------------------------------------------------------------------------ pictures and photos
@pytest.mark.parametrize("n", (3, 4))
def test_the_view_shows_a_models_own_picture_not_a_copy_of_it(qapp, n):
    import pyvista as pv
    from vtkmodules.util.numpy_support import vtk_to_numpy

    from postterra_sketchmapper.gui import make_texture

    a = np.random.default_rng(3).integers(0, 255, (40, 24, n), np.uint8)
    img = loaders.lowest_row_first(a)
    assert np.array_equal(img, a)
    data = make_texture(img, True).GetInput()
    shown = vtk_to_numpy(data.GetPointData().GetScalars())
    assert np.shares_memory(shown, img)
    usual = pv.Texture(np.ascontiguousarray(a)).GetInput()
    assert data.GetDimensions() == usual.GetDimensions()
    assert np.array_equal(shown, vtk_to_numpy(usual.GetPointData().GetScalars()))
    other = vtk_to_numpy(make_texture(a, True).GetInput().GetPointData().GetScalars())  # any other picture: as before
    assert np.array_equal(other, shown)


def test_models_come_with_pictures_the_view_can_show_as_they_are(tmp_path):
    from postterra_sketchmapper import skp_open

    def ready(img):
        return img[::-1].flags.c_contiguous

    assert ready(loaders.load_mesh(parts_file(tmp_path / "x.glb", [picture(1)])).parts[0].image)
    out = io.BytesIO()
    picture(4).save(out, "PNG")
    assert ready(skp_open._image(out.getvalue()))


def test_a_big_map_with_a_palette_is_made_smaller_a_strip_at_a_time(tmp_path, monkeypatch):
    y, x = np.mgrid[0:1500, 0:2100]
    im = Image.fromarray(np.dstack([x % 256, y % 256, (x + y) % 256]).astype(np.uint8)).quantize(64)
    im.save(tmp_path / "a.tif")
    usual = Image.open(tmp_path / "a.tif").convert("RGB").resize((400, 286), Image.LANCZOS)
    sizes, convert = [], Image.Image.convert

    def watched(self, *a, **k):
        sizes.append(self.size[0] * self.size[1])
        return convert(self, *a, **k)

    monkeypatch.setattr(Image.Image, "convert", watched)
    got = photo_ground.load_photo(tmp_path / "a.tif", max_side=400)
    assert got.shape == (286, 400, 3) and got.dtype == np.uint8
    assert np.array_equal(got, np.asarray(usual))
    assert max(sizes) < 2100 * 1500 / 2  # never the whole map in full colour


# ------------------------------------------------------------------------------------------------ exporting
def test_twenty_copies_of_a_model_are_exported_with_one_picture(tmp_path):
    from postterra_sketchmapper import export, export_nodes
    from postterra_sketchmapper.project import Project

    prj = Project()
    m = prj.import_model(parts_file(tmp_path / "x.glb", [picture(1, 1024)]))
    prj.array_items([], [m.id], 1, 20, 5.0, 0.0)
    size = m.parts[0].image.nbytes
    assert len(prj.models) == 20 and size >= 3 << 20
    for name, make in (("nodes", lambda: export_nodes.scene_nodes(prj)),
                       ("gltf", lambda: export._gltf_scene(prj.model_objects()))):
        gc.collect()
        tracemalloc.start()
        out = make()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 3 * size, (name, peak / size)
        if name == "nodes":
            pics = [p.image for n in out for p in n.pieces]
            assert len(pics) == 20 and len({id(a) for a in pics}) == 1  # written once: writers go by the array
            assert np.array_equal(pics[0], m.parts[0].image)


def test_see_through_copies_in_a_web_page_can_still_be_drawn_farthest_first(tmp_path):
    """The page sorts whole batches: cut-out trees in one batch would be drawn in the order of the design."""
    from postterra_sketchmapper import export_nodes, web_export
    from postterra_sketchmapper.project import Project

    tree = picture(1).convert("RGBA")
    tree.putalpha(Image.fromarray(np.tri(tree.height, tree.width, dtype=np.uint8) * 255))
    for look, batches in ((tree, 4), (picture(1), 1)):
        prj = Project()
        m = prj.import_model(parts_file(tmp_path / "x.glb", [look]))
        prj.array_items([], [m.id], 1, 4, 5.0, 0.0)
        info, _packed = web_export._data(export_nodes.scene_nodes(prj))
        assert len(info["batches"]) == batches and len(info["pictures"]) == 1
        assert {b["pic"] for b in info["batches"]} == {0} and {b["mix"] for b in info["batches"]} == {look is tree}
        assert sorted(s[0] for b in info["batches"] for s in b["spans"]) == [0, 1, 2, 3]


# ------------------------------------------------------------------------------------------------ starting
def test_the_source_text_of_imported_modules_is_not_kept():
    code = ("import postterra_sketchmapper.handoff, linecache\nimport wave, mailbox\n"
            "print(sum(len(v[2]) for k, v in linecache.cache.items() if len(v) > 1 and "
            "k.replace('\\\\', '/').endswith(('/wave.py', '/mailbox.py'))))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.stdout.split() == ["0"], out.stderr
