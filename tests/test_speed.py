"""Speed-ups: one redraw per edit or drag step, and a start-up that loads only what the window needs."""
import subprocess
import sys

import numpy as np
import pytest

from postterra_sketchmapper.ui.redraw import one_redraw


class _Plotter:
    def __init__(self):
        self.renders = 0

    def render(self):
        self.renders += 1


class _Window:
    def __init__(self):
        self.plotter = _Plotter()
        self.plans = 0

    def render_plan(self):
        self.plans += 1


def test_inside_one_redraw_the_views_are_drawn_once_at_the_end():
    w = _Window()
    with one_redraw(w):
        w.plotter.render()
        w.render_plan()
        w.plotter.render()
        assert (w.plotter.renders, w.plans) == (0, 0)
    assert (w.plotter.renders, w.plans) == (1, 1)
    w.plotter.render()  # afterwards each call draws straight away again
    w.render_plan()
    assert (w.plotter.renders, w.plans) == (2, 2)


def test_a_block_inside_another_leaves_the_drawing_to_the_outer_one():
    w = _Window()
    with one_redraw(w):
        with one_redraw(w):
            w.plotter.render()
        assert w.plotter.renders == 0
        w.plotter.render()
    assert w.plotter.renders == 1


def test_nothing_to_draw_draws_nothing():
    w = _Window()
    with one_redraw(w):
        pass
    assert (w.plotter.renders, w.plans) == (0, 0)


def test_a_failing_edit_still_draws_and_puts_drawing_back():
    w = _Window()
    with pytest.raises(ValueError):
        with one_redraw(w):
            w.plotter.render()
            raise ValueError("bad value")
    assert w.plotter.renders == 1
    w.plotter.render()
    assert w.plotter.renders == 2


def test_the_window_starts_without_scipy_or_all_of_vtk():
    code = ("import sys, postterra_sketchmapper.gui; "
            "print(sorted(m for m in ('scipy', 'contourpy', 'vtk') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]", "these load only when a scan is processed"


def test_the_material_presets_are_made_without_scipy():
    # the tray draws a thumbnail of every preset when the window opens: scipy alone would add about 20 MB
    code = ("import sys, postterra_sketchmapper.texturing as t; [t.preset_texture(n) for n in t.PRESETS]; "
            "print('scipy' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "False"


def _surface(v, f, uv=None, image=None):
    from postterra_sketchmapper.export import SceneObject

    return SceneObject("s", np.asarray(v, float), np.asarray(f, np.int64), uv=uv, image=image)


def test_the_same_surface_in_new_arrays_has_the_same_digest():
    from postterra_sketchmapper.ui.redraw import piece_digest

    v, f = [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]
    assert piece_digest(_surface(v, f)) == piece_digest(_surface(list(v), list(f)))
    assert len(piece_digest(_surface(v, f))) == 16


def test_a_moved_point_another_triangle_or_a_picture_changes_the_digest():
    from postterra_sketchmapper.ui.redraw import piece_digest

    v, f = [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]
    base = piece_digest(_surface(v, f))
    assert piece_digest(_surface([[0, 0, 0], [1, 0, 0], [0, 1, 1e-9]], f)) != base
    assert piece_digest(_surface(v, [[0, 2, 1]])) != base
    uv, img = np.zeros((3, 2)), np.zeros((2, 2, 3), np.uint8)
    assert piece_digest(_surface(v, f, uv, img)) != base  # drawn with texture coordinates
    assert piece_digest(_surface(v, f, uv)) == base  # (without a picture they are not drawn)
    assert piece_digest(_surface(v, f, uv + 0.5, img)) != piece_digest(_surface(v, f, uv, img))


def _textured_project():
    from shapely.geometry import box

    from postterra_sketchmapper.loaders import MeshPart
    from postterra_sketchmapper.project import ModelObject, Project

    prj = Project()
    prj.add_building(box(0, 0, 10, 8), 6.0)
    rng = np.random.default_rng(3)
    part = MeshPart(vertices=rng.random((60, 3)) * 10, faces=rng.integers(0, 60, (80, 3)), uv=rng.random((60, 2)),
                    image=rng.integers(0, 256, (32, 48, 3), dtype=np.uint8), name="skin")
    prj.models.append(ModelObject(id=1, name="Box", parts=[part], matrix=np.eye(4)))
    return prj


def test_saving_again_makes_no_picture_or_model_file_again(tmp_path, monkeypatch):
    from PIL import Image

    from postterra_sketchmapper.project import Project

    prj = _textured_project()
    prj.save(tmp_path / "a.ptsm")
    made = []
    real_png, real_npz = Image.Image.save, np.savez_compressed
    monkeypatch.setattr(Image.Image, "save", lambda self, *a, **k: made.append("png") or real_png(self, *a, **k))
    monkeypatch.setattr(np, "savez_compressed", lambda *a, **k: made.append("npz") or real_npz(*a, **k))
    prj.save(tmp_path / "b.ptsm")
    assert made == []
    back, want = Project.open(tmp_path / "b.ptsm").models[0].parts[0], prj.models[0].parts[0]
    assert np.array_equal(back.vertices, want.vertices) and np.array_equal(back.image[..., :3], want.image)


def test_a_model_changed_in_place_is_saved_as_it_is_now(tmp_path):
    from postterra_sketchmapper.project import Project

    prj = _textured_project()
    prj.save(tmp_path / "a.ptsm")
    part = prj.models[0].parts[0]
    part.vertices[0] += 5.0
    part.image[0, 0] = (1, 2, 3)
    prj.save(tmp_path / "b.ptsm")
    back = Project.open(tmp_path / "b.ptsm").models[0].parts[0]
    assert np.array_equal(back.vertices, part.vertices) and tuple(back.image[0, 0, :3]) == (1, 2, 3)


def test_compressed_files_are_not_squeezed_twice(tmp_path):
    import zipfile

    _textured_project().save(tmp_path / "a.ptsm")
    with zipfile.ZipFile(tmp_path / "a.ptsm") as z:
        kinds = {i.filename.rsplit(".", 1)[-1]: i.compress_type for i in z.infolist()}
    assert kinds["npz"] == kinds["png"] == zipfile.ZIP_STORED  # deflating them again only costs time
    assert zipfile.ZIP_DEFLATED in kinds.values()  # the rest is still squeezed


def test_kept_bytes_stay_under_their_limit():
    from postterra_sketchmapper.projectzip import KeptBytes

    kept = KeptBytes(limit=3000)
    for k in range(10):
        kept.get(k, lambda: bytes(1200))
    assert kept.used == sum(map(len, kept.items.values())) <= 3000 and set(kept.items) == {8, 9}
    assert kept.get(8, lambda: b"never made") == bytes(1200)  # used again: now the last to go
    kept.get(10, lambda: bytes(1200))
    assert set(kept.items) == {8, 10}
    assert kept.get(11, lambda: bytes(5000)) == bytes(5000)  # bigger than the whole limit: given, not kept
    assert set(kept.items) == {8, 10} and kept.used == 2400
