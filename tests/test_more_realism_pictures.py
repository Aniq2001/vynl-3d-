"""The view as a big picture and as a drawing of lines (big_picture.py, line_drawing.py, ui/picture_part.py)."""
import time
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import pyvista as pv
from PIL import Image
from shapely.geometry import box

from postterra_sketchmapper import big_picture as bp, line_drawing as ld, view_shade
from postterra_sketchmapper.project import Project

from test_more_realism import block, gable, put_model, win  # noqa: F401 - the window fixture


def scene(size=(400, 300)):
    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("#102030", top="#8090a0")
    V, F = gable(0, 0, 8, 6, 4, 3)
    p.add_mesh(pv.PolyData.from_regular_faces(V, F), color="tan")
    p.add_mesh(pv.Line((0, 0, 4), (8, 0, 4)), color="black", line_width=3, lighting=False)
    p.camera_position = [(16, -18, 12), (4, 3, 2), (0, 0, 1)]
    p.render()
    return p


def test_the_picture_is_the_view_only_bigger_and_tiles_have_no_seams():
    p = scene()
    try:
        view = np.asarray(p.screenshot(return_img=True))[..., :3].astype(int)
        cam = [p.camera.GetPosition(), p.camera.GetViewAngle(), p.camera.GetWindowCenter()]
        same = bp.render(p.renderer, 400).astype(int)
        assert same.shape == (300, 400, 3) and np.abs(same - view).mean() < 1.0
        whole, parts = bp.render(p.renderer, 1600), bp.render(p.renderer, 1600, tile=700)
        assert whole.shape == (1200, 1600, 3)
        assert (np.abs(whole.astype(int) - parts).max(axis=2) > 24).mean() < 0.002
        small = np.asarray(Image.fromarray(whole).resize((400, 300), Image.BOX)).astype(int)
        assert (np.abs(small - view).max(axis=2) > 60).mean() < 0.01  # the lines grew with it
        assert [p.camera.GetPosition(), p.camera.GetViewAngle(), p.camera.GetWindowCenter()] == cam
        assert [a.GetProperty().GetLineWidth() for a in p.renderer.actors.values()][-1] == 3  # put back
        assert np.array_equal(np.asarray(p.screenshot(return_img=True))[..., :3], view)  # and the view draws on
        flat = bp.render(p.renderer, 800, over=2)
        assert flat.shape == (600, 800, 3)
        p.camera.SetParallelProjection(True)
        p.camera.SetParallelScale(8)
        a, b = bp.render(p.renderer, 900), bp.render(p.renderer, 900, tile=500)
        assert (np.abs(a.astype(int) - b).max(axis=2) > 24).mean() < 0.003
    finally:
        p.close()


def test_a_clear_background_and_glass_that_is_half_clear():
    p = pv.Plotter(off_screen=True, window_size=(300, 200), lighting="none")
    p.enable_depth_peeling(4)
    p.add_mesh(pv.Box((-3, -1, 0, 1, -1, 1)), color=(200, 40, 40), lighting=False)
    p.add_mesh(pv.Plane(center=(2, 0, 0), direction=(0, 1, 0), i_size=2, j_size=2), color=(40, 80, 200), opacity=0.5,
               lighting=False)
    p.camera_position = [(0, -12, 0), (0, 0, 0), (0, 0, 1)]
    img = bp.render(p.renderer, 600, clear=True)
    p.close()
    assert img.shape == (400, 600, 4) and img[5, 5, 3] == 0
    left, right = img[200, 180], img[200, 385]
    assert left[3] == 255 and np.abs(left[:3].astype(int) - (200, 40, 40)).max() <= 1
    assert abs(int(right[3]) - 128) <= 2 and np.abs(right[:3].astype(int) - (40, 80, 200)).max() <= 3


def test_files_and_bad_sizes(tmp_path):
    img = np.zeros((20, 30, 4), np.uint8)
    img[5:, :, :] = (10, 20, 30, 255)
    for name in ("a.png", "a.tif"):
        bp.save(img, tmp_path / name)
        assert np.array_equal(np.asarray(Image.open(tmp_path / name)), img)
    bp.save(img[..., :3], tmp_path / "a.jpg")
    assert Image.open(tmp_path / "a.jpg").size == (30, 20)
    with pytest.raises(bp.PictureError, match="no clear background"):
        bp.save(img, tmp_path / "b.jpg")
    with pytest.raises(bp.PictureError):
        bp.save(img, tmp_path / "b.gif")
    for bad in (0, 9000, "x", float("nan"), None):
        with pytest.raises(bp.PictureError):
            bp.check_width(bad)
    assert bp.size_for(8000, (1600, 900)) == (8000, 4500) and bp.size_for(8000, (100, 400)) == (2000, 8000)
    assert sum(w * h for _x, _y, w, h in bp.tiles((4500, 2100))) == 4500 * 2100


# ------------------------------------------------------------------ lines
def edges_of(V, F):
    mesh = pv.PolyData.from_regular_faces(V, F).extract_feature_edges(20, boundary_edges=True,
                                                                     non_manifold_edges=False, manifold_edges=False)
    e = np.asarray(mesh.lines).reshape(-1, 3)[:, 1:]
    return np.asarray(mesh.points, float)[e[:, 0]], np.asarray(mesh.points, float)[e[:, 1]]


def camera(pos, to, angle=30.0):
    from vtkmodules.vtkRenderingCore import vtkCamera

    c = vtkCamera()
    c.SetPosition(*pos), c.SetFocalPoint(*to), c.SetViewUp(0, 0, 1), c.SetViewAngle(angle)
    return c


@pytest.mark.parametrize("parallel", [False, True])
def test_a_box_shows_nine_of_its_twelve_edges_where_they_are(parallel):
    V, F = block(0, 0, 4, 3, 2)
    P, Q = edges_of(V, F)
    cam = camera((12, -14, 9), (2, 1.5, 1))
    if parallel:
        cam.SetParallelProjection(True)
        cam.SetParallelScale(4)
    size = (800, 500)
    got = ld.tidy(ld.visible_lines(P, Q, V, F, cam, size))
    assert len(P) == 12 and len(got) == 9
    M = cam.GetCompositeProjectionTransformMatrix(size[0] / size[1], -1, 1)
    M = np.array([[M.GetElement(i, j) for j in range(4)] for i in range(4)])

    def at(p):
        q = M @ np.array([*p, 1.0])
        return (q[0] / q[3] + 1) / 2 * size[0], size[1] - (q[1] / q[3] + 1) / 2 * size[1]

    corner = np.array([at((4, 0, 2)), at((0, 0, 2)), at((4, 3, 2))])
    ends = got.reshape(-1, 2)
    for c in corner:
        assert np.linalg.norm(ends - c, axis=1).min() < 0.8
    hidden = np.array(at((0, 3, 0)))
    assert np.linalg.norm(ends - hidden, axis=1).min() > 5  # the corner behind


def test_a_wall_hides_the_middle_of_a_line_and_a_cut_takes_its_end():
    wall = np.array([[4, 0, -1], [6, 0, -1], [6, 0, 5], [4, 0, 5]], float), np.array([[0, 1, 2], [0, 2, 3]])
    P, Q = np.array([[0, 3, 2.0]]), np.array([[10, 3, 2.0]])
    cam = camera((5, -20, 2), (5, 0, 2), 40)
    got = ld.visible_lines(P, Q, *wall, cam, (1000, 600))
    assert len(got) == 2
    f = 300 / np.tan(np.radians(20)) / 20
    assert abs(got[0][1][0] - (500 - f)) < 1.2 and abs(got[1][0][0] - (500 + f)) < 1.2
    cut = ld.visible_lines(P, Q, *wall, cam, (1000, 600), planes=[((5, 0, 0), (-1, 0, 0))])
    assert len(cut) == 1  # only the left half is kept, and the half wall still hides its part
    assert abs(cut[0][1][0] - (500 - f)) < 1.2


def test_a_cylinder_gets_its_outer_edges_and_behind_the_eye_is_left_out():
    c = pv.Cylinder(center=(0, 0, 2), direction=(0, 0, 1), radius=1.5, height=4, resolution=60).triangulate()
    V, F = np.array(c.points, float), c.faces.reshape(-1, 4)[:, 1:]
    P, Q = ld.outer_edges(V, F, (0, -20, 2))
    up = np.abs((Q - P)[:, 2]) > 3
    assert up.sum() == 2 and abs(np.abs(P[up][:, 0]).mean() - 1.5) < 0.03
    cam = camera((0, 0, 1), (0, 10, 1), 60)
    got = ld.visible_lines([[0, -5, 0], [-30, 20, 0], [-1, -5, 0]], [[0, -2, 0], [30, 20, 0], [1, 30, 0]],
                           np.zeros((0, 3)), np.zeros((0, 3), int), cam, (400, 300))
    assert len(got) == 2 and got.min() >= -1e-6 and got[..., 0].max() <= 400 + 1e-6 and got[..., 1].max() <= 300 + 1e-6


def test_thousands_of_edges_are_quick_and_the_files_read_back(tmp_path, qapp):
    parts = [block(i * 12, j * 10, 8, 6, 3 + (i + j) % 4) for i in range(20) for j in range(20)]
    V, F = view_shade.merge(parts)
    P, Q = (np.vstack(x) for x in zip(*(edges_of(*m) for m in parts)))
    cam = camera((-60, -120, 120), (110, 90, 0), 40)
    t = time.perf_counter()
    lines = ld.tidy(ld.visible_lines(P, Q, V, F, cam, (1600, 900)))
    took = time.perf_counter() - t
    assert len(P) == 4800 and 2000 < len(lines) < 8000 and took < 10
    ld.save(tmp_path / "d.svg", lines, (1600, 900), title="A & B", mark="© me")
    root = ET.parse(tmp_path / "d.svg").getroot()
    ns = "{http://www.w3.org/2000/svg}"
    assert root.get("width") == "297.000mm" and root.find(ns + "path").get("d").count("M") == len(lines)
    assert root.find(ns + "title").text == "A & B" and root.find(ns + "text").text == "© me"
    ld.save(tmp_path / "d.pdf", lines, (1600, 900), mark="(me)")
    pdf = pytest.importorskip("PySide6.QtPdf")
    from PySide6 import QtCore

    doc = pdf.QPdfDocument()
    doc.load(str(tmp_path / "d.pdf"))
    assert doc.pageCount() == 1 and abs(doc.pagePointSize(0).width() - 297 * 72 / 25.4) < 0.1
    page = doc.render(0, QtCore.QSize(800, 450)).convertToFormat(page_format())
    bits = np.frombuffer(page.constBits(), np.uint8).reshape(450, page.bytesPerLine(), )[:, :3200].reshape(450, 800, 4)
    ink = (bits[..., 3] > 40) & (bits[..., 0] < 200)
    assert ink.sum() > 5000
    doc.close()
    with pytest.raises(ld.DrawingError, match="no edges"):
        ld.save(tmp_path / "e.svg", [], (10, 10))
    with pytest.raises(ld.DrawingError, match=".svg or .pdf"):
        ld.save(tmp_path / "e.dxf", lines, (10, 10))


def page_format():
    from PySide6 import QtGui

    return QtGui.QImage.Format_RGBA8888


# ------------------------------------------------------------------ the window
@pytest.fixture
def street(win, monkeypatch):  # noqa: F811
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 8), 12.0)
    prj.add_building(box(14, -2, 26, 7), 5.0)
    put_model(prj, *block(-6, -9, 5, 5, 3), color=(180, 200, 230), name="kiosk")
    win.project = prj
    win.render_all()
    monkeypatch.setattr(win, "_rl_view_size", lambda: (900, 600), raising=False)
    cam = win.main_view.renderer.GetActiveCamera()
    cam.SetPosition(38, -48, 30), cam.SetFocalPoint(10, -2, 2), cam.SetViewUp(0, 0, 1)
    yield win
    win.show_watermark(None)
    win.set_fog(False)


def test_the_window_saves_its_view(street, tmp_path):
    w = street
    w.show_watermark("ACME")
    w.sun_on.setChecked(True)
    w.set_fog(True, start=10, end=300)
    own = w.model_actors[0].GetShaderProperty()
    assert w.run_command(f'BIGPICTURE 1500 "{tmp_path / "v.png"}"')
    img = np.asarray(Image.open(tmp_path / "v.png"))
    assert img.shape == (1000, 1500, 3) and img.std() > 10
    assert w.model_actors[0].GetShaderProperty() is own  # the view keeps its own drawing
    w.run_command(f'bigpicture 1200 {tmp_path / "c.tif"} clear')
    clear = np.asarray(Image.open(tmp_path / "c.tif"))
    assert clear.shape == (800, 1200, 4)
    foggy = w.view_picture(600, clear=True, ground=False, mark=False)
    assert 50 < foggy[..., 3].max() < 255  # far things fade into whatever the picture is laid on
    w.set_fog(False)
    bare = w.view_picture(600, clear=True, ground=False, mark=False)
    assert bare[2, 2, 3] == 0 and bare[..., 3].max() == 255 and 0.02 < (bare[..., 3] > 0).mean() < 0.7
    w.sun_on.setChecked(False)
    assert w.save_big_picture(tmp_path / "x.gif") is None and w.save_big_picture(tmp_path / "x.png", 99999) is None
    assert w.save_big_picture(tmp_path / "none" / "x.png", 200) is None and not list(tmp_path.glob("x*"))


def test_the_window_saves_its_lines(street, tmp_path):
    w = street
    assert w.run_command(f'LINEDRAWING "{tmp_path / "v.svg"}"') and (tmp_path / "v.svg").exists()
    lines, size = w.view_lines()
    assert size == (900, 600) and 15 < len(lines) < 60
    from postterra_sketchmapper import see_through as st

    st.set_opacity(w.project, st.keys_for(w.project, surface="all"), 40)
    w._after_model_change()
    more, _ = w.view_lines()
    assert len(more) > len(lines)  # you can see through the glass
    assert w.save_line_drawing(tmp_path / "v.dwg") is None
    w.project = Project()
    w.project.new_scene()
    w.render_all()
    assert w.save_line_drawing(tmp_path / "empty.svg") is None and not (tmp_path / "empty.svg").exists()


def test_the_boxes_open_with_the_last_choice(street):
    from postterra_sketchmapper.ui.picture_part import PictureBox

    street._rl_picture_last = {"width": 6000, "clear": True, "ground": False}
    b = PictureBox(street)
    assert b.look()["width"] == 6000 and b.look()["clear"] and not b.smooth_box.isEnabled()
    assert "6000 × 4000" in b.size_label.text()
    b.close()
    names = [a.text() for a in street._rl_menu("File").actions()]
    assert "Save the view as a picture…" in names and "Save the view as a line drawing…" in names
