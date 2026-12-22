"""What the window lets go of again: a closed file, a dialog that was closed, a shadow that is off ("its consume alot
of rams", the owner, 22 December)."""
import gc
import sys
import weakref

import numpy as np
import pytest
import pyvista as pv
import shiboken6
from PIL import Image
from PySide6 import QtCore, QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import gui, present_explore, view_shade
from postterra_sketchmapper.loaders import MeshPart, PointCloud
from postterra_sketchmapper.project import ModelObject


@pytest.fixture
def win(qapp):
    w = gui.MainWindow()
    w.new_h.setValue(6.0)
    w.synchronous = True
    w.plotter.ren_win.SetSize(900, 700)
    yield w
    w._may_close = lambda *a: True
    w.close()


def put(win, mesh, name="m"):
    mesh = mesh.triangulate()
    part = MeshPart(np.array(mesh.points, float), np.array(mesh.faces.reshape(-1, 4)[:, 1:]), color=(200, 90, 60))
    m = ModelObject(win.project._next_model_id(), name, [part], np.eye(4))
    win.project.models.append(m)
    win._after_model_change(select=[])
    return m


def wait(app, seconds=10.0, until=lambda: False):
    clock = QtCore.QElapsedTimer()
    clock.start()
    while not until() and clock.elapsed() < seconds * 1000:
        app.processEvents(QtCore.QEventLoop.AllEvents, 20)
    return until()


def closed(app):
    app.processEvents()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


class Reader:
    """A file reader's leftovers: few objects, each holding the other."""

    def __init__(self):
        self.me, self.big = self, np.zeros(1000)


# ------------------------------------------------------------------------------------------------ after a long job
@pytest.mark.parametrize("synchronous", (True, False))
def test_what_a_job_leaves_behind_is_collected(win, qapp, synchronous):
    held, got = [], []

    def job():
        r = Reader()
        held.append(weakref.ref(r))
        return 7

    win.synchronous = synchronous
    gc.collect()
    gc.disable()
    try:
        win.run_task("Reading…", job, got.append)
        assert wait(qapp, until=lambda: bool(got) and held[0]() is None)
    finally:
        gc.enable()
    assert got == [7]


def test_a_job_whose_result_cannot_be_used_is_collected_too(win, qapp, monkeypatch):
    held, said = [], []

    def job():
        r = Reader()
        held.append(weakref.ref(r))

    def no(_result):
        raise RuntimeError("no")

    monkeypatch.setattr(win, "error", lambda msg, details="": said.append(msg))
    win.synchronous = False
    gc.collect()
    gc.disable()
    try:
        win.run_task("Reading…", job, no)
        assert wait(qapp, until=lambda: bool(said) and held[0]() is None)
    finally:
        gc.enable()
    assert said == ["no"]


# ------------------------------------------------------------------------------------------------ a closed file
def test_the_edges_of_a_closed_file_are_not_drawn_on_the_next(win):
    put(win, pv.Cube())
    win.set_face_style("hidden") if hasattr(win, "set_face_style") else None
    assert [e.n_lines for _m, e in win._model_edges()] == [12]
    win.new_scene()
    m = put(win, pv.Cylinder(resolution=20, capping=True))
    assert m.id == 1  # numbers start again
    usual = pv.Cylinder(resolution=20, capping=True).triangulate().clean()
    drawn = win._model_edges()[0][1]
    assert drawn.n_lines != 12 and np.allclose(drawn.bounds, usual.bounds, atol=1e-5)


def test_the_edges_of_a_moved_model_are_kept_once(win):
    m = put(win, pv.Cube())
    for i in range(5):
        m.matrix = m.matrix.copy()
        m.matrix[0, 3] = i
        assert win._model_edges()[0][1].center[0] == pytest.approx(i)
    assert len(win._edge_cache) == 1


def test_walk_mode_and_the_sheets_let_a_closed_file_go(win):
    from postterra_sketchmapper.sheets import scene

    win.project.add_building(box(0, 0, 10, 8), 6.0)
    win._after_model_change(select=[])

    def fill():
        present_explore._get_scene_collider(win.project)
        present_explore._TERRAIN_CACHE[1] = ((), None)
        scene.gather(win.project)
        assert present_explore._COLLIDER_CACHE and scene._CACHE

    fill()
    win.new_scene()
    assert not present_explore._COLLIDER_CACHE and not present_explore._TERRAIN_CACHE and not scene._CACHE
    win.project.add_building(box(0, 0, 10, 8), 6.0)
    win._after_model_change(select=[])
    win.enter_present()
    fill()
    win.leave_present()
    assert not present_explore._COLLIDER_CACHE and not present_explore._TERRAIN_CACHE


def test_a_closed_scan_is_let_go(win, tmp_path):
    P = np.random.default_rng(1).uniform(0, 20, (30_000, 3))
    np.savetxt(tmp_path / "a.xyz", P, fmt="%.3f")
    win.open_scan(str(tmp_path / "a.xyz"))
    assert win._scantool_get_pickers(wait=True)
    win.plotter.render()
    win.lod.light_copy("points") if win.points_actor is not None else None
    held = weakref.ref(win.project.points_data.points if isinstance(win.project.points_data, PointCloud)
                       else win.project.points_data)
    assert held() is not None
    win.new_scene()
    gc.collect()
    assert held() is None and not win._scantool_pickers and not win.lod._cache


# ------------------------------------------------------------------------------------------------ pictures
def test_big_new_pictures_go_to_the_graphics_card_one_by_one():
    """All in one frame, the graphics driver keeps an upload buffer for each of them (400 MB for 24 pictures)."""
    class Watched(pv.Texture):
        def Render(self, renderer):
            sent.append(self.GetInput().GetDimensions()[0])
            super().Render(renderer)

    def drawn(send):
        r, p = np.random.default_rng(5), pv.Plotter(off_screen=True, window_size=(400, 300), lighting="none")
        try:
            textures = [Watched(r.integers(0, 255, (size, size, 3), np.uint8)) for size in (1024, 1500, 64)]
            if send:
                gui.send_pictures(p, textures)
                assert not sent  # nothing was drawn yet: there is no graphics window to send them to
            p.show(auto_close=False)
            for i, t in enumerate(textures):
                p.add_mesh(pv.Plane(center=(2 * i, 0, 0)), texture=t, lighting=False)
            if send:
                gui.send_pictures(p, textures)
                assert sent == [1024, 1500]  # (a small one comes with the frame, as before)
            p.camera_position = "xy"
            p.reset_camera()
            return np.array(p.screenshot(return_img=True))
        finally:
            p.close()

    sent = []
    got = drawn(True)
    assert got.std() > 20 and np.array_equal(got, drawn(False))


def test_the_window_sends_only_new_pictures(win, monkeypatch):
    sent = []
    monkeypatch.setattr(gui, "send_pictures", lambda plotter, new: sent.append(list(new)))
    img = np.random.default_rng(5).integers(0, 255, (32, 32, 3), np.uint8)
    square = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 4], [0, 0, 4]], float)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    parts = [MeshPart(square + [5 * i, 0, 0], np.array([[0, 1, 2], [0, 2, 3]]), uv=uv, image=a, name=f"p{i}")
             for i, a in enumerate((img, img.copy(), img))]
    win.project.models.append(ModelObject(1, "wall", parts, np.eye(4)))
    win._after_model_change(select=[])
    assert [len(s) for s in sent if s] == [2]
    win.render_model()
    assert [len(s) for s in sent if s] == [2] and not sent[-1]


# ------------------------------------------------------------------------------------------------ stickers
def test_stickers_of_one_picture_share_it_on_the_graphics_card(win):
    b = win.project.add_building(box(0, 0, 12, 8), 6.0)
    win._after_model_change(select=[b.id])
    r = np.random.default_rng(2)
    a, c = (r.integers(0, 255, (64, 64, 4), np.uint8) for _ in range(2))
    for i, img in enumerate((a, c, a, a)):
        win.project.add_sticker(img, (2.0 + 2.5 * i, 0.0, 3.0), (0, -1, 0), 1.5, 1.5, opacity=1.0 - .1 * i)

    def drawn():
        win.render_stickers()
        return [win.sticker_actors[id(st)] for st in win.project.stickers]

    now = drawn()
    tex = [x.GetTexture() for x in now]
    assert tex[0] is tex[2] is tex[3] and tex[0] is not tex[1]
    assert [round(x.GetProperty().GetOpacity(), 2) for x in now] == [1.0, .9, .8, .7]
    assert [x.GetTexture() for x in drawn()] == tex  # drawn again: not sent to the card again
    win.project.stickers[2].image = c  # another picture for one of them
    assert [x.GetTexture() for x in drawn()] == [tex[0], tex[1], tex[1], tex[0]]
    del win.project.stickers[0], win.project.stickers[2]
    drawn()
    assert len(win._sticker_textures) == 1
    win.new_scene()
    assert not win._sticker_textures


# ------------------------------------------------------------------------------------------------ the sun
def test_the_suns_picture_is_kept_small_and_goes_with_the_sun(win):
    can, why = view_shade.works()
    if not can:
        pytest.skip(why)
    put(win, pv.Cube(x_length=4, y_length=4, z_length=8))
    win.sun_on.setChecked(True)
    sun = win._rl_sun_map
    assert sun is not None and sun.texture is not None
    data = sun.texture.GetInput().GetPointData().GetScalars()
    assert data.GetDataTypeSize() * data.GetNumberOfComponents() == 3  # bytes for each point of it
    win.sun_on.setChecked(False)
    assert win._rl_sun_map is sun  # on again soon: no waiting
    assert win._rl_sun_rest.isActive()
    win.sun_on.setChecked(True)
    assert win._rl_sun_map is sun and not win._rl_sun_rest.isActive()
    win.sun_on.setChecked(False)
    win._rl_sun_rest.timeout.emit()
    assert win._rl_sun_map is None and sun._plotter is None and sun.texture is None
    win.sun_on.setChecked(True)  # and it comes back
    assert win._rl_sun_map is not None and win._view_shade.sun_map is win._rl_sun_map
    win.new_scene()
    assert win._rl_sun_map is None and win._view_shade.sun_map is None
    win.plotter.render()


# ------------------------------------------------------------------------------------------------ dialogs
def test_the_location_window_goes_with_its_map(win, qapp, monkeypatch):
    from PySide6 import QtGui

    made, usual = [], win.location_dialog

    def location_dialog():
        dlg = usual()
        dlg.map._tiles[("x", 1, 1, 1)] = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB32)
        made.append(dlg)
        QtCore.QTimer.singleShot(0, dlg.reject)
        return dlg

    monkeypatch.setattr(win, "location_dialog", location_dialog)
    assert win.ask_location() is False
    tiles = made[0].map._tiles if shiboken6.isValid(made[0]) else {}
    closed(qapp)
    assert not tiles and not shiboken6.isValid(made[0])
    win.synchronous = False
    monkeypatch.setattr(win, "_names_of", lambda models: [])
    win.find_location()
    assert wait(qapp, until=lambda: not shiboken6.isValid(made[1]))


def test_closed_dialogs_are_deleted(win, qapp, monkeypatch):
    from postterra_sketchmapper.ui import automation_dialog, showcase_overlay

    win.project.add_building(box(0, 0, 10, 8), 6.0)
    win._after_model_change(select=[])
    for cls in (automation_dialog.SmartAutomationDialog, showcase_overlay.ShowcaseEditorDialog):
        monkeypatch.setattr(cls, "exec", lambda self: (self.finished.emit(0), 0)[1])
    win.synchronous = False
    for open_it in (win.open_smart_automations, win.open_showcase_editor):
        dlg = open_it()
        assert shiboken6.isValid(dlg)  # whoever opened it can still read it
        closed(qapp)
        assert not shiboken6.isValid(dlg)


def test_the_tif_studio_reads_its_picture_again_when_it_is_opened_again(qapp, tmp_path):
    from postterra_sketchmapper.ui.tiff_studio_dialog import TiffStudioDialog

    def write(seed, w=3000, h=2200):
        r = np.random.default_rng(seed).integers(0, 255, (h // 100, w // 100, 3), np.uint8)
        Image.fromarray(np.kron(r, np.ones((100, 100, 1), np.uint8))).save(tmp_path / "a.tif")

    write(1)
    dlg = TiffStudioDialog()
    try:
        assert dlg.load_file(tmp_path / "a.tif")
        dlg.show()
        was = dlg._full_rgba.copy()
        assert dlg._full_rgba is not dlg._preview_src_rgba
        dlg._crop_box = (10, 20, 500, 600)
        dlg.hide()
        assert dlg._full_rgba is None
        dlg.show()
        assert np.array_equal(dlg._full_rgba, was) and dlg._crop_box == (10, 20, 500, 600)  # the work goes on
        dlg.hide()
        write(2, w=2800)
        dlg.show()  # another picture under that name now: a cut made for the old one does not fit
        assert dlg._full_rgba.shape[:2] == (2200, 2800) and dlg._crop_box is None
        dlg.hide()
        (tmp_path / "a.tif").unlink()
        said = []
        dlg._notify_error = said.append
        dlg.show()
        assert said and dlg._full_rgba is None
    finally:
        dlg.close()
        dlg.deleteLater()


def test_the_tif_studio_keeps_a_picture_it_could_not_read_again(qapp, tmp_path):
    from postterra_sketchmapper.ui.tiff_studio_dialog import TiffStudioDialog

    dlg = TiffStudioDialog()
    try:
        Image.fromarray(np.zeros((2200, 3000, 3), np.uint8)).save(tmp_path / "a.tif")
        assert dlg.load_file(tmp_path / "a.tif")
        dlg.show()
        (tmp_path / "a.tif").unlink()
        dlg.hide()
        assert dlg._full_rgba is not None
        dlg._scene_model = object()  # a picture that came from the design, not from a file
        dlg.show()
        dlg.hide()
        assert dlg._full_rgba is not None
    finally:
        dlg._scene_model = None
        dlg.close()
        dlg.deleteLater()


def test_nothing_new_is_loaded_to_let_go(win, monkeypatch):
    """A new scene does not bring in the drawing sheets only to empty their list."""
    monkeypatch.delitem(sys.modules, "postterra_sketchmapper.sheets.scene", raising=False)
    win.new_scene()
    assert "postterra_sketchmapper.sheets.scene" not in sys.modules
