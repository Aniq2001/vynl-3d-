"""The Paint Bucket as IngeTrazo's (ui/inge_paint.py): hover mark, pictures not painted, Alt tap eyedropper, Default,
Ctrl = joined faces of the same material, Shift = the whole model, a closed group painted as a whole."""
from __future__ import annotations

from unittest import mock

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

from test_single_face_paint import _make_window, _paint_face

from postterra_sketchmapper.ui import inge_paint

S_PT, S_N = (5.0, 0.0, 2.0), (0.0, -1.0, 0.0)
E_PT, E_N = (10.0, 4.0, 2.0), (1.0, 0.0, 0.0)
N_PT, N_N = (5.0, 8.0, 2.0), (0.0, 1.0, 0.0)
W_PT, W_N = (0.0, 4.0, 2.0), (-1.0, 0.0, 0.0)
R_PT, R_N = (5.0, 4.0, 4.0), (0.0, 0.0, 1.0)


def _setup(qapp):
    win = _make_window(qapp)
    b = win.project.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    win._after_model_change()
    win.set_mode("paint")
    return win, b


def _name(prj, bid, pt, n):
    t = prj.face_texture_at(bid, pt, n)
    return None if t is None else t.name


def test_ctrl_paints_only_the_joined_faces_with_the_same_material(qapp):
    win, b = _setup(qapp)
    prj = win.project
    win.t_source.setCurrentText("Brick")
    for pt, n in ((S_PT, S_N), (E_PT, E_N), (W_PT, W_N)):
        assert _paint_face(win, b.id, pt, n)
    win.t_source.setCurrentText("Concrete")
    assert _paint_face(win, b.id, N_PT, N_N)  # brick S, E, W joined through the corners; north is concrete
    assert _paint_face(win, b.id, R_PT, R_N)  # the roof too: it touches every wall
    win.t_source.setCurrentText("Glass") if win.t_source.findText("Glass") >= 0 else win.t_source.setCurrentIndex(0)
    new = win.t_source.currentText()
    assert _paint_face(win, b.id, S_PT, S_N, ctrl=True)
    assert [_name(prj, b.id, p, n) for p, n in ((S_PT, S_N), (E_PT, E_N), (W_PT, W_N))] == [new] * 3
    assert _name(prj, b.id, N_PT, N_N) == "Concrete"
    assert "Material replaced on 3 faces" in win.statusBar().currentMessage()


def test_ctrl_does_not_jump_to_a_face_of_the_same_material_that_is_not_joined(qapp):
    win, b = _setup(qapp)
    prj = win.project
    win.t_source.setCurrentText("Brick")
    assert _paint_face(win, b.id, S_PT, S_N)
    assert _paint_face(win, b.id, N_PT, N_N)  # opposite walls: brick, not joined (the roof and the sides are plain)
    win.t_source.setCurrentText("Concrete")
    assert _paint_face(win, b.id, S_PT, S_N, ctrl=True)
    assert _name(prj, b.id, S_PT, S_N) == "Concrete" and _name(prj, b.id, N_PT, N_N) == "Brick"
    assert _paint_face(win, b.id, S_PT, S_N, shift=True) is True  # Shift: the whole model (concrete -> concrete)


def test_shift_replaces_in_the_whole_model_and_says_how_many(qapp):
    win, b = _setup(qapp)
    prj = win.project
    b2 = prj.add_building(box(30, 0, 40, 8), 4.0, base_z=0.0)
    win._after_model_change()
    win.t_source.setCurrentText("Brick")
    assert _paint_face(win, b.id, S_PT, S_N)
    assert _paint_face(win, b2.id, (35.0, 0.0, 2.0), S_N)
    win.t_source.setCurrentText("Concrete")
    assert _paint_face(win, b.id, S_PT, S_N, shift=True)
    assert _name(prj, b2.id, (35.0, 0.0, 2.0), S_N) == "Concrete"
    assert "Material replaced on 2 faces" in win.statusBar().currentMessage()


def test_the_same_material_needs_the_same_tile_size(qapp):
    win, b = _setup(qapp)
    prj = win.project
    win.t_source.setCurrentText("Brick")
    assert _paint_face(win, b.id, S_PT, S_N)
    win.t_w.setValue(win.t_w.value() * 2)
    assert _paint_face(win, b.id, E_PT, E_N)  # brick, but bricks twice as big: another material
    win.t_source.setCurrentText("Concrete")
    assert _paint_face(win, b.id, S_PT, S_N, ctrl=True)
    assert _name(prj, b.id, E_PT, E_N) == "Brick"


def test_a_picture_is_not_painted_a_click_takes_it(qapp, tmp_path):
    from test_map_texture_copy import _add_geotiff_ground_model

    win, _b = _setup(qapp)
    gm = _add_geotiff_ground_model(win.project, tmp_path)
    win.t_source.setCurrentText("Brick")
    before = np.asarray(gm.parts[0].image).copy()
    hit = {"bid": None, "mid": gm.id, "pos": np.array([0.0, 0.0, 0.005]), "normal": np.array([0.0, 0.0, 1.0]),
           "part": 0, "roof": False}
    assert win._paint_part_click(hit) is True
    assert np.array_equal(np.asarray(gm.parts[0].image), before)  # not painted with Brick
    assert win.map_piece_active() or win.is_projected_map_paint_active()  # taken as the paint: not nothing


def test_sampling_an_unpainted_face_gives_default_and_default_takes_paint_off(qapp):
    win, b = _setup(qapp)
    prj = win.project
    win.t_source.setCurrentText("Brick")
    assert _paint_face(win, b.id, S_PT, S_N)
    assert _paint_face(win, b.id, E_PT, E_N)
    hit = {"bid": b.id, "mid": None, "pos": np.array(W_PT), "normal": np.array(W_N), "roof": False,
           "face_key": prj.face_key_at(b.id, W_PT, W_N)}
    assert win.sample_material(hit) and win._ig_default
    assert _paint_face(win, b.id, S_PT, S_N)
    assert _name(prj, b.id, S_PT, S_N) is None and _name(prj, b.id, E_PT, E_N) == "Brick"
    prj.undo()
    assert _name(prj, b.id, S_PT, S_N) == "Brick"
    hit["pos"], hit["normal"], hit["face_key"] = np.array(E_PT), np.array(E_N), prj.face_key_at(b.id, E_PT, E_N)
    assert win.sample_material(hit) and not win._ig_default
    assert win.statusBar().currentMessage() == inge_paint.SAMPLED
    win._ig_default = True
    win.t_source.setCurrentText("Concrete")  # a material chosen in the panel ends Default
    assert not win._ig_default


def test_default_on_a_face_of_a_painted_surface_keeps_the_rest(qapp):
    win, b = _setup(qapp)
    prj = win.project
    win.t_source.setCurrentText("Brick")
    assert _paint_face(win, b.id, S_PT, S_N, shift=True, ctrl=True)  # every plain wall -> the walls' own brick
    assert prj.building_textures.get(b.id, {}).get("walls") is not None
    win._ig_default = True
    assert _paint_face(win, b.id, E_PT, E_N)
    assert _name(prj, b.id, E_PT, E_N) is None
    assert [_name(prj, b.id, p, n) for p, n in ((S_PT, S_N), (N_PT, N_N), (W_PT, W_N))] == ["Brick"] * 3


def test_a_closed_group_is_painted_as_a_whole_keeping_own_materials(qapp):
    win, b = _setup(qapp)
    prj = win.project
    b2 = prj.add_building(box(12, 0, 20, 8), 4.0, base_z=0.0)
    win._after_model_change()
    win.t_source.setCurrentText("Brick")
    assert _paint_face(win, b.id, S_PT, S_N)  # its own material
    prj.make_group([b.id, b2.id], [], name="Shops")
    win._after_model_change()
    win.set_mode("paint")
    win.t_source.setCurrentText("Concrete")
    assert _paint_face(win, b.id, E_PT, E_N)
    assert _name(prj, b.id, S_PT, S_N) == "Brick"
    assert _name(prj, b.id, E_PT, E_N) == "Concrete" and _name(prj, b.id, R_PT, R_N) == "Concrete"
    assert _name(prj, b2.id, (16.0, 0.0, 2.0), S_N) == "Concrete"
    assert "painted as a whole" in win.statusBar().currentMessage()


def test_a_group_whose_faces_all_have_their_own_material_is_left(qapp):
    win, b = _setup(qapp)
    prj = win.project
    win.t_source.setCurrentText("Brick")
    for fk, _k in prj.building_face_keys(b.id):
        prj.building_face_textures.setdefault(b.id, {})[fk] = prj.building_face_textures.get(b.id, {}).get(fk) \
            or __import__("postterra_sketchmapper.project", fromlist=["SurfaceTexture"]).SurfaceTexture(
                np.zeros((2, 2, 3), np.uint8), 1.0, 1.0, "Own")
    b2 = prj.add_building(box(12, 0, 20, 8), 4.0, base_z=0.0)
    for fk, _k in prj.building_face_keys(b2.id):
        prj.building_face_textures.setdefault(b2.id, {})[fk] = prj.building_face_textures[b.id]["roof:0"]
    win._after_model_change()
    prj.make_group([b.id, b2.id], [], name="Shops")
    win._after_model_change()
    win.set_mode("paint")
    assert _paint_face(win, b.id, E_PT, E_N)
    assert _name(prj, b.id, E_PT, E_N) == "Own"
    assert "every face has its own material" in win.statusBar().currentMessage()


def test_alt_tap_toggles_the_eyedropper_and_alt_with_a_key_does_not(qapp):
    win, _b = _setup(qapp)
    tap = win._ig_alt_tap
    vtk = win.plotter.interactor

    def key(kind, k):
        return QtGui.QKeyEvent(kind, k, Qt.AltModifier if k == Qt.Key_Alt or kind == QtCore.QEvent.KeyPress
                               else Qt.NoModifier)

    tap.eventFilter(vtk, key(QtCore.QEvent.KeyPress, Qt.Key_Alt))
    assert win._ig_cursor_on  # the eyedropper shows while Alt is down
    assert tap.eventFilter(vtk, key(QtCore.QEvent.KeyRelease, Qt.Key_Alt)) is True
    assert win._sample_pick_mode and win._ig_cursor_on
    tap.eventFilter(vtk, key(QtCore.QEvent.KeyPress, Qt.Key_Alt))
    tap.eventFilter(vtk, key(QtCore.QEvent.KeyRelease, Qt.Key_Alt))
    assert not win._sample_pick_mode and not win._ig_cursor_on
    tap.eventFilter(vtk, key(QtCore.QEvent.KeyPress, Qt.Key_Alt))
    tap.eventFilter(vtk, key(QtCore.QEvent.KeyPress, Qt.Key_S))  # Alt+S: a shortcut, not a tap
    assert tap.eventFilter(vtk, key(QtCore.QEvent.KeyRelease, Qt.Key_Alt)) is False
    assert not win._sample_pick_mode
    win.toggle_eyedropper()
    win.set_mode("select")
    assert not win._sample_pick_mode and not win._ig_cursor_on


def test_the_face_under_the_mouse_is_marked_orange_and_the_mark_ends_with_the_tool(qapp):
    win, b = _setup(qapp)
    prj = win.project
    s = prj.view_solid(b.id)
    f = s.face_at(np.array(S_PT), np.array(S_N), tol=0.1)
    with mock.patch.object(win, "_face_under", return_value={"bid": b.id, "solid": s, "face": f,
                                                             "pos": np.array(S_PT), "normal": np.array(S_N)}):
        win._paint_hover(100, 100)
    a = win.plotter.actors.get(inge_paint.HOVER_NAME)
    assert a is not None and a.GetMapper().GetInput().n_cells == 2  # the wall's two triangles
    with mock.patch.object(win, "_face_under", return_value=None):  # a closed group, a picture, the sky
        win._paint_hover(100, 100)
    assert inge_paint.HOVER_NAME not in win.plotter.actors
    with mock.patch.object(win, "_face_under", return_value={"bid": b.id, "solid": s, "face": f,
                                                             "pos": np.array(S_PT), "normal": np.array(S_N)}):
        win._paint_hover(100, 100)
    win.set_mode("select")
    assert inge_paint.HOVER_NAME not in win.plotter.actors


def test_picking_paint_opens_with_copy_from_map_or_face_on_but_a_chosen_material_paints_at_once(qapp):
    win, b = _setup(qapp)
    prj = win.project
    act = win.tool_actions["paint"]
    win.set_mode("select")
    act.trigger()  # the Paint tool picked (its button or B): Copy from Map / Face is on, the button shows it
    assert win.click_mode == "paint" and win._sample_pick_mode and win.copy_tex_btn.isChecked() and win._ig_cursor_on
    win.set_mode("select")
    assert not win._sample_pick_mode and not win.copy_tex_btn.isChecked()
    win.choose_material("Concrete")  # a swatch in the Materials panel: Paint with it at once
    assert win.click_mode == "paint" and not win._sample_pick_mode
    assert _paint_face(win, b.id, S_PT, S_N) and _name(prj, b.id, S_PT, S_N) == "Concrete"
    win.set_mode("select")
    act.trigger()
    assert win._sample_pick_mode
    win.t_source.setCurrentText("Brick")  # a material chosen while Paint is on: that is painted now
    assert not win._sample_pick_mode
    win.set_mode("select")
    act.trigger()
    hit = {"bid": b.id, "mid": None, "pos": np.array(S_PT), "normal": np.array(S_N), "roof": False,
           "face_key": prj.face_key_at(b.id, S_PT, S_N)}
    iren = win.plotter.iren.interactor
    with mock.patch.object(win, "_model_hit", return_value=hit), \
            mock.patch.object(iren, "GetControlKey", return_value=0), \
            mock.patch.object(iren, "GetShiftKey", return_value=0):
        assert win._paint_click(100, 100)  # the first click copies the concrete wall
        assert not win._sample_pick_mode and win.t_source.currentText() == "Concrete"
        hit["pos"], hit["normal"] = np.array(E_PT), np.array(E_N)
        hit["face_key"] = prj.face_key_at(b.id, E_PT, E_N)
        assert win._paint_click(100, 100)  # the next one paints with it
    assert _name(prj, b.id, E_PT, E_N) == "Concrete"
