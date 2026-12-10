"""Rotate turns anything in the window (ui/turntools.py): the arrows tilt models, a press on a dimension, guide,
the selected sticker or the section plane turns just that, and the scan turns with Turn the scan (all undoable
except guides and the section plane, which are not part of the design's undo)."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper.loaders import MeshPart, PointCloud


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _front_view(w, monkeypatch, hit=None):
    """Looking along +y: screen (x, y) is the point (x / 100, -50, y / 100) and beyond."""
    monkeypatch.setattr(w, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(w, "_display_ray", lambda x, y: (np.array([x / 100.0, -50.0, y / 100.0]),
                                                         np.array([0.0, 1.0, 0.0])))
    monkeypatch.setattr(w, "_model_hit", lambda x, y: None if hit is None else dict(
        hit, pos=np.array([x / 100.0, 0.0, y / 100.0]), normal=np.array([0.0, -1.0, 0.0])))
    monkeypatch.setattr(w, "_snap_step", lambda: 0.0)


def _top_view(w, monkeypatch):
    """Looking straight down: screen (x, y) is the ground point (x / 100, y / 100)."""
    monkeypatch.setattr(w, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(w, "_display_ray", lambda x, y: (np.array([x / 100.0, y / 100.0, 50.0]),
                                                         np.array([0.0, 0.0, -1.0])))
    monkeypatch.setattr(w, "_model_hit", lambda x, y: None)
    monkeypatch.setattr(w, "_snap_step", lambda: 0.0)


def _drag(w, path):
    (x0, y0), *rest = path
    assert w._begin_drag(x0, y0)
    for x, y in rest:
        w._drag_update(x, y)
    w._end_drag()


def _bar_model(w):
    v = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 2)], float)  # 2 m along red
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int64)
    m = w.project._add_geo_model("Bar", [MeshPart(vertices=v, faces=f, name="bar")], "solid")
    w._after_model_change()
    return m


def test_the_left_arrow_tilts_a_model_round_the_green_axis_and_typing_makes_it_exact(win, monkeypatch):
    m = _bar_model(win)
    _front_view(win, monkeypatch, hit={"bid": None, "mid": m.id})
    win.set_mode("rotatebld")
    assert win.arrow_lock(Qt.Key_Left)
    steps = len(win.project._undo)
    _drag(win, [(200, 50), (100, 150)])  # round the middle (1, 0.5, 0.5): from +red to +blue
    lo, hi = win.project.model(m.id).bounds()
    assert np.allclose(hi - lo, (1, 1, 2), atol=1e-6)  # stood on its end
    assert len(win.project._undo) == steps + 1
    assert win._typed_after_drag("45")
    lo, hi = win.project.model(m.id).bounds()
    assert hi[2] - lo[2] == pytest.approx((2 + 1) / np.sqrt(2))
    win.undo()
    lo, hi = win.project.model(m.id).bounds()
    assert np.allclose(lo, (0, 0, 0)) and np.allclose(hi, (2, 1, 1))


def test_the_same_arrow_again_goes_back_to_the_blue_axis_and_a_new_tool_starts_on_blue(win):
    win.set_mode("rotatebld")
    win.arrow_lock(Qt.Key_Right)
    assert win._turn_axis_now() == "x"
    win.arrow_lock(Qt.Key_Right)
    assert win._turn_axis_now() == "z"
    win.arrow_lock(Qt.Key_Left)
    win.set_mode("select")
    win.set_mode("rotatebld")
    assert win._turn_axis_now() == "z"


def test_buildings_stay_upright_when_an_arrow_asks_for_a_tilt(win, monkeypatch):
    b = win.project.add_building(box(0, 0, 4, 2), 3.0, base_z=0.0)
    win._after_model_change(select=[b.id])
    _front_view(win, monkeypatch, hit={"bid": b.id, "mid": None})
    monkeypatch.setattr(win, "_loose", lambda bid: False)
    win.set_mode("rotatebld")
    win.arrow_lock(Qt.Key_Right)
    _drag(win, [(300, 100), (100, 250)])
    assert win.project.building(b.id).polygon.equals(box(0, 0, 4, 2))
    assert win.project.building(b.id).base_z == 0.0


def test_a_press_on_a_dimension_turns_just_it_round_its_middle(win, monkeypatch):
    _top_view(win, monkeypatch)
    i = win.project.add_dimension((0, 0, 0), (10, 0, 0), (0, -1, 0))
    monkeypatch.setattr(win, "_dimension_near", lambda x, y, pixels=10: 0)
    win.set_mode("rotatebld")
    steps = len(win.project._undo)
    _drag(win, [(900, 0), (500, 400)])  # round (5, 0): +90°
    d = win.project.dimensions[i]
    assert np.allclose(d["a"], (5, -5, 0)) and np.allclose(d["b"], (5, 5, 0))
    assert len(win.project._undo) == steps + 1
    assert win._typed_after_drag("180")
    assert np.allclose(win.project.dimensions[i]["a"], (10, 0, 0))
    win.undo()
    assert np.allclose(win.project.dimensions[i]["a"], (0, 0, 0))


def test_a_press_on_the_selected_sticker_turns_it_on_its_wall(win, monkeypatch):
    b = win.project.add_building(box(0, 0, 10, 4), 6.0, base_z=0.0)
    win._after_model_change()
    st = win.project.add_sticker(np.full((8, 8, 4), 255, np.uint8), (5.0, 0.0, 3.0), (0.0, -1.0, 0.0), 2.0)
    win._after_model_change()
    win._select_sticker(st)
    _front_view(win, monkeypatch, hit={"bid": b.id, "mid": None})
    monkeypatch.setattr(win, "_dimension_near", lambda x, y, pixels=10: None)
    monkeypatch.setattr(win, "_sticker_at", lambda x, y: st)
    win.set_mode("rotatebld")
    r0 = st.rotation
    _drag(win, [(500, 400), (600, 300)])  # from straight above the middle to its right: a quarter turn
    assert abs((st.rotation - r0 + 180) % 360 - 180) == pytest.approx(90)
    assert win.project.building(b.id).polygon.equals(box(0, 0, 10, 4))  # the wall stayed
    assert win._typed_after_drag("30")
    assert abs((st.rotation - r0 + 180) % 360 - 180) == pytest.approx(30)
    win.undo()
    assert win.project.stickers[0].rotation == pytest.approx(r0)


def test_a_press_on_a_guide_line_turns_it_round_the_point_pressed(win, monkeypatch):
    _top_view(win, monkeypatch)
    win.guides = [{"p": np.array([0.0, 0.0]), "u": np.array([1.0, 0.0]), "z": 0.0}]
    monkeypatch.setattr(win, "_screen_gap", lambda x, y, a, b, ren: 0.0)
    win.set_mode("rotatebld")
    _drag(win, [(300, 0), (300, 200)])
    g = win.guides[0]
    assert np.allclose(np.abs(g["u"]), (0, 1))
    assert abs(float((np.array([3.0, 0.0]) - g["p"]) @ np.array([-g["u"][1], g["u"][0]]))) < 1e-9  # through (3, 0)


def test_a_press_on_the_section_plane_edge_turns_the_plane(win, monkeypatch):
    _top_view(win, monkeypatch)
    win.set_section((5.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    monkeypatch.setattr(win, "_screen_gap", lambda x, y, a, b, ren: 0.0)
    win.set_mode("rotatebld")
    _drag(win, [(500, 300), (200, 0)])  # round (5, 0): +90°
    assert np.allclose(win.section["normal"], (0, 1, 0)) and np.allclose(win.section["origin"], (5, 0, 0))


def test_turn_the_scan_by_command_then_undo_puts_it_back(win):
    pc = PointCloud(points=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 1.0], [10.0, 4.0, 2.0]]))
    win._data_loaded(pc, "scan.las", "auto", "auto")
    win.run_command("turnscan")
    win._cmd_submit("90")
    assert not win.command_running
    assert np.allclose(win.project.points_data.points[0], (7, -3, 0))  # round the middle (5, 2)
    assert np.allclose(win.points_actor.GetBounds()[:4], (3, 7, -3, 7))  # drawn where it now is
    win.undo()
    assert np.allclose(win.project.points_data.points[0], (0, 0, 0))
    assert np.allclose(win.points_actor.GetBounds()[:4], (0, 10, 0, 4))


def test_tilt_command_tilts_the_selected_model(win):
    m = _bar_model(win)
    win.selected_models = {m.id}
    win._model_selection_changed()
    win.run_command("tilt")
    win._cmd_submit("green")
    win._cmd_submit("90")
    assert not win.command_running
    lo, hi = win.project.model(m.id).bounds()
    assert np.allclose(lo, (0.5, 0, -0.5)) and np.allclose(hi, (1.5, 1, 1.5))  # on its end round (1, 0.5, 0.5)
