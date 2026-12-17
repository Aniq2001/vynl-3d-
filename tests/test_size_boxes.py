"""The size boxes of a finished building (its wall lengths and its height) can be typed into: click a box, type the
size, Enter. A new wall length moves the wall at the far end of that wall (the corner it starts from stays put), so a
box stays square; what is on that far wall (a door, a picture) goes with it."""
import numpy as np
import pytest
from PySide6 import QtCore
from PySide6.QtTest import QTest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project


def _side(b, p, q) -> int:
    """The index of the side of *b*'s outline from corner *p* to corner *q*."""
    ring = np.asarray(b.polygon.exterior.coords)[:, :2]
    for i in range(len(ring) - 1):
        if np.allclose(ring[i], p) and np.allclose(ring[i + 1], q):
            return i
    raise AssertionError(f"no side {p} -> {q} in {ring.tolist()}")


def _corners(b) -> set:
    return {(round(x, 6), round(y, 6)) for x, y in np.asarray(b.polygon.exterior.coords)[:-1, :2]}


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    return p


# ---------------------------------------------------------------- the project: a wall's length, typed
def test_a_typed_wall_length_moves_the_far_wall(prj):
    b = prj.add_building(box(0, 0, 10, 7), 6.0)
    nb = prj.set_wall_length(b.id, _side(b, (0, 0), (10, 0)), 12.0)
    assert _corners(nb) == {(0, 0), (12, 0), (12, 7), (0, 7)}
    assert nb.height == pytest.approx(6.0)


def test_a_shorter_length_brings_the_far_wall_in(prj):
    b = prj.add_building(box(0, 0, 10, 7), 6.0)
    nb = prj.set_wall_length(b.id, _side(b, (10, 0), (10, 7)), 4.5)
    assert _corners(nb) == {(0, 0), (10, 0), (10, 4.5), (0, 4.5)}


def test_a_length_that_would_fold_the_outline_is_refused(prj):
    b = prj.add_building(Polygon([(0, 0), (10, 0), (10, 6), (6, 6), (6, 3), (0, 3)]), 6.0)
    before = _corners(b)
    with pytest.raises(ValueError):
        prj.set_wall_length(b.id, _side(b, (0, 0), (10, 0)), 2.0)  # the right side would cut through the low part
    with pytest.raises(ValueError):
        prj.set_wall_length(b.id, _side(b, (0, 0), (10, 0)), 0.0)
    assert _corners(prj.building(b.id)) == before


def test_a_building_with_shaped_faces_stretches_too(prj):
    b = prj.add_building(box(0, 0, 10, 7), 6.0)
    b = prj.push_pull_face(b.id, (5.0, 3.5, 6.0), (0.0, 0.0, 1.0), 2.0)  # the top pulled up: faces, not a block
    assert b.solid is not None
    nb = prj.set_wall_length(b.id, _side(b, (0, 0), (10, 0)), 12.0)
    assert _corners(nb) == {(0, 0), (12, 0), (12, 7), (0, 7)}
    assert nb.height == pytest.approx(8.0)


def test_a_door_and_a_picture_on_the_far_wall_go_with_it(prj):
    b = prj.add_building(box(0, 0, 10, 7), 6.0)
    _b, door, _m = ds.place_in_wall(prj, "door_panel", b.id, (10.0, 3.5, 1.0), (1.0, 0.0, 0.0))
    far = prj.add_sticker(np.zeros((8, 8, 3), np.uint8), (10.0, 2.0, 4.0), (1.0, 0.0, 0.0), 1.0, name="far")
    near = prj.add_sticker(np.zeros((8, 8, 3), np.uint8), (0.0, 2.0, 4.0), (-1.0, 0.0, 0.0), 1.0, name="near")
    door_x = float(prj.group(door.id).matrix[0, 3])
    _gb, (mid,) = prj.group_items(door.id)
    model_x = float(next(m for m in prj.models if m.id == mid).matrix[0, 3])
    b = prj.building(b.id)
    prj.set_wall_length(b.id, _side(b, (0, 0), (10, 0)), 12.0)
    assert float(prj.group(door.id).matrix[0, 3]) == pytest.approx(door_x + 2.0)
    assert float(next(m for m in prj.models if m.id == mid).matrix[0, 3]) == pytest.approx(model_x + 2.0)  # the door
    assert far.center[0] == pytest.approx(12.0)
    assert near.center[0] == pytest.approx(0.0)


def _solid_xs(b) -> set:
    return {round(float(x), 4) for x in b.solid.vertices[:, 0]}


@pytest.mark.parametrize("length", [9.0, 12.0])
def test_a_recess_in_the_far_wall_keeps_its_depth(prj, length):
    b = prj.add_building(box(0, 0, 10, 7), 6.0)
    square = [(10.0, 2.5, 2.0), (10.0, 4.5, 2.0), (10.0, 4.5, 4.0), (10.0, 2.5, 4.0)]
    b = prj.cut_shape(b.id, (10.0, 3.5, 3.0), (1.0, 0.0, 0.0), square, -0.3)  # a window's recess, 0.3 m deep
    assert _solid_xs(b) == {0.0, 9.7, 10.0}
    nb = prj.set_wall_length(b.id, _side(b, (0, 0), (10, 0)), length)
    assert _solid_xs(nb) == {0.0, round(length - 0.3, 4), length}


def test_a_slightly_out_of_square_outline_moves_its_whole_far_wall(prj):
    b = prj.add_building(Polygon([(0, 0), (10, 0), (9.98, 7), (0, 7)]), 6.0)  # traced: the far wall 2 cm off upright
    nb = prj.set_wall_length(b.id, _side(b, (0, 0), (10, 0)), 12.0)
    assert _corners(nb) == {(0, 0), (12, 0), (11.98, 7), (0, 7)}


def test_groups_of_a_neighbour_or_round_this_building_are_left_alone(prj):
    a = prj.add_building(box(0, 0, 10, 7), 6.0)
    nb = prj.add_building(box(10.4, 0, 15, 7), 6.0)
    g = prj.make_group([nb.id], [])
    held = prj.make_group([a.id], [])
    g_m, held_m = prj.group(g.id).matrix.copy(), prj.group(held.id).matrix.copy()
    prj.set_wall_length(a.id, _side(prj.building(a.id), (0, 0), (10, 0)), 12.0)
    assert np.allclose(prj.group(g.id).matrix, g_m) and _corners(prj.building(nb.id)) == {(10.4, 0), (15, 0), (15, 7), (10.4, 7)}
    a = prj.building(a.id)
    prj.set_wall_length(a.id, _side(a, (12, 7), (0, 7)), 14.0)  # grows the other way, towards the group's corner
    assert np.allclose(prj.group(held.id).matrix, held_m)
    assert _corners(prj.building(a.id)) == {(-2, 0), (12, 0), (12, 7), (-2, 7)}


def test_undo_puts_the_wall_back(prj):
    b = prj.add_building(box(0, 0, 10, 7), 6.0)
    prj.set_wall_length(b.id, _side(b, (0, 0), (10, 0)), 12.0)
    assert prj.undo()
    assert _corners(prj.building(b.id)) == {(0, 0), (10, 0), (10, 7), (0, 7)}


# ---------------------------------------------------------------- the window: click a box, type, Enter
PX = 40.0


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._label_display = lambda p: (float(p[0]) * PX, float(p[1]) * PX)  # the view seen from above, 40 px = 1 m
    b = w.project.add_building(box(0, 0, 10, 7), 6.0)
    w._after_model_change(select=[b.id])
    w.bid = b.id
    yield w
    w._may_close = lambda: True
    w.close()


def _click_box(w, near_xy=None, kind="side"):
    """Click the size box of *kind* (at the wall whose middle is *near_xy*)."""
    boxes = [s for s in w._size_boxes if s.kind == kind and (near_xy is None or np.allclose(s.point[:2], near_xy))]
    assert len(boxes) == 1, w._size_boxes
    x, y = w._label_display(boxes[0].point)
    assert w.click_at(x + 12, y + 5)
    assert w._size_edit is not None
    return w._size_edit[0]


def test_clicking_a_wall_box_and_typing_a_length_changes_that_wall(win):
    editor = _click_box(win, (5.0, 0.0))
    assert editor.text() == "10.00"
    editor.setText("12")
    editor.returnPressed.emit()
    assert win._size_edit is None
    assert _corners(win.project.building(win.bid)) == {(0, 0), (12, 0), (12, 7), (0, 7)}
    assert win._selected_building_ids() == [win.bid]  # still selected: its new boxes are showing


def test_the_height_box_sets_the_height(win):
    editor = _click_box(win, kind="height")
    assert editor.text() == "6.00"
    editor.setText("9 m")
    editor.returnPressed.emit()
    assert win.project.building(win.bid).height == pytest.approx(9.0)


def test_escape_leaves_the_building_as_it_was(win):
    editor = _click_box(win, (10.0, 3.5))
    editor.setText("20")
    QTest.keyClick(editor, QtCore.Qt.Key.Key_Escape)
    assert win._size_edit is None
    assert _corners(win.project.building(win.bid)) == {(0, 0), (10, 0), (10, 7), (0, 7)}


def test_a_wrong_entry_keeps_the_box_open(win):
    editor = _click_box(win, (5.0, 7.0))
    editor.setText("abc")
    editor.returnPressed.emit()
    assert win._size_edit is not None  # still there to put right
    assert _corners(win.project.building(win.bid)) == {(0, 0), (10, 0), (10, 7), (0, 7)}


def test_a_click_away_from_the_boxes_still_selects_as_before(win):
    win._model_hit = lambda x, y: None
    assert not win.click_at(5 * PX, 3.5 * PX + 60)  # inside the building's plan, nowhere near a box
    assert win._size_edit is None


def test_a_press_on_a_size_box_does_not_start_moving_the_building(win):
    """Select can drag what is selected (ui/selectmove.py); a press on one of its size boxes is for typing, so a hand
    that drifts a few pixels before letting go must not move the building."""
    win._model_hit = lambda x, y: {"bid": win.bid, "mid": None, "pos": np.array([x / PX, y / PX, 6.0])}
    wall = [s for s in win._size_boxes if s.kind == "side" and np.allclose(s.point[:2], (5.0, 0.0))][0]
    x, y = win._label_display(wall.point)
    assert not win._begin_select_move(x + 12, y + 5)
    assert win._begin_select_move(5 * PX, 3.5 * PX + 60)  # elsewhere on the selected building: a drag moves it


# ---------------------------------------------------------------- real keys, with the window active (its shortcuts live)
@pytest.fixture
def live(win):
    win.show()
    win.activateWindow()
    QTest.qWaitForWindowActive(win)
    return win


def test_the_enter_key_applies_the_typed_size(live):
    editor = _click_box(live, (5.0, 0.0))
    editor.selectAll()
    QTest.keyClicks(editor, "12")
    QTest.keyClick(editor, QtCore.Qt.Key.Key_Return)  # the window's "finish polygon" shortcut must not take it
    assert live._size_edit is None
    assert _corners(live.project.building(live.bid)) == {(0, 0), (12, 0), (12, 7), (0, 7)}


def test_the_esc_key_closes_the_box(live):
    editor = _click_box(live, (5.0, 0.0))
    QTest.keyClicks(editor, "20")
    QTest.keyClick(editor, QtCore.Qt.Key.Key_Escape)
    assert live._size_edit is None
    assert _corners(live.project.building(live.bid)) == {(0, 0), (10, 0), (10, 7), (0, 7)}


def test_arrow_keys_in_the_box_do_not_nudge_the_building(live):
    editor = _click_box(live, (5.0, 0.0))
    for key in (QtCore.Qt.Key.Key_Up, QtCore.Qt.Key.Key_Down, QtCore.Qt.Key.Key_Left, QtCore.Qt.Key.Key_Right):
        QTest.keyClick(editor, key)
    assert live._size_edit is not None
    assert _corners(live.project.building(live.bid)) == {(0, 0), (10, 0), (10, 7), (0, 7)}


def test_a_building_hidden_by_its_labels_can_still_be_moved(win):
    """Small on the screen: in Move the press goes to the building, in Select the labels can still be typed into."""
    b = win.project.buildings[0]
    win._set_selection({b.id}, set())
    cam = win.plotter.camera
    x0, y0, x1, y1 = b.polygon.bounds
    mid = ((x0 + x1) / 2, (y0 + y1) / 2, b.z_base + b.height)

    def labelled(far):
        cam.focal_point = mid
        cam.position = (mid[0], mid[1] - far, mid[2] + far)
        win.plotter.renderer.ResetCameraClippingRange()
        box = next(v for v in win._size_boxes if v.kind == "side")
        rect = next(r for v, r in win._size_box_rects() if v is box)
        return (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2, win._label_display(mid)

    *_, (mx, my) = labelled(2000.0)
    win.click_mode = "select"
    assert any(r[0] <= mx <= r[2] and r[1] <= my <= r[3] for _, r in win._size_box_rects()), "labels are over it"
    assert win._size_box_at(mx, my) is not None
    win.click_mode = "movebld"
    assert win._size_box_at(mx, my) is None and not win._size_box_press(mx, my)
    lx, ly, _ = labelled(40.0)  # near: the labels take the press as before
    assert win._size_box_at(lx, ly) is not None
