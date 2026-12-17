"""Placed stickers: selected again at any time (also after Done), moved freely along the walls, scaled and stretched
with grips, exact typed sizes, and the Stickers in scene panel (ui/stickertools.py, handles.py).

Off screen the 3D view has no size, so picking is faked: screen point (x, y) is the point (x / 10, 0, y / 10) on the
south wall of a 12 × 8 m block, and past x = 120 the block's east wall."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.handles import (MIN_SIZE, grip_centre, grip_resize, sticker_handles,
                                            sticker_side_handles)
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.texturing import decal_frame
from postterra_sketchmapper.ui.stickertools import parse_sticker_size, sticker_where

SOUTH = (0, -1, 0)  # seen from the south: right is +x, up is +z


# ------------------------------------------------------------------------------------------------ the grips
def test_a_corner_scales_the_sticker_and_the_opposite_corner_stays():
    c, w, h = grip_resize((0, 0, 0), SOUTH, 0, 4, 2, 2, (3, 0, 1.5))
    assert (w, h) == pytest.approx((5, 2.5))
    before, _ = sticker_handles((0, 0, 0), SOUTH, 4, 2, 0)
    after, _ = sticker_handles(c, SOUTH, w, h, 0)
    assert np.allclose(after[0], before[0])  # bottom-left held still while top-right was pulled


def test_a_corner_keeps_the_shape_whichever_way_the_mouse_goes():
    for point in [(3, 0, 0.0), (1, 0, 3.0), (2.5, 0, 1.2)]:
        _c, w, h = grip_resize((0, 0, 0), SOUTH, 0, 4, 2, 2, point)
        assert h / w == pytest.approx(0.5)


def test_shift_stretches_from_a_corner():
    c, w, h = grip_resize((0, 0, 0), SOUTH, 0, 4, 2, 2, (3, 0, 0.5), keep_aspect=False)
    assert (w, h) == pytest.approx((5, 1.5))
    assert np.allclose(sticker_handles(c, SOUTH, w, h, 0)[0][0], (-2, 0, -1))


def test_a_side_grip_stretches_one_way_only():
    c, w, h = grip_resize((0, 0, 0), SOUTH, 0, 4, 2, 6, (3, 0, 0.7))  # the right side
    assert (w, h) == pytest.approx((5, 2)) and c[0] - w / 2 == pytest.approx(-2) and c[2] == pytest.approx(0)
    c, w, h = grip_resize((0, 0, 0), SOUTH, 0, 4, 2, 7, (0.3, 0, 2))  # the top
    assert (w, h) == pytest.approx((4, 3)) and c[2] - h / 2 == pytest.approx(-1) and c[0] == pytest.approx(0)


def test_ctrl_scales_about_the_middle():
    c, w, h = grip_resize((0, 0, 0), SOUTH, 0, 4, 2, 2, (3, 0, 1.5), about_centre=True)
    assert (w, h) == pytest.approx((6, 3)) and np.allclose(c, 0)


def test_a_grip_pulled_past_the_other_side_never_turns_the_sticker_inside_out():
    _c, w, h = grip_resize((0, 0, 0), SOUTH, 0, 4, 2, 6, (-5, 0, 0))
    assert w == pytest.approx(MIN_SIZE) and h == pytest.approx(2)
    _c, w, h = grip_resize((0, 0, 0), SOUTH, 0, 4, 2, 2, (-5, 0, -5))
    assert min(w, h) >= MIN_SIZE - 1e-9


def test_grips_follow_a_turned_sticker():
    right, up = decal_frame(SOUTH, 30)[:2]
    _c, w, h = grip_resize((0, 0, 0), SOUTH, 30, 4, 2, 6, right * 3 + up * 0.4)
    assert (w, h) == pytest.approx((5, 2))


def test_side_grips_sit_in_the_middle_of_each_side():
    sides = sticker_side_handles((0, 0, 0), SOUTH, 4, 2, 0)
    assert np.allclose(sides, [(0, 0, -1), (2, 0, 0), (0, 0, 1), (-2, 0, 0)])


def test_a_typed_size_keeps_the_grip_s_opposite_side_still():
    assert np.allclose(grip_centre((0, 0, 0), SOUTH, 0, 4, 2, 2, 6, 3), (1, 0, 0.5))
    assert np.allclose(grip_centre((0, 0, 0), SOUTH, 0, 4, 2, 2, 6, 3, about_centre=True), (0, 0, 0))
    assert np.allclose(grip_centre((0, 0, 0), SOUTH, 0, 4, 2, None, 6, 3), (0, 0, 0))


@pytest.mark.parametrize("text, grip, keep, size", [
    ("2", 2, True, (2, 1)), ("2", 2, False, (2, 2)), ("3", 6, True, (3, 2)), ("3", 7, True, (4, 3)),
    ("2,1", 2, True, (2, 1)), ("2x1", 2, True, (2, 1)), ("150cm x 80cm", 6, True, (1.5, 0.8)),
    ("2x", 2, True, (8, 4)), ("x2", 6, True, (8, 4)), ("/2", 2, True, (2, 1)), ("250cm", None, True, (2.5, 1.25)),
])
def test_typed_sizes(text, grip, keep, size):
    assert parse_sticker_size(text, 4, 2, grip, keep) == pytest.approx(size)


@pytest.mark.parametrize("text", ["abc", "0", "-2", "2,0", "/0"])
def test_a_typed_size_that_is_not_a_size_is_refused(text):
    with pytest.raises(ValueError):
        parse_sticker_size(text, 4, 2, 2, True)


# ------------------------------------------------------------------------------------------------ the project
def _logo():
    img = np.zeros((10, 20, 4), np.uint8)
    img[..., 0], img[..., 3] = 200, 255
    return img


def test_two_copies_of_one_logo_are_two_stickers():
    """Placing the same tile twice gave two stickers that compared their numpy arrays: picking or deleting the
    second one raised, so it could not be selected again."""
    prj = Project()
    prj.add_building(box(0, 0, 12, 8), 6.0, base_z=0.0)
    img = _logo()
    s1 = prj.add_sticker(img, (3, 0, 3), SOUTH, 2.0, name="arrow")
    s2 = prj.add_sticker(img, (8, 0, 3), SOUTH, 2.0, name="arrow")
    assert s2 in prj.stickers and prj.stickers.index(s2) == 1
    prj.remove_sticker(s2)
    assert prj.stickers == [s1]


def test_where_a_sticker_is():
    prj = Project()
    b = prj.add_building(box(0, 0, 12, 8), 6.0, base_z=0.0)
    st = prj.add_sticker(_logo(), (3, 0, 3), SOUTH, 2.0)
    assert sticker_where(prj, st) == f"Building #{b.id} · south wall"
    b.name = "Shop A"
    roof = prj.add_sticker(_logo(), (6, 4, 6), (0, 0, 1), 2.0)
    assert sticker_where(prj, roof) == "Shop A · roof"


# ------------------------------------------------------------------------------------------------ in the window
@pytest.fixture
def win(qapp):
    from PySide6 import QtWidgets

    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w._may_close = lambda *a: True
    w.show()
    for _ in range(10):
        QtWidgets.QApplication.processEvents()
    yield w


def _settle(n=10):
    from PySide6 import QtWidgets

    for _ in range(n):
        QtWidgets.QApplication.processEvents()


def _scene(win):
    """A 12 × 8 × 6 m block, two copies of one logo on its south wall, and picking faked (see the module doc)."""
    prj = win.project
    b = prj.add_building(box(0, 0, 12, 8), 6.0, base_z=0.0)
    win._after_model_change()
    img = _logo()
    s1 = prj.add_sticker(img, (3, 0, 3), SOUTH, 2.0, name="arrow")
    s2 = prj.add_sticker(img, (8, 0, 3), SOUTH, 2.0, name="arrow")
    win.render_stickers()
    win._refresh_placed_list()
    win.set_mode("select")

    def world(x, y):
        return np.array([x / 10.0, 0.0, y / 10.0])

    def sticker_at(x, y):
        p = world(x, y)
        return next((s for s in reversed(prj.stickers) if abs(s.normal[1] + 1) < 1e-6
                     and abs(p[0] - s.center[0]) <= s.width / 2 and abs(p[2] - s.center[2]) <= s.height / 2), None)

    def face_hit(x, y):
        p = world(x, y)
        if p[0] <= 12:
            return {"pos": p, "normal": np.array([0.0, -1.0, 0.0]), "two_sided": False, "bid": b.id, "mid": None}
        return {"pos": np.array([12.0, p[0] - 12.0, p[2]]), "normal": np.array([1.0, 0.0, 0.0]), "two_sided": False,
                "bid": b.id, "mid": None}

    def model_hit(x, y):
        h = face_hit(x, y)
        return {**h, "roof": False, "obj": None, "cell": 0, "part": None}

    win._in_plan = lambda x, y: False
    win._view_at = lambda x, y: win.main_view
    win._size_box_click = lambda x, y: False  # (off screen every size box sits at the same spot)
    win.select_label_at = lambda x, y, **k: False
    win._sticker_at = sticker_at
    win._sticker_face_hit = face_hit
    win._model_hit = model_hit
    win._display_ray = lambda x, y: (world(x, y) + np.array([0.0, -20.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    win._grips_on_screen = lambda st: [np.array([p[0] * 10.0, p[2] * 10.0]) for p in win._grip_points(st)]
    win._sticker_keys = lambda: (False, False)
    return b, s1, s2


def _drag(win, path):
    """Press, move through *path*, release: through the 3D view's own mouse handlers."""
    iren = win.plotter.iren.interactor
    iren.SetEventInformation(int(path[0][0]), int(path[0][1]), 0, 0)
    win._on_left_press(iren, "LeftButtonPressEvent")
    for x, y in path[1:]:
        iren.SetEventInformation(int(x), int(y), 0, 0)
        win._on_mouse_move(iren, "MouseMoveEvent")
    win._on_left_release(iren, "LeftButtonReleaseEvent")
    _settle()


def test_the_second_copy_of_a_logo_can_be_selected_again(win):
    b, s1, s2 = _scene(win)
    win._select_building(b.id)
    assert win.click_at(80, 30)  # on the second arrow
    assert win.current_sticker() is s2
    assert win._selected_building_ids() == []  # just the sticker: Delete takes the sticker, not its building
    assert win._handles_key is not None  # its grips show
    win.click_at(60, 55)  # on the wall, off the stickers: the building, and the sticker is let go
    assert win.current_sticker() is None and win._selected_building_ids() == [b.id]
    assert win._handles_key is None


def test_done_ends_placing_and_the_last_sticker_stays_selected(win):
    b, s1, s2 = _scene(win)
    win.go_to_step(2)
    win.placed_list.setCurrentRow(1)
    win.set_mode("place")
    assert not win.sticker_done_btn.isHidden()
    win.sticker_done_btn.click()
    assert win.click_mode == "select" and win.sticker_done_btn.isHidden()
    assert win.current_sticker() is s2 and win._handles_key is not None
    win.click_at(30, 30)
    assert win.current_sticker() is s1  # any sticker can be picked again


def test_a_press_without_moving_selects_the_sticker(win):
    b, s1, s2 = _scene(win)
    _drag(win, [(30, 30)])
    _settle()
    assert win.current_sticker() is s1 and np.allclose(s1.center, (3, 0, 3))


def test_dragging_a_sticker_moves_it_along_its_wall_in_one_undo_step(win):
    b, s1, s2 = _scene(win)
    steps = len(win.project._undo)
    _drag(win, [(35, 32), (45, 32), (55, 22)])  # pressed off its middle: that point stays under the mouse
    assert np.allclose(s1.center, (5.0, 0, 2.0)) and np.allclose(s1.normal, SOUTH)
    assert win.current_sticker() is s1 and np.allclose(b.polygon.bounds, (0, 0, 12, 8))  # the block stayed
    assert len(win.project._undo) == steps + 1
    win.undo()
    assert np.allclose(win.project.stickers[0].center, (3, 0, 3))


def test_dragging_a_sticker_on_a_selected_building_moves_the_sticker_not_the_building(win):
    b, s1, s2 = _scene(win)
    win._select_building(b.id)
    _drag(win, [(30, 30), (40, 30), (50, 30)])
    assert np.allclose(s1.center, (5, 0, 3)) and np.allclose(b.polygon.bounds, (0, 0, 12, 8))


def test_a_sticker_slides_over_the_corner_onto_the_next_wall(win):
    b, s1, s2 = _scene(win)
    _drag(win, [(80, 30), (100, 30), (150, 30)])  # past the block's corner: its east wall
    assert np.allclose(s2.normal, (1, 0, 0)) and s2.center[0] == pytest.approx(12.0)
    assert s2.center[1] == pytest.approx(3.0) and s2.building_id == b.id and len(s2.decal.faces)


def test_a_typed_distance_makes_the_move_exact(win):
    b, s1, s2 = _scene(win)
    _drag(win, [(30, 30), (40, 30), (45, 30)])
    win._cmd_submit("2")
    assert np.allclose(s1.center, (5, 0, 3))
    steps = len(win.project._undo)
    win.undo()
    assert np.allclose(win.project.stickers[0].center, (3, 0, 3)) and len(win.project._undo) == steps - 1


def test_a_corner_grip_resizes_the_selected_sticker_and_keeps_its_shape(win):
    b, s1, s2 = _scene(win)
    win.click_at(30, 30)
    assert win.current_sticker() is s1
    corners, _ = win._handle_points(s1)
    bottom_left = corners[0].copy()
    steps = len(win.project._undo)
    _drag(win, [(40, 35), (45, 37), (50, 40)])  # the top-right corner, out along its diagonal
    assert s1.width == pytest.approx(3.0) and s1.height == pytest.approx(1.5)
    assert np.allclose(win._handle_points(s1)[0][0], bottom_left)
    assert len(win.project._undo) == steps + 1
    assert win.s_w.value() == pytest.approx(3.0) and win.s_h.value() == pytest.approx(1.5)
    win.undo()
    assert win.project.stickers[0].width == pytest.approx(2.0)


def test_shift_on_a_corner_and_a_side_grip_stretch(win):
    b, s1, s2 = _scene(win)
    win.click_at(30, 30)
    win._sticker_keys = lambda: (True, False)  # Shift held
    _drag(win, [(40, 35), (45, 40), (50, 45)])
    assert (s1.width, s1.height) == pytest.approx((3.0, 2.0))
    win._sticker_keys = lambda: (False, False)
    w0, h0 = s1.width, s1.height
    side = win._grips_on_screen(s1)[7]  # the top
    _drag(win, [tuple(side), tuple(side + (0, 5)), tuple(side + (0, 10))])
    assert s1.width == pytest.approx(w0) and s1.height == pytest.approx(h0 + 1.0)


def test_a_typed_size_after_a_grip(win):
    b, s1, s2 = _scene(win)
    win.click_at(30, 30)
    steps = len(win.project._undo)
    _drag(win, [(40, 35), (45, 37), (50, 40)])
    win._cmd_submit("4")  # metres: the width, the height follows the shape
    assert (s1.width, s1.height) == pytest.approx((4.0, 2.0))
    win._cmd_submit("2,1.5")
    assert (s1.width, s1.height) == pytest.approx((2.0, 1.5))
    assert np.allclose(win._handle_points(s1)[0][0], (2, 0, 2.5))  # bottom-left still where it was
    assert len(win.project._undo) == steps + 1  # the drag and the typed sizes: one undo step
    win.undo()
    assert win.project.stickers[0].width == pytest.approx(2.0)


def test_the_stickers_in_scene_panel_lists_selects_renames_and_deletes(win):
    from postterra_sketchmapper.ui.tray import PANELS

    assert "stickers" in [k for k, *_ in PANELS]
    b, s1, s2 = _scene(win)
    win.open_panel("stickers")
    _settle()
    win.refresh()
    lst = win.stk_list
    assert lst.count() == 2 and win.stk_count.text().startswith("2 stickers")
    assert all(f"Building #{b.id} · south wall" in lst.item(i).text() for i in range(2))
    lst.itemClicked.emit(lst.item(1))
    assert win.current_sticker() is s2
    assert np.allclose(win._main_camera().GetFocalPoint(), s2.center)  # the view turned to it
    win.stk_name.setText("Shop sign")
    win.stk_name.editingFinished.emit()
    assert s2.name == "Shop sign"
    win.refresh()
    assert lst.item(1).text().startswith("Shop sign")
    win.undo()
    win.refresh()
    assert win.project.stickers[1].name == "arrow" and lst.item(1).text().startswith("arrow")
    lst.itemClicked.emit(lst.item(0))
    win.stk_delete_btn.click()
    win.refresh()
    assert len(win.project.stickers) == 1 and lst.count() == 1
    win.undo()
    win.refresh()
    assert lst.count() == 2
    win.click_at(80, 30)  # selected in the view: its row follows
    win.refresh()
    assert lst.currentItem() is not None and lst.currentItem().data(0x0100) == 1
    win.stk_find.setText("zzz")
    assert lst.count() == 0
    win.stk_find.setText("")
    assert lst.count() == 2


def test_the_panel_follows_a_new_scene_and_an_opened_file(win, tmp_path):
    b, s1, s2 = _scene(win)
    path = tmp_path / "two signs.ptsm"
    win.project.save(path)
    win.open_panel("stickers")
    win.new_scene()
    _settle()
    win.refresh()
    assert win.stk_list.count() == 0 and not win.stk_empty.isHidden()
    win._project_opened(Project.open(path), path)
    _settle()
    win.refresh()
    assert win.stk_list.count() == 2 and win.stk_empty.isHidden()
