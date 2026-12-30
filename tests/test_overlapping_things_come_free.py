"""What already overlaps something when it is taken moves freely; what it did not overlap still stops it."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import overlap
from test_click_drags import aim, event, no_snap, px, win  # noqa: F401 (win: a fixture)
from test_no_model_overlap import _add_box_model


def scene(win, *houses, model=None):
    """Houses put in as an old file has them: nobody asks whether they overlap."""
    ids = [win.project.add_building(box(*h[:4]), h[4], base_z=0.0).id for h in houses]
    m = None if model is None else _add_box_model(win.project, *model).id
    win._after_model_change()
    aim(win, (5, -30, 30), (5, 3, 0))
    no_snap(win)
    return (ids, m)


def x0(win, bid):
    return win.project.building(bid).polygon.bounds[0]


def drag(win, a, b, steps=4):
    """Pressed on the point *a* of the scene, moved to *b* in *steps*, still held."""
    p, q = np.array(px(win, a), float), np.array(px(win, b), float)
    event(win, "MouseMoveEvent", p)
    event(win, "LeftButtonPressEvent", p)
    for k in range(1, steps + 1):
        event(win, "MouseMoveEvent", p + (q - p) * k / steps)
    return q


def drop(win, q):
    """Let go; Move holds on to the thing until the second click."""
    event(win, "LeftButtonReleaseEvent", q)
    if win._drag is not None:
        event(win, "LeftButtonPressEvent", q)
        event(win, "LeftButtonReleaseEvent", q)
    assert win._drag is None


def test_a_house_in_another_one_is_dragged_a_little(win):
    (a, b), _ = scene(win, (0, 0, 4, 4, 3), (3.5, 0, 8, 4, 3))
    win.set_mode("movebld")
    drop(win, drag(win, (6, 2, 3), (6.2, 2, 3)))
    assert x0(win, b) == pytest.approx(3.7, abs=0.05) and x0(win, a) == 0


def test_once_clear_it_is_stopped_again(win):
    (a, b), _ = scene(win, (0, 0, 4, 4, 3), (3.5, 0, 8, 4, 3))
    win.set_mode("movebld")
    drop(win, drag(win, (6, 2, 3), (7.5, 2, 3)))
    assert x0(win, b) == pytest.approx(5.0, abs=0.05)
    drop(win, drag(win, (7, 2, 3), (4, 2, 3)))
    assert x0(win, b) == pytest.approx(4.0, abs=0.02)


def test_the_others_still_stop_it(win):
    (_a, b, c), _ = scene(win, (0, 0, 4, 4, 3), (3.5, 0, 8, 4, 3), (9, 0, 12, 4, 3))
    win.set_mode("movebld")
    drop(win, drag(win, (6, 2, 3), (8, 2, 3)))
    assert win.project.building(b).polygon.bounds[2] == pytest.approx(9.0, abs=0.02) and x0(win, c) == 9


def test_a_model_partly_in_a_house(win):
    (_a,), m = scene(win, (0, 0, 4, 4, 3), model=(3.5, 1, 6, 3, 0, 4))
    win.set_mode("movebld")
    drop(win, drag(win, (5, 2, 4), (5.3, 2, 4)))
    assert win.project.model(m).bounds()[0][0] == pytest.approx(3.8, abs=0.05)


def test_arrow_keys(win):
    from PySide6.QtCore import Qt

    (_a, b), _ = scene(win, (0, 0, 4, 4, 3), (3.5, 0, 8, 4, 3))
    win.set_mode("select")
    win._set_selection({b}, set())
    win.nudge_selection(Qt.Key_Right)
    assert 3.5 < x0(win, b) < 4


@pytest.mark.parametrize("held", (True, False))
@pytest.mark.parametrize("typed, moved", (("0.2", True), ("6", False)))
def test_a_typed_distance(win, typed, moved, held):
    (_a, b, _c), _ = scene(win, (0, 0, 4, 4, 3), (3.5, 0, 8, 4, 3), (10, 0, 12, 4, 3))
    win.set_mode("movebld")
    q = drag(win, (6, 2, 3), (6.4, 2, 3))
    event(win, "LeftButtonReleaseEvent", q) if held else drop(win, q)
    assert (win._drag is not None) == held
    was = x0(win, b)
    win._cmd_submit(typed)
    assert x0(win, b) == pytest.approx(3.7 if moved else was, abs=0.02)


@pytest.mark.parametrize("typed, moved", (("0.2,0,0", True), ("4,0,0", False)))
def test_a_typed_vector(win, typed, moved):
    (_a, b, _c), _ = scene(win, (0, 0, 4, 4, 3), (3.5, 0, 8, 4, 3), (10, 0, 12, 4, 3))
    win.set_mode("select")
    win._set_selection({b}, set())
    assert win._freemove_typed(typed)
    assert x0(win, b) == pytest.approx(3.7 if moved else 3.5, abs=1e-6)


def test_a_model_lifted_out_of_a_house(win):
    (_a,), m = scene(win, (0, 0, 4, 4, 3), model=(1, 1, 2, 2, 1, 2))
    win.set_mode("select")
    win._set_selection(set(), {m})
    win.set_selected_models_elevation(1.5)
    assert win.project.model(m).bounds()[0][2] == pytest.approx(1.5)


def test_rotate_and_scale_checks(win):
    (a, b, c), _ = scene(win, (0, 0, 4, 4, 3), (3.5, 0, 8, 4, 3), (8.5, 0, 12, 4, 3))
    prj = win.project
    for kind, how, stopped in (("rotate", 0.02, 0.7), ("scale", 1.05, 1.6)):  # (0.7: a corner points at the third house)
        win.set_mode("rotatebld" if kind == "rotate" else "scalebld")
        win._set_selection({b}, set())
        assert win._begin_item_drag({"bid": b, "mid": None, "pos": np.array([5.75, 2.0, 3.0])})
        d = win._drag
        moving, static = win._overlap_drag_cache(d, d["ids"], d["mids"])
        from postterra_sketchmapper.project import _rotation_z, _scaling

        def there(v):
            t = _rotation_z(np.degrees(v), (5.75, 2.0)) if kind == "rotate" else _scaling(v, (5.75, 2.0, 0.0))
            return [overlap.transform_collider(k, t) for k in moving]

        zero = 0.0 if kind == "rotate" else 1.0
        assert overlap.clamp_param(there, how, static, zero=zero)[:2] == (how, False), kind
        got, clamped, name = overlap.clamp_param(there, stopped, static, zero=zero)
        assert clamped and got != zero and str(c) in name, kind
        win._end_drag()
    assert a in {x.id for x in prj.buildings}


def test_the_wall_of_a_house_in_another_one_is_pushed(win):
    (_a, b), _ = scene(win, (0, 0, 4, 4, 3), (3.5, 0, 8, 4, 3))
    d = {"kind": "face", "ids": [b], "pos": np.array([8.0, 2.0, 1.0]), "normal": np.array([1.0, 0, 0]),
         "dir": np.array([1.0, 0, 0]), "soft": 20.0, "base": win.project.item_pose([b], [])}
    assert win._overlap_clamp_face_t(d, 0.5) == (0.5, None)


def test_a_roof_goes_up_past_what_pokes_through_it_but_not_into_what_is_above(win):
    (a,), _m = scene(win, (0, 0, 6, 4, 3), model=(1, 1, 2, 2, 1, 5))
    b = win.project.building(a)
    assert win._overlap_clamp_height(b, 4.0) == (4.0, None)
    _add_box_model(win.project, 3, 1, 4, 2, 6, 8, name="Above")
    h, name = win._overlap_clamp_height(b, 9.0)
    assert h == pytest.approx(6.0) and "Above" in name


def test_what_stands_on_a_lower_part_still_stops_that_part():
    """The part's own column counts, not the whole building's box."""
    chair = overlap.collider_from_polygon(box(1, 1, 2, 2), 3.0, 5.0, name="Chair")
    assert overlap.clamp_push_z(box(0, 0, 4, 4), 0.0, 3.0, 1.0, [chair]) == (0.0, "Chair")


def test_a_copy_is_not_dropped_in_its_original(win, monkeypatch):
    (a,), _ = scene(win, (0, 0, 4, 4, 3))
    win.set_mode("movebld")
    monkeypatch.setattr(win, "_copy_wanted", lambda: True)
    q = drag(win, (2, 2, 3), (3, 2, 3))
    assert x0(win, win._drag["ids"][0]) == pytest.approx(0, abs=1e-6)  # waits until it is clear
    q = np.array(px(win, (7, 2, 3)), float)
    event(win, "MouseMoveEvent", q)
    assert x0(win, win._drag["ids"][0]) == pytest.approx(5.0, abs=0.05)
    drop(win, q)
    assert x0(win, a) == 0


def test_the_size_boxes_and_the_commands(win):
    (_a, b, _c), _ = scene(win, (0, 0, 4, 4, 3), (3.5, 0, 8, 4, 3), (10, 0, 12, 4, 3))
    prj = win.project
    base = prj.item_pose([b], [], holes=False)
    prj.move_items([b], [], 0.2, 0, 0)
    assert overlap.check_new_items(prj, [b], [], allow_stack=False, base=base)[0]
    assert not overlap.check_new_items(prj, [b], [], allow_stack=False)[0]  # a new thing may not
    prj.move_items([b], [], 4.0, 0, 0)
    assert not overlap.check_new_items(prj, [b], [], allow_stack=False, base=base)[0]
