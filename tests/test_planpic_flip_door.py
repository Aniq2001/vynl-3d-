"""Tests for Flip Door (swing In <-> Out & hinge Left <-> Right) in model, DXF export, and FloorPlanDialog."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from ezdxf import recover
from PySide6 import QtCore, QtGui, QtTest, QtWidgets
from PySide6.QtCore import Qt

from postterra_sketchmapper.planpic.dxf import plan_document, write_dxf
from postterra_sketchmapper.planpic.model import (
    Opening,
    Plan,
    Room,
    Scale,
    Wall,
    default_door_swing_sign_px,
    door_swing_sign_px,
    flip_door_hinge,
    flip_door_swing,
    rooms_from,
)
from postterra_sketchmapper.ui import floorplan_dialog as fpd

FIXTURES = Path(__file__).parent / "data" / "floorplans"
LINE_PLAN = FIXTURES / "line_apartment.png"


def _simple_room_plan(
    *,
    horiz_door: bool = True,
    double: bool = False,
) -> tuple[Plan, Opening]:
    """Single 4 m x 4 m closed room (100 px/m, wall thickness 20 px) with one door."""
    scale = Scale(0.01, 0.01, guessed=False)
    t = 20.0
    if horiz_door:
        d_w = 160.0 if double else 90.0
        d0, d1 = 200.0, 200.0 + d_w
        walls = [
            Wall(100.0, 100.0, 500.0, 100.0, t, exterior=True),
            Wall(100.0, 500.0, d0, 500.0, t, exterior=True),
            Wall(d1, 500.0, 500.0, 500.0, t, exterior=True),
            Wall(100.0, 100.0, 100.0, 500.0, t, exterior=True),
            Wall(500.0, 100.0, 500.0, 500.0, t, exterior=True),
        ]
        door = Opening("door", d0, 500.0, d1, 500.0, t, exterior=True)
    else:
        d_w = 160.0 if double else 90.0
        d0, d1 = 200.0, 200.0 + d_w
        walls = [
            Wall(100.0, 100.0, 500.0, 100.0, t, exterior=True),
            Wall(100.0, 500.0, 500.0, 500.0, t, exterior=True),
            Wall(100.0, 100.0, 100.0, d0, t, exterior=True),
            Wall(100.0, d1, 100.0, 500.0, t, exterior=True),
            Wall(500.0, 100.0, 500.0, 500.0, t, exterior=True),
        ]
        door = Opening("door", 100.0, d0, 100.0, d1, t, exterior=True)

    outside = np.ones((600, 600), dtype=bool)
    outside[100:500, 100:500] = False
    rooms = rooms_from(walls, [door], outside, scale)
    pic = np.full((600, 600, 3), 255, dtype=np.uint8)
    plan = Plan(
        walls=walls,
        openings=[door],
        rooms=rooms,
        scale=scale,
        thickness=t,
        origin_px=(90.0, 510.0),
        picture=pic,
        outside=outside,
    )
    return plan, door


def _arc_endpoints(arc) -> tuple[tuple[float, float], tuple[float, float]]:
    cx, cy = arc.dxf.center.x, arc.dxf.center.y
    r = arc.dxf.radius
    a0 = math.radians(arc.dxf.start_angle)
    a1 = math.radians(arc.dxf.end_angle)
    return (
        (cx + r * math.cos(a0), cy + r * math.sin(a0)),
        (cx + r * math.cos(a1), cy + r * math.sin(a1)),
    )


# ============================================================================== Model tests
def test_opening_defaults_and_normalization():
    op = Opening("door", 10.0, 20.0, 100.0, 20.0, 12.0)
    assert op.exterior is False
    assert op.swing == 1
    assert op.hinge == 0

    op_flipped = Opening("door", 10.0, 20.0, 100.0, 20.0, 12.0, True, swing=-5, hinge=3)
    assert op_flipped.swing == -1
    assert op_flipped.hinge == 1


def test_model_flip_helpers_all_four_states_and_errors():
    plan, door = _simple_room_plan(horiz_door=True)
    win = Opening("window", 200.0, 100.0, 320.0, 100.0, 20.0, exterior=True)
    plan.openings.append(win)

    seen = {(door.swing, door.hinge)}
    assert plan.flip_door_swing(door) == -1
    seen.add((door.swing, door.hinge))
    assert plan.flip_door_hinge(door) == 1
    seen.add((door.swing, door.hinge))
    assert flip_door_swing(door) == 1
    seen.add((door.swing, door.hinge))
    assert seen == {(1, 0), (-1, 0), (-1, 1), (1, 1)}

    # flip_door works with both index and Opening instance
    plan.flip_door(0, swing=True, hinge=True)
    assert (door.swing, door.hinge) == (-1, 0)
    plan.flip_door(door, swing=True)
    assert (door.swing, door.hinge) == (1, 0)

    # Window raises ValueError
    with pytest.raises(ValueError):
        flip_door_swing(win)
    with pytest.raises(ValueError):
        flip_door_hinge(win)
    with pytest.raises(ValueError):
        plan.flip_door(1, swing=True)

    # Undo snapshot preserves swing & hinge
    snap = plan.state()
    plan.flip_door(door, swing=True, hinge=True)
    assert (door.swing, door.hinge) == (-1, 1)
    plan.set_state(snap)
    assert (plan.openings[0].swing, plan.openings[0].hinge) == (1, 0)


def test_door_swing_sign_reverses_when_flipped():
    plan, door = _simple_room_plan(horiz_door=True)
    base = default_door_swing_sign_px(plan, door)
    assert base == -1  # bottom wall door swings upward (-y in px) into room
    assert door_swing_sign_px(plan, door) == -1
    plan.flip_door_swing(door)
    assert door_swing_sign_px(plan, door) == +1


def _two_rooms_with_door() -> tuple[Plan, Opening]:
    """A 2 m and a 5 m wide room with a door in the wall between them."""
    t = 20.0
    walls = [Wall(100, 100, 800, 100, t), Wall(100, 400, 800, 400, t), Wall(100, 100, 100, 400, t),
             Wall(800, 100, 800, 400, t), Wall(300, 100, 300, 200, t), Wall(300, 290, 300, 400, t)]
    door = Opening("door", 300, 200, 300, 290, t)
    plan = Plan(walls, [door], [], Scale(0.01, 0.01, False), t, (90.0, 410.0))
    plan.recompute_rooms()
    return plan, door


@pytest.mark.parametrize("flips", [1, 2])
def test_a_door_the_user_flipped_keeps_its_side(flips):
    """The larger room decides only until the user has: after that a new wall doesn't turn the door round again."""
    plan, door = _two_rooms_with_door()
    assert door_swing_sign_px(plan, door) == +1  # into the larger room, on the right
    for _ in range(flips):
        plan.flip_door_swing(door)
    side = door_swing_sign_px(plan, door)
    assert side == (-1 if flips == 1 else +1)
    plan.add_wall((400, 100), (400, 400))  # the room on the right is the smaller one now
    assert default_door_swing_sign_px(plan, door) == -1
    assert door_swing_sign_px(plan, door) == side
    plan.set_state(plan.state())
    assert door_swing_sign_px(plan, plan.openings[0]) == side
    plan.flip_door_swing(plan.openings[0])  # and it still turns when asked
    assert door_swing_sign_px(plan, plan.openings[0]) == -side


def test_a_door_nobody_flipped_follows_the_rooms():
    plan, door = _two_rooms_with_door()
    plan.add_wall((400, 100), (400, 400))
    assert door_swing_sign_px(plan, door) == -1


# ============================================================================== DXF & 2D 1:1 geometry tests
@pytest.mark.parametrize("horiz_door", [True, False])
def test_dxf_and_canvas_match_1_to_1_across_all_four_states(qapp, tmp_path, horiz_door):
    plan, door = _simple_room_plan(horiz_door=horiz_door)
    dlg = fpd.FloorPlanDialog(None)
    dlg.plan = plan
    dlg.canvas.set_plan(plan, reset_view=True)

    signatures = set()
    for swing in (1, -1):
        for hinge in (0, 1):
            door.swing = swing
            door.hinge = hinge

            # Export DXF and verify it audits completely clean
            out = write_dxf(plan, tmp_path / f"door_{horiz_door}_{swing}_{hinge}.dxf")
            doc, aud = recover.readfile(str(out))
            assert not aud.errors
            assert not aud.fixes

            msp = doc.modelspace()
            lines = list(msp.query('LINE[layer=="DOORS"]'))
            arcs = list(msp.query('ARC[layer=="DOORS"]'))
            assert len(lines) == 1
            assert len(arcs) == 1
            ln, arc = lines[0], arcs[0]

            # Arc is an exact 90-degree sweep with radius == door width (0.9 m)
            sweep = (arc.dxf.end_angle - arc.dxf.start_angle) % 360.0
            assert sweep == pytest.approx(90.0, abs=1e-6)
            assert arc.dxf.radius == pytest.approx(0.9, abs=1e-6)

            # Compare 2D canvas leaf geometry with DXF leaf + arc 1:1
            specs = dlg.canvas._door_leaf_specs(door)
            assert len(specs) == 1
            h_px, c_px, t_px = specs[0]
            h_m = plan.to_metres(*h_px)
            c_m = plan.to_metres(*c_px)
            t_m = plan.to_metres(*t_px)

            assert (ln.dxf.start.x, ln.dxf.start.y) == pytest.approx(h_m, abs=1e-6)
            assert (ln.dxf.end.x, ln.dxf.end.y) == pytest.approx(t_m, abs=1e-6)
            assert (arc.dxf.center.x, arc.dxf.center.y) == pytest.approx(h_m, abs=1e-6)

            # Arc endpoints must match {closed_end, open_tip}
            ep0, ep1 = _arc_endpoints(arc)
            pair_a = math.dist(ep0, c_m) + math.dist(ep1, t_m)
            pair_b = math.dist(ep0, t_m) + math.dist(ep1, c_m)
            assert min(pair_a, pair_b) < 1e-6

            sig = (
                round(ln.dxf.start.x, 4),
                round(ln.dxf.start.y, 4),
                round(ln.dxf.end.x, 4),
                round(ln.dxf.end.y, 4),
                round(arc.dxf.start_angle % 360.0, 2),
                round(arc.dxf.end_angle % 360.0, 2),
            )
            signatures.add(sig)

    # All 4 (swing, hinge) states produce 4 distinct door geometries
    assert len(signatures) == 4
    dlg.close()


def test_double_door_flip_swing_in_dxf():
    plan, door = _simple_room_plan(horiz_door=True, double=True)
    doc_in = plan_document(plan)
    lines_in = list(doc_in.modelspace().query('LINE[layer=="DOORS"]'))
    assert len(lines_in) == 2
    assert all(ln.dxf.end.y > ln.dxf.start.y for ln in lines_in)  # swings inward (+y in DXF)

    plan.flip_door_swing(door)
    doc_out = plan_document(plan)
    lines_out = list(doc_out.modelspace().query('LINE[layer=="DOORS"]'))
    assert len(lines_out) == 2
    assert all(ln.dxf.end.y < ln.dxf.start.y for ln in lines_out)  # swings outward (-y in DXF)


# ============================================================================== UI controls, Undo/Redo, shortcuts, menu
def test_buttons_object_names_tooltips_and_enable_states(qapp):
    dlg = fpd.FloorPlanDialog(None)
    swing_btn = dlg.findChild(QtWidgets.QPushButton, "FlipDoorSwingBtn")
    hinge_btn = dlg.findChild(QtWidgets.QPushButton, "FlipDoorHingeBtn")
    assert swing_btn is dlg.flip_door_swing_btn
    assert hinge_btn is dlg.flip_door_hinge_btn
    assert swing_btn.text() == "Flip Door"
    assert hinge_btn.text() == "Flip Hinge"
    assert swing_btn.toolTip() == "Flip door swing inward / outward (F)"
    assert hinge_btn.toolTip() == "Flip door hinge left / right along wall (Shift+F)"

    # No plan loaded -> disabled
    assert not swing_btn.isEnabled()
    assert not hinge_btn.isEnabled()

    assert dlg.load_picture(LINE_PLAN) is True
    assert not swing_btn.isEnabled()
    assert not hinge_btn.isEnabled()

    # Wall selected -> disabled
    dlg.canvas.set_selected(dlg.plan.walls[0])
    assert not swing_btn.isEnabled()
    assert not hinge_btn.isEnabled()

    # Room selected -> disabled
    dlg.canvas.set_selected(dlg.plan.rooms[0])
    assert not swing_btn.isEnabled()
    assert not hinge_btn.isEnabled()

    # Window selected -> Door<->Window enabled, Flip Door / Flip Hinge disabled
    win = next(o for o in dlg.plan.openings if o.kind == "window")
    dlg.canvas.set_selected(win)
    assert dlg.flip_btn.isEnabled()
    assert not swing_btn.isEnabled()
    assert not hinge_btn.isEnabled()

    # Door selected -> ALL enabled
    door = next(o for o in dlg.plan.openings if o.kind == "door")
    dlg.canvas.set_selected(door)
    assert dlg.flip_btn.isEnabled()
    assert swing_btn.isEnabled()
    assert hinge_btn.isEnabled()

    # Converting selected door to window disables Flip Door / Flip Hinge immediately
    assert dlg.flip_selected() is True
    assert door.kind == "window"
    assert not swing_btn.isEnabled()
    assert not hinge_btn.isEnabled()

    # Converting back to door re-enables them
    assert dlg.flip_selected() is True
    assert door.kind == "door"
    assert swing_btn.isEnabled()
    assert hinge_btn.isEnabled()
    dlg.close()


def test_buttons_cycle_all_four_states_with_undo_redo_and_paint(qapp):
    plan, door = _simple_room_plan(horiz_door=True)
    dlg = fpd.FloorPlanDialog(None)
    dlg.plan = plan
    dlg.canvas.set_plan(plan, reset_view=True)
    dlg.canvas.set_selected(door)
    dlg._refresh_ui()
    dlg.show()
    qapp.processEvents()

    assert (door.swing, door.hinge) == (1, 0)

    # Click Flip Door -> (-1, 0)
    dlg.flip_door_swing_btn.click()
    assert (door.swing, door.hinge) == (-1, 0)
    assert dlg.canvas.selected is door
    assert dlg.undo_btn.isEnabled()
    pix1 = dlg.canvas.grab()
    assert not pix1.isNull()

    # Click Flip Hinge -> (-1, 1)
    dlg.flip_door_hinge_btn.click()
    assert (door.swing, door.hinge) == (-1, 1)
    assert dlg.canvas.selected is door
    pix2 = dlg.canvas.grab()
    assert not pix2.isNull()

    # Click Flip Door -> (1, 1)
    dlg.flip_door_swing_btn.click()
    assert (door.swing, door.hinge) == (1, 1)
    pix3 = dlg.canvas.grab()
    assert not pix3.isNull()

    # Undo back step by step: (1, 1) -> (-1, 1) -> (-1, 0) -> (1, 0)
    assert dlg.undo() is True
    assert (dlg.plan.openings[0].swing, dlg.plan.openings[0].hinge) == (-1, 1)
    assert dlg.undo() is True
    assert (dlg.plan.openings[0].swing, dlg.plan.openings[0].hinge) == (-1, 0)
    assert dlg.undo() is True
    assert (dlg.plan.openings[0].swing, dlg.plan.openings[0].hinge) == (1, 0)

    # Redo forward step by step
    assert dlg.redo() is True
    assert (dlg.plan.openings[0].swing, dlg.plan.openings[0].hinge) == (-1, 0)
    assert dlg.redo() is True
    assert (dlg.plan.openings[0].swing, dlg.plan.openings[0].hinge) == (-1, 1)
    assert dlg.redo() is True
    assert (dlg.plan.openings[0].swing, dlg.plan.openings[0].hinge) == (1, 1)
    dlg.close()


def test_keyboard_shortcuts_f_and_shift_f(qapp):
    plan, door = _simple_room_plan(horiz_door=False)
    win = Opening("window", 200.0, 100.0, 320.0, 100.0, 20.0, exterior=True)
    plan.openings.append(win)

    dlg = fpd.FloorPlanDialog(None)
    dlg.plan = plan
    dlg.canvas.set_plan(plan, reset_view=True)
    dlg.canvas.set_selected(door)
    dlg._refresh_ui()
    dlg.show()
    dlg.activateWindow()
    dlg.canvas.setFocus()
    qapp.processEvents()

    assert (door.swing, door.hinge) == (1, 0)

    # F flips swing exactly once (not twice)
    QtTest.QTest.keyClick(dlg.canvas, Qt.Key_F)
    qapp.processEvents()
    assert (door.swing, door.hinge) == (-1, 0)
    assert len(dlg._undo_stack) == 1

    # Shift+F flips hinge exactly once (not twice)
    QtTest.QTest.keyClick(dlg.canvas, Qt.Key_F, Qt.ShiftModifier)
    qapp.processEvents()
    assert (door.swing, door.hinge) == (-1, 1)
    assert len(dlg._undo_stack) == 2

    # Pressing F again flips swing back to +1
    QtTest.QTest.keyClick(dlg.canvas, Qt.Key_F)
    qapp.processEvents()
    assert (door.swing, door.hinge) == (1, 1)
    assert len(dlg._undo_stack) == 3

    # Selecting window: F and Shift+F do nothing and do not push undo
    dlg.canvas.set_selected(win)
    QtTest.QTest.keyClick(dlg.canvas, Qt.Key_F)
    QtTest.QTest.keyClick(dlg.canvas, Qt.Key_F, Qt.ShiftModifier)
    qapp.processEvents()
    assert len(dlg._undo_stack) == 3
    dlg.close()


def test_right_click_context_menu_and_right_drag_pan(qapp):
    plan, door = _simple_room_plan(horiz_door=True)
    dlg = fpd.FloorPlanDialog(None)
    dlg.plan = plan
    dlg.canvas.set_plan(plan, reset_view=True)
    dlg.show()
    qapp.processEvents()

    # Check context menu action labels and triggers
    dlg.canvas.set_selected(door)
    menu = dlg.create_door_context_menu(door)
    assert menu.objectName() == "DoorContextMenu"
    labels = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert labels == [
        "Flip Swing (In / Out)",
        "Flip Hinge (Left / Right)",
        "Switch to Window",
        "Delete",
    ]
    by_label = {a.text(): a for a in menu.actions() if not a.isSeparator()}

    by_label["Flip Swing (In / Out)"].trigger()
    assert door.swing == -1
    by_label["Flip Hinge (Left / Right)"].trigger()
    assert door.hinge == 1
    by_label["Switch to Window"].trigger()
    assert door.kind == "window"
    assert dlg.undo() is True
    assert dlg.plan.openings[0].kind == "door"
    dlg.canvas.set_selected(dlg.plan.openings[0])
    by_label["Delete"].trigger()
    assert len(dlg.plan.openings) == 0
    assert dlg.undo() is True
    assert len(dlg.plan.openings) == 1

    # Check canvas emits doorContextMenuRequested on right-click over door
    door = dlg.plan.openings[0]
    dlg.canvas.set_selected(None)
    requested: list[Opening] = []
    dlg.canvas.doorContextMenuRequested.disconnect(dlg._on_door_context_menu)
    dlg.canvas.doorContextMenuRequested.connect(lambda op, _pos: requested.append(op))

    door_mid_w = dlg.canvas.to_widget((door.x0 + door.x1) / 2.0, door.y0).toPoint()
    ev = QtGui.QContextMenuEvent(
        QtGui.QContextMenuEvent.Mouse,
        door_mid_w,
        dlg.canvas.mapToGlobal(door_mid_w),
    )
    QtWidgets.QApplication.sendEvent(dlg.canvas, ev)
    assert requested == [door]
    assert dlg.canvas.selected is door

    # Right-drag (> 4px) pans the canvas and suppresses the context menu
    requested.clear()
    pan_before = QtCore.QPointF(dlg.canvas._pan)
    p0 = QtCore.QPointF(door_mid_w)
    p1 = QtCore.QPointF(door_mid_w.x() + 25, door_mid_w.y() + 15)
    g0 = QtCore.QPointF(dlg.canvas.mapToGlobal(door_mid_w))
    g1 = QtCore.QPointF(dlg.canvas.mapToGlobal(QtCore.QPoint(door_mid_w.x() + 25, door_mid_w.y() + 15)))
    QtWidgets.QApplication.sendEvent(
        dlg.canvas,
        QtGui.QMouseEvent(QtCore.QEvent.MouseButtonPress, p0, g0, Qt.RightButton, Qt.RightButton, Qt.NoModifier),
    )
    QtWidgets.QApplication.sendEvent(
        dlg.canvas,
        QtGui.QMouseEvent(QtCore.QEvent.MouseMove, p1, g1, Qt.NoButton, Qt.RightButton, Qt.NoModifier),
    )
    QtWidgets.QApplication.sendEvent(
        dlg.canvas,
        QtGui.QMouseEvent(QtCore.QEvent.MouseButtonRelease, p1, g1, Qt.RightButton, Qt.NoButton, Qt.NoModifier),
    )
    assert dlg.canvas._pan.x() == pytest.approx(pan_before.x() + 25.0)
    assert dlg.canvas._pan.y() == pytest.approx(pan_before.y() + 15.0)
    ev2 = QtGui.QContextMenuEvent(
        QtGui.QContextMenuEvent.Mouse,
        door_mid_w,
        dlg.canvas.mapToGlobal(door_mid_w),
    )
    QtWidgets.QApplication.sendEvent(dlg.canvas, ev2)
    assert requested == []
    dlg.close()
