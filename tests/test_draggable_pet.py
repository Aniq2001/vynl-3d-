"""Tests for draggable pet placement anywhere in MainWindow except the exposed 3D scene."""
from __future__ import annotations

import random

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui import memorymeter, motion, store
from postterra_sketchmapper.ui.pet import (
    Pet,
    clamp_rect_to_bounds,
    compute_forbidden_scene_region,
    exposed_scene_region,
    is_valid_pet_position,
    is_valid_pet_rect,
    resolve_valid_pet_rect,
)


def _settle(rounds: int = 8) -> None:
    for _ in range(rounds):
        QtWidgets.QApplication.processEvents()


def _drag_pet(pet: Pet, target_global: QtCore.QPoint, *, release: bool = True) -> None:
    """Simulate a left-button press on the pet's body center, smooth drag moves, and optional release."""
    start_local = pet.body_rect().center()
    start_global = QtCore.QPointF(pet.mapToGlobal(start_local.toPoint()))
    press = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonPress,
        start_local,
        start_local,
        start_global,
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(pet, press)

    # First step past DRAG_THRESHOLD, then move to target_global
    mid_global = QtCore.QPointF(start_global.x() + 12.0, start_global.y() - 12.0)
    for gpos in (mid_global, QtCore.QPointF(target_global)):
        lpos = QtCore.QPointF(pet.mapFromGlobal(gpos.toPoint()))
        move = QtGui.QMouseEvent(
            QtCore.QEvent.MouseMove,
            lpos,
            lpos,
            gpos,
            Qt.NoButton,
            Qt.LeftButton,
            Qt.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(pet, move)
        QtWidgets.QApplication.processEvents()

    if release:
        gpos = QtCore.QPointF(target_global)
        lpos = QtCore.QPointF(pet.mapFromGlobal(gpos.toPoint()))
        rel = QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease,
            lpos,
            lpos,
            gpos,
            Qt.LeftButton,
            Qt.NoButton,
            Qt.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(pet, rel)
        _settle()


@pytest.fixture
def main_win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1500, 900)
    w.show()
    w.apply_ui_layout({"pet": True, "pet_kind": "cat"})
    _settle(12)
    yield w
    w._may_close = lambda: True
    w.close()


# --------------------------------------------------------------------------- pure geometry helpers

def test_exposed_scene_region_subtracts_ui_panels_and_enforces_zero_overlap():
    win_rect = QtCore.QRect(0, 0, 1200, 800)
    scene_rect = QtCore.QRect(50, 40, 1100, 720)
    scene_panel = QtCore.QRect(880, 52, 260, 696)
    top_bar = QtCore.QRect(0, 0, 1200, 40)
    left_rail = QtCore.QRect(0, 40, 50, 720)
    status_bar = QtCore.QRect(0, 760, 1200, 40)

    forbidden = exposed_scene_region([scene_rect], [scene_panel, top_bar, left_rail, status_bar])

    # Center of 3D scene is forbidden
    assert not is_valid_pet_rect(QtCore.QRect(400, 350, 38, 28), win_rect, forbidden)
    # Over UI chrome & floating Scene panel is valid
    assert is_valid_pet_rect(QtCore.QRect(200, 6, 38, 28), win_rect, forbidden)  # top bar
    assert is_valid_pet_rect(QtCore.QRect(6, 300, 38, 28), win_rect, forbidden)  # left rail
    assert is_valid_pet_rect(QtCore.QRect(950, 200, 38, 28), win_rect, forbidden)  # scene panel
    assert is_valid_pet_rect(QtCore.QRect(500, 766, 38, 28), win_rect, forbidden)  # status bar
    # Straddling edge between Scene panel (x=880) and 3D scene (x<880) is forbidden (zero overlap!)
    assert not is_valid_pet_rect(QtCore.QRect(875, 200, 38, 28), win_rect, forbidden)
    # Outside window bounds is forbidden
    assert not is_valid_pet_rect(QtCore.QRect(-10, 6, 38, 28), win_rect, forbidden)
    assert not is_valid_pet_rect(QtCore.QRect(1180, 6, 38, 28), win_rect, forbidden)

    clamped = clamp_rect_to_bounds(QtCore.QRect(-15, -5, 38, 28), win_rect)
    assert clamped == QtCore.QRect(0, 0, 38, 28)

    # Narrow left rail (x=0..41, 42 px wide) allows minimal nudge clear of 3D scene (x>=42) when pointer is on the rail
    narrow_forbidden = exposed_scene_region([QtCore.QRect(42, 40, 1100, 720)], [])
    grazing = QtCore.QRect(6, 300, 38, 28)  # center at x=25 (on rail), right edge at x=43 (2 px into scene)
    assert not is_valid_pet_rect(grazing, win_rect, narrow_forbidden)
    resolved = resolve_valid_pet_rect(grazing, win_rect, narrow_forbidden)
    assert resolved is not None and is_valid_pet_rect(resolved, win_rect, narrow_forbidden)
    # Center inside exposed 3D scene is NEVER nudged
    assert resolve_valid_pet_rect(QtCore.QRect(35, 300, 38, 28), win_rect, narrow_forbidden) is None


# --------------------------------------------------------------------------- quick click vs drag

def test_quick_click_hops_with_heart_and_does_not_undock(main_win):
    pet = main_win.pet
    assert pet is not None and pet.isVisible() and pet.is_docked()

    QTest.mouseClick(pet, Qt.LeftButton, Qt.NoModifier, pet.body_rect().center().toPoint())
    _settle()
    assert pet.pose() == "hop"
    assert len(pet.hearts()) >= 1
    assert pet.is_docked()
    assert pet.parentWidget() is main_win.statusBar()


# --------------------------------------------------------------------------- valid drops across MainWindow chrome

def test_drag_pet_to_top_bar_left_rail_and_scene_panel(main_win):
    pet = main_win.pet
    assert pet.is_docked()

    # 1. Drag to Top Bar (and verify ClosedHandCursor mid-drag over valid drop zone)
    top_target = main_win.top_bar.mapToGlobal(QtCore.QPoint(main_win.top_bar.width() // 2, main_win.top_bar.height() // 2))
    _drag_pet(pet, top_target, release=False)
    assert pet.is_dragging()
    assert pet.is_drag_valid()
    assert pet.cursor().shape() == Qt.ClosedHandCursor
    lpos = QtCore.QPointF(pet.mapFromGlobal(top_target))
    QtWidgets.QApplication.sendEvent(
        pet,
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease,
            lpos,
            lpos,
            QtCore.QPointF(top_target),
            Qt.LeftButton,
            Qt.NoButton,
            Qt.NoModifier,
        ),
    )
    _settle()
    assert pet.dock_mode() == "window"
    assert pet.parentWidget() is main_win
    assert pet.isVisible()
    assert pet.width() <= 60 and pet.height() <= 48  # compact child widget tightly around pet
    forbidden = compute_forbidden_scene_region(main_win, exclude=pet)
    assert not forbidden.intersects(pet.body_rect_in_window())

    # 2. Drag to Left Tool Rail
    main_win._place_bar("rail", "left")
    _settle()
    rail = main_win.rail_bar
    assert rail.isVisible()
    rail_rect = QtCore.QRect(rail.mapTo(main_win, QtCore.QPoint(0, 0)), rail.size())
    rail_target = rail.mapToGlobal(QtCore.QPoint(rail.width() // 2, rail.height() // 2))
    _drag_pet(pet, rail_target)
    assert pet.dock_mode() == "window"
    assert pet.isVisible()
    assert rail_rect.contains(pet.body_rect_in_window().center())
    assert not compute_forbidden_scene_region(main_win, exclude=pet).intersects(pet.body_rect_in_window())

    # 3. Drag to right-side Scene panel (which floats over plotter.interactor!)
    scene_dock = main_win.scene_dock
    assert scene_dock.isVisible()
    scene_target = scene_dock.mapToGlobal(QtCore.QPoint(scene_dock.width() // 2, scene_dock.height() // 2))
    _drag_pet(pet, scene_target)
    assert pet.dock_mode() == "window"
    assert pet.isVisible()
    dock_rect = QtCore.QRect(scene_dock.mapTo(main_win, QtCore.QPoint(0, 0)), scene_dock.size())
    assert dock_rect.contains(pet.body_rect_in_window())
    assert not compute_forbidden_scene_region(main_win, exclude=pet).intersects(pet.body_rect_in_window())


# --------------------------------------------------------------------------- forbidden 3D scene rejection

def test_drag_over_3d_scene_is_rejected_and_returns_to_last_valid_spot(main_win):
    pet = main_win.pet
    assert pet.is_docked()
    orig_px = pet._px

    # Compute an exposed 3D scene point (center of free 3D view between rails and Scene panel)
    free_rect = main_win.free_view_rect()
    central = main_win.plotter.interactor.parentWidget()
    scene_center_global = central.mapToGlobal(free_rect.center())

    # Drag from status bar over 3D scene and check mid-drag forbidden feedback before releasing
    _drag_pet(pet, scene_center_global, release=False)
    assert pet.is_dragging()
    assert not pet.is_drag_valid()
    assert pet.cursor().shape() == Qt.ForbiddenCursor

    # Paint while in forbidden drag state to ensure dim/tint renders cleanly without error
    pm = QtGui.QPixmap(pet.size())
    pm.fill(Qt.transparent)
    pet.render(pm)
    assert not pm.isNull()

    # Release over 3D scene -> rejected, returned to status bar
    lpos = QtCore.QPointF(pet.mapFromGlobal(scene_center_global))
    rel = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonRelease,
        lpos,
        lpos,
        QtCore.QPointF(scene_center_global),
        Qt.LeftButton,
        Qt.NoButton,
        Qt.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(pet, rel)
    _settle()
    assert not pet.is_dragging()
    assert pet.is_docked()
    assert pet.parentWidget() is main_win.statusBar()
    assert abs((pet._px or 0.0) - (orig_px or 0.0)) < 2.0
    assert not compute_forbidden_scene_region(main_win, exclude=pet).intersects(pet.body_rect_in_window())

    # Now drag to Top Bar first, then try dragging from Top Bar into 3D scene -> returns to Top Bar!
    top_target = main_win.top_bar.mapToGlobal(QtCore.QPoint(main_win.top_bar.width() // 2, main_win.top_bar.height() // 2))
    _drag_pet(pet, top_target)
    assert pet.dock_mode() == "window"
    saved_center = pet.float_center()
    assert saved_center is not None

    _drag_pet(pet, scene_center_global, release=True)
    assert pet.dock_mode() == "window"
    assert pet.float_center() == saved_center
    assert not compute_forbidden_scene_region(main_win, exclude=pet).intersects(pet.body_rect_in_window())


# --------------------------------------------------------------------------- re-docking to status bar

def test_drag_back_to_status_bar_redocks_cleanly(main_win):
    pet = main_win.pet
    bar = main_win.statusBar()

    # Undock to Top Bar
    top_target = main_win.top_bar.mapToGlobal(QtCore.QPoint(main_win.top_bar.width() // 2, main_win.top_bar.height() // 2))
    _drag_pet(pet, top_target)
    assert not pet.is_docked()
    if pet._strut is not None:
        assert not pet._strut.isVisible()

    # Drag back into status bar's free stretch
    left, right = pet.span()
    drop_bar_x = int((left + right) / 2)
    bar_target = bar.mapToGlobal(QtCore.QPoint(drop_bar_x, bar.height() // 2))
    _drag_pet(pet, bar_target)

    assert pet.is_docked()
    assert pet.parentWidget() is bar
    assert pet.isVisible()
    if pet._strut is not None:
        assert pet._strut.isVisible()
    assert abs((pet._px or 0.0) - drop_bar_x) <= 20.0
    assert "dock" not in store.pet() and "pos" not in store.pet()


# --------------------------------------------------------------------------- dragging when animations paused

def test_can_drag_pet_when_animations_are_paused(main_win):
    pet = main_win.pet
    motion.set_enabled(False, remember=False)
    try:
        pet.sync()
        assert not pet.moving()
        top_target = main_win.top_bar.mapToGlobal(QtCore.QPoint(main_win.top_bar.width() // 2, main_win.top_bar.height() // 2))
        _drag_pet(pet, top_target)
        assert pet.dock_mode() == "window"
        assert pet.isVisible()
    finally:
        motion.set_enabled(True, remember=False)
        pet.sync()


# --------------------------------------------------------------------------- floating pet life & safety

def test_floating_pet_stays_alive_and_never_walks_into_3d_scene(main_win):
    pet = main_win.pet
    top_target = main_win.top_bar.mapToGlobal(QtCore.QPoint(main_win.top_bar.width() // 2, main_win.top_bar.height() // 2))
    _drag_pet(pet, top_target)
    assert pet.dock_mode() == "window"
    start_rect = pet.body_rect_in_window()
    forbidden = compute_forbidden_scene_region(main_win, exclude=pet)

    seen_poses = set()
    xs = set()
    for _ in range(1200):
        pet.advance(0.1, pointer=None)
        seen_poses.add(pet.pose())
        br = pet.body_rect_in_window()
        xs.add(br.center().x())
        assert main_win.rect().contains(br)
        assert not forbidden.intersects(br)
        assert abs(br.center().y() - start_rect.center().y()) <= 6  # stays on horizontal strip (hop/stroll only)
    assert "sleep" in seen_poses
    assert "walk" in seen_poses and len(xs) > 5  # safely patrols horizontal top bar without entering 3D scene

    # Pointer wakes it and makes it look toward pointer
    near = pet.mapToGlobal(pet.body_rect().center().toPoint()) + QtCore.QPoint(25, 0)
    pet.advance(0.1, pointer=near)
    assert pet.pose() != "sleep" and pet.look() > 0

    # Quick click makes it hop + heart while staying floating
    QTest.mouseClick(pet, Qt.LeftButton, Qt.NoModifier, pet.body_rect().center().toPoint())
    _settle()
    assert pet.pose() == "hop" and pet.hearts()
    assert pet.dock_mode() == "window"


# --------------------------------------------------------------------------- panel hide & window resize safety

def test_hiding_scene_panel_under_pet_snaps_pet_back_to_status_bar(main_win):
    pet = main_win.pet
    scene_dock = main_win.scene_dock
    assert scene_dock.isVisible()

    scene_target = scene_dock.mapToGlobal(QtCore.QPoint(scene_dock.width() // 2, scene_dock.height() // 2))
    _drag_pet(pet, scene_target)
    assert pet.dock_mode() == "window"

    # Hide the panel the pet was resting on -> spot is now exposed 3D scene -> snaps cleanly back to status bar!
    scene_dock.hide()
    _settle(12)
    assert pet.is_docked()
    assert pet.parentWidget() is main_win.statusBar()
    assert not compute_forbidden_scene_region(main_win, exclude=pet).intersects(pet.body_rect_in_window())


def test_resizing_window_so_pet_overlaps_3d_scene_snaps_pet_back_to_status_bar(qapp):
    """Lightweight window with a 3D viewport and a right-side floating panel: shrinking the window so the pet's
    saved spot falls out of bounds or hits the exposed 3D scene returns it cleanly to the status bar."""
    win = QtWidgets.QMainWindow()
    central = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(central)
    lay.setContentsMargins(0, 0, 0, 0)
    viewport = QtWidgets.QWidget(central)
    viewport.setObjectName("SceneViewport")
    viewport.setProperty("scene_viewport", True)
    lay.addWidget(viewport)
    win.plotter = type("MockPlotter", (), {"interactor": viewport})()
    win.setCentralWidget(central)
    memorymeter.install(win)

    panel = QtWidgets.QFrame(central)
    panel.setObjectName("MockSidePanel")
    panel.setGeometry(650, 20, 220, 420)
    panel.show()
    panel.raise_()

    win.resize(900, 520)
    win.show()
    _settle()
    try:
        pet = Pet(win.statusBar(), rng=random.Random(3))
        pet.set_on(True)
        _settle()
        panel_center_win = panel.mapTo(win, panel.rect().center())
        assert pet.place_floating(panel_center_win, persist=False)
        assert pet.dock_mode() == "window"

        # Shrink window and move panel away so the old floating coordinate is now outside / over 3D scene
        panel.setGeometry(380, 20, 140, 300)
        win.resize(540, 400)
        _settle(10)
        assert pet.is_docked()
        assert pet.parentWidget() is win.statusBar()
    finally:
        win.close()
        win.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


# --------------------------------------------------------------------------- right-click context menu

def test_context_menu_returns_floating_pet_to_status_bar(main_win):
    pet = main_win.pet
    docked_menu = pet.build_context_menu()
    assert docked_menu is not None
    assert "Return pet to status bar" not in [a.text() for a in docked_menu.actions()]

    top_target = main_win.top_bar.mapToGlobal(QtCore.QPoint(main_win.top_bar.width() // 2, main_win.top_bar.height() // 2))
    _drag_pet(pet, top_target)
    assert pet.dock_mode() == "window"

    menu = pet.build_context_menu()
    assert menu is not None
    ret_actions = [a for a in menu.actions() if a.text() == "Return pet to status bar"]
    assert len(ret_actions) == 1

    ret_actions[0].trigger()
    _settle()
    assert pet.is_docked()
    assert pet.parentWidget() is main_win.statusBar()
    assert "dock" not in store.pet()


# --------------------------------------------------------------------------- persistence & Present mode

def test_placement_persists_and_restores_on_sync_pet_and_falls_back_if_invalid(main_win):
    pet = main_win.pet

    # Backward-compatible default store shape
    assert store.pet() == {"on": True, "kind": "cat"}

    # Drag to Top Bar -> persists in store.pet()
    top_target = main_win.top_bar.mapToGlobal(QtCore.QPoint(main_win.top_bar.width() // 2, main_win.top_bar.height() // 2))
    _drag_pet(pet, top_target)
    saved = store.pet()
    assert saved["on"] is True and saved["kind"] == "cat"
    assert saved["dock"] == "window"
    assert isinstance(saved["pos"], list) and len(saved["pos"]) == 2
    saved_pos = list(saved["pos"])

    # Changing kind preserves saved placement
    store.set_pet(kind="wolf")
    assert store.pet() == {"on": True, "kind": "wolf", "dock": "window", "pos": saved_pos}

    # Present mode hides floating pet and restores it cleanly on leave_present
    main_win.enter_present()
    _settle(10)
    assert not pet.isVisible()
    main_win.leave_present()
    _settle(10)
    assert pet.isVisible() and pet.dock_mode() == "window"

    # Next MainWindow restores the persisted floating position automatically via _sync_pet()
    from postterra_sketchmapper import gui

    w2 = gui.MainWindow()
    try:
        w2.resize(1500, 900)
        w2.show()
        _settle(12)
        assert w2.pet is not None and w2.pet.is_on()
        assert w2.pet.kind() == "wolf"
        assert w2.pet.dock_mode() == "window"
        assert w2.pet.isVisible()
        assert not compute_forbidden_scene_region(w2, exclude=w2.pet).intersects(w2.pet.body_rect_in_window())
    finally:
        w2._may_close = lambda: True
        w2.close()

    # If store has an invalid saved position (center of 3D scene), _sync_pet falls back cleanly to status bar
    free_rect = main_win.free_view_rect()
    bad_pt = main_win.plotter.interactor.parentWidget().mapTo(main_win, free_rect.center())
    store.set_pet(on=True, kind="dog", dock="window", pos=(bad_pt.x(), bad_pt.y()))
    main_win._sync_pet()
    _settle(10)
    assert main_win.pet.is_docked()
    assert main_win.pet.parentWidget() is main_win.statusBar()
    assert is_valid_pet_position(main_win, main_win.pet.body_rect_in_window(), exclude=main_win.pet)
