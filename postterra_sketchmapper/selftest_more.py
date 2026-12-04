"""More window checks for the self-test (``python -m postterra_sketchmapper --selftest``), added after the final review of the new
look. Each check opens the demo outline file itself, so the checks can run on their own and in any order:

* the plan, the status chip and the wall bar follow sticker edits, deletes and New empty scene;
* opening another file forgets the chosen wall;
* the Courtyard chip looks into the courtyard;
* long building names fit the Buildings page and show whole in tooltips;
* Present mode keeps the selection marks and outlines away, also after a theme switch;
* choosing a library sticker reads one picture, not the whole library;
* a click on a wall in the plan acts like that wall's chip;
* "Plan + 3D" and "3 views" always start with a plan;
* Export and the step buttons show their page, from Present or with the panel closed;
* the liquid glass under Present's controls shows the 3D view behind them, once they have floated in;
* the glass pills slide to the chosen tool and view layout (and jump there with Animations off);
* opening an AutoCAD drawing (.dxf) asks which layers, then adds its outlines as buildings in one undo step.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from shapely.geometry import Point, Polygon

from . import library as library_mod
from .texturing import text_image
from .walls import building_walls

MARKS = ("highlight", "dims", "wallflash", "outlines")  # actor names Present must not show


def _settle(ms=80):
    QTest.qWait(ms)


def _open(win, files):
    if win.is_presenting:
        win.leave_present()
    win.show_outlines.setChecked(True)  # earlier parts of the self-test may have switched them off
    win.open_data(str(files["outlines"]))
    win.set_view_count(1)
    win.set_mode("select")
    _settle()


def _longest_segment(wall):
    return max(wall.segments, key=lambda sg: float(np.hypot(*(sg[1] - sg[0]))))


def _sticker_on_a_wall(win, b, name="REVIEW"):
    w = max((w for w in building_walls(b.polygon) if not w.courtyard), key=lambda w: w.length)
    a, e = _longest_segment(w)
    c = np.array([*(a + e) / 2, b.base_z + 0.5 * (b.roof_z - b.base_z)])
    st = win.project.add_sticker(text_image(name, color=(255, 255, 255), background=(30, 90, 200)), c,
                                 np.array([*w.normal, 0.0]), width=2.0, name=name)
    win.render_stickers()
    win._refresh_placed_list(select=win.project.stickers.index(st))
    return st, w


def _chip_text(win, index):
    return next(c.text() for c in win.wall_bar.chips() if int(c.property("wallIndex")) == index)


def check_sticker_edits_redraw_the_plan_chip_and_wall_bar(win, files):
    _open(win, files)
    win.set_view_count(2)
    b = max(win.project.buildings, key=lambda b: b.area)
    st, w = _sticker_on_a_wall(win, b)
    assert "1 sticker" in _chip_text(win, w.index), _chip_text(win, w.index)
    calls, method = [], win.render_plan
    win.render_plan = lambda *a, **k: (calls.append(1), method(*a, **k))[1]
    try:
        win.s_lock.setChecked(False)
        win.s_w.setValue(st.width + 1.0)
        win._apply_sticker_edits()
        assert calls, "the plan was not redrawn after the sticker was resized"
        assert f"{st.width:.1f} ×" in win.status_chip.GetInput(), win.status_chip.GetInput()
        calls.clear()
        win.delete_sticker()
        assert calls, "the plan was not redrawn after the sticker was deleted"
        assert "REVIEW" not in win.status_chip.GetInput(), win.status_chip.GetInput()
        texts = [c.text() for c in win.wall_bar.chips()]  # no chips at all once nothing is selected
        assert not any("sticker" in t for t in texts), f"the wall bar still counts the deleted sticker: {texts}"
        calls.clear()
        win.new_scene()
        assert calls, "the plan was not redrawn for the empty scene"
    finally:
        del win.render_plan  # back to the method


def check_opening_a_file_forgets_the_chosen_wall(win, files):
    _open(win, files)
    b = win.project.buildings[0]
    win._select_building(b.id)
    win.focus_wall(b.id, 0)
    assert win.selected_wall == (b.id, 0)
    _open(win, files)
    assert win.selected_wall is None, f"the new file still has {win.selected_wall} chosen"


def check_the_courtyard_chip_looks_into_the_courtyard(win, files):
    _open(win, files)
    b = next(b for b in win.project.buildings if list(b.polygon.interiors))
    k = next(i for i, w in enumerate(building_walls(b.polygon)) if w.courtyard)
    win._select_building(b.id)
    win.focus_wall(b.id, k)
    cam = win.main_view.renderer.GetActiveCamera()
    pos, focal = np.array(cam.GetPosition()), np.array(cam.GetFocalPoint())
    hole = Polygon(b.polygon.interiors[0])
    assert hole.contains(Point(*focal[:2])), f"the camera looks at {focal}, not into the courtyard"
    assert hole.contains(Point(*pos[:2])) and pos[2] > b.roof_z, f"the camera at {pos} is not above the courtyard"


def check_long_names_fit_the_buildings_page(win, files):
    _open(win, files)
    b = win.project.buildings[0]
    long = "Building 1 tower 1 · St Peter's church north aisle with the parish hall annexe"
    win._select_building(b.id)
    win.bld_name.setText(long)
    win.rename_selected_building()
    win.go_to_step(1)
    _settle(150)
    page = win.tabs.widget(1)
    need, have = page.widget().minimumSizeHint().width(), page.viewport().width()
    assert need <= have, f"a long name makes the Buildings page {need} px wide in a {have} px panel"
    assert win.sel_title.toolTip() == long, win.sel_title.toolTip()
    win._refresh_scene_tree()
    tree = win.scene_tree
    items = [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
    it = next(it for it in items if it.data(0, Qt.UserRole) == ("building", b.id))
    assert long in it.toolTip(0), it.toolTip(0)


def check_present_stays_free_of_editing_marks(win, files):
    _open(win, files)
    b = win.project.buildings[0]
    win._select_building(b.id)
    assert win.highlight_actor is not None and win.outline_actor is not None
    theme = win.theme_name
    win.enter_present()
    try:
        win.set_theme("dark" if theme == "light" else "light")  # the theme button is on screen in Present
        win.render_outlines()  # as undo and redo do
        shown = sorted(n for n, a in win.plotter.actors.items() if n.startswith(MARKS) and a.GetVisibility())
        assert not shown, f"Present shows editing marks: {shown}"
    finally:
        win.leave_present()
        win.set_theme(theme)
    assert win.highlight_actor is not None and win.highlight_actor.GetVisibility(), "the highlight did not come back"
    assert win.outline_actor is not None and win.outline_actor.GetVisibility(), "the outlines did not come back"


def check_picking_a_library_sticker_reads_one_picture(win, files):
    _open(win, files)
    reads, load = [], library_mod.load_image
    library_mod.load_image = lambda path, *a, **k: (reads.append(path), load(path, *a, **k))[1]
    try:
        win.library_panel.refresh()  # new items: nothing read yet
        reads.clear()
        win.s_lock.setChecked(True)
        win.lib_list.setCurrentRow(0)
        win._library_picked(win.lib_list.item(0))
        assert len(reads) <= 1, f"choosing one sticker read {len(reads)} pictures"
    finally:
        library_mod.load_image = load


def check_a_click_on_a_wall_in_the_plan_acts_like_its_chip(win, files):
    from .gui import _world_to_display

    _open(win, files)
    win.set_view_count(2)
    _settle(150)
    plan = win.order[0]
    b = max(win.project.buildings, key=lambda b: b.area)
    w = max((w for w in building_walls(b.polygon) if not w.courtyard), key=lambda w: w.length)
    a, e = _longest_segment(w)
    n = np.asarray(w.normal, float)
    p = (a + e) / 2 + n * 0.3
    x, y = _world_to_display(win.plotter, np.array([p[0], p[1], win.project.ground_z()]), plan.renderer)
    win.bld_list.clearSelection()
    assert win.click_at(x, y), "the click in the plan did nothing"
    _settle()
    assert win.selected_wall == (b.id, w.index), win.selected_wall
    checked = [int(c.property("wallIndex")) for c in win.wall_bar.chips() if c.isChecked()]
    assert checked == [w.index], f"the wall bar shows {checked} chosen, not {w.name}"
    cam = win.main_view.renderer.GetActiveCamera()
    look = np.array(cam.GetFocalPoint()) - np.array(cam.GetPosition())
    assert float(look[:2] @ n) < 0, "the 3D view did not turn to face the wall"


def check_plan_and_3d_always_starts_with_a_plan(win, files):
    _open(win, files)
    switch = win.view_bar_widget.switch
    switch._buttons[1].click()
    _settle()
    win._set_view_kind(win.order[0], "Front")
    switch._buttons[0].click()
    switch._buttons[1].click()
    _settle()
    assert win._is_plan(win.order[0]), f"Plan + 3D shows {win.order[0].kind} on the left"
    win._set_view_kind(win.order[0], "Left")
    win.view_count_actions[1].trigger()
    win.view_count_actions[3].trigger()
    _settle()
    assert [v.kind for v in win.order] == ["Top", "3D", "Front"], [v.kind for v in win.order]


def check_export_and_the_steps_show_their_page(win, files):
    _open(win, files)
    win.enter_present()
    _settle()
    win.top_bar.export_btn.click()
    _settle()
    assert not win.is_presenting, "Export did nothing visible in Present"
    assert win.dock.isVisible() and win.tabs.currentIndex() == 3
    win.dock.hide()
    win.top_bar.step_bar.stepClicked.emit(1)
    _settle()
    assert win.dock.isVisible() and win.tabs.currentIndex() == 1, "a step click left the panel closed"


def _pixels(img):
    img = img.convertToFormat(QtGui.QImage.Format_RGB888)
    return np.frombuffer(img.constBits(), np.uint8, img.sizeInBytes()).reshape(img.height(), img.bytesPerLine())[
        :, : img.width() * 3].astype(float)


def check_present_glass_shows_the_3d_view_behind_it(win, files):
    from .ui import glass
    from .ui.present import MARGIN

    _open(win, files)
    win.enter_present()
    _settle(900)  # the controls float in, then the window reads the glass again
    ov, view = win.present_overlay, win.plotter.interactor
    try:
        bar = ov.bar
        want = QtCore.QPoint((view.width() - bar.width()) // 2, view.height() - bar.height() - MARGIN)
        assert bar.pos() == want, f"the Present bar stopped at {bar.pos()}, not {want}"
        dpr = view.devicePixelRatioF()
        for w in (ov.title_card, bar, ov.full_btn):
            raw, soft = win.glass.pictures(w)
            assert raw is not None and soft is not None, f"no glass behind {w.objectName()}"
            assert abs(raw.width() - w.width() * dpr) <= 2 and abs(raw.height() - w.height() * dpr) <= 2, \
                f"the glass behind {w.objectName()} is {raw.size()}, the control {w.size()} at {dpr}x"
        at = view.mapFromGlobal(bar.mapToGlobal(QtCore.QPoint(0, 0)))
        now = glass.read_pixels(win.plotter.ren_win, *glass.render_rect(QtCore.QRect(at, bar.size()), dpr,
                                                                        win.plotter.ren_win.GetSize()))
        raw, _ = win.glass.pictures(bar)
        assert raw.size() == now.size() and np.abs(_pixels(raw) - _pixels(now)).mean() < 2.0, \
            "the glass under the Present bar does not show what the 3D view shows there"
    finally:
        win.leave_present()


def check_glass_pills_follow_the_chosen_tool_and_view_switch(win, files):
    from .ui import motion

    _open(win, files)
    rail, switch = win.rail, win.view_bar_widget.switch

    def tool_button(mode):
        return next(b for b in rail.buttons() if b.defaultAction() is win.tool_actions[mode])

    win.set_mode("rect")
    _settle(700)
    assert rail.pill.widget.geometry() == tool_button("rect").geometry(), "the rail pill did not reach Rectangle"
    switch._buttons[1].click()
    _settle(700)
    assert switch.pill.widget.geometry() == switch._buttons[1].geometry(), "the view switch pill did not move"
    was = motion.enabled()
    motion.set_enabled(False, remember=False)
    try:
        win.set_mode("select")
        QtWidgets.QApplication.processEvents()
        assert rail.pill.widget.geometry() == tool_button("select").geometry(), \
            "with Animations off the pill should jump straight to the tool"
    finally:
        motion.set_enabled(was, remember=False)
        switch._buttons[0].click()
        _settle()


def check_the_view_hint_is_a_frosted_glass_chip(win, files):
    from .ui.viewchip import MARGIN

    _open(win, files)
    chip, view, switch = win.view_chip, win.plotter.interactor, win.view_bar_widget.switch
    try:
        win.set_mode("rect")
        win.plotter.render()
        _settle(600)
        assert chip.isVisible() and chip.text() == win._chip_text.strip(), \
            f"the 3D view's hint chip shows {chip.text()!r}, not {win._chip_text!r}"
        g, vg = chip.geometry(), view.geometry()
        assert g.left() == vg.left() + MARGIN and g.bottom() == vg.bottom() - MARGIN, \
            f"the hint chip sits at {g}, not in the lower-left corner of the view {vg}"
        assert g.right() < vg.right() - MARGIN, "the hint chip runs off the 3D view"
        raw, soft = win.glass.pictures(chip)
        assert raw is not None and soft is not None, "no frosted glass behind the hint chip"
        switch._buttons[2].click()  # three views: the chip follows the 3D view to the middle
        _settle(700)
        win.plotter.render()
        _settle(100)
        vp = win.main_view.renderer.GetViewport()
        left = vg.left() + round(vp[0] * vg.width()) + MARGIN
        assert abs(chip.geometry().left() - left) <= 1, f"the hint chip is at x={chip.geometry().left()}, not {left}"
        assert chip.geometry().right() <= vg.left() + round(vp[2] * vg.width()) - MARGIN, \
            "the hint chip runs out of the middle view"
        win.enter_present()
        _settle(300)
        assert not chip.isVisible(), "the hint chip shows in Present"
        win.leave_present()
        _settle(300)
        assert chip.isVisible(), "the hint chip did not come back after Present"
    finally:
        if win.is_presenting:
            win.leave_present()
        switch._buttons[0].click()
        win.set_mode("select")
        _settle()


def check_a_dxf_drawing_comes_in_as_buildings_on_its_layers(win, files):
    from pathlib import Path

    from . import dxf_import
    from .ui.dxf_dialog import DxfImportDialog

    if not dxf_import.available():  # ezdxf is not installed: nothing to check
        return
    import ezdxf

    path = Path(files["outlines"]).parent / "selftest_plan.dxf"
    doc = ezdxf.new("R2010")
    doc.units = 6  # metres
    doc.layers.add("DXF_HOUSES", color=1)
    msp = doc.modelspace()
    for x in (200.0, 215.0):
        msp.add_lwpolyline([(x, 0), (x + 10, 0), (x + 10, 8), (x, 8)], close=True,
                           dxfattribs={"layer": "DXF_HOUSES"})
    msp.add_text("not a building", dxfattribs={"layer": "NOTES"})
    doc.saveas(path)

    _open(win, files)
    prj = win.project
    before = {b.id for b in prj.buildings}
    seen = {}

    def answer():
        dlg = QtWidgets.QApplication.activeModalWidget()
        seen["dialog"] = dlg
        if isinstance(dlg, DxfImportDialog):
            dlg.refresh()
            seen["button"] = dlg.ok_button.text()
            dlg.accept()
        elif dlg is not None:
            dlg.reject()

    QtCore.QTimer.singleShot(300, answer)
    win.open_data(str(path))  # what the Open dialog and a dropped file do
    _settle(200)
    assert isinstance(seen.get("dialog"), DxfImportDialog), f"opening a .dxf showed {seen.get('dialog')!r}"
    assert seen.get("button") == "Import 2 buildings", f"the DXF window offered {seen.get('button')!r}"
    new = [b for b in prj.buildings if b.id not in before]
    assert len(new) == 2 and all(b.layer == "DXF_HOUSES" for b in new), (
        f"the drawing came in as {[(b.id, b.layer) for b in new]}")
    lay = prj.layer("DXF_HOUSES")
    assert lay is not None and lay.color == (255, 0, 0), "the drawing's layer was not added in its colour"
    assert all(abs(b.height - win.new_h.value()) < 1e-6 for b in new), "the new buildings are not the New height"
    assert set(win._selected_building_ids()) == {b.id for b in new}, "the new buildings are not selected"
    assert "Imported 2 buildings" in win.statusBar().currentMessage(), win.statusBar().currentMessage()
    win.undo()
    _settle()
    assert {b.id for b in prj.buildings} == before and prj.layer("DXF_HOUSES") is None, (
        "one Undo did not take the whole drawing back out")


CHECKS = (
    check_sticker_edits_redraw_the_plan_chip_and_wall_bar,
    check_opening_a_file_forgets_the_chosen_wall,
    check_the_courtyard_chip_looks_into_the_courtyard,
    check_long_names_fit_the_buildings_page,
    check_present_stays_free_of_editing_marks,
    check_picking_a_library_sticker_reads_one_picture,
    check_a_click_on_a_wall_in_the_plan_acts_like_its_chip,
    check_plan_and_3d_always_starts_with_a_plan,
    check_export_and_the_steps_show_their_page,
    check_present_glass_shows_the_3d_view_behind_it,
    check_glass_pills_follow_the_chosen_tool_and_view_switch,
    check_the_view_hint_is_a_frosted_glass_chip,
    check_a_dxf_drawing_comes_in_as_buildings_on_its_layers,
)


def run(win, files, collect: bool = False) -> list[str]:
    """Run every check. A failure stops the self-test, or with *collect* is listed and the next check runs."""
    failed = []
    for check in CHECKS:
        try:
            check(win, files)
        except AssertionError as e:
            if not collect:
                raise
            failed.append(f"{check.__name__}: {e}")
    return failed
