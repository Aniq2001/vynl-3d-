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
* opening an AutoCAD drawing (.dxf) asks which layers, then adds its outlines as buildings in one undo step;
* Auto 3D model turns a scanned gable house and a flat block into a gable roof and a block, with the ground;
* the SketchUp face tools, by mouse clicks: a rectangle drawn on a roof and pulled up into a tower, a line across
  a roof moved up into a gable, an offset on a roof, all undone again.
"""
from __future__ import annotations

import numpy as np
import shapely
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


def _gable_scan(path):
    """A small LAS: a gable house (ridge 9 m along x, eaves 6 m) and a flat 7 m block on open ground."""
    import laspy

    rng = np.random.default_rng(3)
    gx, gy = np.meshgrid(np.arange(0, 60, 0.5), np.arange(0, 45, 0.5))
    g = np.column_stack([gx.ravel(), gy.ravel()])
    houses = [(Polygon([(20, 10), (40, 10), (40, 22), (20, 22)]), lambda x, y: 6.0 + 3.0 * (1 - np.abs(y - 16) / 6)),
              (Polygon([(5, 28), (15, 28), (15, 38), (5, 38)]), lambda x, y: np.full_like(x, 7.0))]
    on = np.zeros(len(g), bool)
    for poly, _f in houses:
        on |= shapely.contains_xy(poly, g[:, 0], g[:, 1])
    pts, cls = [np.column_stack([g[~on], np.zeros((~on).sum())])], [np.full((~on).sum(), 2)]
    for poly, roof in houses:
        r = g[shapely.contains_xy(poly, g[:, 0], g[:, 1])]
        r = r + rng.normal(0, 0.03, r.shape)
        pts.append(np.column_stack([r, roof(r[:, 0], r[:, 1])]))
        cls.append(np.full(len(r), 6))
        ring = poly.exterior
        for d in np.arange(0, ring.length, 0.5):
            q = ring.interpolate(d)
            zs = np.arange(0.5, float(roof(np.array([q.x]), np.array([q.y]))[0]), 0.5)
            pts.append(np.column_stack([np.full(len(zs), q.x), np.full(len(zs), q.y), zs]))
            cls.append(np.full(len(zs), 6))
    P = np.vstack(pts) + [1000.0, 2000.0, 0.0]
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.offsets = P.min(0)
    header.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(header)
    las.x, las.y, las.z = P[:, 0], P[:, 1], P[:, 2]
    las.classification = np.concatenate(cls).astype(np.uint8)
    roof_red = np.concatenate(cls) == 6
    las.red = np.where(roof_red, 180, 110).astype(np.uint16) * 257
    las.green = np.where(roof_red, 60, 140).astype(np.uint16) * 257
    las.blue = np.where(roof_red, 50, 90).astype(np.uint16) * 257
    las.write(str(path))


def check_auto_3d_model_turns_a_scan_into_a_gable_house_and_a_block(win, files):
    from pathlib import Path

    path = Path(files["outlines"]).parent / "selftest_gable.las"
    _gable_scan(path)
    if win.is_presenting:
        win.leave_present()
    win.open_data(str(path))
    _settle()
    prj = win.project
    assert prj.is_point_cloud and win.auto_btn.isEnabled(), "Auto 3D model is not offered for a scan"
    win.auto_btn.click()
    _settle(150)
    assert len(prj.buildings) == 2, f"the scan became {len(prj.buildings)} buildings"
    gable = [b for b in prj.buildings if b.solid is not None]
    flat = [b for b in prj.buildings if b.solid is None]
    assert len(gable) == 1 and len(flat) == 1, "expected one shaped roof and one flat block"
    g, f = gable[0], flat[0]
    assert abs(g.top_z - g.base_z - 9.0) < 0.5 and abs(g.roof_z - g.base_z - 6.0) < 0.6, (g.base_z, g.roof_z, g.top_z)
    assert g.solid.is_closed() and abs(f.roof_z - f.base_z - 7.0) < 0.4, (f.base_z, f.roof_z)
    assert "Ground" in {m.name for m in prj.models}, "the ground was not made"
    msg = win.statusBar().currentMessage()
    assert msg.startswith("Auto 3D model") and "gable" in msg, msg
    assert not win.show_points.isChecked(), "the scan points still hide the new model"
    win.undo()
    _settle()
    assert not prj.buildings and not prj.models, "one Undo did not take the auto model back out"


def check_face_tools_shape_buildings_like_sketchup(win, files):
    from shapely.geometry import box

    from .gui import _world_to_display

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    prj = win.project
    a = prj.add_building(box(0, 0, 12, 8), 4.0, base_z=0.0)
    b = prj.add_building(box(30, 0, 42, 8), 4.0, base_z=0.0)
    c = prj.add_building(box(60, 0, 72, 8), 4.0, base_z=0.0)
    win._after_model_change(select=[])
    win.set_view_count(1)

    def at(bid, p):
        win.zoom_to_building(bid)
        win.plotter.render()
        return _world_to_display(win.plotter, np.asarray(p, float))

    # a rectangle drawn on the roof, then pulled up 3 m: a tower
    win.set_mode("rect")
    assert win.click_at(*at(a.id, (4.0, 3.0, 4.0))), "the Rectangle did not start on the roof"
    assert win.click_at(*at(a.id, (7.0, 5.0, 4.0))), "the Rectangle on the roof was not finished"
    s = prj.building(a.id).solid
    assert s is not None and len(s.faces) == 7, "drawing on the roof did not split the roof face"
    win.set_mode("pushpull")
    assert win._begin_drag(*at(a.id, (5.5, 4.0, 4.0))), "Push/Pull did not grab the new face"
    win._end_drag()
    win._cmd_submit("3")
    t = prj.building(a.id)
    assert abs(t.top_z - 7.0) < 1e-6 and t.solid.is_closed() and abs(t.solid.volume() - (96 * 4 + 6 * 3)) < 1e-6, (
        t.top_z, t.solid.volume())

    # a line across the roof, then that line moved up 2 m: a gable roof
    win.set_mode("line")
    # (just inside the roof: right on its edge the click may land on the wall; the Line snaps to the edge)
    assert win.click_at(*at(b.id, (30.3, 4.0, 4.0))), "the Line did not start on the roof edge"
    assert win.click_at(*at(b.id, (41.7, 4.0, 4.0))), "the Line did not end on the other edge"
    assert len(prj.building(b.id).solid.faces) == 7, "the line did not split the roof"
    win.set_mode("movebld")
    assert win._begin_drag(*at(b.id, (36.0, 4.0, 4.0))), "Move did not grab the line on the roof"
    assert win._drag["kind"] == "edge", f"Move grabbed the {win._drag['kind']}, not the line on the roof"
    win._end_drag()
    win._cmd_submit("2")
    gb = prj.building(b.id)
    assert abs(gb.top_z - 6.0) < 1e-6 and abs(gb.roof_z - 4.0) < 1e-6, (gb.roof_z, gb.top_z)
    assert gb.solid.is_closed() and abs(gb.solid.volume() - (96 * 4 + 96 * 2 / 2)) < 1e-6, gb.solid.volume()

    # an offset on the roof, the distance typed
    win.set_mode("offset")
    assert win.click_at(*at(c.id, (66.0, 4.0, 4.0))), "Offset did not start on the roof"
    win._cmd_submit("0.5")
    s = prj.building(c.id).solid
    assert s is not None and len(s.faces) == 7, "the offset did not add a face inside the roof"
    inner = [f for f in range(len(s.faces)) if s.normal(f)[2] > 0.99 and abs(s.area(f) - 11 * 7) < 1e-6]
    assert inner, "the offset face is not 0.5 m in from the edges"

    for _ in range(5):
        win.undo()
    _settle()
    assert all(prj.building(i).solid is None for i in (a.id, b.id, c.id)), "Undo did not take the face edits back"


def check_the_menu_panel_and_page_buttons_replace_the_step_bar(win, files):
    """No step bar in the top bar; "← …" page buttons, ☰ Workflow and the ☰ panel's search reach every step and
    command."""
    if win.is_presenting:
        win.leave_present()
    assert not win.top_bar.step_bar.isVisible(), "the step bar shows in the top bar again"
    win.dock.show()
    win.go_to_step(2)
    _settle()
    win.back_buttons[2].click()
    _settle()
    assert win.tabs.currentIndex() == 1 and win.step_actions[1].isChecked(), "← Model did not go back"
    win.step_actions[3].trigger()
    _settle()
    assert win.tabs.currentIndex() == 3, "☰ Workflow › Export did not open the page"
    win.top_bar.menu_btn.click()
    _settle()
    panel = win.top_bar.menu_panel
    assert panel is not None and panel.isVisible(), "☰ did not open the menu panel"
    assert [s.title for s in panel.sections][:3] == ["File", "Edit", "Workflow"]
    before = win.show_ground.isChecked()
    QTest.keyClicks(panel.search, "ground and grid")
    QTest.keyClick(panel.search, Qt.Key_Return)
    _settle()
    assert win.show_ground.isChecked() != before and panel.isVisible(), "the Ground and grid switch did not flip"
    panel.search.clear()
    QTest.keyClicks(panel.search, "3 · stickers")
    QTest.keyClick(panel.search, Qt.Key_Return)
    _settle()
    assert not panel.isVisible() and win.tabs.currentIndex() == 2, "searching and Enter did not open Stickers"
    win.show_ground.setChecked(before)
    win.go_to_step(1)
    _settle()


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
    check_auto_3d_model_turns_a_scan_into_a_gable_house_and_a_block,
    check_face_tools_shape_buildings_like_sketchup,
    check_the_menu_panel_and_page_buttons_replace_the_step_bar,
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
