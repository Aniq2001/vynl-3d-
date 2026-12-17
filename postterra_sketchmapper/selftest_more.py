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
* Curve bends a wall (drag, then a typed bulge), A / L give a Polygon a curved side, and the Shapes panel places
  ready shapes by a click and by a drop, with every wall facing outwards and the textures kept.
* Facade from photos (the FACADE command): a street photo of a shophouse, straightened, its windows, door,
  signboard and balcony put on the chosen wall with the facade picture behind them, in one undo step.
* Khubaib says hi: a new design starts with him by the origin and a speech bubble over his head that follows
  him; Delete, Undo, Tools > Add Khubaib, and the setting that turns him off.
* Designs (Tools > Designs): a double door and windows clicked onto a wall are pushed into it, a hip roof and a
  stone wall design clicked onto the building keep them, a stair clicked onto the ground, a glass balcony hung on
  the wall, and a ready shophouse found by searching and clicked onto the ground; each one undo step;
* View → Theme → High contrast is solid black with no glass, is kept, and switching back restores the look;
* sounds are off until View → Sounds is ticked; then a snap gives one tick (played by a stand-in, so the self-test
  stays silent);
* the architectural plan look (Show → Architectural plan) adds hatching and dimension lines round the selected
  building, a striped scale bar and a half-filled north arrow; off, the plan draws as before;
* Present → Compare shows the plain design left of a line you can drag: it follows an edit and a theme switch, and
  is gone after Present;
* a huge scan (a million points) is drawn from a light copy while the mouse turns the view and at full detail again
  a moment after; the turntable keeps full detail;
* every view smooths its edges with FXAA (no multisampling): the 3D view, the extra views and Compare's left;
* a design with a Location gets the satellite map under it by itself (from FakeTiles, never the network); it
  grows with the design, hides the grid, credits the imagery; an aerial photo lies under the design;
* Stickers on a photo opens from the File menu and the Export page, on the wall chosen in the plan, and makes a
  picture the photo's size;
* a scene layer package (.slpk) comes in through Open at its place, undone in one step;
* one Export window (Ctrl+E) writes every ticked format into one folder; with no place yet it offers the Location
  window;
* Explode on an imported model makes each part a model of its own, selected, so Make Group can put them together.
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
    asked = []
    win.export_dialog = lambda *a, **k: asked.append("export")  # (it waits for an answer)
    try:
        win.top_bar.export_btn.click()
        _settle()
        assert not win.is_presenting and asked == ["export"], "Export did nothing visible in Present"
        win.step_actions[3].trigger()
        assert asked == ["export"] * 2, "☰ Workflow › Export opened nothing"
    finally:
        del win.export_dialog
    win.scene_dock.hide()
    win.step_actions[2].trigger()
    _settle()
    assert win.scene_dock.isVisible() and win.right_panel.active_page() == "stickers", "Stickers did not open"
    win.go_to_step(1)
    assert win.right_panel.active_page() == "scene"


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
        # the lower-left corner of the part of the view the glass side panels leave free
        g, vg, free = chip.geometry(), view.geometry(), win.free_view_rect()
        assert g.left() == free.left() + MARGIN and g.bottom() == vg.bottom() - MARGIN, \
            f"the hint chip sits at {g}, not in the lower-left corner of the free view {free}"
        assert g.right() < free.right() - MARGIN, "the hint chip runs under a side panel"
        raw, soft = win.glass.pictures(chip)
        assert raw is not None and soft is not None, "no frosted glass behind the hint chip"
        switch._buttons[2].click()  # three views: the chip follows the 3D view to the middle
        _settle(700)
        win.plotter.render()
        _settle(100)
        vp, free = win.main_view.renderer.GetViewport(), win.free_view_rect()
        left = max(vg.left() + round(vp[0] * vg.width()), free.left()) + MARGIN
        assert abs(chip.geometry().left() - left) <= 1, f"the hint chip is at x={chip.geometry().left()}, not {left}"
        right = min(vg.left() + round(vp[2] * vg.width()), free.left() + free.width())
        assert chip.geometry().right() <= right - MARGIN, "the hint chip runs out of the middle view"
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
    win.go_to_step(1)
    _settle()
    assert win.tabs.currentIndex() == 1 and win.step_actions[1].isChecked(), "the step isn't marked in ☰ Workflow"
    win.top_bar.menu_btn.click()
    _settle()
    panel = win.top_bar.menu_panel
    assert panel is not None and panel.isVisible(), "☰ did not open the menu panel"
    sections = [s.title for s in panel.sections]
    assert sections[:5] == ["File", "Map", "3D Warehouse", "Edit", "Workflow"], sections  # Map, 3D Warehouse: own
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


def _accept_next_dialog(fill=None):
    """Answer the next modal box (the naming boxes) as a user would: fill it in, then press its OK button."""
    def answer():
        dlg = QtWidgets.QApplication.activeModalWidget()
        if dlg is None:
            QtCore.QTimer.singleShot(20, answer)
            return
        if fill is not None:
            fill(dlg)
        dlg.accept()
    QtCore.QTimer.singleShot(0, answer)


def _wall_area(prj, bid):
    from .outlines import WALL

    bm = prj.building_mesh
    mask = (bm.building_ids == bid) & (bm.kinds == WALL)
    t = bm.vertices[bm.faces[mask]]
    return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


def check_groups_and_components_work_like_sketchup(win, files):
    """The naming boxes (New model, Make Group, Create Component), a click selecting a whole group, a double-click
    opening it with the rest faded, a click outside closing it, component copies following an edit, a window
    cutting its opening, Explode, a copy that faces the camera, placing a copy glued to a wall, and the
    panel tray."""
    from shapely.geometry import box

    from .gui import _world_to_display
    from .loaders import MeshPart
    from .project import ModelObject, _translation
    from .ui.tray import PANELS

    from .ui import khubaibtools as kt

    if win.is_presenting:
        win.leave_present()
    was_on = kt.greets_new_designs()
    win.khubaib_greets_act.setChecked(False)  # his own group would be the first group here (his check tests him)
    try:
        _accept_next_dialog(lambda d: (d.name_edit.setText("Shop house"), d.desc_edit.setPlainText("Two units")))
        assert win.new_model_dialog(), "the New model box did not make a model"
    finally:
        win.khubaib_greets_act.setChecked(was_on)
    prj = win.project
    assert prj.title == "Shop house" and prj.description == "Two units", (prj.title, prj.description)
    a = prj.add_building(box(0, 0, 6, 4), 3.0, base_z=0.0)
    b = prj.add_building(box(8, 0, 12, 4), 5.0, base_z=0.0)
    w = prj.add_building(box(1, -0.1, 2.5, 0.0), 1.2, base_z=0.9)  # a window box on the south wall of a
    win._after_model_change(select=[])
    win.set_view_count(1)
    win.set_mode("select")

    def at(p, bid=None):
        win.zoom_to_building(a.id if bid is None else bid)
        win.plotter.render()
        return _world_to_display(win.plotter, np.asarray(p, float))

    # Make Group asks for a name first
    win._set_selection({a.id, b.id}, set())
    _accept_next_dialog(lambda d: d.name_edit.setText("Houses"))
    assert win.make_group_dialog(), "Make Group did not make a group"
    g = next(x for x in prj.groups if x.name == "Houses")  # (Khubaib, who greets a new model, is a group too)
    assert g.name == "Houses" and set(g.buildings) == {a.id, b.id}
    win._set_selection(set(), set())
    win._last_click = None
    assert win.click_at(*at((3, 2, 3))), "a click on the roof did nothing"
    assert set(win._selected_building_ids()) == {a.id, b.id}, "a click did not select the whole group"
    assert win.selected_group_ids() == [g.id] and "group_highlight" in win.plotter.actors
    # double-click: open the group; the window outside it is faded and can't be clicked
    x, y = at((3, 2, 3))
    win._last_click = None
    win.click_at(x, y)
    win.click_at(x, y)
    assert win.edit_context == g.id, "a double-click did not open the group"
    assert any(n.startswith("faded_") for n in win.plotter.actors), "the rest of the model is not faded"
    win._last_click = None
    win.click_at(*at((3, 2, 3)))
    assert win._selected_building_ids() == [a.id], "inside the group a click should pick one building"
    # what is drawn inside the open group belongs to it
    prj.add_building(box(2, 1, 3, 2), 1.0, base_z=3.0)
    win._after_model_change()
    assert len(g.buildings) == 3, "a building drawn inside the open group did not join it"
    win._last_click = None
    win.click_at(8, win.plotter.renderer.GetSize()[1] - 8)  # empty sky in the top corner of the view
    assert win.edit_context is None and win.selected_group_ids() == [g.id], "a click outside did not close it"
    # Enter opens it again, Esc with nothing in progress closes it
    assert win.open_selected_group() and win.edit_context == g.id
    win.escape_act.trigger()
    assert win.edit_context is None and win.click_mode == "select", "Esc did not close the open group"

    # Create Component: the window, glued to walls, cutting its opening
    win.close_all_groups()
    before = _wall_area(prj, a.id)

    def fill(d):
        d.name_edit.setText("Window")
        d.desc_edit.setPlainText("1.5 x 1.2 m")
        d.glue.setCurrentIndex(d.glue.findData("vertical"))
        d.cut.setChecked(True)
        d.adv_toggle.setChecked(True)
        d.price.setText("120")
    win._set_selection({w.id}, set())
    _accept_next_dialog(fill)
    assert win.make_component_dialog(), "Create Component did not make a component"
    d = prj.definition("Window")
    inst = prj.instances("Window")[0]
    assert d.glue == "vertical" and d.cut_opening and d.attributes.get("price") == "120", d
    assert abs(before - _wall_area(prj, a.id) - 1.8) < 1e-6, ("no opening cut", before, _wall_area(prj, a.id))
    # a second copy, then an edit inside the first one reaches it
    new_b, _ = prj.copy_items([w.id], [], 2.5, 0)
    win._after_model_change()
    second = [x for x in prj.instances("Window") if x.id != inst.id][0]
    assert abs(before - _wall_area(prj, a.id) - 3.6) < 1e-6, "the copy did not cut its own opening"
    assert win.open_group(inst.id)
    prj.set_building_height(w.id, 1.5)
    win._after_model_change()
    assert abs(prj.building(second.buildings[0]).height - 1.5) < 1e-6, "the other copy did not follow the edit"
    win.close_group()
    assert win.selected_group_ids() == [inst.id] and win.make_unique_act.isEnabled()

    # a model that always faces the camera turns as the view goes round
    v = np.array([[-0.5, 0, 0], [0.5, 0, 0], [0.5, 0, 1.8], [-0.5, 0, 1.8]], float)
    person = ModelObject(id=prj._next_model_id(), name="Person", parts=[MeshPart(vertices=v,
                         faces=np.array([[0, 1, 2], [0, 2, 3]]), name="figure", color=(60, 90, 160))],
                         matrix=_translation(20, 5, 0))
    prj.models.append(person)
    win._after_model_change()
    win._set_selection(set(), {person.id})
    assert win.make_component_dialog(values={"name": "Person", "description": "", "glue": "horizontal",
                                             "cut_opening": False, "face_camera": True, "shadows_face_sun": True,
                                             "axes": None, "replace_selection": True})
    assert win._facecam, "the face-the-camera copy has no actor of its own"
    cam = win.plotter.camera
    cam.focal_point, cam.position = (20, 5, 1), (20, -30, 6)
    win.plotter.render()
    actor = next(iter(win._facecam.values()))[0]
    m1 = np.array([[actor.GetUserMatrix().GetElement(i, j) for j in range(4)] for i in range(4)])
    cam.position = (55, 5, 6)
    win.plotter.render()
    m2 = np.array([[actor.GetUserMatrix().GetElement(i, j) for j in range(4)] for i in range(4)])
    assert not np.allclose(m1, m2), "the copy did not turn to face the camera"
    win.sun_on.setChecked(True)
    _settle()
    assert "shadows" in win.plotter.actors, "no shadows with the sun on"
    win.sun_on.setChecked(False)

    # place a copy of the window on the east wall of b (glued: it turns to face out of that wall)
    assert win.start_placing("Window")
    n = len(prj.instances("Window"))
    assert win.click_at(*at((12.0, 2.0, 2.0), b.id)), "placing the copy on the wall did not work"
    assert len(prj.instances("Window")) == n + 1
    placed = prj.instances("Window")[-1]
    assert np.allclose(placed.matrix[:2, 1], [-1, 0], atol=1e-6), placed.matrix
    win.set_mode("select")

    # Explode, then undo
    win._select_building(a.id)  # as a click does: the whole group
    assert win.selected_group_ids() == [g.id]
    assert win.explode_selected() and prj.group(g.id) is None
    win.undo()
    assert prj.group(g.id) is not None, "Undo did not bring the group back"

    # the same by typed commands: XP explodes, GRP asks for a name and groups again
    win._select_building(a.id)
    assert win.run_command("xp") and prj.group(g.id) is None, "typing XP did not explode the group"
    win._set_selection({a.id}, set())
    _accept_next_dialog(lambda dlg: dlg.name_edit.setText("Typed group"))
    assert win.run_command("grp"), "typing GRP did not run"
    _settle(30)
    assert any(x.name == "Typed group" for x in prj.groups), [x.name for x in prj.groups]
    win.undo()
    win.undo()
    assert prj.group(g.id) is not None, "Undo did not bring the group back after the typed commands"

    # every panel of the tray opens and fills in; Entity Info names the component
    for key, title, *_ in PANELS:
        win.open_panel(key)
        _settle(30)
        assert win.tray_dock.isVisible() and win.tray_dock.windowTitle() == title, key
    win._select_building(w.id)
    win.open_panel("entity")
    win._tray_sig.clear()
    win.refresh()
    texts = [c.text() for c in win.tray_pages["entity"].findChildren(QtWidgets.QLabel)]
    assert any(t.startswith("Component (") for t in texts), texts
    win.open_panel("entity", toggle=True)
    assert not win.tray_dock.isVisible()
    _settle()


def _walls_face_outwards(prj) -> bool:
    """No reversed faces: every wall triangle's normal points out of its building (into the street or a courtyard)."""
    from .outlines import WALL

    bm = prj.building_mesh
    polys = {b.id: b.polygon for b in prj.buildings}
    v, f = bm.vertices, bm.faces
    for i in np.flatnonzero(bm.kinds == WALL):
        a, b, c = v[f[i]]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n[:2]) < 1e-12:
            continue
        n = n / np.linalg.norm(n)
        mid = (a + b + c) / 3
        if polys[int(bm.building_ids[i])].contains(Point(*(mid[:2] + n[:2] * 0.05))):
            return False
    return True


def check_curves_and_ready_shapes(win, files):
    """The Curve tool bends a wall by a drag and a typed bulge, A / L give a Polygon a curved side, and the Shapes
    panel's tiles place ready shapes by a click and by a drop: walls always face outwards, textures stay."""
    from shapely.geometry import box

    from .gui import _world_to_display

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    prj = win.project
    a = prj.add_building(box(0, 0, 12, 8), 4.0, base_z=0.0)
    win._after_model_change(select=[])
    win.set_view_count(1)
    prj.set_surface_texture("walls", np.full((8, 8, 3), 170, np.uint8), 2.0, name="Brick", building_ids=[a.id])
    textures = dict(prj.building_textures[a.id])
    rail = [b.defaultAction() for b in win.rail.buttons()]
    assert win.tool_actions["curve"] in rail and win.shapes_act in rail, "Curve / Shapes are not on the tool rail"

    # Curve: press on the north wall, drag out, then type the exact bulge
    win.zoom_to_building(a.id)
    win.plotter.render()
    press = _world_to_display(win.plotter, np.array([6.0, 8.0, 2.0]))
    out = _world_to_display(win.plotter, np.array([6.0, 10.0, 2.0]))
    win.set_mode("curve")
    assert win._begin_drag(*press), "the Curve tool did not grab the wall"
    assert win._drag["kind"] == "curve", win._drag["kind"]
    win._drag_update(*out)
    assert prj.building(a.id).polygon.bounds[3] > 9.0, "dragging out did not bend the wall"
    win._end_drag()
    win._cmd_submit("2")
    bent = prj.building(a.id)
    assert abs(bent.polygon.bounds[3] - 10.0) < 1e-6, f"the typed bulge is not exact: {bent.polygon.bounds}"
    assert bent.polygon.area > 96 + 10 and prj.building_textures[a.id] == textures, "the bend lost the wall texture"

    # Polygon with a curved side: A while drawing, then L for straight again
    win.set_mode("poly")
    for pt in ("100,0", "112,0"):
        win._cmd_submit(pt)
    win.tool_actions["curve"].trigger()  # A
    assert win.click_mode == "poly" and win._poly_arc, "A while drawing did not make the next side curved"
    win._cmd_submit("112,8")
    win.tool_actions["poly"].trigger()  # L
    assert win.click_mode == "poly" and not win._poly_arc and win._draw_pts, "L did not go back to straight sides"
    win._cmd_submit("100,8")
    n = len(prj.buildings)
    assert win.finish_polygon(), "the Polygon with a curved side was not finished"
    d = prj.buildings[-1]
    assert len(prj.buildings) == n + 1 and abs(d.polygon.bounds[2] - 116.0) < 1e-6, d.polygon.bounds
    assert abs(d.polygon.area - (96 + 0.5 * 12 * 16 * np.sin(np.radians(15)))) < 1e-6, d.polygon.area

    # Shapes: a tile clicked, then the ground clicked; another tile dropped on the 3D view
    win.open_panel("shapes")
    _settle()
    assert win.tray_dock.isVisible() and win.shapes_panel.isVisibleTo(win), "the Shapes panel did not open"
    next(t for t in win.shapes_panel.tiles if t.key == "star").click()
    assert win.click_mode == "shape", win.click_mode
    win.reset_view()
    win.plotter.render()
    n = len(prj.buildings)
    assert win.click_at(*_world_to_display(win.plotter, np.array([60.0, -25.0, 0.0]))), "the star was not placed"
    star = prj.buildings[-1]
    assert len(prj.buildings) == n + 1 and win.click_mode == "select", "a click did not place one star"
    assert star.id in win._selected_building_ids(), "the new star is not selected"
    assert abs(max(np.ptp(np.asarray(star.polygon.exterior.coords), axis=0)) - 12.0) < 1e-6
    view = win.plotter.interactor
    assert win._drop_shape_at(view.mapTo(win, view.rect().center()), "ring"), "dropping a tile did not place it"
    assert len(prj.buildings[-1].polygon.interiors) == 1, "the round courtyard has no courtyard"
    _settle()
    assert _walls_face_outwards(prj), "a curved wall or a ready shape has faces turned inside out"

    for _ in range(4):
        win.undo()
    _settle()
    assert len(prj.buildings) == 1 and abs(prj.building(a.id).polygon.area - 96.0) < 1e-6, "Undo missed a step"
    assert prj.building_textures[a.id] == textures
    win.open_panel("shapes", toggle=True)
    win.set_mode("select")
    _settle()


def _menu_texts(menu) -> list:
    out = []
    for act in menu.actions():
        if act.menu() is not None:
            out += _menu_texts(act.menu())
        elif act.text():
            out.append(act.text())
    return out


def check_facade_from_photos(win, files):
    """FACADE: a street photo of a shophouse goes on the chosen wall of a building. The window straightens it and
    finds its windows, door, signboard and balcony; "Put on the wall" adds them with the facade picture behind them,
    in one undo step. The wall keeps its texture, every face still faces outwards, and the view shows the wall."""
    import tempfile
    from pathlib import Path

    from PIL import Image
    from shapely.geometry import box

    from . import facade as fc
    from .ui.facade_dialog import FacadeDialog

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    prj = win.project
    a = prj.add_building(box(0, 0, 12, 8), 10.0, base_z=0.0)
    prj.add_building(box(30, 0, 40, 8), 6.0, base_z=0.0)
    win._after_model_change(select=[])
    win.set_view_count(1)
    prj.set_surface_texture("walls", np.full((8, 8, 3), 170, np.uint8), 2.0, name="Brick", building_ids=[a.id])
    textures = dict(prj.building_textures[a.id])
    assert any(t.startswith("Facade from photos") for t in _menu_texts(win.main_menu)), "no Tools menu entry"
    assert win.facade_btn.text().startswith("Facade from photos"), "no button on the Stickers page"
    assert win.open_facade_dialog(show=False) is None, "the window opened with no building chosen"

    # pick the building and its south wall in the wall bar, then type FACADE
    win._after_model_change(select=[a.id])
    _settle()
    south = next(w for w in building_walls(prj.building(a.id).polygon) if w.name == "South wall")
    next(c for c in win.wall_bar.chips() if int(c.property("wallIndex")) == south.index).click()
    _settle()
    assert win.facade_target() == (a.id, south.index), win.facade_target()
    photo = Path(tempfile.mkdtemp(prefix="ptsm_facade_")) / "shophouse.jpg"
    Image.fromarray(fc.sample_photo()).save(photo, quality=92)
    seen = {}

    def fill(dlg):  # runs inside the window's own event loop: it must never raise, or the window stays open
        try:
            job = dlg.jobs[0]
            seen["window"] = type(dlg).__name__
            seen["corners"] = float(np.abs(job.corners - np.array(fc.SAMPLE_CORNERS)).max())
            seen["details"] = sorted(d.kind for d in job.details)
            seen["wall"] = job.wall_index
            dlg.set_mode("both")
        except Exception as e:  # noqa: BLE001 - reported by the asserts below
            seen["error"] = repr(e)

    real = QtWidgets.QFileDialog.getOpenFileNames
    QtWidgets.QFileDialog.getOpenFileNames = staticmethod(lambda *_a, **_k: ([str(photo)], ""))
    try:
        steps = len(prj._undo)
        _accept_next_dialog(fill)
        assert win.run_command("facade"), "FACADE is not a command"
    finally:
        QtWidgets.QFileDialog.getOpenFileNames = real
    _settle(150)
    assert "error" not in seen and seen.get("window") == FacadeDialog.__name__, seen
    assert seen["wall"] == south.index, seen
    assert seen["corners"] < 12, f"the facade's corners were not found: {seen['corners']:.0f} px off"
    assert seen["details"].count("window") == 10 and seen["details"].count("door") == 1, seen["details"]
    made = [st for st in prj.stickers if st.building_id == a.id]
    assert len(prj._undo) == steps + 1, "the facade took more than one undo step"
    assert sum(st.backdrop for st in made) == 1 and len(made) == 1 + len(seen["details"]), [st.name for st in made]
    assert prj.building_textures[a.id] == textures, "the wall lost its texture"
    assert _walls_face_outwards(prj), "the facade turned walls inside out"
    for st in made:  # on the south wall, facing the street
        V, F = st.decal.vertices, st.decal.faces
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        assert (n[:, 1] < 0).all() and np.allclose(V[:, 1], -prj.sticker_offset), st.name
    assert win.selected_wall == (a.id, south.index), win.selected_wall
    assert _chip_text(win, south.index).endswith(f"{len(made)} stickers"), _chip_text(win, south.index)

    # the view was turned to the wall: the red signboard is on screen
    win.plotter.render()
    img = np.asarray(win.plotter.screenshot(return_img=True)).astype(int)
    red = (img[..., 0] > 110) & (img[..., 0] > 2.2 * img[..., 1]) & (img[..., 0] > 2.2 * img[..., 2])
    assert red.sum() > 400, f"the signboard is not seen on the wall ({red.sum()} red pixels)"

    win.undo()
    _settle()
    assert not [st for st in prj.stickers if st.building_id == a.id], "Undo left facade stickers"
    assert prj.building_textures[a.id] == textures
    win.set_mode("select")
    _settle()


def check_a_file_geodatabase_goes_out_and_comes_back_in(win, files):
    """A design on the map is saved as a File Geodatabase, then opened again by its .gdb folder (as Open and a drop
    do) and by a .zip of it: the same buildings, names and heights, at the same place on the map, one Undo."""
    import tempfile
    import zipfile
    from pathlib import Path

    from shapely.geometry import box

    try:
        import pyogrio  # noqa: F401
        import pyproj  # noqa: F401
    except ImportError:  # the map formats are not installed: nothing to check
        return
    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    prj = win.project
    prj.add_building(box(0, 0, 20, 12), 10.0, base_z=0.0)
    kedai = prj.add_building(box(30, 0, 45, 15).difference(box(35, 5, 40, 10)), 6.0, base_z=0.0)
    prj.rename_building(kedai.id, "Kedai")
    prj.set_location(lat=1.558, lon=110.344, elevation=8.0)
    win._after_model_change(select=[])
    before = {b.name or "plain": (b.polygon.area, b.roof_z - b.base_z,
                                  tuple(prj.geo_frame().lonlat([[*b.polygon.bounds[:2], b.base_z]])[0]))
              for b in prj.buildings}
    tmp = Path(tempfile.mkdtemp(prefix="pt_gdb_check_"))
    win.export_map(".gdb", str(tmp / "site.gdb"))
    assert (tmp / "site.gdb").is_dir(), "the geodatabase was not written"
    with zipfile.ZipFile(tmp / "site.zip", "w") as z:
        for f in (tmp / "site.gdb").iterdir():
            z.write(f, f"site.gdb/{f.name}")
    for opened in (tmp / "site.gdb", tmp / "site.zip"):
        win.new_scene()
        win.open_data(str(opened))
        _settle()
        prj = win.project
        assert len(prj.buildings) == 2, f"{opened.name}: {len(prj.buildings)} buildings came back"
        frame = prj.geo_frame()
        for b in prj.buildings:
            area, tall, where = before[b.name if b.name == "Kedai" else "plain"]
            # the file is in UTM 49N, which the design now uses: grid metres, 0.03 % short of ground ones here
            assert abs(b.polygon.area - area) < 0.002 * area and abs(b.roof_z - b.base_z - tall) < 1e-6, b
            got = frame.lonlat([[*b.polygon.bounds[:2], b.base_z]])[0]
            assert abs(got[0] - where[0]) < 1e-7 and abs(got[1] - where[1]) < 1e-7, (got, where)
            assert abs(got[2] - where[2]) < 1e-3, (got, where)
        kedai = next(b for b in prj.buildings if b.name == "Kedai")
        assert len(kedai.polygon.interiors) == 1, "the courtyard did not come back"
        assert prj.undo() and not prj.buildings, "the import is not one Undo"
    print("gdb: a design saved as a File Geodatabase came back by its .gdb folder and by a .zip, same place")


def _shirt_pixels(win) -> int:
    """How much of Khubaib's navy PostTerra shirt is on screen (he faces the view: his front shows)."""
    from . import khubaib

    win.plotter.render()
    img = np.asarray(win.plotter.screenshot(return_img=True)).astype(int)
    return int((np.abs(img[..., :3] - khubaib.SHIRT).max(axis=2) < 22).sum())


def check_khubaib_says_hi_in_a_new_design(win, files):
    """A new design: Khubaib (a 1.77 m person) stands by the origin facing the view and says hi in a speech bubble
    over his head, with no undo step. The bubble follows his head as the view turns, and he turns to face it; Delete
    takes him and his bubble out, Ctrl+Z brings him back, Tools > Add Khubaib adds him again in one undo step, and
    with "Khubaib says hi in new designs" off a new design starts empty."""
    from . import khubaib as kb
    from .ui import khubaibtools as kt

    if win.is_presenting:
        win.leave_present()
    win.set_view_count(1)
    texts = _menu_texts(win.main_menu)
    assert any(t.startswith("Add Khubaib") for t in texts) and "Khubaib says hi in new designs" in texts, texts
    was_on = kt.greets_new_designs()
    try:
        win.khubaib_greets_act.setChecked(True)
        win.new_scene()
        assert win.greet_new_design(delay_ms=0), "Khubaib did not join the new design"
        _settle(600)  # the bubble pops up
        prj = win.project
        found = kb.figures(prj)
        assert len(found) == 1 and not prj.can_undo, "Khubaib must come with the new design, not as an undo step"
        him = found[0]
        g = prj.groups[0]
        assert prj.definition(g.definition).face_camera and g.models == [him.id]
        bubble = win._khubaib_bubble
        assert bubble.isVisible() and bubble.title.startswith("Hi! I'm Khubaib"), (bubble.isVisible(), bubble.title)
        at = win.bubble_anchor()
        free = win.free_view_rect()
        assert at is not None and free.contains(at), f"his head is not in the view ({at}, {free})"
        assert (bubble.pos() + bubble.tip() - at).manhattanLength() <= 2, "the bubble's tail is not on his head"
        assert free.contains(bubble.geometry().center()), "the bubble is under a glass card"
        seen = _shirt_pixels(win)
        assert seen > 2500, f"Khubaib is too small or not facing the view ({seen} shirt pixels)"

        # the view turns: he turns to face it, and the bubble follows his head
        before = bubble.pos()
        win.plotter.camera.azimuth = win.plotter.camera.azimuth + 75
        win.plotter.render()
        _settle(100)
        at = win.bubble_anchor()
        assert at is not None and (bubble.pos() + bubble.tip() - at).manhattanLength() <= 2
        assert bubble.pos() != before, "the bubble stayed where it was"
        assert _shirt_pixels(win) > 0.6 * seen, "Khubaib did not turn to face the view"

        # Delete takes him and his bubble out; Undo brings him back
        win.select_group(g.id)
        win.delete_selection()
        _settle(100)
        assert not kb.figures(prj) and not bubble.speaking and not bubble.isVisible(), "Delete left Khubaib or his bubble"
        win.undo()
        _settle(100)
        assert len(kb.figures(prj)) == 1, "Undo did not bring Khubaib back"

        # Tools > Add Khubaib: one undo step, and he says hi again
        steps = len(prj._undo)
        act = next(a for a in win.main_menu.findChildren(QtGui.QAction) if a.text().startswith("Add Khubaib"))
        act.trigger()
        _settle(500)
        assert len(kb.figures(prj)) == 2 and len(prj._undo) == steps + 1 and len(prj.definitions) == 1
        assert bubble.isVisible() and bubble.title.startswith("Hi again"), bubble.title
        win.undo()
        _settle(100)
        assert len(kb.figures(prj)) == 1

        # turned off: a new design starts empty
        win.khubaib_greets_act.setChecked(False)
        win.new_scene()
        assert not win.greet_new_design(delay_ms=0) and not win.project.models, "Khubaib came though turned off"
    finally:
        win.khubaib_greets_act.setChecked(was_on)
    win.new_scene()
    win.set_mode("select")
    _settle()


def check_khubaib_wears_the_theme(win, files):
    """A festive theme dresses Khubaib in the 3D view (Chinese New Year, Hari Raya, Gawai, Halloween, Christmas) and
    his bubble sits on the costume's head; the design itself keeps his PostTerra polo and gains no undo step. Back on
    Light he wears his polo again."""
    from . import khubaib as kb
    from .ui import appearance as ap
    from .ui import theme as th

    start = th.active()
    try:
        win.apply_ui_theme(ap.preset("light"))
        win.new_scene()
        calls = [0]  # nobody to dress: a new outfit redraws no models
        real = win.render_model
        win.render_model = lambda *a, **k: (calls.__setitem__(0, calls[0] + 1), real(*a, **k))[1]
        try:
            for pid in ap.FESTIVE_ORDER:
                win.apply_ui_theme(ap.preset(pid))
        finally:
            del win.render_model
        assert calls[0] == 0, f"with no Khubaib in the design the outfits redrew the models {calls[0]} times"
        win.apply_ui_theme(ap.preset("light"))
        _g, m = kb.add_figure(win.project, (0.0, 0.0, 0.0), undo=False)
        win.render_model()
        undo = len(win.project._undo)
        for pid in ap.FESTIVE_ORDER:
            win.apply_ui_theme(ap.preset(pid))
            _settle(50)
            seen = next(o for o in win.model_objs if o.model_id == m.id)
            assert seen.image is kb.picture(ap.preset(pid).outfit), f"{pid}: Khubaib is not dressed for the theme"
            kept = next(o for o in win.project.model_objects() if o.model_id == m.id)
            assert kept.image is kb.picture(), f"{pid}: the design itself was dressed"
            assert len(win.project._undo) == undo, f"{pid}: dressing him made an undo step"
            head = kb.head_point(m, win._outfit())[2]
            assert abs(head - (kb.full_height(pid) + 0.12)) < 1e-6, (pid, head)

        # what the view adds round him follows the costume (Gawai's headdress is the tallest): the selection box, the
        # Hidden line edges, the faded copy while another group is open, his shadow
        def top_of(name) -> float:
            actors = [a for n, a in win.plotter.actors.items() if n == name or (name == "faded" and n.startswith(name))]
            assert actors, f"no {name} drawn"
            return max(a.GetBounds()[5] for a in actors)

        def shadow_size() -> float:
            b = win.plotter.actors["shadows"].GetBounds()
            return float(np.hypot(b[1] - b[0], b[3] - b[2]))

        tall = kb.full_height("gawai")
        win.sun_on.setChecked(True)
        win.sun_time.setValue(9 * 4)  # a low morning sun: long shadows
        _settle(50)
        polo_shadow = shadow_size()
        win.apply_ui_theme(ap.preset("gawai"))
        _settle(50)
        try:
            assert shadow_size() > polo_shadow * 1.04, ("his shadow is still the polo's", shadow_size(), polo_shadow)
            win._set_selection(set(), {m.id})
            assert abs(top_of("model_highlight") - (tall + 0.05)) < 0.02, ("selection box", top_of("model_highlight"))
            win._set_selection(set(), set())
            win.set_face_style("hidden")
            assert abs(top_of("style_edges") - tall) < 0.02, ("Hidden line edges", top_of("style_edges"))
            win.set_face_style("textured")
            g2, _m2 = kb.add_figure(win.project, (6.0, 0.0, 0.0), undo=False)
            win.render_model()
            assert win.open_group(g2.id)
            assert abs(top_of("faded") - tall) < 0.02, ("the faded copy", top_of("faded"))
            win.close_group()
        finally:
            win.set_face_style("textured")
            win.sun_on.setChecked(False)
        win.apply_ui_theme(ap.preset("light"))
        ids = {f.id for f in kb.figures(win.project)}  # closing his component may have made his copies anew
        seen = [o for o in win.model_objs if getattr(o, "model_id", None) in ids]
        assert seen and all(o.image is kb.picture() for o in seen), "back on Light he still wears the costume"
    finally:
        win.apply_ui_theme(start)
        win.new_scene()
        _settle()


def _leaf_rects(win, bars) -> list:
    """The controls of *bars* (leaf widgets; spin, combo and text boxes whole), festive overlays aside, in the window's
    coordinates: the rule the festive stage keeps to."""
    from .ui.festive_stage import control_rects

    return control_rects(bars, win)


def check_festive_themes_dress_the_window(win, files):
    """Each festive theme dresses the window: lanterns, a ketupat or bats only in the free space of the top band (never
    on a control or the 3D view), the Chinese New Year dragon setting off when it is picked, props in the status row,
    the Hari Raya moon, the Gawai beads; the festive clock runs and the 3D view never renders for them. Mirrored and in
    Present too; back on Light everything is gone and the clock stops."""
    from dataclasses import replace

    from . import khubaib as kb
    from .ui import appearance as ap
    from .ui import dragon, festive, graphics, store
    from .ui import theme as th
    from .ui.festive_stage import FLYERS, GROUND, HANGING

    c = festive.clock()
    patched = True  # held in front for the whole check: a hidden desktop never puts the app there, and a click on
    # another window during a run would take it away halfway (the clock pauses then: ui/festive.py _active)
    if patched:
        c._active = lambda: True
    profile = graphics._current  # Balanced and Low keep the festive things still: this checks them moving, as High
    graphics._current = replace(graphics.current(), animations=True)
    start = th.active()
    was_mirrored = bool(store.ui_layout()["mirror"])
    if win.is_presenting:
        win.leave_present()
    bars = (win.top_bar, *win._festive_rows())
    view = win.plotter.interactor

    def view_rect() -> QtCore.QRect:
        return QtCore.QRect(view.mapTo(win, QtCore.QPoint(0, 0)), view.size())

    def bars_settled(stage, quiet_ms=250, most_ms=3000):
        """Wait until the band and the bars' controls stop moving: the tool rail and the side panels can take another
        pass a few hundred ms after a change (swapping sides), and the stage follows that pass when it comes."""
        last, still, waited = None, QtCore.QElapsedTimer(), QtCore.QElapsedTimer()
        still.start()
        waited.start()
        while waited.elapsed() < most_ms:
            now = (stage.band(), stage._controls(QtCore.QPoint(0, 0)))
            if now != last:
                last = now
                still.restart()
            elif still.elapsed() >= quiet_ms:
                return
            _settle(30)

    def stage_in_free_space(pid: str):
        t = ap.preset(pid)
        stage = win._festive_stage
        bars_settled(stage)
        wanted = bool(HANGING.get(t.decor) or FLYERS.get(t.decor) or t.dragon)
        assert stage.isVisible() == wanted, (pid, stage.isVisible())
        g = stage.geometry()
        assert g.top() >= 0 and g.bottom() < view_rect().top(), f"{pid}: the stage {g} reaches the 3D view"
        controls = _leaf_rects(win, bars)
        for kind, r in stage.items():
            r = r.translated(stage.pos())
            hit = [cr for cr in controls if r.intersects(cr)]
            assert not hit, f"{pid}: the {kind} at {r} covers a control at {hit[0]}"
            assert not r.intersects(view_rect()), f"{pid}: the {kind} is on the 3D view"
        placed = list(stage.items())
        stage.relayout()  # placed for the bars as they are now, not as they were
        assert stage.items() == placed, f"{pid}: the items were placed for old bars: {placed} -> {stage.items()}"
        return stage

    try:
        win.apply_ui_theme(ap.preset("light"))
        win.new_scene()
        kb.add_figure(win.project, (0.0, 0.0, 0.0), undo=False)
        win.render_model()
        for pid in ap.FESTIVE_ORDER:
            win.apply_ui_theme(ap.preset(pid))
            _settle(300)
            assert c.running(), f"{pid}: the festive clock is not running"
            stage = stage_in_free_space(pid)
            props, bar = win._festive_props, win.statusBar()
            assert props.isVisible() == bool(GROUND.get(pid)), f"{pid}: the status row props"
            if props.isVisible():
                assert bar.rect().contains(QtCore.QRect(props.mapTo(bar, QtCore.QPoint(0, 0)), props.size()))
            assert win.top_bar.moon.isVisible() == (pid == "raya"), f"{pid}: the moon"
            beads = [w for w in win.top_bar.findChildren(QtWidgets.QWidget) if w.property("festive") == "beads"]
            assert any(b.isVisible() for b in beads) == (pid == "gawai"), f"{pid}: the beads"
            if pid == "cny":
                assert stage._dragon_t0 is not None and dragon.progress(c.time() - stage._dragon_t0) is not None, \
                    "the dragon did not set off when Chinese New Year was picked"
            # the theme's own redraws (Khubaib changes clothes) end with a late one or two (the glass cards catching
            # up, then the 5-a-second auto redraw): wait for the view to go quiet, then count. Decorations that drew
            # the 3D view would keep it from going quiet (they move 20 times a second) and be counted.
            ren_win = win.plotter.ren_win
            last = [QtCore.QElapsedTimer()]
            last[0].start()
            tag = ren_win.AddObserver("EndEvent", lambda *_: last[0].restart())
            waited = QtCore.QElapsedTimer()
            waited.start()
            try:
                while last[0].elapsed() < 400 and waited.elapsed() < 4000:
                    _settle(50)
            finally:
                ren_win.RemoveObserver(tag)
            renders = [0]
            tag = ren_win.AddObserver("EndEvent", lambda *_: renders.__setitem__(0, renders[0] + 1))
            try:
                _settle(600)
            finally:
                ren_win.RemoveObserver(tag)
            assert renders[0] == 0, f"{pid}: the 3D view rendered {renders[0]} times for the decorations"

        # mirrored: the tool rail on the right, the 3D view moves; the stage follows it
        win.apply_ui_theme(ap.preset("cny"))
        try:
            win.apply_ui_layout({"mirror": True})
            _settle(300)
            stage_in_free_space("cny")
        finally:
            win.apply_ui_layout({"mirror": was_mirrored})
            _settle(200)

        # Plan + 3D and 3 views rebuild the per-view row (from the menu, and from a scene that remembers its views):
        # the band stays put, the hanging items move off the new controls
        try:
            for pid in ("halloween", "cny"):
                win.apply_ui_theme(ap.preset(pid))
                _settle(200)
                for n in (2, 3):
                    win.choose_layout(n)
                    _settle(200)
                    stage_in_free_space(pid)
                    win.set_view_count(1)  # as a scene with one view does
                    _settle(200)
                    win.set_view_count(n)  # a scene that remembers n views
                    _settle(200)
                    stage_in_free_space(pid)
        finally:
            win.choose_layout(1)
            _settle(200)

        # a small window, with 3 views too
        was_max, size = win.isMaximized(), win.size()
        try:
            win.showNormal()
            win.resize(1024, 700)
            _settle(300)
            for pid in ap.FESTIVE_ORDER:
                win.apply_ui_theme(ap.preset(pid))
                _settle(200)
                stage_in_free_space(pid)
            win.choose_layout(3)
            _settle(200)
            stage_in_free_space(pid)
        finally:
            win.choose_layout(1)
            win.showMaximized() if was_max else win.resize(size)
            _settle(300)

        # Present: the top bar alone, nothing on the 3D view
        win.enter_present()
        _settle(400)
        try:
            stage = win._festive_stage
            assert stage.band().height() == win.top_bar.height(), (stage.band(), win.top_bar.height())
            assert not stage.geometry().intersects(view_rect()), "in Present the stage reaches the 3D view"
            for kind, r in stage.items():
                assert not r.translated(stage.pos()).intersects(view_rect()), f"in Present the {kind} is on the view"
        finally:
            win.leave_present()
            _settle(300)

        win.apply_ui_theme(ap.preset("light"))
        _settle(150)
        assert not c.running(), "the festive clock still runs on Light"
        assert not win._festive_stage.isVisible() and not win._festive_props.isVisible()
        assert not win.top_bar.moon.isVisible()
        assert not any(w.isVisible() for w in win.top_bar.findChildren(QtWidgets.QWidget)
                       if w.property("festive") == "beads")
    finally:
        if patched:
            del c._active
        graphics._current = profile
        win.apply_ui_theme(start)
        win.new_scene()
        _settle()


def check_festive_decorations_take_clicks_safely(win, files):
    """The festive decorations can be played with, safely: a click on a hanging lantern sets it swinging with a burst
    of sparks and goes no further; a click on a button beside it still reaches the button; the pointer coming onto a
    lantern sets it swinging; a click on the Christmas props runs the lights' chase and a flurry; with animations off
    nothing reacts."""
    from .ui import appearance as ap
    from .ui import festive, motion
    from .ui import theme as th

    app = QtWidgets.QApplication.instance()
    c = festive.clock()
    patched = True  # held in front for the whole check: a hidden desktop never puts the app there, and a click on
    # another window during a run would take it away halfway (the clock pauses then: ui/festive.py _active)
    if patched:
        c._active = lambda: True
    start, was_motion, real_cursor = th.active(), motion.enabled(), festive._cursor_pos
    if win.is_presenting:
        win.leave_present()

    def click(at_global: QtCore.QPoint) -> QtWidgets.QWidget:
        """A left click where Qt would deliver it: to the widget under that point."""
        under = app.widgetAt(at_global)
        assert under is not None and under.window() is win, f"not the window under {at_global}"
        QTest.mouseClick(under, Qt.LeftButton, Qt.NoModifier, under.mapFromGlobal(at_global))
        _settle(60)
        return under

    try:
        motion.set_enabled(True, remember=False)
        win.apply_ui_theme(ap.preset("cny"))
        _settle(500)
        stage = win._festive_stage
        assert stage.isVisible() and stage.items(), "no lantern to click"  # two, or one where the bars are full
        stage._bursts.clear()
        r0 = stage.items()[0][1]
        under = click(stage.mapToGlobal(r0.center()))
        assert [b[0] for b in stage.bursts()] == ["sparks"], f"a click on a lantern ({under}): {stage.bursts()}"
        assert stage.swing_at(0, c.time()) != 0.0, "the clicked lantern did not swing"

        bars = (win.top_bar, *win._festive_rows())
        buttons = [b for bar in bars for b in bar.findChildren(QtWidgets.QAbstractButton)
                   if b.isVisible() and b.isEnabled() and b.width() > 4 and app.widgetAt(b.mapToGlobal(b.rect().center())) is b]
        near = min(buttons, key=lambda b: (b.mapTo(stage, b.rect().center()) - r0.center()).manhattanLength())
        stage._bursts.clear()
        QTest.mousePress(near, Qt.LeftButton, Qt.NoModifier, near.rect().center())
        down = near.isDown()
        QTest.mouseRelease(near, Qt.LeftButton, Qt.NoModifier, QtCore.QPoint(-50, -50))  # let go off it: no action
        _settle(60)
        assert down and stage.bursts() == [], f"the button beside a lantern ({near.text()!r}) did not take the press"

        # empty bar space just beside the lantern: the press goes on to the bar, the stage keeps nothing
        free = stage._free()
        spots = [QtCore.QPoint(x, r0.center().y()) for x in range(0, stage.width(), 5)]
        spots = [q for q in spots if free.contains(q) and stage._at(q) is None
                 and app.widgetAt(stage.mapToGlobal(q)) in stage._watched]
        assert spots, "no empty bar space beside the lanterns to click"
        q = min(spots, key=lambda q: abs(q.x() - r0.center().x()))
        under = click(stage.mapToGlobal(q))
        press = QtGui.QMouseEvent(QtCore.QEvent.MouseButtonPress, QtCore.QPointF(under.mapFromGlobal(stage.mapToGlobal(q))),
                                  QtCore.QPointF(stage.mapToGlobal(q)), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        assert stage.bursts() == [] and not stage.eventFilter(under, press), \
            f"a click on the bar beside a lantern ({under}) was kept: {stage.bursts()}"

        last = len(stage.items()) - 1
        r1 = stage.items()[last][1]
        stage._pokes.clear()
        festive._cursor_pos = lambda: stage.mapToGlobal(r1.center())  # the pointer comes onto the last lantern
        stage.hover(None, c.time())
        c._tick()
        assert stage.swing_at(last, c.time() + 0.15) != 0.0, "the pointer over a lantern did not set it swinging"
        festive._cursor_pos = real_cursor

        win.apply_ui_theme(ap.preset("christmas"))
        _settle(400)
        props = win._festive_props
        assert props.isVisible() and props.height() <= win.statusBar().height(), "the props in the status row"
        click(props.mapToGlobal(props.prop_rects()[0][1].center().toPoint()))
        lights = [w for w in win.top_bar.findChildren(festive.LightsStrip) if not w.isHidden()]
        assert lights and lights[0].chasing(c.time() + 0.2), "a click on the tree did not run the lights' chase"
        assert festive.flurry_k(c.time() + 0.4) > 0.0, "a click on the tree brought no flurry"

        motion.set_enabled(False, remember=False)  # animations off: nothing reacts, clicks fall through
        win.apply_ui_theme(ap.preset("cny"))
        _settle(300)
        stage._bursts.clear()
        stage._pokes.clear()
        click(stage.mapToGlobal(stage.items()[0][1].center()))
        assert stage.bursts() == [] and stage.swing_at(0, c.time()) == 0.0, "a lantern reacted with animations off"
    finally:
        festive._cursor_pos = real_cursor
        motion.set_enabled(was_motion, remember=False)
        win.apply_ui_theme(start)
        if patched:
            del c._active
        c.sync()
        _settle()


def check_festive_themes_follow_the_calendar(win, files):
    """The festive themes follow the calendar: in December the window wears Christmas (stage, Khubaib's outfit) without
    keeping it as the person's theme; a theme picked by hand stays that month; the theme picker's "Follow the
    festivals" tick shows the festival again at once, and off brings their own theme back; High contrast is never
    replaced; after the month their own theme returns."""
    import os

    from . import khubaib as kb
    from .ui import appearance as ap
    from .ui import festive_calendar as fc
    from .ui import store
    from .ui import theme as th

    def on(day):
        os.environ[fc.ENV] = day
        win.follow_calendar()
        _settle(150)

    start, day_was = th.active(), os.environ.get(fc.ENV)
    try:
        ap.set_follows_festivals(True)
        on("2027-07-15")
        win.apply_ui_theme(ap.preset("light"))  # their own theme, picked by hand outside the festival months
        on("2026-12-09")
        assert th.active() == ap.preset("christmas") and win._calendar_pid == "christmas", th.active().name
        assert win._festive_props.isVisible(), "the Christmas tree and gifts did not show in December"
        assert win._outfit() == kb.outfit_or_everyday(ap.preset("christmas").outfit) != "", win._outfit()
        assert ap.load_active() == ap.preset("light") and store.theme() == "light", "Christmas was kept as theirs"

        win.apply_ui_theme(ap.preset("dark"))  # picked by hand: stays this month
        on("2026-12-20")
        assert th.active() == ap.preset("dark") and ap.load_active() == ap.preset("dark") and win._outfit() == ""

        win.show_theme_picker()
        QtWidgets.QApplication.processEvents()
        tick = win._theme_picker.findChild(QtGui.QAction, "FollowFestivals")
        assert tick is not None and tick.isChecked(), "the picker has no ticked Follow the festivals"
        tick.trigger()  # off: their own theme (dark already)
        _settle(150)
        assert not ap.follows_festivals() and th.active() == ap.preset("dark")
        tick.trigger()  # on again: this month's festival at once, though picked away from
        _settle(150)
        assert ap.follows_festivals() and th.active() == ap.preset("christmas"), th.active().name
        win._theme_picker.close()
        win.set_follow_festivals(False)  # off while Christmas shows: their own theme and Khubaib's polo at once
        _settle(150)
        assert th.active() == ap.preset("dark") and win._outfit() == "" and not win._festive_props.isVisible()
        win.set_follow_festivals(True)

        win.apply_ui_theme(th.contrast_theme())  # High contrast is never replaced
        for _pid, day in fc.festival_days(2027):
            on(day.isoformat())
            assert th.is_contrast(th.active()), f"High contrast was replaced on {day}"

        win.apply_ui_theme(ap.preset("light"))
        on("2027-02-01")
        assert th.active() == ap.preset("cny"), th.active().name
        on("2027-04-15")  # Sakura has April
        assert th.active() == ap.preset("sakura"), th.active().name
        on("2027-05-15")  # no festival in May: their own theme
        assert th.active() == ap.preset("light") and win._calendar_pid is None, th.active().name
        on("2027-11-30")  # Autumn has November, to its last day
        assert th.active() == ap.preset("autumn"), th.active().name
        on("2027-09-15")  # nothing in September: their own theme again
        assert th.active() == ap.preset("light"), th.active().name

        on("2026-12-09")  # the Theme studio in December: a theme tried, then Undo changes
        assert th.active() == ap.preset("christmas"), th.active().name
        studio = win.open_theme_studio()
        _settle(150)
        studio.list.setCurrentItem(next(studio.list.item(i) for i in range(studio.list.count())
                                        if studio.list.item(i).text() == "Dark"))
        assert th.active() == ap.preset("dark"), th.active().name
        studio.findChild(QtWidgets.QPushButton, "undo_changes").click()
        studio.close()
        _settle(150)
        assert th.active() == ap.preset("christmas") and ap.load_active() == ap.preset("light"), "Undo kept Christmas"
        on("2027-01-02")
        assert th.active() == ap.preset("light"), f"after December the studio's Undo left {th.active().name}"
        assert win._calendar_timer.isActive() and win._calendar_timer.interval() == 10 * 60 * 1000
    finally:
        if day_was is None:
            os.environ.pop(fc.ENV, None)
        else:
            os.environ[fc.ENV] = day_was
        ap.set_follows_festivals(True)
        win.apply_ui_theme(start)
        win.follow_calendar()
        _settle()
    print("festive calendar: December wears Christmas (not kept), hand pick stays, tick on/off, High contrast kept")


def check_the_camera_and_keys_work_like_sketchup(win, files):
    """SketchUp's keys (and no key on two commands, where neither would work); the wheel zooming at the mouse with
    no limit, through a building and far out, in 3D and in a plan; the middle button orbiting about the point under
    the mouse with a level horizon, Shift+middle and the right button panning, a middle double click centring;
    Orbit / Pan / Zoom Window
    as tools; Esc cancelling and staying in the tool; Line on open ground drawing a new building."""
    import numpy as np
    from PySide6 import QtCore, QtGui, QtWidgets
    from shapely.geometry import box

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    prj = win.project
    b = prj.add_building(box(0, 0, 20, 10), 8.0, base_z=0.0)
    win._after_model_change(select=[])
    win.set_mode("select")
    win.reset_view()
    _settle()
    it, iren = win.plotter.interactor, win.plotter.iren.interactor
    ren = win.plotter.renderer
    cam = ren.GetActiveCamera()
    w, h = ren.GetSize()

    # the keys: SketchUp's defaults, none of them on two commands
    sketchup = {"select": "Space", "line": "L", "rect": "R", "circle": "C", "curve": "A", "pushpull": "P",
                "offset": "F", "movebld": "M", "rotatebld": "Q", "scalebld": "S", "eraser": "E", "paint": "B",
                "tape": "T", "orbit": "O", "pan": "H", "zoom": "Z"}
    for mode, key in sketchup.items():
        got = win.tool_actions[mode].shortcut().toString()
        assert got == key, f"{mode} is on {got!r}, not on SketchUp's {key}"
    for act, key in ((win.zoom_extents_act, "Shift+Z"), (win.back_edges_act, "K"), (win.make_component_act, "G"),
                     (win.select_all_act, "Ctrl+A"), (win.select_none_act, "Ctrl+T"), (win.escape_act, "Esc")):
        assert act.shortcut().toString() == key, f"{act.text()} is on {act.shortcut().toString()!r}, not {key}"
    owners = {}
    for a in win.findChildren(QtGui.QAction):
        if a is win.present_esc_act:  # only on while presenting, when Esc's other command is off
            continue
        for k in a.shortcuts():
            owners.setdefault(k.toString(), []).append(a.text())
    twice = {k: v for k, v in owners.items() if len(v) > 1}
    assert not twice, f"keys on two commands, so neither works: {twice}"

    def project(p):
        ren.SetWorldPoint(*map(float, p), 1.0)
        ren.WorldToDisplay()
        return np.array(ren.GetDisplayPoint()[:2])

    def pixel_on(p):
        """The display pixel of world point *p*, as a wheel event there would give it."""
        x, y = project(p)
        return win._qt_to_display(QtCore.QPointF(win._display_to_qt(x, y)))

    def glided():
        """Wait until the view has glided to where a notch, a double click or Zoom Window sends it."""
        for _ in range(60):
            _settle(30)
            if not (win._wheel_smooth.is_active() or win._nav_anim.is_active()):
                return

    def wheel(x, y, notches=1):
        pos = QtCore.QPointF(win._display_to_qt(x, y))
        e = QtGui.QWheelEvent(pos, QtCore.QPointF(it.mapToGlobal(pos.toPoint())), QtCore.QPoint(0, 0),
                              QtCore.QPoint(0, int(round(120 * notches))), QtCore.Qt.NoButton, QtCore.Qt.NoModifier,
                              QtCore.Qt.NoScrollPhase, False)
        QtWidgets.QApplication.sendEvent(it, e)
        glided()

    # the wheel zooms towards what is under the mouse, which stays under the mouse
    x, y = pixel_on((15.0, 7.0, 8.0))  # on the roof, off the middle of the view
    target = win._nav_point(ren, x, y)
    assert -0.05 <= target[0] <= 20.05 and -0.05 <= target[1] <= 10.05 and -0.05 <= target[2] <= 8.05, \
        f"the point under the mouse {target} is not on the building"
    c0 = np.array(cam.GetPosition())
    d0 = np.linalg.norm(target - c0)
    wheel(x, y)
    d1 = np.linalg.norm(target - np.array(cam.GetPosition()))
    assert abs(d1 / d0 - 0.8) < 0.02, f"one notch went {1 - d1 / d0:.0%} of the way, not a fifth"
    assert np.linalg.norm(project(target) - (x, y)) < 2.5, "the point under the mouse moved away from the mouse"
    # ... with no limit: on through the roof, the floor and the ground
    u = (target - c0) / d0
    last = float(np.dot(np.array(cam.GetPosition()) - c0, u))
    for _ in range(80):
        wheel(x, y)
        now = float(np.dot(np.array(cam.GetPosition()) - c0, u))
        assert now > last, "a wheel notch did not move in: the zoom stuck"
        last = now
    assert last > d0 + 0.2, f"the zoom stopped {d0 - last:.2f} m short of the roof instead of going through"
    # ... and out without an end
    win.reset_view()
    _settle()
    mid = np.array([10.0, 5.0, 4.0])
    far0 = np.linalg.norm(np.array(cam.GetPosition()) - mid)
    x, y = pixel_on(mid)
    for _ in range(40):
        wheel(x, y, -1)
    far = np.linalg.norm(np.array(cam.GetPosition()) - mid)
    assert far > 1000 * far0, f"zooming out stopped at {far / far0:.0f} times as far"
    win.reset_view()
    _settle()

    # a plan zooms about the mouse too
    win._set_view_kind(win.main_view, "Top")
    _settle()
    corner = np.array([18.0, 8.0, 8.0])
    x, y = pixel_on(corner)
    scale0 = cam.GetParallelScale()
    for _ in range(3):
        wheel(x, y)
    assert abs(cam.GetParallelScale() / scale0 - 0.8 ** 3) < 1e-6, f"three notches in the plan: {cam.GetParallelScale() / scale0:.4f}, not {0.8 ** 3:.4f}"
    assert np.linalg.norm(project(corner) - (x, y)) < 2.5, "the plan's point under the mouse moved away from it"
    win._set_view_kind(win.main_view, "3D")
    _settle()

    def drag(button, start, end, shift=0, repeat=0):
        press, release = {"left": ("LeftButtonPressEvent", "LeftButtonReleaseEvent"),
                          "middle": ("MiddleButtonPressEvent", "MiddleButtonReleaseEvent"),
                          "right": ("RightButtonPressEvent", "RightButtonReleaseEvent")}[button]
        iren.SetEventInformation(int(start[0]), int(start[1]), 0, shift, "\0", repeat, None)
        iren.InvokeEvent(press)
        if end is not None:
            iren.SetEventInformation(int(end[0]), int(end[1]), 0, shift, "\0", 0, None)
            iren.InvokeEvent("MouseMoveEvent")
        iren.SetEventInformation(int((end or start)[0]), int((end or start)[1]), 0, shift, "\0", 0, None)
        iren.InvokeEvent(release)
        _settle(30)

    def level():
        dop = np.array(cam.GetDirectionOfProjection())
        return abs(np.cross(dop, cam.GetViewUp())[2]) < 1e-6

    # the middle button orbits about the point it is pressed on, keeping the horizon level
    x, y = pixel_on((5.0, 3.0, 8.0))
    pivot = win._nav_point(ren, x, y)
    r0 = np.linalg.norm(np.array(cam.GetPosition()) - pivot)
    dir0 = np.array(cam.GetDirectionOfProjection())
    drag("middle", (x, y), (x + 150, y - 60))
    dir1 = np.array(cam.GetDirectionOfProjection())
    assert abs(np.linalg.norm(np.array(cam.GetPosition()) - pivot) - r0) < 1e-6 * max(r0, 1.0), \
        "the orbit did not go round the point under the mouse"
    assert level(), "the orbit tipped the horizon"
    turned = np.degrees(np.arctan2(dir0[0] * dir1[1] - dir0[1] * dir1[0], dir0[0] * dir1[0] + dir0[1] * dir1[1]))
    assert abs(abs(turned) - 150 * 200.0 / w) < 1.0, f"the orbit turned {turned:.1f} degrees"
    # Shift+middle pans: what is under the mouse follows it
    x, y = pixel_on((10.0, 5.0, 8.0))
    p = win._nav_point(ren, x, y)
    drag("middle", (x, y), (x + 80, y + 50), shift=1)
    assert np.linalg.norm(project(p) - (x + 80, y + 50)) < 2.5, "the pan did not keep the point under the mouse"
    # the right button moves the view right, left, up and down the same way (the view does not turn)
    for dx, dy in ((120, 0), (-200, 0), (0, 90), (0, -150)):
        x, y = pixel_on((10.0, 5.0, 8.0))
        p, dop = win._nav_point(ren, x, y), np.array(cam.GetDirectionOfProjection())
        drag("right", (x, y), (x + dx, y + dy))
        assert np.linalg.norm(project(p) - (x + dx, y + dy)) < 2.5, f"the right-drag by {dx}, {dy} did not pan"
        assert np.allclose(cam.GetDirectionOfProjection(), dop), "the right-drag turned the view"
    # a double click with the middle button centres the view there
    x, y = pixel_on((2.0, 2.0, 8.0))
    p = win._nav_point(ren, x, y)
    drag("middle", (x, y), None, repeat=1)
    glided()
    assert np.linalg.norm(project(p) - (w / 2.0, h / 2.0)) < 2.5, "the double click did not centre the view"

    # Orbit as a tool: the left button orbits, and a click selects nothing
    win.reset_view()
    _settle()
    QTest.keyClick(it, QtCore.Qt.Key_O)
    assert win.click_mode == "orbit" and it.cursor().shape() == QtCore.Qt.SizeAllCursor, "O is not Orbit"
    x, y = pixel_on((10.0, 5.0, 8.0))
    dir0 = np.array(cam.GetDirectionOfProjection())
    drag("left", (x, y), (x - 100, y))
    assert np.linalg.norm(np.array(cam.GetDirectionOfProjection()) - dir0) > 0.05 and level(), "Orbit did not orbit"
    drag("left", (x, y), None)
    assert not win._selected_building_ids(), "a click with Orbit selected the building"
    # Zoom Window: the box's middle comes to the middle of the view, nearer
    QTest.keyClick(it, QtCore.Qt.Key_W, QtCore.Qt.ControlModifier | QtCore.Qt.ShiftModifier)
    assert win.click_mode == "zoomwin", "Ctrl+Shift+W is not Zoom Window"
    x, y = pixel_on((4.0, 4.0, 8.0))
    p = win._nav_point(ren, x, y)
    far = np.linalg.norm(np.array(cam.GetPosition()) - p)
    drag("left", (x - 40, y - 30), (x + 40, y + 30))
    glided()
    assert np.linalg.norm(project(p) - (w / 2.0, h / 2.0)) < 3.0, "Zoom Window did not centre the box"
    assert np.linalg.norm(np.array(cam.GetPosition()) - p) < 0.3 * far, "Zoom Window did not zoom in"
    QTest.keyClick(it, QtCore.Qt.Key_Z, QtCore.Qt.ShiftModifier)  # Zoom Extents
    _settle()
    x, y = pixel_on((10.0, 5.0, 4.0))
    assert 0 < x < w and 0 < y < h, "Shift+Z did not bring the model back into view"

    # the keys reach the tools from the 3D view
    for key, mode in ((QtCore.Qt.Key_Space, "select"), (QtCore.Qt.Key_L, "line"), (QtCore.Qt.Key_P, "pushpull"),
                      (QtCore.Qt.Key_H, "pan"), (QtCore.Qt.Key_Z, "zoom"), (QtCore.Qt.Key_Space, "select")):
        QTest.keyClick(it, key)
        assert win.click_mode == mode, f"{QtGui.QKeySequence(key).toString()} gave {win.click_mode}, not {mode}"
    QTest.keyClick(it, QtCore.Qt.Key_K)
    assert win.back_edges, "K did not show the back edges"
    QTest.keyClick(it, QtCore.Qt.Key_K)
    assert not win.back_edges, "K again did not hide the back edges"
    QTest.keyClick(it, QtCore.Qt.Key_A, QtCore.Qt.ControlModifier)
    assert win._selected_building_ids() == [b.id], "Ctrl+A did not select everything"
    QTest.keyClick(it, QtCore.Qt.Key_T, QtCore.Qt.ControlModifier)
    assert not win._selected_building_ids(), "Ctrl+T did not select nothing"

    # Esc cancels and stays in the tool; again, back to Select
    ground = (int(w * 0.1), int(h * 0.1))  # open ground in the lower left of the view
    assert win._model_hit(*ground) is None and win._ground_point(*ground) is not None, "no open ground there"
    win.set_mode("rect")
    win.click_at(*ground)
    assert len(win._draw_pts) == 1, "the rectangle did not start"
    QTest.keyClick(it, QtCore.Qt.Key_Escape)
    assert win.click_mode == "rect" and not win._draw_pts, "Esc did not cancel the rectangle and stay in it"
    QTest.keyClick(it, QtCore.Qt.Key_Escape)
    assert win.click_mode == "select", "Esc with nothing going on did not go back to Select"
    # Line on open ground draws a new building, as SketchUp's Line does
    win.set_mode("line")
    win.click_at(*ground)
    assert win.click_mode == "poly" and len(win._draw_pts) == 1, "Line on the ground did not start a building"
    win.escape_pressed()
    win.escape_pressed()
    assert win.click_mode == "select" and not win._draw_pts
    win.reset_view()
    _settle()


def check_designs_from_the_panel(win, files):
    """The Designs panel (Tools > Designs): a double door and two windows clicked onto a wall are pushed into it,
    with a cyan ghost first; a hip roof and a stone wall design clicked onto the building keep the openings; a
    straight stair clicked onto the ground; each one undo step, and Esc leaves the tool."""
    from . import designs as ds
    from .gui import _world_to_display

    if win.is_presenting:
        win.leave_present()
    win.set_view_count(1)
    assert any(t.startswith("Designs") for t in _menu_texts(win.main_menu)), "Tools > Designs is missing"
    win.new_scene()
    prj = win.project
    b = prj.add_building(shapely.box(0, 0, 14, 9), 7.0, base_z=0.0)
    win._after_model_change(select=[])
    cam = win.plotter.camera
    cam.focal_point, cam.position, cam.up = (7.0, 4.0, 3.5), (2.0, -26.0, 11.0), (0, 0, 1)
    win.plotter.reset_camera_clipping_range()
    win.plotter.render()
    _settle()

    def at(p):
        return _world_to_display(win.plotter, np.asarray(p, float), win.plotter.renderer)

    win.open_designs()
    _settle(60)
    panel = win.designs_panel
    assert win.tray_dock.isVisible() and win.tray_dock.windowTitle() == "Designs"
    panel.show_kind("Doors")
    panel.tiles["door_double"].click()
    assert win.click_mode == "design" and win._design_key == "door_double"
    x, y = at((5.0, 0.0, 1.2))
    win._design_mouse_move(x, y)
    assert "preview" in win.plotter.actors, "no ghost of the door on the wall"
    undo0 = len(prj._undo)
    assert win.click_at(x, y), win._last_hint
    assert win.click_mode == "select" and len(prj._undo) == undo0 + 1
    s = prj.building(b.id).solid
    assert s.is_closed() and abs(s.volume() - (14 * 9 * 7 - 1.8 * 2.4 * 0.2)) < 1e-3, s.volume()
    panel.show_kind("Windows")
    panel.tiles["window_casement"].click()
    for wx in (9.5, 12.0):
        assert win.click_at(*at((wx, 0.0, 4.6)), ctrl=True), win._last_hint
    assert win.click_mode == "design", "Ctrl+click should keep the tool for another window"
    win.escape_pressed()
    assert win.click_mode == "select"
    assert len(prj._undo) == undo0 + 3 and len(prj.models) == 3
    vol = prj.building(b.id).solid.volume()
    panel.show_kind("Roofs")
    panel.tiles["roof_hip"].click()
    assert win.click_at(*at((7.0, 0.0, 3.0))), win._last_hint
    nb = prj.building(b.id)
    assert nb.roof_z == 7.0 and nb.top_z > 9.0 and nb.solid.is_closed()
    # the hip is a roof piece of its own on the walls (roofs.py); the walls keep the door and windows
    assert nb.roof is not None and nb.roof.spec.kind == "hip" and nb.roof.solid.is_closed()
    assert abs(nb.solid.volume() - vol) < 1e-3, "the roof lost the openings"
    panel.show_kind("Walls")
    panel.tiles["wall_stone"].click()
    assert win.click_at(*at((3.0, 0.0, 3.0))), win._last_hint
    assert prj.building_textures[b.id]["walls"].name == "Stone"
    panel.show_kind("Stairs")
    panel.tiles["stairs_straight"].click()
    assert win.click_at(*at((17.0, -2.0, 0.0))), win._last_hint
    g = prj.groups[-1]
    assert prj.definition(g.definition).attributes.get("design") == "stairs_straight"
    assert abs(g.matrix[2, 3]) < 1e-6 and g.matrix[0, 3] > 14
    assert len(prj._undo) == undo0 + 6
    panel.show_kind("Balconies")
    panel.tiles["balcony_glass"].click()
    x, y = at((3.0, 0.0, 3.6))
    win._design_mouse_move(x, y)
    assert "preview" in win.plotter.actors, "no ghost of the balcony on the wall"
    assert win.click_at(x, y), win._last_hint
    g = prj.groups[-1]
    assert prj.definition(g.definition).attributes.get("design") == "balcony_glass" and g.matrix[1, 3] < 1e-6
    panel.search.setText("shophouse")  # found by searching, then clicked onto the ground
    assert panel.shown()[0] == "shophouse", panel.shown()
    panel.tiles["shophouse"].click()
    x, y = at((19.5, 5.0, 0.0))
    win._design_mouse_move(x, y)
    assert "preview" in win.plotter.actors, "no ghost of the shophouse"
    assert win.click_at(x, y), win._last_hint
    assert len(prj.buildings) == 2 and len(prj._undo) == undo0 + 8
    shop = prj.buildings[-1]
    assert shop.name == "Shophouse" and shop.solid.is_closed() and shop.roof_z == 7.2
    assert prj.building_textures[shop.id]["walls"].name == "Plaster with grooves"
    assert len(ds.openings_on(prj, shop.id)) == 6
    panel.search.clear()
    for _ in range(8):
        win.undo()
    assert not prj.models and prj.building(b.id).solid is None and b.id not in prj.building_textures
    assert [x.id for x in prj.buildings] == [b.id]
    win.open_panel("designs", toggle=True)
    _settle()


def check_the_paint_bucket_takes_the_map_photo(win, files):
    """The Paint Bucket with the Satellite photo material gives a clicked roof the piece of the map's photo under it
    (in a drawing turned on the map too; a wall click paints the roof); Roofs from the map paints every roof and lays
    the map on the ground in one undo step; a new roof inside the plate needs no more tiles; Alt+click (Sample Paint)
    takes a wall's brick and, on the ground plate, the map photo; with no place on Earth it says so."""
    import io

    import numpy as np
    from PIL import Image
    from PySide6 import QtCore
    from shapely.geometry import box

    from . import mapphoto
    from .geo import GeoFrame

    class Tiles:  # stands in for the map servers: each tile's colours say where its pixels are on the map
        def __init__(self):
            self.keys = []

        def tile(self, key, url, done):
            self.keys.append(key)
            _tag, _src, _z, tx, ty = key
            c, r = np.meshgrid(np.arange(256), np.arange(256))
            img = np.dstack([(tx * 256 + c) % 256, (ty * 256 + r) % 256, np.full((256, 256), 90)]).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="PNG")
            done(buf.getvalue(), False)

        def get(self, url, done):
            done(None, True)

        def keep_only(self, keys):
            return []

        def stop(self):
            pass

    def gap(a, b):
        d = abs(float(a) - float(b)) % 256
        return min(d, 256 - d)

    def roof_shows_the_map(bid, zoom):
        """Every roof triangle of *bid* shows the map pixel that is under its middle."""
        frame = GeoFrame(prj.location, prj.offset)
        seen = 0
        for obj in prj.model_objects():
            if not obj.name.startswith("roof") or obj.uv is None or obj.building_ids is None:
                continue
            img = np.asarray(obj.image)
            h, w = img.shape[:2]
            for fi in np.nonzero(np.asarray(obj.building_ids) == bid)[0]:
                tri = obj.faces[fi]
                mid = obj.vertices[tri].mean(axis=0)
                u, v = obj.uv[tri].mean(axis=0)
                got = img[h - 1 - int((v % 1.0) * h) % h, int((u % 1.0) * w) % w]
                lon, lat, _ = frame.lonlat([[mid[0], mid[1], 0.0]])[0]
                wx, wy = mapphoto.lonlat_to_world(lon, lat, zoom)
                assert gap(got[0], np.floor(wx)) <= 2.5 and gap(got[1], np.floor(wy)) <= 2.5, \
                    f"roof #{bid} at {mid[:2]} shows map pixel {got[:2]}, not {np.floor([wx, wy]) % 256}"
                seen += 1
        assert seen, f"no roof of building #{bid} has the photo"

    if win.is_presenting:
        win.leave_present()
    had = getattr(win, "map_fetcher", None)
    win.map_fetcher = tiles = Tiles()
    try:
        win.new_scene()
        win.set_view_count(1)
        prj = win.project
        a = prj.add_building(box(0, 0, 20, 10), 8.0, base_z=0.0)
        b = prj.add_building(box(32, 0, 44, 14), 5.0, base_z=0.0)
        win._after_model_change(select=[])
        win.reset_view()
        _settle()
        ren = win.plotter.renderer

        def pixel_on(p):
            ren.SetWorldPoint(*map(float, p), 1.0)
            ren.WorldToDisplay()
            x, y = ren.GetDisplayPoint()[:2]
            return win._qt_to_display(QtCore.QPointF(win._display_to_qt(x, y)))

        # the materials: both maps are there, in the list and in the Materials panel
        for name in ("Satellite photo", "Street map"):
            assert win.t_source.findText(name) >= 0, f"{name} is not a material"
        win.open_panel("materials")
        _settle()
        names = [win.mat_list.item(i).data(QtCore.Qt.UserRole) for i in range(win.mat_list.count())]
        assert "Satellite photo" in names and "Street map" in names, names
        win.choose_material("Satellite photo")
        assert win.click_mode == "paint" and win.map_material_chosen() == "satellite"

        # no place on Earth yet: it says how to put the design on the map, and nothing changes
        try:
            win.paint_roofs_from_map()
            raise AssertionError("roofs were painted with no place on Earth")
        except RuntimeError as e:
            assert "on the map first" in str(e), str(e)
        assert not prj.building_textures and not tiles.keys

        # placed (turned 20 degrees on the map): a click on a's roof gives it the photo under it, a's roof only
        prj.set_location(lat=1.5580, lon=110.3440, elevation=12.0, north=20.0)
        win._map_photos.clear()
        x, y = pixel_on((14.0, 6.0, 8.0))
        assert win.click_at(x, y), "the Paint Bucket did not paint the roof with the map photo"
        assert prj.building_textures[a.id]["roof"].name == "Satellite photo"
        assert b.id not in prj.building_textures and "walls" not in prj.building_textures[a.id]
        zoom = tiles.keys[-1][2]
        assert zoom == 19, f"a small roof should use the finest map (19), not {zoom}"
        roof_shows_the_map(a.id, zoom)
        # a click on b's wall paints b's roof (a photo from above shows roofs)
        north_side = ren.GetActiveCamera().GetPosition()[1] > 7.0  # the walls that face the camera
        x, y = pixel_on((38.0, 14.0 if north_side else 0.0, 2.5))
        hit = win._model_hit(x, y)
        assert hit is not None and hit["bid"] == b.id and abs(hit["normal"][2]) < 0.5, hit
        assert win.click_at(x, y)
        assert prj.building_textures[b.id]["roof"].name == "Satellite photo"
        assert "walls" not in prj.building_textures[b.id]
        roof_shows_the_map(b.id, tiles.keys[-1][2])
        win.undo()
        assert "roof" not in prj.building_textures.get(b.id, {}) and "roof" in prj.building_textures[a.id]

        # Roofs from the map: every roof and the map on the ground, one undo step
        win.set_map_paint_ground(True)
        n_models = len(prj.models)
        win.run_command("maproofs")
        plate_zoom = tiles.keys[-1][2]
        plates = [m for m in prj.models if m.source == "map-photo:satellite"]
        assert len(plates) == 1 and plates[0].layer == mapphoto.PLATE_LAYER, [m.source for m in prj.models]
        assert all(prj.building_textures[i]["roof"].name == "Satellite photo" for i in (a.id, b.id))
        plate_lo, plate_hi = plates[0].bounds()
        assert plate_lo[0] <= -24 and plate_hi[0] >= 68 and abs(plate_hi[2] - 0.01) < 1e-6, (plate_lo, plate_hi)
        win.render_ground()
        assert win.map_on_ground() and "grid" not in win.plotter.actors, "the grid shows through the map"
        x, y = pixel_on((26.0, 34.0 if north_side else -15.0, 0.01))
        hit = win._model_hit(x, y)
        assert hit is not None and hit.get("mid") == plates[0].id, f"the map on the ground is not seen: {hit}"
        roof_shows_the_map(b.id, tiles.keys[-1][2])
        win.undo()
        assert len(prj.models) == n_models and "roof" not in prj.building_textures.get(b.id, {})
        assert not win.map_on_ground() and "grid" in win.plotter.actors, "the grid did not come back"
        win.redo()
        assert len([m for m in prj.models if m.source == "map-photo:satellite"]) == 1

        # a new building inside the plate: its roof comes from the plate, no more tiles
        c = prj.add_building(box(6, 20, 16, 28), 4.0, base_z=0.0)
        win._after_model_change(select=[])
        _settle()
        win._map_photos.clear()  # as after opening the project again: only the plate has the photo
        asked = len(tiles.keys)
        x, y = pixel_on((11.0, 24.0, 4.0))
        assert win.click_at(x, y)
        assert prj.building_textures[c.id]["roof"].name == "Satellite photo" and len(tiles.keys) == asked
        roof_shows_the_map(c.id, plate_zoom)

        # Sample Paint (Alt+click): a brick wall gives Brick, the ground plate gives the map photo
        win.choose_material("Brick")
        pt_wall = (10.0, 10.0 if north_side else 0.0, 4.0)
        n_wall = (0.0, 1.0 if north_side else -1.0, 0.0)
        x, y = pixel_on(pt_wall)
        assert win.click_at(x, y)
        _wtex = prj.face_texture_at(a.id, pt_wall, n_wall)
        assert _wtex is not None and _wtex.name == "Brick"
        win.choose_material("Concrete")
        assert win.sample_at(x, y) and win.t_source.currentText() == "Brick" and win.click_mode == "paint"
        x, y = pixel_on((26.0, 34.0 if north_side else -15.0, 0.01))
        hit = win._model_hit(x, y)
        assert hit is not None and hit.get("mid") == plates[0].id, hit
        assert win.sample_at(x, y) and win.map_material_chosen() == "satellite"
        win.open_panel("materials", toggle=True)
        _settle()
    finally:
        win.map_fetcher = had
        win.set_mode("select")


def check_design_parts_take_real_textures(win, files):
    """Designs come in real textures (timber, glass, metal ...), or plain colours with Real textures off in the
    Designs panel. Alt+click on a door's leaf takes its Timber; the Paint Bucket paints the clicked part of one copy
    (a door's frame in Concrete); Shift+click paints that part on every copy and on copies placed later; each paint
    is one undo step."""
    from unittest import mock

    from shapely.geometry import box

    if win.is_presenting:
        win.leave_present()
    win.set_view_count(1)
    win.new_scene()
    prj = win.project
    b = prj.add_building(box(0, 0, 18, 9), 7.0, base_z=0.0)
    win._after_model_change(select=[])
    win.open_panel("designs")
    _settle(60)
    panel = win.designs_panel
    assert panel.real.isChecked(), "Real textures should be on at first"
    front = np.array([0.0, -1.0, 0.0])
    for x in (3.0, 7.0, 11.0):
        win.place_design("door_panel", bid=b.id, point=np.array([x, 0.0, 1.0]), normal=front)
    doors = [m for m in prj.models if m.source == "design:door_panel"]
    assert len(doors) == 3, len(doors)
    names = [p.name for p in doors[0].parts]
    frame = next(k for k, n in enumerate(names) if n.endswith(" frame"))
    leaf = next(k for k, n in enumerate(names) if n.endswith(" timber"))
    assert doors[0].parts[leaf].image is not None, f"the door's leaf has no real texture: {names}"
    before = {m.id: [p.image for p in m.parts] for m in doors}

    win.set_mode("paint")
    assert win.sample_material({"mid": doors[0].id, "part": leaf, "bid": None})
    assert win._current_material()[0] == "Timber", win._current_material()[0]

    def paint(part, mid, shift):
        mods = Qt.ShiftModifier if shift else Qt.NoModifier
        with mock.patch.object(QtWidgets.QApplication, "keyboardModifiers", return_value=mods):
            assert win._paint_part_click({"mid": mid, "part": part, "bid": None})
        return win.statusBar().currentMessage()

    win.t_source.setCurrentIndex(win.t_source.findText("Concrete"))
    undo0 = len(prj._undo)
    said = paint(frame, doors[1].id, False)
    assert "frame" in said and len(prj._undo) == undo0 + 1, said
    for m in doors:
        now = prj.model(m.id)
        changed = now.parts[frame].image is not before[m.id][frame]
        assert changed == (m.id == doors[1].id), f"door #{m.id}: the frame should change on the clicked copy only"
        assert now.parts[leaf].image is before[m.id][leaf], "the leaf changed with the frame"

    win.t_source.setCurrentIndex(win.t_source.findText("Brick"))
    said = paint(leaf, doors[0].id, True)
    assert "all 3 copies" in said and len(prj._undo) == undo0 + 2, said
    brick = prj.model(doors[0].id).parts[leaf].image
    assert all(prj.model(m.id).parts[leaf].image is brick for m in doors), "Shift+click missed a copy"
    win.place_design("door_panel", bid=b.id, point=np.array([15.0, 0.0, 1.0]), normal=front)
    later = prj.models[-1]
    assert later.source == "design:door_panel" and later.parts[leaf].image is brick, "a later copy lost the paint"

    panel.real.setChecked(False)  # plain colours
    win.place_design("window_casement", bid=b.id, point=np.array([5.0, 0.0, 4.6]), normal=front)
    assert all(p.image is None for p in prj.models[-1].parts), "Real textures off still gave textures"
    panel.real.setChecked(True)
    for _ in range(4):
        win.undo()
    assert len(prj.models) == 3 and len(prj._undo) == undo0
    for m in doors:
        now = [p.image for p in prj.model(m.id).parts]
        assert all(a is c for a, c in zip(now, before[m.id])), f"undo left door #{m.id} painted"
    win.set_mode("select")
    win.open_panel("designs", toggle=True)
    _settle()


def check_sketchup_ways_from_the_tutorials(win, files):
    """What SketchUp's tutorials teach first, done the same way here: Ctrl copies with Move and 5x / /4 arrays, the
    selection box (left to right: a window, right to left: a crossing), the arrow keys locking an axis (Move straight
    up on blue, a Line point held on red), the right-click menu (a click opens it on what is under the mouse, a drag
    still pans), Flip Along, Hide / Unhide and Shift+Eraser, the standard views, Parallel Projection, Previous / Next
    and Zoom Selection."""
    from shapely.geometry import box

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    prj = win.project
    a = prj.add_building(box(0, 0, 6, 4), 3.0, base_z=0.0)
    b = prj.add_building(box(0, 20, 6, 24), 5.0, base_z=0.0)
    ell = Polygon([(40, 0), (46, 0), (46, 2), (42, 2), (42, 6), (40, 6)])
    c = prj.add_building(ell, 4.0, base_z=0.0)
    win._after_model_change(select=[])
    win.set_mode("select")
    win.standard_view("Iso")
    _settle()
    it, iren = win.plotter.interactor, win.plotter.iren.interactor
    ren = win.plotter.renderer
    cam = ren.GetActiveCamera()

    def px(p):
        ren.SetWorldPoint(*map(float, p), 1.0)
        ren.WorldToDisplay()
        return np.array(ren.GetDisplayPoint()[:2])

    def mouse(button, start, end=None, ctrl=0, shift=0):
        press, release = {"left": ("LeftButtonPressEvent", "LeftButtonReleaseEvent"),
                          "right": ("RightButtonPressEvent", "RightButtonReleaseEvent")}[button]
        iren.SetEventInformation(int(start[0]), int(start[1]), ctrl, shift, "\0", 0, None)
        iren.InvokeEvent(press)
        if end is not None:
            for t in (0.5, 1.0):
                p = np.asarray(start, float) + (np.asarray(end, float) - start) * t
                iren.SetEventInformation(int(p[0]), int(p[1]), ctrl, shift, "\0", 0, None)
                iren.InvokeEvent("MouseMoveEvent")
        iren.SetEventInformation(int((end if end is not None else start)[0]),
                                 int((end if end is not None else start)[1]), ctrl, shift, "\0", 0, None)
        iren.InvokeEvent(release)
        _settle(30)

    def key(k):
        for kind in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
            QtWidgets.QApplication.sendEvent(it, QtGui.QKeyEvent(kind, k, Qt.NoModifier))

    def lefts(shape):
        return sorted(round(bl.polygon.bounds[0], 3) for bl in prj.buildings
                      if abs(bl.polygon.area - shape.area) < 1e-6 and bl.id not in (b.id, c.id))

    assert win.zoom_selection_act.shortcut().toString() == "Shift+W"
    # Move with Ctrl: the drag moves a copy, then 5x makes 5 in a row and /4 puts copies in between instead
    win.set_mode("movebld")
    win.snap.setCurrentIndex(win.snap.findData(0.5))
    mouse("left", px((3, 2, 3)), px((11, 2, 3)), ctrl=1)
    assert lefts(a.polygon) == [0.0, 8.0], f"Ctrl+Move did not leave a copy 8 m on: {lefts(a.polygon)}"
    win._cmd_submit("5x")
    assert lefts(a.polygon) == [0.0, 8.0, 16.0, 24.0, 32.0, 40.0], f"5x made {lefts(a.polygon)}"
    win._cmd_submit("/4")
    assert lefts(a.polygon) == [0.0, 2.0, 4.0, 6.0, 8.0], f"/4 made {lefts(a.polygon)}"
    win.undo()
    win.undo()
    assert lefts(a.polygon) == [0.0], "two undos did not take the array and the copy away"

    # the Up arrow holds Move to the blue axis: straight up, then a typed height makes it exact
    win._set_selection({a.id}, set())
    key(Qt.Key_Up)
    _settle()
    spots = [(x, y) for x in (3, 4, 5, 5.7, 2, 1, 0.3) for y in (2, 3, 3.7, 1, 0.3)]  # (a size label takes the press)
    taken = [win._size_box_at(*(int(v) for v in px((x, y, 3)))) is not None for x, y in spots]
    assert not all(taken), f"size labels cover the whole roof: {[b.text for b in win._size_boxes]}"
    spot = spots[taken.index(False)]
    mouse("left", px((*spot, 3)), px((*spot, 9)))
    lifted = prj.building(a.id)
    assert lifted.polygon.bounds[:2] == (0.0, 0.0) and lifted.base_z > 2.0, \
        f"Move with Up went to base {lifted.base_z:.2f} at {lifted.polygon.bounds[:2]}, not straight up"
    win._cmd_submit("4")
    assert abs(prj.building(a.id).base_z - 4.0) < 1e-6, "a typed 4 after the Up-locked move did not lift it 4 m"
    assert win._lock_line_key is None, "the blue axis line stayed after the drag"
    win.undo()
    assert abs(prj.building(a.id).base_z) < 1e-6
    # ... and with Ctrl the copy goes up: a typed 3 makes it 3 m, then 4x stacks four storeys
    win._set_selection({a.id}, set())
    key(Qt.Key_Up)
    mouse("left", px((*spot, 3)), px((*spot, 9)), ctrl=1)
    win._cmd_submit("3")
    win._cmd_submit("4x")
    stack = sorted(round(bl.base_z, 6) for bl in prj.buildings
                   if abs(bl.polygon.area - 24.0) < 1e-6 and bl.polygon.bounds[:2] == (0.0, 0.0))
    assert stack == [0.0, 3.0, 6.0, 9.0, 12.0], f"Ctrl+Up, 3 and 4x stacked {stack}"
    win.undo()
    win.undo()
    assert [bl.id for bl in prj.buildings] == [a.id, b.id, c.id], "two undos left copies behind"

    # the Right arrow holds a Line's next point on the red axis, and lets go once a point is clicked
    win.set_mode("line")
    key(Qt.Key_Right)
    xy, _ = win._cad_xy(np.array([13.0, 7.0]), base=np.array([10.0, 2.0, 0.0]))
    assert np.allclose(xy, (13.0, 2.0)), f"the red lock gave {xy}"
    xy, _ = win._cad_xy(np.array([13.0, 7.0]), base=np.array([10.0, 10.0, 0.0]))
    assert np.allclose(xy, (13.0, 7.0)) and win._axis_lock is None, "the lock held on past the next point"
    key(Qt.Key_Up)
    assert win._axis_lock is None, "Up locked a drawing (blue is for Move)"

    # the selection box: left to right a window (all inside), right to left a crossing (touching)
    win.set_mode("select")
    win.standard_view("Top")
    _settle()

    def screen_box(bl):
        x0, y0, x1, y1 = bl.polygon.bounds
        pts = np.array([px((x, y, z)) for x in (x0, x1) for y in (y0, y1) for z in (bl.base_z, bl.roof_z)])
        return pts.min(axis=0), pts.max(axis=0)

    lo, hi = screen_box(prj.building(a.id))
    mouse("left", lo - 8, hi + 8)
    assert set(win._selected_building_ids()) == {a.id}, f"the window took {win._selected_building_ids()}"
    blo, bhi = screen_box(prj.building(b.id))
    mid = (blo + bhi) / 2
    mouse("left", mid + 4, mid - 4, ctrl=1)  # right to left, inside b: a crossing touches it; Ctrl adds
    assert set(win._selected_building_ids()) == {a.id, b.id}, f"the crossing took {win._selected_building_ids()}"
    mouse("left", blo - 8, (mid[0], bhi[1] + 8))  # left to right over only the left half of b
    assert not win._selected_building_ids(), "a window took a building that was not wholly inside"

    # the right-click menu: a click opens it on what is under the mouse (selected first), a drag still pans
    win.standard_view("Iso")
    _settle()
    p = px((43, 1, 4))
    menu = win.view_menu_at(*p)
    assert set(win._selected_building_ids()) == {c.id}, "the right click did not select what it was on"
    texts = [x.text() for x in menu.actions()]
    for want in ("Erase", "Hide", "Hide Others", "Flip Along", "Zoom Selection", "Zoom Extents"):
        assert want in texts, f"the right-click menu has no {want}: {texts}"
    menu.deleteLater()
    f0 = np.array(cam.GetFocalPoint())
    mouse("right", p)
    _settle(60)
    popup = QtWidgets.QApplication.activePopupWidget()
    assert isinstance(popup, QtWidgets.QMenu), "a right click did not open the menu"
    popup.close()
    assert np.allclose(cam.GetFocalPoint(), f0), "a right click moved the view"
    mouse("right", p, p + (60, 0))
    _settle(60)
    popup = QtWidgets.QApplication.activePopupWidget()
    if popup is not None:
        popup.close()
    assert popup is None, "a right drag opened the menu"
    assert not np.allclose(cam.GetFocalPoint(), f0), "a right drag did not pan"

    # Flip Along red: mirrored in place about its middle
    win._set_selection({c.id}, set())
    assert win.flip_selection("x")
    want = Polygon([(46, 0), (40, 0), (40, 2), (44, 2), (44, 6), (46, 6)])
    got = prj.building(c.id).polygon
    assert got.symmetric_difference(want).area < 1e-6, f"Flip Along red gave {got.wkt}"
    win.undo()
    assert prj.building(c.id).polygon.symmetric_difference(ell).area < 1e-6

    # Hide, Hide Others, Unhide Last / All; Shift+Eraser hides instead of erasing
    win._set_selection({a.id}, set())
    assert win.hide_selection() == 1 and a.id in win.hidden_ids and a.id not in win._selected_building_ids()
    win._set_selection({b.id}, set())
    assert win.hide_others() == 1 and c.id in win.hidden_ids and b.id not in win.hidden_ids
    assert win.unhide_last() == 1 and c.id not in win.hidden_ids and a.id in win.hidden_ids
    assert win.unhide_all() == 1 and not win.hidden_ids
    win.set_mode("eraser")
    n = len(prj.buildings)
    mouse("left", px((43, 1, 4)), shift=1)
    assert len(prj.buildings) == n and c.id in win.hidden_ids, "Shift+Eraser erased instead of hiding"
    win.unhide_all()

    # the standard views, Parallel Projection kept by Zoom Extents, Previous / Next, Zoom Selection
    win.set_mode("select")
    for name, dop in (("Top", (0, 0, -1)), ("Front", (0, 1, 0)), ("Right", (-1, 0, 0))):
        win.standard_view(name)
        got = cam.GetDirectionOfProjection()
        assert np.allclose(got, dop, atol=1e-6), f"{name} looks along {got}"
        _settle(700)  # the camera rests: the view goes into the history
    assert win.previous_view() and np.allclose(cam.GetDirectionOfProjection(), (0, 1, 0), atol=1e-6)
    assert win.previous_view() and np.allclose(cam.GetDirectionOfProjection(), (0, 0, -1), atol=1e-6)
    assert win.next_view() and np.allclose(cam.GetDirectionOfProjection(), (0, 1, 0), atol=1e-6)
    win.standard_view("Iso")
    d = np.linalg.norm(np.array(cam.GetPosition()) - cam.GetFocalPoint())
    win.set_parallel_projection(True)
    half = np.tan(np.radians(cam.GetViewAngle()) / 2)
    assert cam.GetParallelProjection() and abs(cam.GetParallelScale() - d * half) < 1e-6, "parallel lost the size"
    win.reset_view()
    assert cam.GetParallelProjection(), "Zoom Extents went back to perspective"
    win.set_parallel_projection(False)
    assert not cam.GetParallelProjection() and win.perspective_act.isChecked()
    assert abs(win.set_field_of_view(35) - 35) < 1e-9 and abs(cam.GetViewAngle() - 35) < 1e-9
    w, h = ren.GetSize()

    def share():
        lo, hi = screen_box(prj.building(b.id))
        return max((hi[0] - lo[0]) / w, (hi[1] - lo[1]) / h)

    before = share()
    win._set_selection({b.id}, set())
    assert win.zoom_selection()
    assert share() > max(0.35, 2 * before), f"Zoom Selection left the building small ({before:.2f} -> {share():.2f})"
    win.set_field_of_view(30)
    win.reset_view()
    _settle()


def check_lines_on_walls_push_in_and_out(win, files):
    """A line clicked across a wall, then the part above it pulled out; a door outline (a bent line from the floor
    edge and back) pushed in; on a 24-sided round building, R runs a level line round every wall and Push/Pull pulls
    its band out as one ring; AROUND does a box's band by typed numbers. The lines show, the faces stay closed and
    facing out, a save keeps them, and Undo takes it all back."""
    import tempfile
    from pathlib import Path

    from shapely.geometry import box

    from .gui import _world_to_display
    from .modeling import regular_polygon
    from .project import Project
    from .solid import Solid

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    prj = win.project
    a = prj.add_building(box(0, 0, 12, 8), 6.0, base_z=0.0)
    ring = regular_polygon((40, 0), 8.0, sides=24)
    r = prj.add_building(ring, 10.0, base_z=0.0)
    c = prj.add_building(box(70, 0, 80, 6), 4.0, base_z=0.0)
    win._after_model_change(select=[])
    snap0 = win.snap.currentIndex()
    win.snap.setCurrentIndex(win.snap.findData(0.1))
    cam = win.plotter.renderer.GetActiveCamera()
    it = win.plotter.interactor
    steps = len(prj._undo)

    def look(focal, position):
        cam.SetFocalPoint(*focal)
        cam.SetPosition(*position)
        cam.SetViewUp(0, 0, 1)
        win.plotter.renderer.ResetCameraClippingRange()
        win.plotter.render()

    def px(p):
        return _world_to_display(win.plotter, np.asarray(p, float))

    def sound(bid):
        s = prj.building(bid).solid
        return s is not None and s.is_closed() and s.volume() > 0

    south = (0.0, -1.0, 0.0)
    # 1. a level line across the south wall 4.8 m up (the clicks a little off), then the part above pulled out
    look((6, 0, 3), (6, -30, 5))
    win.set_mode("line")
    assert win.click_at(*px((0.2, 0, 4.83))), "the Line did not start on the wall"
    assert win.click_at(*px((11.8, 0, 4.77))), "the Line did not end on the wall's far edge"
    s = prj.building(a.id).solid
    assert s is not None and len(s.faces) == 7 and sound(a.id), "the line did not split the wall"
    top = s.face_at((6, 0, 5.4), south)
    assert top is not None and abs(s.area(top) - 12 * 1.2) < 1e-6, "the line is not level at 4.8 m"
    drawn = [pl for pl in win._outline_polylines([prj.building(a.id)])
             if np.ptp(pl[:, 0]) > 11.9 and np.all(np.abs(pl[:, 2] - 4.8) < 0.03)]
    assert drawn, "the line on the wall is not drawn"
    win.set_mode("pushpull")
    assert win._begin_drag(*px((6, 0, 5.4))), "Push/Pull did not grab the part above the line"
    win._end_drag()
    win._cmd_submit("0.3")
    vol = prj.building(a.id).solid.volume()
    assert sound(a.id) and abs(vol - (12 * 8 * 6 + 12 * 1.2 * 0.3)) < 1e-6, f"the band did not come out 0.3 m ({vol})"

    # 2. a door: a bent line from the floor edge, up, across and down again, then pushed in 0.3 m
    win.set_mode("line")
    for p in ((3.0, 0, 0.15), (3.04, 0, 2.2), (4.0, 0, 2.23)):
        assert win.click_at(*px(p)), f"the door's line did not take the click at {p}"
    assert win._face_draw is not None and len(win._face_draw["path"]) == 3, "the door's corners were not kept"
    assert win.click_at(*px((4.02, 0, 0.12))), "the door's line did not end on the floor edge"
    s = prj.building(a.id).solid
    door = s.face_at((3.5, 0, 1.0), south)
    assert door is not None and abs(s.area(door) - 2.2) < 1e-6 and sound(a.id), "the bent line did not cut a door"
    v0 = s.volume()
    win.set_mode("pushpull")
    assert win._begin_drag(*px((3.5, 0, 1.0))), "Push/Pull did not grab the door"
    win._end_drag()
    win._cmd_submit("-0.3")
    vol = prj.building(a.id).solid.volume()
    assert sound(a.id) and abs(vol - (v0 - 2.2 * 0.3)) < 1e-6, f"the door was not pushed in 0.3 m ({vol})"

    # 3. a round building of 24 sides: R runs a level line round every wall at the clicked height, and Push/Pull
    #    pulls its whole band out as one ring with mitred corners
    s0 = Solid.from_prism(prj.building(r.id).polygon, 0.0, 10.0)
    f = min((g for g in range(len(s0.faces)) if abs(s0.normal(g)[2]) < 0.1), key=lambda g: s0.normal(g)[1])
    mid = s0.vertices[s0.faces[f][0]][:, :2].mean(axis=0)
    look((40, 0, 7), (40, -40, 9))
    win.set_mode("line")
    assert win.click_at(*px((mid[0], mid[1], 9.4))), "the Line did not start on the round wall"
    QTest.keyClick(it, Qt.Key_R)
    assert win.click_mode == "line" and win._face_draw is None, "R did not run the line round (or changed tools)"
    s = prj.building(r.id).solid
    assert s is not None and len(s.faces) == 2 + 48 and sound(r.id), "R did not split all 24 walls"
    win.set_mode("pushpull")
    assert win._begin_drag(*px((mid[0], mid[1], 9.7))), "Push/Pull did not grab the band"
    assert win._drag.get("run") == 24, "Push/Pull did not take the whole band of the round wall"
    win._end_drag()
    win._cmd_submit("0.3")
    want = ring.area * 9.4 + ring.buffer(0.3, join_style="mitre", mitre_limit=10).area * 0.6
    vol = prj.building(r.id).solid.volume()
    assert sound(r.id) and abs(vol - want) < 1e-3, f"the band did not come out as one ring ({vol} not {want})"
    assert "Band of 24 faces" in win.statusBar().currentMessage(), win.statusBar().currentMessage()

    # 4. AROUND by typed numbers: a line 0.6 m under the top of a box, its band pulled out 0.25 m all round
    win._set_selection({c.id}, set())
    win.run_command("around")
    win._cmd_submit("-0.6")
    win._cmd_submit("0.25")
    assert not win.command_running, "AROUND did not finish"
    vol = prj.building(c.id).solid.volume()
    assert sound(c.id) and abs(vol - (240 + (10.5 * 6.5 - 60) * 0.6)) < 1e-6, f"AROUND's band is wrong ({vol})"

    # a save keeps every face; the soffit under a band takes the wall's colour, not the floor's
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "wall_lines.ptsm"
        prj.save(path)
        back = Project.open(path)
        for b in (a, r, c):
            s, t = prj.building(b.id).solid, back.building(b.id).solid
            # (a save rounds corners to the micrometre: a round building's volume moves by about 1e-4 m³)
            assert t is not None and len(t.faces) == len(s.faces) and t.is_closed(), "the faces did not survive saving"
            assert abs(t.volume() - s.volume()) < 1e-6 * s.volume(), "the shape changed in saving and opening"
    from .outlines import FLOOR

    m = prj.building_mesh
    lows = m.vertices[m.faces].mean(axis=1)[:, 2]
    assert not np.any((m.kinds == FLOOR) & (lows > 1.0)), "a soffit up on the wall is drawn as floor"

    for _ in range(len(prj._undo) - steps):
        win.undo()
    _settle()
    assert all(prj.building(b.id).solid is None for b in (a, r, c)), "Undo did not take the wall lines back"
    win.snap.setCurrentIndex(snap0)
    win.set_mode("select")
    win.reset_view()
    _settle()


def _qt_mouse(win, kind, p, button=Qt.LeftButton):
    """A real Qt mouse press / move / release at display pixel *p* of the 3D view (VTK's y is up)."""
    w = win.plotter.interactor
    dpr = w.devicePixelRatioF()
    at = QtCore.QPointF(int(p[0]) / dpr, w.height() - 1 - int(p[1]) / dpr)
    buttons = Qt.NoButton if kind == QtCore.QEvent.MouseButtonRelease else button
    QtWidgets.QApplication.sendEvent(w, QtGui.QMouseEvent(kind, at, w.mapToGlobal(at), button, buttons,
                                                           Qt.NoModifier))


def check_drawing_stays_flat_until_pulled(win, files):
    """A rectangle on the ground is a flat face, Push/Pull makes it a block, and the Eraser takes the line between two
    blocks, not a block."""
    prj = win.project
    steps, had = len(prj._undo), win.new_h.value()
    blocks, faces = {b.id for b in prj.buildings}, {m.id for m in prj.models}
    win.new_h.setValue(0.0)
    try:
        for x in (7000.0, 7010.0):
            win.set_mode("rect")
            win._rect_xy((x, 0.0))
            assert win._rect_xy((x + 10.0, 8.0)), "the rectangle was not drawn"
        assert {b.id for b in prj.buildings} == blocks, "drawing made a block by itself"
        new = [m for m in prj.models if m.id not in faces]
        assert len(new) == 2, [m.name for m in new]
        for m, x in zip(new, (7005.0, 7015.0)):
            z = float(m.bounds()[0][2])
            prj.push_pull_face(win._fe_auto_edit(m.id), (x, 4.0, z), (0.0, 0.0, 1.0), 5.0)
        a, b = [b for b in prj.buildings if b.id not in blocks]
        assert a.solid is None and abs(a.height - 5.0) < 0.02, (a.height, a.solid)
        win._after_model_change()
        win.set_mode("eraser")
        from .line_erase import erase_line

        top = (7010.0, 4.0, a.roof_z)
        assert erase_line(prj, a.id, (7010.0, 0.0, a.roof_z), (7010.0, 8.0, a.roof_z), top, [a.id, b.id]) == "joined"
        one = [b for b in prj.buildings if b.id not in blocks]
        assert len(one) == 1 and abs(one[0].area - 160.0) < 1e-6, [b.area for b in one]
    finally:
        win.new_h.setValue(had)
        win.set_mode("select")
        while len(prj._undo) > steps and prj.undo():
            pass
        win._after_model_change(select=[])
    assert {b.id for b in prj.buildings} == blocks and {m.id for m in prj.models} == faces


def check_the_cut_tool_draws_and_pushes_on_walls(win, files):
    """The Cut tool (U) on a 12 × 8 × 9 m block, by clicks in the window's own view: a square pushed in 0.3 m, a circle
    pulled out 0.4 m, an arched door from the wall's foot (a curve with straight sides) pushed in, and a free-drawn
    shape (a real mouse stroke) opened right through. Four cuts, each one Undo step, the solid closed, the cut sides
    drawn as wall, the roof where it was; Tab cycles the chips; Esc while pushing changes nothing. A push frame on a
    busy scene (30 blocks, an apartment and an office) works out its mesh in under 50 ms."""
    import statistics
    import time

    from shapely.geometry import box

    from . import design_buildings as db
    from . import wallcut as wc
    from .gui import _world_to_display
    from .ui.cuttools import CUT_SHAPES

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    prj = win.project
    a = prj.add_building(box(0, 0, 12, 8), 9.0, base_z=0.0)
    win._after_model_change(select=[])
    snap0 = win.snap.currentIndex()
    win.snap.setCurrentIndex(win.snap.findData(0.0))  # Off: the clicks land where they are
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetFocalPoint(6, 0, 4.5)
    cam.SetPosition(6, -32, 6)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()
    _settle()

    def px(p):
        return _world_to_display(win.plotter, np.asarray(p, float))

    def push_mouse(depth):
        """Hover where the shape's middle would be *depth* along the wall's normal."""
        plan = win._cut["plan"]
        _vtk_hover(win, px(plan.middle3d() + depth * plan.n))
        _settle()

    def zones():
        s = prj.building(a.id).solid
        return () if s is None or not s.zones else s.zones

    steps = len(prj._undo)
    win.set_mode("cut")
    assert not win.cut_chips.isHidden(), "the Cut tool's shape chips are not shown"
    shown = []
    for _ in CUT_SHAPES:  # Tab in the view cycles the chips
        shown.append(win.cut_chips.lit_text())
        _send_key(win, Qt.Key_Tab)
    assert shown == ["Square", "Circle", "Curve", "Free draw", "Line / Slice"] and win.cut_chips.lit_text() == shown[0], \
        f"Tab did not cycle the shapes ({shown})"

    # 1. a square, two clicks, pushed in by the mouse, then exactly 0.3 m typed
    win.choose_cut_shape("square")
    assert win.click_at(*px((1.0, 0, 1.0))) and win.click_at(*px((3.0, 0, 3.0))), "the square did not close"
    assert win._cut is not None and win._cut["stage"] == "push", "the square is not being pushed"
    push_mouse(-0.25)
    assert prj.building(a.id).solid is None, "the push changed the building before the click"
    assert any(n.startswith("cut_preview_") for n in win.plotter.actors), "the push is not drawn"
    win._cmd_submit("0.3")
    assert len(zones()) == 1 and abs(zones()[0].depth + 0.3) < 1e-9, "the square was not pushed in 0.3 m"
    assert len(prj._undo) == steps + 1, "the square was not one Undo step"
    assert not any(n.startswith("cut_preview_") for n in win.plotter.actors), "the push preview stayed"

    # 2. a circle (middle, then a click on its edge) pulled out 0.4 m
    win.choose_cut_shape("circle")
    assert win.click_at(*px((6.0, 0, 4.5))) and win.click_at(*px((7.0, 0, 4.5))), "the circle did not close"
    push_mouse(0.3)
    win._cmd_submit("0.4")
    assert len(zones()) == 2 and abs(zones()[1].depth - 0.4) < 1e-9, "the circle was not pulled out 0.4 m"

    # Esc while pushing changes nothing
    assert win.click_at(*px((9.5, 0, 6.5))) and win.click_at(*px((10.0, 0, 6.5)))
    push_mouse(-0.3)
    v_before = prj.building(a.id).solid.volume()
    win.escape_pressed()
    assert win._cut is None and len(zones()) == 2 and len(prj._undo) == steps + 2, "Esc did not drop the push"
    assert abs(prj.building(a.id).solid.volume() - v_before) < 1e-9

    # 3. an arched door from the wall's very foot (a click right on its bottom edge picks the wall, not the hidden
    # floor): straight bottom and sides (L), a curved top, closed with Enter, pushed in 0.2 m
    win.choose_cut_shape("curve")
    for p, straight in (((9.0, 0, 0.0), True), ((11.0, 0, 0.0), True), ((11.0, 0, 3.0), False),
                        ((10.0, 0, 4.0), False), ((9.0, 0, 3.0), True)):
        assert win.click_at(*px(p)), f"the curve did not take the click at {p}"
        if straight:
            win._tool_chosen("line")  # L: the next side straight
    assert win.click_mode == "cut", "L changed the tool while drawing a curve"
    win.finish_polygon()  # Enter
    assert win._cut is not None and win._cut["stage"] == "push", "Enter did not close the curve"
    push_mouse(-0.15)
    win._cmd_submit("0.2")
    arch = zones()[-1]
    assert len(zones()) == 3 and abs(arch.depth + 0.2) < 1e-9, "the arched door was not pushed in"
    assert abs(arch.normal[1] + 1) < 1e-9, "the door's first click on the wall's foot did not pick the wall"
    top = arch.outline[:, 2].max()
    assert 3.9 < top < 4.05 and len(arch.outline) > 12, "the arch is not curved through its top point"
    assert abs(arch.outline[:, 2].min() - wc.SILL) < 1e-6, "the door does not stand 2 cm above the wall's foot"

    # 4. a free-drawn shape: a real mouse stroke round (4, 0, 6.5), then t: right through the wall
    win.choose_cut_shape("free")
    ring = [(4.0 + 0.8 * np.cos(t), 0.0, 6.5 + 0.8 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 60)]
    _qt_mouse(win, QtCore.QEvent.MouseButtonPress, px(ring[0]))
    for p in ring[1:]:
        _qt_mouse(win, QtCore.QEvent.MouseMove, px(p))
    _qt_mouse(win, QtCore.QEvent.MouseButtonRelease, px(ring[-1]))
    _settle()
    assert win._cut is not None and win._cut["stage"] == "push", "the free stroke did not close a shape"
    win._cmd_submit("t")
    assert len(zones()) == 4 and zones()[-1].through, "the free shape did not go through the wall"

    s = prj.building(a.id).solid
    assert s.is_closed() and s.volume() > 0, "the cut building is not closed"
    assert len(prj._undo) == steps + 4, "the four cuts are not four Undo steps"
    assert abs(prj.building(a.id).roof_z - 9.0) < 1e-9, "a cut moved the roof"
    walls = [o for o in win.model_objs if o.name.startswith("walls") and o.building_ids is not None]
    roofs = [o for o in win.model_objs if o.name.startswith("roof") and o.building_ids is not None]

    sq = zones()[0].outline  # the clicks land a few mm off whole numbers (snap is off)
    z_lo, x_lo, x_hi = sq[:, 2].min(), sq[:, 0].min(), sq[:, 0].max()

    def low_sill(objs):  # the square's bottom side: facing up, ~1 m up, 0..0.3 m into the wall
        for o in objs:
            T = o.vertices[o.faces]
            mid = T.mean(axis=1)
            if np.any((np.abs(mid[:, 2] - z_lo) < 1e-4) & (mid[:, 0] > x_lo) & (mid[:, 0] < x_hi)
                      & (mid[:, 1] > 0.0) & (mid[:, 1] < 0.3)):
                return True
        return False

    assert low_sill(walls) and not low_sill(roofs), "the square's sides that face up are not drawn as wall"
    win.undo()
    assert len(zones()) == 3, "Undo did not take back the last cut"
    win.redo()
    assert len(zones()) == 4

    # a push frame on a busy scene: 30 blocks, an apartment and an office
    win.set_mode("select")
    win.new_scene()
    prj = win.project
    for i in range(30):
        prj.add_building(box(i % 6 * 25.0, i // 6 * 25.0, i % 6 * 25.0 + 12, i // 6 * 25.0 + 8), 9.0, base_z=0.0)
    db.place_building(prj, "apartment", (200.0, 0.0, 0.0), textured=True)
    db.place_building(prj, "office", (260.0, 0.0, 0.0), textured=True)
    win._after_model_change(select=[])
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetFocalPoint(6, 0, 4.5)
    cam.SetPosition(6, -40, 12)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()
    _settle()
    win.set_mode("cut")
    win.choose_cut_shape("circle")
    assert win.click_at(*px((6.0, 0, 4.5))) and win.click_at(*px((7.0, 0, 4.5))), "no circle on the busy scene"
    plan = win._cut["plan"]
    times, renders = [], []
    real_render = win.plotter.render
    try:
        win.plotter.render = lambda *a, **k: None  # the frame's own work; the redraw is timed on its own below
        for k in range(1, 11):
            t0 = time.perf_counter()
            win._cut_move(*px(plan.middle3d() - 0.04 * k * plan.n))
            times.append(time.perf_counter() - t0)
    finally:
        win.plotter.render = real_render
    for _ in range(5):
        t0 = time.perf_counter()
        win.plotter.render()
        renders.append(time.perf_counter() - t0)
    frame, draw = statistics.median(times), statistics.median(renders)
    print(f"cut push frame: {frame * 1000:.1f} ms work + {draw * 1000:.1f} ms redraw (32 buildings)")
    assert frame < 0.05, f"a push frame took {frame * 1000:.0f} ms to work out (over 50 ms)"
    win.escape_pressed()
    win.snap.setCurrentIndex(snap0)
    win.set_mode("select")
    win.new_scene()
    _settle()


class _TileReply:
    def __init__(self, data):
        self._data = data

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeTiles:
    """Stands in for the map service in the self-test, so no check reaches the network: every map tile is the same
    made-up picture (a green block with a grey street), and the calls are counted."""

    def __init__(self):
        import io

        from PIL import Image, ImageDraw

        img = Image.new("RGB", (256, 256), (198, 226, 190))
        ImageDraw.Draw(img).rectangle((0, 116, 255, 140), fill=(250, 250, 250), outline=(160, 160, 160))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        self.png = buf.getvalue()
        self.calls = 0

    def __call__(self, req, timeout=None):
        self.calls += 1
        return _TileReply(self.png)


def check_high_contrast_is_solid_and_saved(win, files):
    """View → Theme → High contrast: black, solid panels (no glass reading the view) and a black 3D view, kept for
    the next start; choosing the theme it had puts everything back."""
    from .ui import store
    start, glass_was = win.theme_name, win.glass.enabled
    win.theme_actions["contrast"].trigger()
    QtWidgets.QApplication.processEvents()
    assert win.theme_name == "contrast" and store.theme() == "contrast"
    assert win.theme_actions["contrast"].isChecked() and not win.theme_actions["light"].isChecked()
    assert not win.glass.enabled, "high contrast has no see-through glass"
    assert max(win.plotter.renderer.GetBackground()) < 0.01, win.plotter.renderer.GetBackground()
    win.theme_actions[start].trigger()
    QtWidgets.QApplication.processEvents()
    assert win.theme_name == start and store.theme() == start and win.glass.enabled == glass_was


def check_sounds_are_off_until_switched_on(win, files):
    """View → Sounds: off at first; ticked, the snap marker moving to a new point gives one tick, and the same point
    again gives none. A stand-in plays the sounds, so the self-test makes no noise."""
    from . import cad
    from .ui import sounds, store

    played = []

    class Quiet:
        def __init__(self, path):
            self.path = path

        def play(self):
            played.append(self.path.stem)

    real, sounds._new_effect = sounds._new_effect, Quiet
    try:
        assert not win.sounds.enabled and not win.sounds_act.isChecked() and not store.sounds()
        win._marker_key = None
        win._show_marker(cad.Snap("end", (1.0, 2.0)), 0.0, None)
        assert played == [], "sounds are off by default"
        win.sounds_act.setChecked(True)
        assert win.sounds.enabled and store.sounds()
        win.sounds._last = -1e9
        win._show_marker(cad.Snap("end", (3.0, 4.0)), 0.0, None)
        win._show_marker(cad.Snap("end", (3.0, 4.0)), 0.0, None)  # the same point: no new tick
        assert played == ["tick"], played
    finally:
        win.sounds_act.setChecked(False)
        win._clear_marker()
        win.sounds._effects.clear()
        sounds._new_effect = real
    assert not store.sounds()


def check_the_plan_has_hatching_and_dimensions(win, files):
    """Show → Architectural plan: with a building selected in Plan + 3D, the plan gets more pieces (hatching and
    dimension lines) and a striped scale bar with a filled block; switched off, it draws as before."""
    from .plan import plan_geometry
    from .ui import store

    _open(win, files)
    win.set_view_count(2)
    _settle(150)
    plan = win.order[0]
    assert win._is_plan(plan)
    b = max(win.project.buildings, key=lambda b: b.area)
    win._select_building(b.id)
    _settle()
    blds = list(win.project.buildings)
    g = plan_geometry(blds, [], {b.id}, None)
    assert win.arch_plan_act.isChecked() and store.arch_plan(), "the architectural look is on at first"
    on = win._plan_props(g, blds, plan)
    win.arch_plan_act.setChecked(False)
    _settle()
    try:
        assert not store.arch_plan()
        off = win._plan_props(g, blds, plan)
        assert len(on) > len(off), (len(on), len(off))
        assert plan.overlay["bar"][0].GetNumberOfPolys() == 0, "off: the scale bar is a plain line"
    finally:
        win.arch_plan_act.setChecked(True)
        _settle()
    assert store.arch_plan()
    win.plotter.render()
    assert plan.overlay["bar"][0].GetNumberOfPolys() == 2, "on: two filled blocks in the scale bar"
    assert plan.overlay["north"][0].GetNumberOfPolys() == 1, "on: the arrow's filled half"
    cam = plan.renderer.GetActiveCamera()  # zoom far out: the hatching and dimensions are drawn again at that scale
    was = plan.drawn_mpp
    cam.SetParallelScale(cam.GetParallelScale() * 3)
    win.plotter.render()
    _settle(400)
    assert plan.drawn_mpp is not None and abs(plan.drawn_mpp / was - 3) < 0.1, (was, plan.drawn_mpp)
    win.set_view_count(1)
    _settle()


def check_compare_follows_edits_and_theme(win, files):
    """Present → Compare: a second renderer draws the plain copies (plus the shared ground and grid) left of the
    line; deleting a building takes its copy away, a theme switch recolours its sky, and leaving Present removes
    it."""
    _open(win, files)
    designing = win.plotter.ren_win.GetRenderers().GetNumberOfItems()  # Present hides the axes and their renderer
    win.enter_present()
    _settle(300)
    renderers = win.plotter.ren_win.GetRenderers().GetNumberOfItems()
    win.present_overlay.bar.before_after._buttons[1].click()  # Compare
    _settle()
    try:
        assert win.compare.active and win.compare_handle.isVisible()
        assert win.plotter.ren_win.GetRenderers().GetNumberOfItems() == renderers + 1
        shared = sum(1 for n in ("ground", "grid") if win.plotter.actors.get(n) is not None)
        plain = win.project.model_objects(hidden=set(win.hidden_ids), plain=True,
                                          hidden_models=set(win.hidden_models))
        count = win.compare.renderer.GetViewProps().GetNumberOfItems()
        assert count == len(plain) + shared, (count, len(plain), shared)
        assert all(a.GetVisibility() for a in win.sticker_actors.values()), "the right side keeps its stickers"
        win.compare_handle.moved.emit(0.3)
        assert abs(win.compare.split - 0.3) < 1e-9

        def left_points():  # the plain copies' points (the pieces are per material, so count points, not pieces)
            ground = {id(win.plotter.actors.get(n)) for n in ("ground", "grid")}
            return sum(a.GetMapper().GetInput().GetNumberOfPoints() for a in win.compare._actors
                       if id(a) not in ground and a is not win.points_actor)

        before = left_points()
        b = win.project.buildings[-1]
        win.project.remove_buildings([b.id])
        win.render_model()
        assert left_points() < before, "the deleted building stays on the left"
        win.undo()
        assert left_points() == before, "undo did not bring it back on the left"
        start = win.theme_name
        other = "dark" if start != "dark" else "light"
        win.set_theme(other)
        sky = QtGui.QColor(win.view_style.sky_bottom).getRgbF()[:3]
        assert np.allclose(win.compare.renderer.GetBackground(), sky, atol=1e-3), "the left sky kept the old theme"
        win.set_theme(start)
    finally:
        win.leave_present()
        _settle()
    assert not win.compare.active and not win.compare_handle.isVisible()
    assert win.plotter.ren_win.GetRenderers().GetNumberOfItems() == designing


def check_the_view_goes_light_while_the_camera_moves(win, files):
    """A million scan points: while the mouse turns the view they are drawn from a light copy of 300 000, and at
    full detail again a moment after the button is let go; the turntable (no mouse) keeps full detail."""
    import time

    from .loaders import PointCloud
    from .ui.lod import LIGHT_POINTS

    _open(win, files)
    rng = np.random.default_rng(0)
    n = 1_000_000
    had = win.project.data
    win.project.data = PointCloud(points=rng.random((n, 3)) * [60, 60, 10],
                                  colors=rng.integers(0, 255, (n, 3), dtype=np.uint8))
    win.show_points.setChecked(True)
    win.render_points()
    try:
        end = time.monotonic() + 30
        while win.lod.light_copy("points") is None:
            assert time.monotonic() < end, "the light copy of the scan was never made"
            _settle(50)

        def shown():
            return win.points_actor.GetMapper().GetInput().GetNumberOfPoints()

        assert shown() == n and not win.lod.is_light()
        widget = win.plotter.interactor
        centre = QtCore.QPoint(widget.width() // 2, widget.height() // 3)
        QTest.mousePress(widget, Qt.MiddleButton, Qt.NoModifier, centre)  # orbit (a left drag draws a box)
        for k in range(1, 4):
            QTest.mouseMove(widget, centre + QtCore.QPoint(15 * k, 0))
            _settle(20)
        assert win.lod.is_light() and shown() == LIGHT_POINTS, (win.lod.is_light(), shown())
        QTest.mouseRelease(widget, Qt.MiddleButton, Qt.NoModifier, centre + QtCore.QPoint(45, 0))
        _settle(400)
        assert not win.lod.is_light() and shown() == n, "full detail did not come back"
        win.zoom_at(widget.width() // 2, widget.height() // 2, 1.0)  # a wheel notch
        assert win.lod.is_light() and shown() == LIGHT_POINTS, "the wheel zoom did not go light"
        _settle(400)
        assert not win.lod.is_light() and shown() == n, "full detail did not come back after the wheel"
        win._turn_step()
        _settle(50)
        assert not win.lod.is_light() and shown() == n, "the turntable went light"
    finally:
        win.project.data = had
        win.render_points()
        win.render_ground()


def check_every_view_smooths_its_edges_with_fxaa(win, files):
    """Edges are smoothed by FXAA, not by multisampling: the same look in a third less drawing time, and the graphics
    driver keeps far less memory each time the view changes size (Present, a resized window). Every view smooths
    its edges: the 3D view, the extra views of "3 views" and Compare's left side."""
    _open(win, files)
    assert win.plotter.ren_win.GetMultiSamples() == 0, win.plotter.ren_win.GetMultiSamples()
    assert win.main_view.renderer.GetUseFXAA(), "the 3D view"
    win.choose_layout(3)
    _settle()
    try:
        for v in win.extra_views[:2]:
            assert v.renderer.GetUseFXAA(), v.kind
    finally:
        win.choose_layout(1)
        _settle()
    win.enter_present()
    _settle(300)
    try:
        win.present_overlay.bar.before_after._buttons[1].click()  # Compare
        _settle()
        assert win.compare.active and win.compare.renderer.GetUseFXAA(), "Compare's left side"
    finally:
        win.leave_present()
        _settle()


def check_the_map_opens_by_itself_under_the_design(win, files):
    """A design with a Location gets the satellite map under it a second later without asking: the grid hides and
    the imagery's credit shows. The map is fetched again when the design grows out of the mapped area,
    not when a building moves a metre; the credit follows the theme; switched off, the grid is back. A photo without
    a world file lies under the middle of the design. Tiles come from the self-test's FakeTiles: a real connection
    fails the check."""
    import socket
    import tempfile
    from pathlib import Path

    from PIL import Image
    from shapely.geometry import box

    from .geo import Location
    from .ui.maplayer import MAP_NAME

    _open(win, files)
    prj = win.project
    fake = win._map_opener
    assert isinstance(fake, FakeTiles), "the self-test must never fetch real map tiles"
    real_connect = socket.socket.connect

    def no_network(*_a, **_k):
        raise AssertionError("the self-test reached the network")

    socket.socket.connect = no_network
    try:
        assert win.map_wanted and win.map_act.isChecked(), "the map is on until switched off"
        prj.set_location(lat=3.139, lon=101.687)
        win.render_model()
        assert win.plotter.actors.get(MAP_NAME) is None, "the map waits a second after a change"
        _settle(1300)
        actor = win.plotter.actors.get(MAP_NAME)
        assert actor is not None and actor.GetVisibility(), "the map did not come by itself"
        assert not win.map_credit.GetVisibility(), "the map credit banner should stay hidden"
        grid = win.plotter.actors.get("grid")
        assert grid is None or not grid.GetVisibility(), "the grid shows over the map"
        calls = fake.calls
        assert calls > 0
        x0, y0, x1, y1 = win._design_xy()
        prj.add_building(box(x1 + 500, y0, x1 + 510, y0 + 10), height=6.0)
        win.render_model()
        _settle(1300)
        assert fake.calls > calls, "the map did not grow with the design"
        calls = fake.calls
        b = prj.buildings[0]
        prj.move_buildings([b.id], 1.0, 0.0)
        win.render_model()
        _settle(1300)
        assert fake.calls == calls, "a building moved by a metre fetched the map again"
        start = win.theme_name
        win.set_theme("dark" if start != "dark" else "light")
        assert not win.map_credit.GetVisibility(), "switching themes showed the hidden map credit banner"
        win.set_theme(start)
        # Roofs from the map lays the map photo on the ground as a model: then that plate is the map, not two maps
        from .loaders import MeshPart
        from .mapphoto import SOURCE_PREFIX
        from .project import ModelObject

        x0, y0, x1, y1 = win._design_xy()
        corners = np.array([[x0, y0, -0.03], [x1, y0, -0.03], [x1, y1, -0.03], [x0, y1, -0.03]], float)
        plate = ModelObject(id=prj._next_model_id(), name="Map photo", source=SOURCE_PREFIX + "satellite",
                            parts=[MeshPart(vertices=corners, faces=np.array([[0, 1, 2], [0, 2, 3]]),
                                            color=(200, 200, 200), name="photo")], matrix=np.eye(4))
        prj.models.append(plate)
        win.render_model()
        _settle(1300)
        assert win.plotter.actors.get(MAP_NAME) is None, "two maps: ours stayed over the map photo's ground plate"
        assert not win.map_credit.GetVisibility()
        prj.models.remove(plate)
        win.render_model()
        _settle(1300)
        actor = win.plotter.actors.get(MAP_NAME)
        assert actor is not None and actor.GetVisibility(), "the map did not come back when the plate went"
        win.map_act.setChecked(False)
        assert win.plotter.actors.get(MAP_NAME) is None and not win.map_credit.GetVisibility()
        grid = win.plotter.actors.get("grid")
        assert grid is not None and grid.GetVisibility(), "the grid did not come back"
        win.map_act.setChecked(True)
        assert win.plotter.actors.get(MAP_NAME) is not None, "switched on again, the map did not come back"
        assert fake.calls == calls, "the tiles fetched before were not kept"
        x0, y0, x1, y1 = win._design_xy()
        photo = Path(tempfile.mkdtemp(prefix="postterra_photo_")) / "site_photo.png"
        Image.new("RGB", (200, 100), (90, 120, 80)).save(photo)
        m = win.add_photo_ground_dialog(str(photo))
        assert m is not None and m.name == "site_photo" and m.id in win.selected_models
        lo, hi = m.bounds()
        assert np.allclose((lo[:2] + hi[:2]) / 2, ((x0 + x1) / 2, (y0 + y1) / 2), atol=1e-6), "not under the middle"
    finally:
        socket.socket.connect = real_connect
        if not win.map_act.isChecked():
            win.map_act.setChecked(True)
        prj.location = Location()
        win.render_model()


def check_stickers_on_a_photo_window_opens_on_the_chosen_wall(win, files):
    """Stickers on a photo: in the File menu and on the Export page; it opens beside the window (not blocking it) on
    the wall chosen in the plan, and the picture it makes is the photo's size."""
    import tempfile
    from pathlib import Path

    from PIL import Image

    _open(win, files)
    file_menu = next(a.menu() for a in win.main_menu.actions() if a.text() == "&File")
    assert "Stickers on a photo…" in [a.text() for a in file_menu.actions()], "File has no Stickers on a photo"
    assert any(b.text() == "Stickers on a photo…" for b in win.findChildren(QtWidgets.QPushButton)), (
        "the Export page has no Stickers on a photo button")
    b = max(win.project.buildings, key=lambda b: b.area)
    _st, w = _sticker_on_a_wall(win, b, "PHOTO")
    win.selected_wall = (b.id, w.index)
    photo = Path(tempfile.mkdtemp(prefix="pt_photo_")) / "front.jpg"
    Image.new("RGB", (640, 480), (150, 140, 130)).save(photo)
    dlg = win.stickers_on_photo_dialog(str(photo))
    try:
        _settle()
        assert dlg.isVisible() and not dlg.isModal(), "the window is not open beside the main window"
        assert (dlg.building.currentData(), dlg.wall.currentData()) == (b.id, w.index), (
            dlg.building.currentData(), dlg.wall.currentData())
        assert dlg.add_btn.isEnabled() and dlg.save_btn.isEnabled()
        assert dlg.result().size == (640, 480)
    finally:
        dlg.close()


def check_a_scene_layer_package_comes_in_at_its_place(win, files):
    """A scene layer package (.slpk) comes in through Open, as the Open dialog and a dropped file do: a new design
    takes the package's place, the status bar says what came in, and one undo takes it out again. File has its own
    item and the Start page a button. (Google Earth files and geodatabases have their own checks.)"""
    import shutil
    import tempfile
    from pathlib import Path

    _open(win, files)
    map_menu = next(a.menu() for a in win.main_menu.actions() if a.text() == "&Map")
    assert "Import ArcGIS scene layer package (SLPK)…" in [a.text() for a in map_menu.actions()],         "Map has no SLPK item"
    assert any(b.text() == "Import an ArcGIS scene layer package (SLPK)…"
               for b in win.findChildren(QtWidgets.QPushButton)), "the Start page has no SLPK button"
    win.project.set_location(lat=3.139, lon=101.687)
    folder = Path(tempfile.mkdtemp(prefix="postterra_maps_"))
    try:
        path = folder / "design.slpk"
        win.project.export_map(path)
        win.new_scene()
        new = win.project
        before = len(new.models)
        win.open_data(str(path))
        _settle(200)
        assert len(new.models) == before + 1, f"{path.name} brought {len(new.models) - before} models"
        assert new.location.is_set, f"{path.name} did not set the design's place"
        msg = win.statusBar().currentMessage()
        assert msg.startswith("Imported") and "set the design's place" in msg and "Ctrl+Z" in msg, msg
        win.undo()
        assert len(new.models) == before, "one undo did not take the package out"
        assert new.location.is_set, "undo moved the design off the map (the place stays, as after every import)"
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_one_export_window_writes_every_ticked_format(win, files):
    """File → Export… (Ctrl+E) and the Export page's first button open one window. With a map format ticked and no
    place yet, the window says so and its "Find it on the map…" opens the Location window; once a place is set the
    window can export. Ticking every format and the zip writes them all into one folder in one go, the .gdb as a
    folder."""
    import shutil
    import tempfile
    from pathlib import Path

    from .geo import Location
    from .loaders import collada_available
    from .ui.export_dialog import EXPORT_KINDS, ExportDialog

    _open(win, files)
    file_menu = next(a.menu() for a in win.main_menu.actions() if a.text() == "&File")
    act = next((a for a in file_menu.actions() if a.text() == "Export…"), None)
    assert act is not None and act.shortcut().toString() == "Ctrl+E", "File has no Export… on Ctrl+E"
    assert any(b.text().startswith("Export… (OBJ, DAE, KMZ, GDB, SLPK") for b in win.findChildren(QtWidgets.QPushButton)), (
        "the Export page has no Export… button")
    prj = win.project
    prj.location = Location()
    seen = []

    def located():  # stands in for the Location window (its map is checked on its own)
        seen.append("location window")
        prj.set_location(lat=3.139, lon=101.687)
        return True

    def place_first():
        dlg = QtWidgets.QApplication.activeModalWidget()
        seen.append(dlg)
        if isinstance(dlg, ExportDialog):
            for e, cb in dlg.formats.items():
                cb.setChecked(e == ".slpk")
            dlg.refresh()
            seen.append(dlg.place_btn.isVisible() and not dlg.export_btn.isEnabled())
            dlg.place_btn.click()
            seen.append(dlg.export_btn.isEnabled() and not dlg.place_btn.isVisible())
        if dlg is not None:
            dlg.reject()

    win.ask_location = located
    try:
        QtCore.QTimer.singleShot(300, place_first)
        win.export_dialog()
        _settle(100)
    finally:
        del win.ask_location
    assert len(seen) == 4 and isinstance(seen[0], ExportDialog) and seen[1] is True,         f"the window did not ask for the place: {seen}"
    assert seen[2] == "location window" and seen[3] is True, f"Find it on the map did not lead to exporting: {seen}"

    prj.set_location(lat=3.139, lon=101.687)
    # 3DML is left out: it needs Skyline's own licensed converter on this computer (tests/test_skyline_3dml.py
    # checks it with a stand-in), so a missing or expired Skyline licence must not stop the self-test here.
    kinds = [e for e in EXPORT_KINDS if (collada_available() or e not in (".dae", ".kmz")) and e != ".3dml"]
    folder = Path(tempfile.mkdtemp(prefix="postterra_export_"))
    try:
        win.export_all({"kinds": kinds, "folder": str(folder), "name": "selftest", "zip_gdb": True,
                        "real_coords": False})
        want = [folder / f"selftest{e}" for e in kinds] + [folder / "selftest.gdb.zip"]
        missing = [w.name for w in want if not w.exists()]
        assert not missing, f"not written: {missing}"
        assert (folder / "selftest.gdb").is_dir(), "the geodatabase is not a folder"
        assert all(w.is_dir() or w.stat().st_size > 0 for w in want), "an export is empty"
        msg = win.statusBar().currentMessage()
        assert msg.startswith(f"Exported {len(want)} files"), msg
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        prj.location = Location()


def check_an_imported_model_explodes_into_parts_and_groups_again(win, files):
    """Select a model made of several parts (an import): Explode (Ctrl+Shift+G, Entity Info's button, or typing XP)
    makes each part a model of its own in the same place, all selected, so Make Group puts them back together; each
    is one undo step. A one-piece model has Explode off."""
    import numpy as np
    from PySide6 import QtWidgets

    from .loaders import MeshPart

    _open(win, files)
    prj = win.project
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])

    def tet(x, name):
        v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], float) + [x, -30, 0]
        return MeshPart(vertices=v, faces=faces.copy(), color=(180, 120, 60), name=name)

    kiosk = prj._add_geo_model("Kiosk", [tet(0, "roof"), tet(3, "counter"), tet(6, "sign")], "kiosk.obj")
    bench = prj._add_geo_model("Bench", [tet(10, "seat")], "bench.obj")
    win._after_model_change()
    _settle()
    win._set_selection(set(), {kiosk.id})
    assert win.explode_act.isEnabled(), "Explode is off for a model made of several parts"
    win.open_panel("entity")
    _settle(30)
    btn = next((b for b in win.tray_dock.findChildren(QtWidgets.QPushButton)
                if b.text() == "Explode" and b.isVisibleTo(win.tray_dock)), None)
    assert btn is not None and btn.isEnabled(), "Entity Info has no Explode button for the model"
    btn.click()
    _settle()
    parts = [x for x in prj.models if x.name.startswith("Kiosk - ")]
    assert prj.model(kiosk.id) is None and len(parts) == 3, [x.name for x in prj.models]
    assert win.selected_models == {x.id for x in parts}, "the parts are not selected after Explode"
    assert "Kiosk" in win.statusBar().currentMessage(), win.statusBar().currentMessage()

    _accept_next_dialog(lambda dlg: dlg.name_edit.setText("Kiosk again"))
    assert win.run_command("grp"), "typing GRP did not run"
    _settle(30)
    g = next((x for x in prj.groups if x.name == "Kiosk again"), None)
    assert g is not None and sorted(g.models) == sorted(x.id for x in parts), "the parts did not group again"
    win.undo()
    win.undo()
    assert prj.model(kiosk.id) is not None and len(prj.model(kiosk.id).parts) == 3, "Undo did not make it whole"

    win._set_selection(set(), {kiosk.id})
    assert win.run_command("xp") and prj.model(kiosk.id) is None, "typing XP did not explode the model"
    win.undo()
    win._set_selection(set(), {bench.id})
    assert not win.explode_act.isEnabled(), "Explode is on for a one-piece model"
    win._set_selection(set(), set())


def _world_px(win, p):
    """The display pixel of world point *p* in the main view."""
    ren = win.plotter.renderer
    ren.SetWorldPoint(*map(float, p), 1.0)
    ren.WorldToDisplay()
    return np.array(ren.GetDisplayPoint()[:2])


def _vtk_mouse(win, button, start, end=None, ctrl=0, shift=0):
    """A press, a move (in two steps) and a release of *button* in the 3D view, as VTK gets them."""
    iren = win.plotter.iren.interactor
    press, release = {"left": ("LeftButtonPressEvent", "LeftButtonReleaseEvent"),
                      "right": ("RightButtonPressEvent", "RightButtonReleaseEvent")}[button]
    iren.SetEventInformation(int(start[0]), int(start[1]), ctrl, shift, "\0", 0, None)
    iren.InvokeEvent(press)
    if end is not None:
        for t in (0.5, 1.0):
            p = np.asarray(start, float) + (np.asarray(end, float) - start) * t
            iren.SetEventInformation(int(p[0]), int(p[1]), ctrl, shift, "\0", 0, None)
            iren.InvokeEvent("MouseMoveEvent")
    last = end if end is not None else start
    iren.SetEventInformation(int(last[0]), int(last[1]), ctrl, shift, "\0", 0, None)
    iren.InvokeEvent(release)
    _settle(30)


def _vtk_hover(win, p):
    """The mouse over display pixel *p* of the 3D view, moved there through Qt as a real mouse is. Qt's key events
    give VTK the last position Qt saw, so a hover straight into VTK was lost at the next key (an arrow lock then
    measured from wherever an earlier check's drag ended)."""
    w = win.plotter.interactor
    dpr = w.devicePixelRatioF()
    at = QtCore.QPointF(int(p[0]) / dpr, w.height() - 1 - int(p[1]) / dpr)  # VTK's y is up, in device pixels
    QtWidgets.QApplication.sendEvent(w, QtGui.QMouseEvent(QtCore.QEvent.MouseMove, at, w.mapToGlobal(at),
                                                           Qt.NoButton, Qt.NoButton, Qt.NoModifier))


def _send_key(win, k):
    for kind in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
        QtWidgets.QApplication.sendEvent(win.plotter.interactor, QtGui.QKeyEvent(kind, k, Qt.NoModifier))


def check_sketchup_repeats_paint_keys_and_guides(win, files):
    """Push/Pull: a double click on another roof repeats the last distance. Paint Bucket: Shift paints every surface
    with the clicked one's material, Ctrl those of the connected buildings, Ctrl+Shift those of that building. Tape
    Measure: a tap of Ctrl turns guides on; a guide line parallel to an edge at a typed distance, on the side the
    mouse is; a guide point from a corner held on the green axis by the Left arrow; drawing snapping to where guides
    cross, onto a guide and to a guide point; Delete Guides; the Right arrow holding a measurement on the red axis."""
    from shapely.geometry import box

    from . import gui as gui_mod

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    prj = win.project
    a = prj.add_building(box(0, 0, 6, 4), 3.0, base_z=0.0)
    b = prj.add_building(box(6, 0, 12, 4), 3.0, base_z=0.0)  # against a: connected
    c = prj.add_building(box(30, 0, 36, 4), 3.0, base_z=0.0)  # on its own
    win._after_model_change(select=[])
    win.set_mode("select")
    win.standard_view("Iso")
    _settle()
    win.snap.setCurrentIndex(win.snap.findData(0.5))

    def px(p):
        return _world_px(win, p)

    def click(p, **keys):
        _vtk_mouse(win, "left", px(p), **keys)

    # Push/Pull a roof up 2 m; a double click on another roof pushes it up 2 m too
    win.set_mode("pushpull")
    _vtk_mouse(win, "left", px((3, 2, 3)), px((3, 2, 5)))
    assert abs(prj.building(a.id).height - 5.0) < 1e-6, f"the roof went to {prj.building(a.id).height:.2f} m"
    click((33, 2, 3))
    click((33, 2, 3))
    assert abs(prj.building(c.id).height - 5.0) < 1e-6, \
        f"a double click left the roof at {prj.building(c.id).height:.2f} m, not 2 m higher"
    win.undo()
    assert abs(prj.building(c.id).height - 3.0) < 1e-6, "one undo did not take the repeat back"
    win.undo()  # (the first click of the double click moved nothing: no undo step)
    assert abs(prj.building(a.id).height - 3.0) < 1e-6 and prj.building(c.id) is not None

    # Paint Bucket keys (north walls: the side the Iso view sees)
    names = [n for n in (win.t_source.itemText(i) for i in range(win.t_source.count())) if n in gui_mod.PRESETS][:3]
    assert len(names) == 3, "fewer than 3 ready materials to paint with"
    p1, p2, p3 = names

    def wall(bid):  # its north wall: a plain click paints that wall only
        x = {a.id: 3.0, b.id: 9.0, c.id: 33.0}[bid]
        t = prj.face_texture_at(bid, (x, 4.0, 1.5), (0.0, 1.0, 0.0))
        return None if t is None else t.name

    def roof(bid):
        x = {a.id: 3.0, b.id: 9.0, c.id: 33.0}[bid]
        t = prj.face_texture_at(bid, (x, 2.0, 3.0), (0.0, 0.0, 1.0))
        return None if t is None else t.name

    win.set_mode("paint")
    win.t_source.setCurrentText(p1)
    click((3, 4, 1.5))
    assert (wall(a.id), wall(b.id), wall(c.id)) == (p1, None, None), "a plain click painted more than one building"
    win.t_source.setCurrentText(p2)
    click((9, 4, 1.5), shift=1)  # Shift: every plain wall in the model
    assert (wall(a.id), wall(b.id), wall(c.id)) == (p1, p2, p2), \
        f"Shift gave walls {(wall(a.id), wall(b.id), wall(c.id))}"
    assert roof(a.id) is None and roof(c.id) is None, "Shift on a wall painted roofs"
    win.t_source.setCurrentText(p1)
    click((9, 4, 1.5), ctrl=1)  # Ctrl: the same material on the buildings connected to b (a and b, not c)
    assert (wall(a.id), wall(b.id), wall(c.id)) == (p1, p1, p2), \
        f"Ctrl gave walls {(wall(a.id), wall(b.id), wall(c.id))}"
    win.t_source.setCurrentText(p3)
    click((33, 2, 3), ctrl=1, shift=1)  # Ctrl+Shift: c's roof (its walls have another material)
    assert roof(c.id) == p3 and wall(c.id) == p2 and roof(a.id) is None, "Ctrl+Shift painted the wrong surfaces"
    win.undo()
    assert roof(c.id) is None, "one undo did not take the Ctrl+Shift paint back"

    # Tape Measure guides: tap Ctrl, then from a's south edge a guide 5 m south, from its west edge one 4 m west
    win.set_mode("tape")
    win.standard_view("Top")
    _settle()
    win.delete_guides()
    win.snap.setCurrentIndex(0)  # no grid snap: only the guides pull the points
    for kind in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
        QtWidgets.QApplication.sendEvent(win.plotter.interactor, QtGui.QKeyEvent(kind, Qt.Key_Control,
                                                                                 Qt.ControlModifier))
    assert win._guide_mode, "a tap of Ctrl in Measure did not turn guides on"
    click((3, 0.1, 3))
    assert win._guide is not None and win._guide["kind"] == "line", "a click by an edge did not start a guide line"
    _vtk_hover(win, px((3, -3, 0)))
    win._cmd_submit("5")
    assert len(win.guides) == 1 and abs(win.guides[0]["p"][1] + 5.0) < 1e-6 and abs(win.guides[0]["u"][1]) < 1e-9, \
        f"the guide is not the line y = -5: {win.guides}"
    click((0.1, 2, 3))
    _vtk_hover(win, px((-2, 2, 0)))
    win._cmd_submit("4")
    assert len(win.guides) == 2 and abs(win.guides[1]["p"][0] + 4.0) < 1e-6, f"the second guide: {win.guides[1:]}"
    xy, _ = win._cad_xy(np.array([-4.2, -4.8]))
    assert np.allclose(xy, (-4.0, -5.0)), f"drawing did not snap to where the guides cross: {xy}"
    xy, _ = win._cad_xy(np.array([10.0, -4.8]))
    assert np.allclose(xy, (10.0, -5.0)), f"drawing did not go onto the guide: {xy}"
    # a guide point from c's corner, held on the green axis by the Left arrow, 3 m on
    click((35.9, 3.9, 3))
    assert win._guide is not None and win._guide["kind"] == "point", "a click by a corner did not start a guide point"
    _vtk_hover(win, px((36, 10, 0)))
    _send_key(win, Qt.Key_Left)
    win._cmd_submit("3")
    assert len(win.guide_points) == 1 and np.allclose(win.guide_points[0], (36, 7, 3), atol=1e-3), \
        f"the guide point is at {win.guide_points}"
    xy, _ = win._cad_xy(np.array([36.2, 7.1]))
    assert np.allclose(xy, (36.0, 7.0)), f"drawing did not snap to the guide point: {xy}"
    assert win.delete_guides() == 3 and not win.guides and not win.guide_points
    xy, _ = win._cad_xy(np.array([10.0, -4.8]))
    assert np.allclose(xy, (10.0, -4.8)), "a deleted guide still pulled the point"

    # the Right arrow holds a measurement on the red axis
    win.toggle_guide_mode()
    assert not win._guide_mode
    n = len(win.measurements)
    click((3, 2, 3))
    _send_key(win, Qt.Key_Right)
    click((20, 10, 0))
    assert len(win.measurements) == n + 1, "no measurement"
    m0, m1, dist = win.measurements[-1]
    assert abs(m1[1] - m0[1]) < 1e-6 and abs(m1[2] - m0[2]) < 1e-6 and abs(dist - 17.0) < 0.15, \
        f"the red lock measured {m0} -> {m1} ({dist:.2f} m)"
    win.clear_measurements()
    win.snap.setCurrentIndex(win.snap.findData(0.5))
    win.set_mode("select")
    win.reset_view()
    _settle()


def check_follow_me_3d_text_walk_protractor_and_rotated_rectangle(win, files):
    """SketchUp's Follow Me: a cornice round a building's roof edge (a typed 2 makes it twice as big, one undo takes
    it away), a band at the height Shift+clicked on a wall, Tab for the next profile, a dome fitted to the middle of a
    roof (typed radius,height remakes it) and none on a wall. 3D Text standing on a wall (reading along it, out of it)
    and lying flat on a roof. Protractor guides at a typed angle, a clicked angle (15° steps) and a typed slope.
    Rotated Rectangle: two clicks at any angle and a typed width make a building. Position Camera puts the eye 1.68 m
    above the clicked ground, a typed eye height lifts it, Look Around turns the head, Walk steps with the arrow keys
    and the held mouse, and a building's wall stops it. Menus and typed commands reach every tool."""
    import math

    from shapely.geometry import Point, box

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    win.delete_guides(render=False)
    prj = win.project
    a = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    win._after_model_change(select=[])
    win.set_mode("select")
    win.standard_view("Iso")
    _settle()
    win.snap.setCurrentIndex(win.snap.findData(0.5))

    def px(p):
        return _world_px(win, p)

    def click(p, **keys):
        _vtk_mouse(win, "left", px(p), **keys)

    def newest():
        return max(prj.models, key=lambda m: m.id) if prj.models else None

    # the menus and the command line reach the tools
    tools_menu = next(act.menu() for act in win.main_menu.actions() if act.menu() is not None
                      and act.menu().title().replace("&", "") == "Tools")
    fm_menu = next((act.menu() for act in tools_menu.actions() if act.menu() is win.followme_menu), None)
    assert fm_menu is not None, "Tools has no Follow Me menu"
    names = [act.text() for act in fm_menu.actions() if not act.isSeparator()]
    assert {"Cornice", "Plinth (base course)", "Dome", "Onion dome", "Spire", "Column"} <= set(names), names
    texts = [act.text() for act in tools_menu.actions()]
    assert "3D Text…" in texts and "Protractor" in texts and "Rotated Rectangle" in texts, texts
    for word, mode in (("fm", "followme"), ("walk", "walk"), ("look", "look"), ("pc", "poscam"),
                       ("protractor", "protractor"), ("rotrect", "rrect")):
        win.run_command(word)
        _settle(20)
        assert win.click_mode == mode, f"typing {word} gave {win.click_mode}"
        assert win.tool_actions[mode].isChecked(), f"{mode}'s action is not checked"
    assert win.tool_labels["followme"] == "Follow Me"

    # Follow Me: a cornice round the roof edge (a click on the north wall), twice as big, then undone
    win.followme_choose("cornice")
    assert win.click_mode == "followme"
    before = len(prj.models)
    click((5, 6, 3))
    m = newest()
    assert len(prj.models) == before + 1 and m.source == "followme:cornice", "no cornice was made"
    lo, hi = m.bounds()
    assert np.allclose(lo, [-0.3, -0.3, 6.0 - 0.32], atol=1e-3) and np.allclose(hi, [10.3, 6.3, 6.0], atol=1e-3), \
        f"the cornice runs {lo} .. {hi}"
    win._cmd_submit("2")
    m2 = newest()
    lo, hi = m2.bounds()
    assert len(prj.models) == before + 1 and np.allclose(lo, [-0.6, -0.6, 6.0 - 0.64], atol=1e-3), \
        f"typed 2 gave {lo} with {len(prj.models) - before} models"
    win.undo()
    assert len(prj.models) == before, "one undo did not take the cornice away"

    # a band at the height Shift+clicked; Tab picks the next profile
    win.followme_choose("band")
    click((5, 6, 3), shift=1)
    lo, hi = newest().bounds()
    assert abs(lo[2] - 2.88) < 0.05 and abs(hi[2] - 3.12) < 0.05, f"the band runs {lo[2]:.2f} .. {hi[2]:.2f} m up"
    win.plotter.interactor.setFocus()
    _send_key(win, Qt.Key_Tab)
    assert win.fm_profile == "plinth", f"Tab gave {win.fm_profile}"

    # a dome in the middle of the roof, fitted to it; a typed radius,height remakes it; none on a wall
    win.followme_choose("dome")
    n0 = len(prj.models)
    click((5, 6, 3))
    assert len(prj.models) == n0, "a dome was put on a wall"
    click((3, 2, 6), shift=1)
    lo, hi = newest().bounds()
    assert np.allclose((lo[:2] + hi[:2]) / 2, (5, 3), atol=0.05) and abs(hi[2] - (6 + 2.7)) < 0.05, \
        f"the dome runs {lo} .. {hi} (middle of the roof, radius 2.7)"
    win._cmd_submit("1.5,4")
    lo, hi = newest().bounds()
    assert len(prj.models) == n0 + 1 and abs(hi[2] - 10.0) < 1e-3 and abs(hi[0] - 6.5) < 0.01, \
        f"radius 1.5, height 4 gave {lo} .. {hi}"

    # 3D Text: standing on the north wall, out of it and reading west (along the wall as you face it)
    win.t3d = {"text": "HELLO", "family": "Arial", "bold": False, "italic": False, "align": "left", "height": 1.0,
               "depth": 0.1, "colour": (40, 40, 40)}
    win.set_mode("text3d")
    n0 = len(prj.models)
    click((8, 6, 2))
    m = newest()
    assert len(prj.models) == n0 + 1 and m.source == "3dtext", "no 3D text was placed"
    lo, hi = m.bounds()
    assert lo[1] > 6.0 - 1e-3 and 6.09 < hi[1] < 6.12, f"the letters are not 0.1 m out of the wall: y {lo[1]}..{hi[1]}"
    assert abs(lo[2] - 2.0) < 0.06 and abs(hi[2] - 3.0) < 0.06, f"the letters stand {lo[2]:.2f} .. {hi[2]:.2f} m"
    assert hi[0] < 8.0 and lo[0] < 5.0, f"the letters do not read along the wall from the click: x {lo[0]}..{hi[0]}"
    assert win.click_mode == "select" and win.selected_models == {m.id}
    win.t3d = dict(win.t3d, depth=0.0, text="ROOF")
    win.set_mode("text3d")
    click((1.5, 4.0, 6))  # a part of the roof the dome does not hide
    lo, hi = newest().bounds()
    assert abs(lo[2] - 6.005) < 1e-3 and abs(hi[2] - 6.005) < 1e-3, f"flat text lies at {lo[2]}..{hi[2]}"

    # Protractor: a typed 30°, a clicked angle in 15° steps, a slope typed straight after the centre
    win.delete_guides(render=False)
    win.set_mode("protractor")
    click((14, -4, 0))
    click((18, -4, 0))
    win._cmd_submit("30")
    g = win.guides[-1]
    assert np.allclose(g["u"], [math.cos(math.radians(30)), math.sin(math.radians(30))], atol=1e-6) and \
        np.allclose(g["p"], (14, -4)), f"the 30° guide is {g}"
    click((14, -12, 0))
    click((18, -12, 0))
    q = np.array([14 + 4 * math.cos(math.radians(47)), -12 + 4 * math.sin(math.radians(47)), 0.0])
    click(q)
    assert len(win.guides) == 2 and np.allclose(win.guides[-1]["u"], [math.sqrt(0.5)] * 2, atol=1e-6), \
        f"a click at 47° gave {win.guides[-1]['u']} (15° steps: 45°)"
    click((24, -12, 0))
    win._cmd_submit("1:1")
    assert len(win.guides) == 3 and np.allclose(win.guides[-1]["u"], [math.sqrt(0.5)] * 2, atol=1e-6)
    win.delete_guides(render=False)

    # Rotated Rectangle: a 5 m side at 53°, then a typed width of 2 m
    win.set_mode("rrect")
    nb = len(prj.buildings)
    click((20, 0, 0))
    click((23, 4, 0))
    _vtk_hover(win, px((20.7, 2.6, 0)))  # the width goes to the side the mouse is on
    win._cmd_submit("2")
    assert len(prj.buildings) == nb + 1, "no rotated rectangle was made"
    nb_new = max(prj.buildings, key=lambda b: b.id)
    assert abs(nb_new.polygon.area - 10.0) < 1e-6 and nb_new.polygon.contains(Point(20.7, 2.6)), \
        f"the rectangle is {nb_new.polygon.wkt}"

    # Position Camera: the eye 1.68 m above the ground, looking the way the view looked; a typed eye height
    cam = win.plotter.renderer.GetActiveCamera()
    d0 = np.array(cam.GetDirectionOfProjection())[:2]
    d0 /= np.linalg.norm(d0)
    win.set_mode("poscam")
    click((5, -10, 0))
    assert win.click_mode == "look", "Position Camera did not go on to Look Around"
    pos = np.array(cam.GetPosition())
    assert np.allclose(pos[:2], [5, -10], atol=0.05) and abs(pos[2] - 1.676) < 1e-6, f"the eye is at {pos}"
    d1 = (np.array(cam.GetFocalPoint()) - pos)
    assert abs(d1[2]) < 1e-6 and np.allclose(d1[:2] / np.linalg.norm(d1[:2]), d0, atol=1e-6), "the eye looks elsewhere"
    win._cmd_submit("2")
    assert abs(cam.GetPosition()[2] - 2.0) < 1e-6, f"eye height 2 put the eye at {cam.GetPosition()[2]}"

    # Look Around: a drag 100 px to the left turns the head 25° left
    c = win.plotter.interactor
    mid = np.array([c.width() * 0.5, c.height() * 0.5]) * (c.devicePixelRatioF() or 1.0)
    pe = np.array(cam.GetPosition())
    _vtk_mouse(win, "left", mid, mid + (-100, 0))
    d2 = np.array(cam.GetFocalPoint()) - np.array(cam.GetPosition())
    ang = math.degrees(math.atan2(d0[0] * d2[1] - d0[1] * d2[0], d0 @ d2[:2]))
    assert abs(ang - 25.0) < 0.5, f"Look Around turned {ang:.1f}°"
    assert np.allclose(cam.GetPosition(), pe, atol=1e-6), "Look Around moved the eye"

    # Walk: the Up arrow steps 0.5 m along the level look; the held mouse walks on; a wall stops it
    win.set_mode("walk")
    p0 = np.array(cam.GetPosition())
    c.setFocus()
    _send_key(win, Qt.Key_Up)
    p1 = np.array(cam.GetPosition())
    assert abs(np.linalg.norm(p1[:2] - p0[:2]) - 0.5) < 1e-6 and abs(p1[2] - p0[2]) < 1e-9, f"Up stepped {p1 - p0}"
    iren = win.plotter.iren.interactor
    iren.SetEventInformation(int(mid[0]), int(mid[1]), 0, 0, "\0", 0, None)
    iren.InvokeEvent("LeftButtonPressEvent")
    iren.SetEventInformation(int(mid[0]), int(mid[1] + 80), 0, 0, "\0", 0, None)
    iren.InvokeEvent("MouseMoveEvent")
    _settle(400)
    iren.InvokeEvent("LeftButtonReleaseEvent")
    p2 = np.array(cam.GetPosition())
    assert np.linalg.norm(p2[:2] - p1[:2]) > 0.3 and abs(p2[2] - p1[2]) < 1e-9, f"holding the mouse walked {p2 - p1}"
    assert win._walk is None and not win._walk_timer.isActive(), "Walk kept going after the button was let go"
    win.position_camera((5, -1, 0), look=(5, 3))
    pa = np.array(cam.GetPosition())
    assert not win.walk_by(forward=2.0) and np.allclose(cam.GetPosition(), pa), "Walk went through a wall"
    assert win.walk_by(forward=2.0, through=True), "Alt did not walk through the wall"

    win.set_mode("select")
    win.reset_view()
    _settle()

def check_sandbox_terrain_scale_grips_and_tape_resize(win, files):
    """Sandbox: From Scratch with a typed grid spacing and two clicks, Smoove by dragging up and then a typed exact
    height (one undo takes it back), Stamp levelling the ground under a building, Drape sitting a floating building
    on a hill, From Contours through two outlines at their heights; the Sandbox menu and commands. Scale: pressed
    near a corner it holds the opposite corner still, with Ctrl the middle. Measure: after a measurement, a typed
    length resizes the whole model (when the question is answered yes)."""
    from shapely.geometry import box

    from . import sandbox as sb
    from .ui.sandbox_tools import is_terrain

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    prj = win.project
    a = prj.add_building(box(0, 0, 6, 6), 4.0, base_z=0.0)
    win._after_model_change(select=[])
    win.set_mode("select")
    win.standard_view("Iso")
    _settle()
    win.snap.setCurrentIndex(win.snap.findData(0.5))

    def px(p):
        return _world_px(win, p)

    def click(p, **keys):
        _vtk_mouse(win, "left", px(p), **keys)

    tools_menu = next(act.menu() for act in win.main_menu.actions() if act.menu() is not None
                      and act.menu().title().replace("&", "") == "Tools")
    assert any(act.menu() is win.sandbox_menu for act in tools_menu.actions()), "Tools has no Sandbox menu"
    names = [act.text() for act in win.sandbox_menu.actions() if not act.isSeparator()]
    assert names == ["From Scratch", "From Contours", "Smoove", "Stamp", "Drape (sit on the terrain)",
                     "Add Detail", "Flip Edge"], names
    for word, mode in (("terrain", "sbscratch"), ("sm", "smoove"), ("stp", "stamp")):
        win.run_command(word)
        _settle(20)
        assert win.click_mode == mode, f"typing {word} gave {win.click_mode}"

    # From Scratch: spacing 1, two corners round the building
    win.set_mode("sbscratch")
    win._cmd_submit("1")
    assert win.sb_spacing == 1.0
    click((-4, -4, 0))
    click((10, 10, 0))
    ts = win.terrains()
    assert len(ts) == 1 and is_terrain(ts[0]) and ts[0].layer == "Ground", "From Scratch made no terrain"
    t = ts[0]
    lo, hi = t.bounds()
    assert np.allclose(lo, [-4, -4, 0], atol=1e-6) and np.allclose(hi, [10, 10, 0], atol=1e-6), f"terrain {lo}..{hi}"
    assert sum(len(p.faces) for p in t.parts) == 14 * 14 * 2

    def height(xy):
        V, F = win._model_mesh(prj.model(t.id))
        return sb.terrain_height(V, F, xy)

    # Smoove: radius 3, a drag up, then exactly 2.5 m; one undo flattens it again
    win.set_mode("smoove")
    win._cmd_submit("3")
    assert win.sb_radius == 3.0
    start = px((-2, 7, 0))
    _vtk_mouse(win, "left", start, start + (0, 60))
    assert height((-2, 7)) > 0.3, f"a drag up raised the ground to {height((-2, 7)):.2f} m"
    assert abs(height((2, 7))) < 1e-6, "Smoove reached past its radius"
    win._cmd_submit("2.5")
    assert abs(height((-2, 7)) - 2.5) < 1e-6 and abs(height((-0.5, 7)) - 1.25) < 1e-6, \
        f"a typed 2.5 gave {height((-2, 7)):.3f} m"
    win.undo()
    assert abs(height((-2, 7))) < 1e-6, "one undo did not flatten the Smoove"
    win._cmd_submit("r4")
    assert win.sb_radius == 4.0

    # Stamp: a hill under the building, then the ground under it is level at its foot
    prj.checkpoint()
    win.smoove_at(t.id, (3, 3), 2.0, radius=6.0)
    win._after_model_change()
    assert height((3, 3)) > 1.9
    win.set_mode("stamp")
    win._cmd_submit("2")
    click((3, 3, 4))
    for p in [(0.5, 0.5), (3, 3), (5.5, 5.5)]:
        assert abs(height(p)) < 1e-6, f"Stamp left the ground at {height(p):.2f} m under the building at {p}"
    assert height((3, 8.2)) > 0.05, "Stamp flattened the hill past its offset"  # 2.2 m out, on the hill

    # Drape: a building floating over the hill sits down on it
    prj.checkpoint()
    win.smoove_at(t.id, (8, 2), 1.5, radius=3.0)
    win._after_model_change()
    c = prj.add_building(box(7, 1, 9, 3), 3.0, base_z=5.0)
    win._after_model_change(select=[c.id])
    V, F = win._model_mesh(prj.model(t.id))
    want = sb.lowest_under(V, F, prj.building(c.id).polygon)
    assert win.drape_selection([c.id], []) == 1
    assert abs(prj.building(c.id).base_z - want) < 1e-6 and 0.5 < want < 1.5, \
        f"Drape put the foot at {prj.building(c.id).base_z:.2f} m, the ground is {want:.2f} m"
    prj.remove_buildings([c.id])
    win._after_model_change(select=[])

    # From Contours: two outlines at 0 m and 3 m
    r1 = prj.add_building(box(30, 0, 50, 20), 0.5, base_z=0.0)
    r2 = prj.add_building(box(36, 6, 44, 14), 0.5, base_z=3.0)
    win._after_model_change(select=[])
    tc = win.terrain_from_contours([r1.id, r2.id])
    assert tc is not None and is_terrain(tc)
    V, F = win._model_mesh(tc)
    assert abs(sb.terrain_height(V, F, (40, 10)) - 3.0) < 1e-6 and 0.0 < sb.terrain_height(V, F, (33, 10)) < 3.0
    prj.remove_models([tc.id])
    prj.remove_buildings([r1.id, r2.id])
    win._after_model_change(select=[])

    # Scale: near a corner the opposite corner holds still; with Ctrl the middle
    win._set_selection({a.id}, set())
    win.set_mode("scalebld")
    _vtk_mouse(win, "left", px((5.6, 5.6, 4)), px((8.4, 8.4, 4)))
    x0, y0, x1, y1 = prj.building(a.id).polygon.bounds
    assert np.allclose((x0, y0), (0, 0), atol=1e-6) and abs(x1 - 9.0) < 0.31, \
        f"a corner drag scaled to {(x0, y0, x1, y1)} (the opposite corner should stay at 0,0)"
    win.undo()
    _vtk_mouse(win, "left", px((5.6, 5.6, 4)), px((8.4, 8.4, 4)), ctrl=1)
    x0, y0, x1, y1 = prj.building(a.id).polygon.bounds
    assert abs((x0 + x1) / 2 - 3) < 1e-6 and abs((y0 + y1) / 2 - 3) < 1e-6 and x1 - x0 > 9, \
        f"Ctrl scaled to {(x0, y0, x1, y1)} (about the middle, 3,3)"
    win.undo()
    assert prj.building(a.id).polygon.bounds == (0.0, 0.0, 6.0, 6.0)

    # Measure, then type the real length: the whole model is resized (yes), or left (no)
    win.set_mode("tape")
    win._tape_at(np.array([0.0, 0.0, 0.0]))
    win._tape_at(np.array([6.0, 0.0, 0.0]))
    win.auto_answer = False
    win._cmd_submit("12")
    assert prj.building(a.id).polygon.bounds == (0.0, 0.0, 6.0, 6.0), "a no resized the model"
    win.auto_answer = True
    win._cmd_submit("12")
    b = prj.building(a.id)
    assert np.allclose(b.polygon.bounds, (0, 0, 12, 12), atol=1e-6) and abs(b.height - 8.0) < 1e-6, \
        f"resizing 6 m to 12 m gave {b.polygon.bounds}, {b.height:.2f} m high"
    lo, hi = prj.model(t.id).bounds()
    assert np.allclose(lo[:2], (-8, -8), atol=1e-6), f"the terrain was not resized with it: {lo}"
    win.undo()
    assert prj.building(a.id).polygon.bounds == (0.0, 0.0, 6.0, 6.0), "one undo did not take the resize back"
    win.auto_answer = None

    win.set_mode("select")
    win.reset_view()
    _settle()


def check_compact_models_keep_their_textures(win, files):
    """Make the model compact: in the File menu under Save project, the box with the texture lock on, Compact this
    model (fewer triangles, the texture untouched, one Ctrl+Z), a compact copy that is smaller and keeps every
    texture pixel, the COMPACT command, and the hint after a heavy model comes in."""
    import tempfile
    from pathlib import Path

    import pyvista as pv

    from . import compact
    from .compact import LEVELS, CompactOptions
    from .loaders import MeshPart
    from .project import ModelObject, Project
    from .ui.compact import CompactDialog

    file_menu = next(a.menu() for a in win.main_menu.actions() if a.menu() is not None
                     and a.text().replace("&", "") == "File")
    names = [a.text() for a in file_menu.actions()]
    assert names.index("Save as…") < names.index("Make the model compact…") < names.index(""), names  # by the saves

    win.new_scene()
    prj = win.project
    s = pv.Sphere(radius=4, theta_resolution=150, phi_resolution=150).triangulate().clean()
    V = np.asarray(s.points, float) + (0, 0, 4)
    F = np.asarray(s.faces).reshape(-1, 4)[:, 1:]
    UV = np.column_stack([np.arctan2(V[:, 1], V[:, 0]) / (2 * np.pi) + 0.5, V[:, 2] / 8])
    yy, xx = np.mgrid[0:256, 0:512]
    img = np.dstack([xx // 2, yy, (xx + yy) // 3]).astype(np.uint8)  # a picture that packs like a photo would
    prj.models.append(ModelObject(id=prj._next_model_id(), name="Globe", matrix=np.eye(4),
                                  parts=[MeshPart(vertices=V, faces=F, uv=UV, image=img, name="skin")]))
    win._after_model_change()
    before = compact.model_triangles(prj)

    seen = {}

    def strong_here(dlg):
        assert isinstance(dlg, CompactDialog), type(dlg)
        seen["locked"] = dlg.lock.isChecked() and not dlg.texture_size.isVisibleTo(dlg)
        dlg.level.setCurrentIndex(list(LEVELS).index("strong"))
        seen["keep"] = dlg.keep.value()
        dlg.here_btn.click()

    _accept_next_dialog(strong_here)
    assert win.compact_dialog(), "Compact this model did nothing"
    assert seen == {"locked": True, "keep": 25}, f"the box did not start with the textures locked: {seen}"
    part = prj.models[0].parts[0]
    assert compact.model_triangles(prj) <= 0.3 * before, "the model did not get fewer triangles"
    assert part.image is img and part.uv is not None, "compacting touched the texture"
    assert prj.compact == {"lock_textures": True, "texture_size": 2048}
    assert "compact" in win.statusBar().currentMessage()
    win.undo()
    assert compact.model_triangles(prj) == before and prj.models[0].parts[0].vertices is V, "Ctrl+Z did not undo it"

    tmp = Path(tempfile.mkdtemp(prefix="pt_compact_check_"))
    full, small = tmp / "full.ptsm", tmp / "small.ptsm"
    prj.save(full)
    assert win.save_compact_copy_as(CompactOptions.level("medium"), str(small)) and small.exists()
    assert small.stat().st_size < 0.7 * full.stat().st_size, (full.stat().st_size, small.stat().st_size)
    back = Project.open(small).models[0].parts[0]
    assert np.array_equal(back.image[..., :3], img), "the compact copy changed the texture"
    assert len(back.faces) < len(F) and prj.models[0].parts[0].vertices is V, "the open model changed"

    kinds = []
    _accept_next_dialog(lambda dlg: kinds.append(type(dlg).__name__))
    win.run_command("cpt")
    assert kinds == ["CompactDialog"], kinds
    assert compact.model_triangles(prj) == before, "closing the box changed the model"

    old = compact.HEAVY_TRIS
    compact.HEAVY_TRIS = 1000
    try:
        win._suggest_compact()
        assert win.statusBar().currentMessage().startswith("Heavy model"), win.statusBar().currentMessage()
    finally:
        compact.HEAVY_TRIS = old
    win.new_scene()
    _settle()


def check_community_presets(win, files):
    """Designs > Community with a fake list (no internet): the door tile downloads the preset once, checks it and
    starts placing it; a cyan ghost on the wall, then a click pushes the painted teak door in (one undo step); the
    right-click menu offers Share to the community…; Ctrl+Z takes the door back."""
    import hashlib
    import io
    import json

    from PIL import Image

    from . import community as cm
    from . import design_materials as dm
    from . import designs as ds
    from . import preset_use as pu
    from . import presets as pr
    from .gui import _world_to_display
    from .project import Project, _solid_of
    from .ui import store

    if win.is_presenting:
        win.leave_present()
    win.set_view_count(1)
    texts = _menu_texts(win.main_menu)
    assert any(t.startswith("Browse shared presets") for t in texts), "Community > Browse is missing"
    assert any(t.startswith("Import preset file") for t in texts), "File > Import preset file is missing"
    src = Project()
    src.new_scene()
    sb = src.add_building(shapely.box(0, 0, 12, 8), 9.0)
    _b, _g, m = ds.place_in_wall(src, "door_panel", sb.id, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0),
                                 values={"width": 0.9, "height": 2.1})
    stripes = np.zeros((20, 10, 3), np.uint8)
    stripes[:] = (150, 100, 60)
    stripes[::3] = (90, 60, 30)
    dm.paint_part(src, m.id, 1, stripes, (0.5, 1.0))
    buf = io.BytesIO()
    Image.new("RGB", (pr.THUMB, pr.THUMB), (150, 100, 60)).save(buf, format="PNG")
    thumb = buf.getvalue()
    info = {"name": "Teak door", "category": "Doors", "description": "Dark teak.", "tags": ["wood"], "author": "Ali"}
    data = pu.make_preset(src, [], [m.id], info, thumb)
    pid = "teak-door-1a2b3c"
    row = {"id": pid, "kind": "design", "name": "Teak door", "category": "Doors", "author": "Ali", "tags": ["wood"],
           "description": "Dark teak.", "thumb": f"presets/{pid}/thumb.png", "file": f"presets/{pid}/{pid}.ptpreset",
           "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "created": "2026-12-07"}
    pages = {cm.RAW_BASE + "index.json": json.dumps({"format": 1, "presets": [row]}).encode("utf-8"),
             cm.RAW_BASE + row["file"]: data, cm.RAW_BASE + row["thumb"]: thumb}

    class FakeFetcher:  # the community's files, without the internet
        def get(self, url, done):
            done(pages.get(url), False)

        def post(self, url, body, content_type, done):
            done(None, 0, True)

    old = getattr(win, "_community", None)
    win._community = cm.Community(FakeFetcher(), store.app_data_dir() / "community_check", "")
    try:
        win.new_scene()
        prj = win.project
        b = prj.add_building(shapely.box(0, 0, 14, 9), 7.0, base_z=0.0)
        win._after_model_change(select=[])
        cam = win.plotter.camera
        cam.focal_point, cam.position, cam.up = (7.0, 4.0, 3.5), (2.0, -26.0, 11.0), (0, 0, 1)
        win.plotter.reset_camera_clipping_range()
        win.plotter.render()
        _settle()

        def at(p):
            return _world_to_display(win.plotter, np.asarray(p, float), win.plotter.renderer)

        win.open_designs()
        _settle(60)
        panel = win.designs_panel
        panel.kind_buttons["Community"].click()
        _settle(30)
        view = panel.community
        assert not view.isHidden() and view.shown() == [pid], view.shown()
        assert view.tiles[pid].has_picture(), "the tile has no picture"
        view.tiles[pid].click()
        assert win.click_mode == "preset", win._last_hint
        assert "Teak door" in win._last_hint, win._last_hint
        x, y = at((5.0, 0.0, 1.2))
        win._preset_mouse_move(x, y)
        assert "preview" in win.plotter.actors, "no ghost of the door on the wall"
        _settle()
        before = _solid_of(prj.building(b.id)).volume()
        undo0 = len(prj._undo)
        assert win.click_at(x, y), win._last_hint
        assert win.click_mode == "select" and len(prj._undo) == undo0 + 1
        s = prj.building(b.id).solid
        assert s.is_closed() and before - s.volume() > 0.1, "the door was not pushed into the wall"
        door = prj.models[-1]
        assert np.array_equal(np.asarray(door.parts[1].image)[..., :3], stripes), "the teak paint was lost"
        _settle()
        menu = win.view_menu_at(x, y)
        assert "Share to the community…" in [a.text() for a in menu.actions()], "no Share in the right-click menu"
        menu.deleteLater()
        win.undo()
        assert not prj.models and abs(_solid_of(prj.building(b.id)).volume() - before) < 1e-6
        panel.show_kind("Doors")
        win.open_panel("designs", toggle=True)
        _settle()
    finally:
        win._community = old


def check_graphics_quality_levels(win, files):
    """View › Graphics quality (ui/graphics.py): Low draws solid panels with no FXAA or depth peeling, Balanced lets
    the glass wait for the view to stop where reading it is slow, High draws everything; the choice is kept."""
    from .ui import graphics

    acts = win.graphics_actions
    assert set(acts) == set(graphics.LEVELS), "the Graphics quality menu misses a level"
    def submenus(menu):
        return [t for a in menu.actions() if a.menu() is not None for t in [a.text(), *submenus(a.menu())]]

    assert "Graphics quality" in submenus(win.main_menu), "no View › Graphics quality"
    assert any(t.startswith("Automatic") for t in _menu_texts(win.main_menu)), "no Automatic level in the menu"
    ren = win.plotter.renderer
    try:
        win.set_graphics_quality("low")
        assert win.glass.mode == "off" and not ren.GetUseFXAA() and not ren.GetUseDepthPeeling(), "Low draws heavy"
        assert acts["low"].isChecked() and graphics.saved_level() == "low", "Low was not kept"
        _settle()
        win.set_graphics_quality("balanced")
        assert win.glass.mode == "adaptive" and ren.GetUseFXAA() and ren.GetMaximumNumberOfPeels() == 4
        _settle()
    finally:
        win.set_graphics_quality("high")  # what the rest of the self-test draws with
    assert win.glass.mode == "live" and ren.GetUseDepthPeeling() and ren.GetMaximumNumberOfPeels() == 6
    _settle()


def check_a_model_redraw_draws_the_view_once(win, files):
    """Redrawing the model (after hiding a building, an undo, another face style…) puts every piece in the view and
    then draws it once: each piece drawing a whole frame of its own made a big design take seconds."""
    if len(win.model_objs) < 2:
        _open(win, files)
    frames = []
    plotter = win.plotter
    old = plotter.__dict__.get("render")
    real = plotter.render
    plotter.render = lambda *a, **k: frames.append(1) or real(*a, **k)
    try:
        win.render_model()
    finally:
        if old is None:
            del plotter.render
        else:
            plotter.render = old
    assert len(win.model_objs) > 1, "nothing in the view to redraw"
    assert len(frames) <= 2, f"one redraw of {len(win.model_objs)} pieces drew {len(frames)} frames"
    _settle()


def check_selecting_a_building_draws_the_view_once(win, files):
    """Clicking another building redraws the outlines, its highlight and its dimensions once, then draws the view
    once: the list cleared and then selected (two redraws), and each line or label drew a frame of its own."""
    if len(win.project.buildings) < 2:
        _open(win, files)
    a, b = win.project.buildings[:2]
    win._select_building(a.id)
    frames, outlines = [], []
    plotter = win.plotter
    old_render = plotter.__dict__.get("render")
    real_render, real_outlines = plotter.render, win.render_outlines
    plotter.render = lambda *a_, **k: frames.append(1) or real_render(*a_, **k)
    win.render_outlines = lambda: outlines.append(1) or real_outlines()
    try:
        win._select_building(b.id)
    finally:
        del win.render_outlines
        if old_render is None:
            del plotter.render
        else:
            plotter.render = old_render
    assert win._selected_building_ids() == [b.id] and win.highlight_actor is not None, "the click selected nothing"
    assert len(outlines) == 1, f"one click that selects a building redrew the outlines {len(outlines)} times"
    assert len(frames) <= 1, f"one click that selects a building drew {len(frames)} frames"
    _settle()


def check_a_redraw_keeps_the_actors_of_unchanged_surfaces(win, files):
    """A redraw keeps the actor of every surface that comes again unchanged (after an edit most of a big design is
    the same), and another face style keeps them too: only their colour or picture changes."""
    if len(win.model_objs) < 2:
        _open(win, files)
    win.render_model()
    first = list(win.model_actors)
    win.render_model()
    assert [id(a) for a in win.model_actors] == [id(a) for a in first], "an unchanged surface got a new actor"
    view = win.plotter.renderer.GetViewProps()
    assert all(view.IsItemPresent(a) for a in win.model_actors), "a kept actor is not in the view"
    style = win.face_style
    try:
        win.set_face_style("mono")
        assert {id(a) for a in win.model_actors} == {id(a) for a in first}, "another face style made new actors"
        assert all(view.IsItemPresent(a) for a in win.model_actors), "a kept actor left the view"
        mono = [(a.GetTexture(), a.GetProperty().GetColor()) for a in win.model_actors]
        assert all(t is None and np.allclose(c, (0.93, 0.93, 0.92), atol=0.01) for t, c in mono),             "a kept actor did not take the Monochrome look"
    finally:
        win.set_face_style(style)
    _settle()



def check_the_welcome_tour_shows_the_basics(win, files):
    """Help > Welcome tour: Khubaib's card walks through the basics in a top corner of the 3D view, never over the
    middle of it; a ring shows the button each step talks about; nothing blocks the window or takes the keyboard; a
    step's button does the step; Present hides the tour and leaving brings it back; Skip tour closes it and is
    remembered. (Who sees it pop up at the start is tested in tests/test_welcome_tour.py.)"""
    from .ui import welcome_tour as wt

    if win.is_presenting:
        win.leave_present()
    assert "Welcome tour…" in _menu_texts(win.main_menu), "Help has no Welcome tour"
    win.welcome_tour_act.trigger()
    _settle(300)
    t = win._welcome_tour
    assert t.is_open and t.index == 0 and t.card.isVisible(), "Help > Welcome tour did not open it"
    assert QtWidgets.QApplication.activeModalWidget() is None and not t.card.isWindow()
    assert all(b.focusPolicy() == Qt.NoFocus for b in t.card.findChildren(QtWidgets.QAbstractButton))
    keys = [s.key for s in t.steps]
    parent = t.card.parentWidget()
    for i, key in enumerate(keys):
        t.go(i)
        _settle(150)
        card = t.card.geometry()
        assert parent.rect().contains(card), (key, card, parent.rect())
        assert not card.contains(win.free_view_rect().center()), f"the {key} card covers the middle of the view"
        if key in ("draw", "push", "decorate", "ready"):
            assert t.ring.isVisible() and win.rect().contains(t.ring.geometry()), f"no ring on the {key} step"
    t.go(keys.index("draw"))
    t.card.act_btn.click()
    _settle(150)
    assert win.click_mode == "rect", win.click_mode
    win.set_mode("select")
    win.enter_present()
    _settle(150)
    t.poll()
    assert not t.card.isVisible() and not t.ring.isVisible(), "the tour shows in Present"
    win.leave_present()
    _settle(150)
    t.poll()
    assert t.card.isVisible(), "the tour did not come back after Present"
    t.card.skip_btn.click()
    _settle(100)
    assert not t.is_open and not t.card.isVisible() and wt.state() == wt.SKIPPED


def check_roof_edge_drag_move_and_roofs_by_hand(win, files):
    """Push/Pull pressed near a flat roof's side and dragged sideways pulls that side out over the gap (it stops at
    the next block's wall; a typed distance makes it exact), dragged up it still raises the roof; Move near a point on
    the roof lifts just that point (roofs by hand); in Select a drag on the selected building moves it (Up arrow:
    straight up), a press on another one still draws a box or selects it, and the arrow keys nudge the selection as
    one undo step (Ctrl+Up raises it). Undo takes it all back."""
    from PySide6.QtCore import Qt
    from shapely.geometry import box

    from .gui import _world_to_display
    from .solid import ROOF_EDGE_THICKNESS

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    prj = win.project
    a = prj.add_building(box(0, 0, 12, 8), 6.0, base_z=0.0)
    b = prj.add_building(box(15, -2, 25, 10), 9.0, base_z=0.0)
    win._after_model_change(select=[])
    snap0 = win.snap.currentIndex()
    win.snap.setCurrentIndex(win.snap.findData(0.1))
    cam = win.plotter.renderer.GetActiveCamera()
    steps = len(prj._undo)

    class _At:  # what gui._on_left_press reads from VTK: where the press was
        def __init__(self, x, y):
            self.x, self.y = x, y

        def GetEventPosition(self):
            return self.x, self.y

    def look(focal, position):
        cam.SetFocalPoint(*focal)
        cam.SetPosition(*position)
        cam.SetViewUp(0, 0, 1)
        win.plotter.renderer.ResetCameraClippingRange()
        win.plotter.render()

    def px(p):
        return _world_to_display(win.plotter, np.asarray(p, float))

    def press(p):
        x, y = px(p)
        win.plotter.iren.interactor.SetEventPosition(x, y)
        win._on_left_press(_At(x, y), None)
        return x, y

    # 1. Push/Pull near the roof's east side, dragged sideways: out over the gap, stopping at the next block
    win.set_mode("pushpull")
    look((13, 4, 6), (13, -18, 22))
    assert win._begin_drag(*px((11.5, 4.0, 6.0))), "Push/Pull did not grab the roof near its side"
    assert "edge_choice" in win._drag, "a press near the roof's side did not offer to pull that side"
    win._drag_update(*px((14.8, 4.0, 6.0)))
    assert win._drag.get("roofedge"), "a sideways drag near the roof's side did not take the roof's edge"
    win._drag_update(*px((14.8, 4.0, 6.0)))
    assert "gap is closed" in win.statusBar().currentMessage(), win.statusBar().currentMessage()
    win._end_drag()
    s = prj.building(a.id).solid
    assert s is not None and s.is_closed() and abs(s.bounds[1][0] - 15.0) < 1e-9, "the roof did not meet the block"
    assert abs(s.volume() - (12 * 8 * 6 + 3 * 8 * ROOF_EDGE_THICKNESS)) < 1e-6, s.volume()
    win._cmd_submit("2")
    assert abs(prj.building(a.id).solid.bounds[1][0] - 14.0) < 1e-9, "a typed distance did not make it exact"
    win._cmd_submit("-1")  # minus: pushed back in, 1 m behind the wall
    s = prj.building(a.id).solid
    assert s.is_closed() and abs(s.volume() - (12 * 8 * 6 - 1 * 8 * ROOF_EDGE_THICKNESS)) < 1e-6, s.volume()
    win.undo()
    assert prj.building(a.id).solid is None, "Undo did not bring the plain block back"

    # 2. the same press dragged up: the roof goes up, as before
    assert win._begin_drag(*px((11.5, 4.0, 6.0)))
    win._drag_update(*px((11.5, 4.0, 8.0)))
    assert not win._drag.get("roofedge"), "an upward drag near the roof's side took the side"
    win._end_drag()
    assert abs(prj.building(a.id).height - 8.0) < 0.25, prj.building(a.id).height
    win.undo()

    # 3. a roof by hand: a ridge line drawn, its east end lifted (Move near a point), then the line lifted
    win.set_mode("line")
    look((6, 4, 5), (-4, -22, 20))
    assert win.click_at(*px((0.3, 4.0, 6.0))), "the Line did not start on the roof's edge"
    assert win.click_at(*px((11.7, 4.0, 6.0))), "the Line did not end on the roof's other edge"
    win.set_mode("movebld")
    assert win._begin_drag(*px((12.0, 4.0, 6.0))), "Move did not grab the ridge line's end"
    assert win._drag["kind"] == "edge" and win._drag.get("point"), "Move grabbed the line, not its end point"
    win._end_drag()
    win._cmd_submit("2")
    s = prj.building(a.id).solid
    assert s.is_closed() and np.isclose(s.vertices[:, 2], 8.0).sum() == 1, "more than the one point went up"
    win.undo()
    assert win._begin_drag(*px((6.0, 4.0, 6.0))), "Move did not grab the ridge line"
    assert win._drag["kind"] == "edge" and not win._drag.get("point"), "Move grabbed a point, not the line"
    win._end_drag()
    win._cmd_submit("3")
    g = prj.building(a.id)
    assert g.solid.is_closed() and abs(g.top_z - 9.0) < 1e-9 and abs(g.solid.volume() - (96 * 6 + 96 * 3 / 2)) < 1e-6
    win.undo()
    win.undo()

    # 4. Select: a drag on the selected building moves it; Up while dragging lifts it
    win.set_mode("select")
    look((10, 4, 4), (6, -30, 22))
    win._set_selection({a.id}, set())
    x, y = press((6, 4, 6))
    assert win._drag is not None and win._drag["kind"] == "selmove", "a press on the selection was not a move"
    win._drag_update(*px((9.0, 6.0, 6.0)))
    assert win._drag["kind"] == "move", "the drag on the selection did not move it"
    win._end_drag()
    x0, y0, _x1, _y1 = prj.building(a.id).polygon.bounds
    assert abs(x0 - 3.0) < 0.15 and abs(y0 - 2.0) < 0.15, (x0, y0)
    assert prj.building(b.id).polygon.bounds == (15.0, -2.0, 25.0, 10.0), "the other building moved too"
    win._cmd_submit("4")
    x0, y0, _x1, _y1 = prj.building(a.id).polygon.bounds
    assert abs(np.hypot(x0, y0) - 4.0) < 1e-6, "a typed distance did not make the move exact"
    win.undo()
    assert prj.building(a.id).polygon.bounds == (0.0, 0.0, 12.0, 8.0)
    x, y = press((6, 4, 6))
    win._drag_update(x + 20, y)
    win.plotter.iren.interactor.SetEventPosition(x, y + 60)
    assert win.arrow_lock(Qt.Key_Up), "Up did not lock the drag of the selection"
    win._drag_update(x, y + 60)
    win._end_drag()
    lifted = prj.building(a.id)
    assert lifted.base_z > 0.5 and lifted.polygon.bounds == (0.0, 0.0, 12.0, 8.0), (lifted.base_z,)
    win.undo()

    # 5. a press on the other building draws a box (a click selects it); a click on the selection keeps it
    press((20, 4, 9))
    assert win._drag["kind"] == "box", f"a press on what is not selected gave a {win._drag['kind']}"
    win._end_drag()
    _settle()
    assert set(win._selected_building_ids()) == {b.id}, win._selected_building_ids()
    win._fs_clicks = None  # a click of its own, later: not the second of a double click, which takes one face
    press((20, 4, 9))
    assert win._drag["kind"] == "selmove"
    win._end_drag()
    _settle()
    assert set(win._selected_building_ids()) == {b.id} and prj.building(b.id).polygon.bounds == (15, -2, 25, 10), \
        (win._selected_building_ids(), win.selected_roof, prj.building(b.id).polygon.bounds)

    # 6. the arrow keys nudge the selection: one undo step for presses one after another
    win._set_selection({a.id}, set())
    look((6, 4, 0), (6, -40, 30))  # looking north
    win.plotter.interactor.setFocus()
    n0 = len(prj._undo)
    for k in (Qt.Key_Right, Qt.Key_Right):
        _send_key(win, k)
    for kind in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):  # Ctrl+Up: straight up
        QtWidgets.QApplication.sendEvent(win.plotter.interactor, QtGui.QKeyEvent(kind, Qt.Key_Up, Qt.ControlModifier))
    m = prj.building(a.id)
    assert abs(m.polygon.bounds[0] - 0.2) < 1e-9 and abs(m.base_z - 0.1) < 1e-9, (m.polygon.bounds, m.base_z)
    assert len(prj._undo) == n0 + 1, "the nudges were not one undo step"
    assert "raised" in win.statusBar().currentMessage(), win.statusBar().currentMessage()
    win.undo()
    assert prj.building(a.id).polygon.bounds == (0.0, 0.0, 12.0, 8.0) and prj.building(a.id).base_z == 0.0
    assert len(prj._undo) == steps, (len(prj._undo), steps)
    win._set_selection(set(), set())
    win.snap.setCurrentIndex(snap0)
    win.set_mode("select")


def check_select_a_roof_and_delete_it(win, files):
    """Select: a click on a house's roof piece selects just the roof (its building's row too; the highlight lies on
    the roof only), Delete takes the roof off and leaves the walls as they were; a click on a wall selects the whole
    building; the right-click menu on a roof offers "Delete roof"; Undo brings the roof back."""
    import math

    from shapely.geometry import box

    from .gui import _world_to_display
    from .roofs import RoofSpec

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    b = prj.set_roof(b.id, RoofSpec("gable"))
    walls = b.solid
    win._after_model_change(select=[])
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetFocalPoint(5, 3, 5)
    cam.SetPosition(5, -22, 18)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()

    def px(p):
        return _world_to_display(win.plotter, np.asarray(p, float))

    a = math.radians(30.0)
    slope = (5.0, 1.5, 6.0 + 1.5 * math.tan(a) + 0.2 / math.cos(a))  # the south slope, halfway up
    wall = (5.0, 0.0, 3.0)
    win.set_mode("select")

    # 1. a click on the roof: just the roof
    assert win.click_at(*px(slope)), "a click on the roof selected nothing"
    assert win.selected_roof == b.id, f"the roof was not selected: {win.selected_roof}"
    assert list(win._selected_building_ids()) == [b.id], "the building's row was not selected with its roof"
    win.render_outlines()
    pts = np.asarray(win.highlight_actor.mapper.dataset.points)
    low = float(b.roof.solid.vertices[:, 2].min())  # its overhanging eaves: below the walls' top
    assert len(pts) and pts[:, 2].min() >= low - 0.01, f"the highlight reaches below the roof: {pts[:, 2].min()}"

    # 2. Delete: the roof goes, the walls stay
    steps = len(prj._undo)
    win.delete_selection()
    nb = prj.building(b.id)
    assert nb is not None and nb.roof is None, "Delete did not take the roof off"
    assert nb.solid is walls, "Delete changed the walls"
    assert len(prj._undo) == steps + 1 and win.selected_roof is None

    # 3. Undo brings it back; a click on a wall selects the whole building
    win.undo()
    assert prj.building(b.id).roof is not None, "Undo did not bring the roof back"
    assert win.click_at(*px(wall)), "a click on the wall selected nothing"
    assert win.selected_roof is None and list(win._selected_building_ids()) == [b.id], "a wall click took the roof"

    # 4. the right-click menu on the roof
    menu = win.view_menu_at(*px(slope))
    names = [act.text() for act in menu.actions()]
    menu.deleteLater()
    assert "Delete roof" in names, names
    assert win.selected_roof == b.id, "the right-click did not select the roof"
    win.new_scene()


def check_roof_tool_puts_a_roof_on_and_edits_it(win, files):
    """The Roof tool (Shift+R): it has a rail button and Find a tool lists it; with Hip lit a click on a block puts
    a hip roof on (one undo step) and the value bar shows its settings; a typed 30d makes the pitch exact; Tab puts
    the next type on the roof being edited; Esc stops editing and hides the bar; Undo takes it all back."""
    from PySide6 import QtCore, QtGui
    from PySide6.QtCore import Qt
    from shapely.geometry import box

    from .gui import _world_to_display

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    win._after_model_change(select=[])
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetFocalPoint(5, 3, 4)
    cam.SetPosition(5, -20, 22)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()
    steps = len(prj._undo)

    rail = [getattr(btn, "defaultAction", lambda: None)() for btn in win.rail.buttons()]
    assert win.tool_actions["roof"] in rail, "the Roof tool has no rail button"
    cut = rail.index(win.tool_actions["cut"])
    assert rail[cut + 1] is win.tool_actions["roof"], "the Roof tool is not next to Cut on the rail"
    assert win.tool_actions["roof"].shortcut().toString() == "Shift+R", win.tool_actions["roof"].shortcut().toString()
    found = [e.name for e in win.top_bar.find_box.entries()]
    assert "Roof" in found, "Find a tool does not list the Roof tool"

    win.set_mode("roof")
    assert win.roof_chips.isVisible(), "the type chips did not show"
    win.choose_roof_kind("hip")
    x, y = _world_to_display(win.plotter, np.array([5.0, 3.0, 6.0]))
    assert win.click_at(x, y), "a click on the block put no roof on"
    nb = prj.building(b.id)
    assert nb.roof is not None and nb.roof.spec.kind == "hip", "the click did not put a hip roof on"
    assert len(prj._undo) == steps + 1 and win.roof_editing == b.id
    assert win.roof_bar.isVisible(), "the value bar did not show"
    assert win.roof_bar.geometry().top() >= win.roof_chips.geometry().bottom(), "the value bar is not under the chips"

    win._cmd_submit("30d")
    assert abs(prj.building(b.id).roof.pitch_deg() - 30.0) < 1e-6, prj.building(b.id).roof.pitch_deg()
    tab = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Tab, Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(win.plotter.interactor, tab)
    assert prj.building(b.id).roof.spec.kind == "pyramid", prj.building(b.id).roof.spec.kind

    win.escape_pressed()
    assert win.click_mode == "roof" and win.roof_editing is None, "Esc did not stop editing (or left the tool)"
    assert not win.roof_bar.isVisible(), "the value bar stayed after Esc"
    while len(prj._undo) > steps:
        win.undo()
    assert prj.building(b.id).roof is None, "Undo did not take the roof off"
    assert win.click_at(x, y) and win.roof_editing == b.id
    win.new_scene()  # a new design: no roof is being edited any more (its ids start again)
    assert win.roof_editing is None and not win.roof_bar.isVisible(), "New kept the roof being edited"
    win.set_mode("select")
    win.new_scene()


def check_roof_tool_handles_drag(win, files):
    """Roof tool handles, through the 3D view's own mouse events: a gabled house's ridge dragged up 60 px raises it
    (drawn live, one undo step at the release, the camera left alone); an eaves edge dragged out lengthens the
    overhang; Ctrl+Z during a ridge drag cancels the drag only; Ctrl+Z twice gets back to the plain gable."""
    from shapely.geometry import box

    from .gui import _world_to_display

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    win._after_model_change(select=[])
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetFocalPoint(5, 3, 5)
    cam.SetPosition(-9, -24, 17)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()
    iren = win.plotter.iren.interactor

    def px(p):
        return _world_to_display(win.plotter, np.asarray(p, float))

    def mouse(event, x, y):
        iren.SetEventInformation(int(round(x)), int(round(y)), 0, 0, "\0", 0)
        iren.InvokeEvent(event)

    def drag(start, end, release=True):
        mouse("LeftButtonPressEvent", *start)
        for t in (0.15, 0.4, 0.7, 1.0):
            mouse("MouseMoveEvent", start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1]))
        if release:
            mouse("LeftButtonReleaseEvent", *end)

    win.set_mode("roof")
    win.choose_roof_kind("gable")
    assert win.click_at(*px((5.0, 3.0, 6.0))), "a click on the block put no roof on"
    g = prj.building(b.id)
    assert g.roof.spec.kind == "gable" and win.roof_editing == b.id
    assert "roof_handles" in win.plotter.actors, "the roof's handles were not drawn"
    rise0, over0, steps = g.roof.spec.rise, g.roof.spec.overhang, len(prj._undo)
    cam0 = (cam.GetPosition(), cam.GetFocalPoint())

    # 1. the ridge, 60 px up
    p, q = g.roof.ridge_line()
    mid = (np.asarray(p) + np.asarray(q)) / 2
    x, y = px(mid)
    assert win._roof_handle_at(x, y + 3) is not None, "the ridge can't be grabbed"
    drag((x, y), (x, y + 60), release=False)
    assert win._roof_drag is not None and win._roof_drag["field"] == "rise", win._roof_drag
    assert prj.building(b.id) is g, "the drag changed the project before the release"
    mouse("LeftButtonReleaseEvent", x, y + 60)
    r = prj.building(b.id).roof
    assert r.spec.rise > rise0 + 0.2, (rise0, r.spec.rise)
    assert len(prj._undo) == steps + 1, "the ridge drag was not one undo step"
    assert (cam.GetPosition(), cam.GetFocalPoint()) == cam0, "the drag turned the camera"

    # 2. the south eaves, dragged out
    e = next(e for e in r.eave_edges() if e[2][1] < -0.5)
    emid = (e[0] + e[1]) / 2
    ex, ey = px(emid)
    out = np.subtract(px(emid + e[2]), (ex, ey))
    out = out / np.linalg.norm(out)
    drag((ex, ey), (ex + 40 * out[0], ey + 40 * out[1]))
    assert prj.building(b.id).roof.spec.overhang > over0 + 0.1, prj.building(b.id).roof.spec.overhang
    assert len(prj._undo) == steps + 2

    # 3. Ctrl+Z during a ridge drag: just the drag goes
    before = prj.building(b.id)
    p, q = before.roof.ridge_line()
    x, y = px((np.asarray(p) + np.asarray(q)) / 2)
    drag((x, y), (x, y + 40), release=False)
    assert win._roof_drag is not None
    win.undo()
    assert win._roof_drag is None and win._live is None, "Ctrl+Z left the drag going"
    assert prj.building(b.id) is before and len(prj._undo) == steps + 2, "Ctrl+Z during a drag undid a step"
    mouse("LeftButtonReleaseEvent", x, y + 40)
    assert prj.building(b.id) is before, "the release after Ctrl+Z changed the roof"

    # 4. Ctrl+Z twice: the plain gable
    win.undo()
    win.undo()
    r = prj.building(b.id).roof
    assert r.spec.kind == "gable" and abs(r.spec.rise - rise0) < 1e-9 and abs(r.spec.overhang - over0) < 1e-9
    win.set_mode("select")
    win.new_scene()


def check_roof_draw_a_hip_by_hand(win, files):
    """Roof tool, Draw: two clicks inside a house's walls, Enter, the mouse moved up 2 m and a click put a drawn roof
    on (one undo step) with four sloping faces (a hip); a click outside the walls is refused and says why."""
    from shapely.geometry import box

    from .gui import _world_to_display

    if win.is_presenting:
        win.leave_present()
    win.new_scene()
    win.set_view_count(1)
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    win._after_model_change(select=[])
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetFocalPoint(5, 3, 5)
    cam.SetPosition(-6, -22, 19)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()
    iren = win.plotter.iren.interactor
    steps = len(prj._undo)

    def px(p):
        return _world_to_display(win.plotter, np.asarray(p, float))

    win.set_mode("roof")
    win.choose_roof_kind("drawn")
    assert win.click_at(*px((3.0, 3.0, 6.0))), "the first ridge point did not start a drawing"
    assert win._roof_draw is not None and np.allclose(win._roof_draw["pts"][0], (3.0, 3.0), atol=0.05)
    win.click_at(*px((14.0, 3.0, 6.0)))
    assert len(win._roof_draw["pts"]) == 1 and "inside the walls" in win._last_hint, win._last_hint
    win.click_at(*px((7.0, 3.0, 6.0)))
    assert len(win._roof_draw["pts"]) == 2, win._roof_draw["pts"]
    assert win.finish_polygon(), "Enter did not end the points"
    assert win._roof_draw["stage"] == "lift"
    x, y = px((3.0, 3.0, 8.0))  # 2 m above the eaves over the first point
    iren.SetEventInformation(int(round(x)), int(round(y)), 0, 0, "\0", 0)
    iren.InvokeEvent("MouseMoveEvent")
    assert win._roof_draw["z"] is not None and abs(win._roof_draw["z"] - 2.0) < 0.15, win._roof_draw["z"]
    assert prj.building(b.id).roof is None, "the lift changed the project before the click"
    win.click_at(x, y)
    r = prj.building(b.id).roof
    assert r is not None and r.spec.kind == "drawn", "the click did not put the drawn roof on"
    assert len(prj._undo) == steps + 1 and win._roof_draw is None
    n = r.solid.normals()
    slopes = int(((n[:, 2] > 0.05) & (n[:, 2] < 0.999)).sum())
    assert slopes == 4, f"the drawn roof is not a hip (4 slopes): {slopes}, ridge {r.spec.ridge}"
    win.undo()
    assert prj.building(b.id).roof is None
    win.set_mode("select")
    win.new_scene()


def check_the_tool_bars_can_bounce_and_light_up(win, files):
    from .ui import motion
    from .ui.toolrail import RailButton

    _open(win, files)
    was, effect = motion.enabled(), motion.rail_effect()
    motion.set_enabled(True, remember=False)
    try:
        motion.set_rail_effect("both")
        rect = next(b for b in win.rail.buttons() if b.defaultAction() is win.tool_actions["rect"])
        win.tool_actions["rect"].trigger()  # as a click or the R key does
        assert isinstance(rect, RailButton) and motion.is_running(rect, b"hop"),             "Bounce: the Rectangle tool did not hop when picked"
        _settle(RailButton.HOP_MS + 200)
        assert rect.lift() == 0.0, "the Rectangle tool did not land after its hop"
        for rail in (win.rail, getattr(win, "tray_rail", None)):
            if rail is None or not rail.isVisible() or not rail.buttons():
                continue
            b = rail.buttons()[0]
            at = QtCore.QPoint(b.width() // 2, b.height() // 2)
            move = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(at), QtCore.QPointF(b.mapToGlobal(at)),
                                     Qt.NoButton, Qt.NoButton, Qt.NoModifier)
            QtWidgets.QApplication.sendEvent(b, move)
            assert rail.spotlight.isVisible(), f"Spotlight: no light under the mouse on {rail.objectName()}"
            QtWidgets.QApplication.sendEvent(rail, QtCore.QEvent(QtCore.QEvent.Leave))
            _settle(450)
            assert not rail.spotlight.isVisible(), f"Spotlight: the light stayed on {rail.objectName()} after leaving"
        motion.set_rail_effect("glide")
        win.tool_actions["select"].trigger()
        sel = next(b for b in win.rail.buttons() if b.defaultAction() is win.tool_actions["select"])
        assert not motion.is_running(sel, b"hop"), "Glide: the Select tool hopped"
    finally:
        motion.set_rail_effect(effect)
        motion.set_enabled(was, remember=False)
        win.set_mode("select")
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
    check_groups_and_components_work_like_sketchup,
    check_curves_and_ready_shapes,
    check_facade_from_photos,
    check_a_file_geodatabase_goes_out_and_comes_back_in,
    check_khubaib_says_hi_in_a_new_design,
    check_khubaib_wears_the_theme,
    check_festive_themes_dress_the_window,
    check_festive_themes_follow_the_calendar,
    check_festive_decorations_take_clicks_safely,
    check_the_camera_and_keys_work_like_sketchup,
    check_designs_from_the_panel,
    check_the_paint_bucket_takes_the_map_photo,
    check_design_parts_take_real_textures,
    check_sketchup_ways_from_the_tutorials,
    check_sketchup_repeats_paint_keys_and_guides,
    check_follow_me_3d_text_walk_protractor_and_rotated_rectangle,
    check_sandbox_terrain_scale_grips_and_tape_resize,
    check_lines_on_walls_push_in_and_out,
    check_drawing_stays_flat_until_pulled,
    check_the_cut_tool_draws_and_pushes_on_walls,
    check_high_contrast_is_solid_and_saved,
    check_sounds_are_off_until_switched_on,
    check_the_plan_has_hatching_and_dimensions,
    check_compare_follows_edits_and_theme,
    check_the_view_goes_light_while_the_camera_moves,
    check_every_view_smooths_its_edges_with_fxaa,
    check_the_map_opens_by_itself_under_the_design,
    check_stickers_on_a_photo_window_opens_on_the_chosen_wall,
    check_a_scene_layer_package_comes_in_at_its_place,
    check_one_export_window_writes_every_ticked_format,
    check_an_imported_model_explodes_into_parts_and_groups_again,
    check_compact_models_keep_their_textures,
    check_community_presets,
    check_graphics_quality_levels,
    check_a_model_redraw_draws_the_view_once,
    check_a_redraw_keeps_the_actors_of_unchanged_surfaces,
    check_selecting_a_building_draws_the_view_once,
    check_the_welcome_tour_shows_the_basics,
    check_roof_edge_drag_move_and_roofs_by_hand,
    check_select_a_roof_and_delete_it,
    check_roof_tool_puts_a_roof_on_and_edits_it,
    check_roof_tool_handles_drag,
    check_roof_draw_a_hip_by_hand,
    check_the_tool_bars_can_bounce_and_light_up,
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
