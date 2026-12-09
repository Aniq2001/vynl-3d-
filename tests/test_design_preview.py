"""The Designs panel's Scale and the preview card beside it (user: "make new small window for user preview the
design when edit the scaling. and i need the can edit the scaling"): designs.scaled / scale_range, models placed at
a scale (their copy scaled, one component), doors / windows / ready buildings with their sizes multiplied, the
panel's Scale row, sizes that still count for the design being placed while another kind is shown, and the card:
what it draws, that it follows the panel, its mouse, and that it closes with the panel."""
import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project


def _model_size(prj, group):
    lo, hi = prj.model(group.models[0]).bounds()
    return np.asarray(hi) - np.asarray(lo)


# --------------------------------------------------------------------------- the scale itself
def test_a_model_scales_freely_and_keeps_its_sizes():
    assert ds.scale_range("stairs_straight") == ds.SCALE_MODEL
    v, s = ds.scaled("stairs_straight", {"width": 1.5}, 1.5)
    assert s == 1.5 and v == ds.design("stairs_straight").values({"width": 1.5})  # the copy is scaled, not its sizes
    assert ds.scaled("stairs_straight", None, 9.0)[1] == ds.SCALE_MODEL[1]  # kept inside its range
    assert ds.scaled("balcony_glass", None, 0.5)[1] == 0.5


def test_a_door_or_building_has_its_sizes_multiplied_inside_their_ranges():
    d = ds.design("door_panel")
    lo, hi = ds.scale_range("door_panel")
    assert lo < 1.0 < hi
    v, s = ds.scaled("door_panel", None, hi)
    assert s == 1.0 and v["depth"] == d.values()["depth"]  # how far it is pushed in stays
    for p in d.params:
        assert p.lo <= v[p.key] <= p.hi
    assert v["width"] == pytest.approx(d.values()["width"] * hi, abs=1e-3)
    assert v["height"] == pytest.approx(d.values()["height"] * hi, abs=1e-3)  # in proportion: nothing clamped
    wide = ds.scale_range("door_panel", {"width": d.params[0].hi})
    assert wide[1] == 1.0  # already as wide as it goes: it can only get smaller
    house = ds.design("house_gable")
    v, _ = ds.scaled("house_gable", None, 1.5)
    assert v["width"] == pytest.approx(15.0) and v["height"] == pytest.approx(4.8) and v["pitch"] == 30  # not degrees
    assert ds.scale_range("roof_gable") == (1.0, 1.0) and ds.scaled("roof_gable", None, 2.0) == (
        ds.design("roof_gable").values(), 1.0)
    assert ds.scale_range("wall_stone") == (1.0, 1.0)  # a wall design covers the building it is put on
    lo, hi = ds.scale_range("house_gable")
    for p in house.params:
        if p.unit == "m":
            assert p.lo <= house.values()[p.key] * lo + 1e-9 and house.values()[p.key] * hi <= p.hi + 1e-9


def test_a_model_placed_at_150_percent_is_one_bigger_copy_of_the_same_component():
    prj = Project()
    prj.new_scene()
    g1, _ = ds.place_model(prj, "stairs_straight", (0.0, 0.0, 0.0))
    g2, _ = ds.place_model(prj, "stairs_straight", (10.0, 0.0, 0.0), scale=1.5)
    assert np.allclose(_model_size(prj, g2), _model_size(prj, g1) * 1.5)
    assert len([cd for cd in prj.definitions if cd.attributes.get("design") == "stairs_straight"]) == 1
    lo, _hi = prj.model(g2.models[0]).bounds()
    assert lo[2] == pytest.approx(0.0)  # still standing on the ground
    assert prj.undo() and len(prj.groups) == 1  # one undo step
    with pytest.raises(ValueError):
        ds.place_model(prj, "stairs_straight", (0.0, 0.0, 0.0), scale=0.0)


def test_a_balcony_hangs_at_its_scale_and_must_fit_the_wall_at_that_size():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 8, 6), 9.0)
    front = (0.0, -1.0, 0.0)
    g1, _ = ds.place_on_wall(prj, "balcony_glass", b.id, (4.0, 0.0, 4.0), front)
    g2, _ = ds.place_on_wall(prj, "balcony_glass", b.id, (4.0, 0.0, 7.0), front, scale=2.0)
    assert np.allclose(_model_size(prj, g2), _model_size(prj, g1) * 2.0)
    assert np.asarray(g2.matrix)[1, 3] == pytest.approx(0.0, abs=1e-6)  # on the wall's face, not off it
    with pytest.raises(ValueError, match="no room"):  # 3 m at 400 % = 12 m: wider than the 8 m wall
        ds.facade_place(prj, "balcony_glass", b.id, (4.0, 0.0, 4.0), front, scale=4.0)


def test_a_scaled_door_cuts_a_bigger_opening():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12, 8), 6.0)
    v, s = ds.scaled("door_panel", None, 1.3)
    _b, g, _m = ds.place_in_wall(prj, "door_panel", b.id, (6.0, 0.0, 1.0), (0.0, -1.0, 0.0), v)
    cd = prj.definition(g.definition)
    assert ds.values_from(cd.attributes["values"])["width"] == pytest.approx(v["width"])
    assert v["width"] > ds.design("door_panel").values()["width"]


# --------------------------------------------------------------------------- what the card draws
@pytest.mark.parametrize("key", [d.key for d in ds.DESIGNS])
def test_every_design_has_something_to_draw(key):
    from postterra_sketchmapper.ui.design_preview import grid_lines, scene_parts, size_caption

    parts, grid = scene_parts(key, None, 1.0, textured=True, figure=False)
    assert parts and all(len(p.faces) and np.isfinite(np.asarray(p.vertices)).all() for p in parts), key
    assert all(p.uv is not None for p in parts if p.image is not None)
    lines = grid_lines(grid)
    assert lines is None or (lines.ndim == 3 and lines.shape[1:] == (2, 3))
    assert size_caption(key)


def test_the_scene_grows_with_the_scale_and_khubaib_does_not():
    from postterra_sketchmapper.ui.design_preview import scene_parts

    def sizes(scale):
        parts, _grid = scene_parts("stairs_straight", None, scale, textured=False)
        him = [p for p in parts if p.name == "Khubaib"]
        rest = np.vstack([p.vertices for p in parts if p.name != "Khubaib"])
        return np.ptp(rest, axis=0), (np.ptp(him[0].vertices, axis=0) if him else None)

    one, him1 = sizes(1.0)
    two, him2 = sizes(2.0)
    assert np.allclose(two, one * 2.0)
    if him1 is not None:  # (when his picture can be had) he stays 1.77 m beside it
        assert np.allclose(him1, him2) and him1[2] == pytest.approx(1.77, abs=0.02)


def test_the_size_caption_says_what_goes_in():
    from postterra_sketchmapper.ui.design_preview import size_caption

    # width, climb, riser (3 m / 18 steps), tread at 150 %; rail sizes are left out
    assert size_caption("stairs_straight", None, 1.5).startswith("1.8 × 4.5 × 0.25 × 0.42 m")
    assert "150 %" in size_caption("stairs_straight", None, 1.5)
    assert "%" not in size_caption("stairs_straight")
    assert size_caption("door_panel", {"width": 1.0, "height": 2.2}, 1.2).startswith("1.2 × 2.64")
    assert "30° pitch" in size_caption("roof_gable")


def test_parts_are_merged_by_picture_and_colour():
    from postterra_sketchmapper.ui.design_preview import merged, scene_parts

    parts, _grid = scene_parts("apartment", None, 1.0, textured=True, figure=False)
    joined = merged(parts)
    assert len(joined) < len(parts) / 4
    assert sum(len(p.faces) for p in joined) == sum(len(p.faces) for p in parts)
    for p in joined:
        assert int(np.asarray(p.faces).max()) < len(p.vertices)
        assert p.uv is None or len(p.uv) == len(p.vertices)


# --------------------------------------------------------------------------- the panel's Scale row
def test_the_scale_row(qapp):
    from postterra_sketchmapper.ui.designs_panel import DesignsPanel

    panel = DesignsPanel()
    changed = []
    panel.sizes_changed.connect(lambda: changed.append(panel.scale()))
    panel.pick("stairs_straight")
    assert panel.scale() == 1.0 and (panel.scale_box.minimum(), panel.scale_box.maximum()) == (10, 400)
    panel.scale_slider.setValue(150)
    assert panel.scale() == 1.5 and panel.scale_box.value() == 150 and changed[-1] == 1.5
    panel.scale_box.setValue(80)
    assert panel.scale_slider.value() == 80
    panel.scale_reset.click()
    assert panel.scale() == 1.0
    panel.set_scale(1.25)
    panel.pick("roof_hip")
    assert panel.scale_box is None and panel.scale() == 1.0  # a roof follows its building
    panel.pick("stairs_straight")
    assert panel.scale() == 1.25  # kept for each design
    panel.pick("door_panel")
    lo, hi = ds.scale_range("door_panel")
    assert (panel.scale_box.minimum(), panel.scale_box.maximum()) == (round(lo * 100), round(hi * 100))
    panel.scale_box.setValue(panel.scale_box.maximum())
    panel.boxes["width"].setValue(1.8)  # wider: it can grow less, and a scale past the new limit is pulled in
    lo, hi = ds.scale_range("door_panel", panel.values())
    assert panel.scale_box.maximum() == round(hi * 100) and panel.scale() == pytest.approx(round(hi * 100) / 100)
    assert panel.scale_slider.maximum() == panel.scale_box.maximum()
    panel.deleteLater()


def test_the_step_height_row(qapp):
    """User: "add the scaling for stairs steps which mean height of steps on stair": a % of the design's own riser;
    the climb stays and the number of steps follows (whole steps)."""
    from PySide6.QtWidgets import QAbstractSlider

    from postterra_sketchmapper.ui.designs_panel import DesignsPanel

    panel = DesignsPanel()
    panel.pick("stairs_straight")
    riser, steps, climb = (panel.boxes[k] for k in ("riser", "steps", "height"))
    base = ds.design("stairs_straight").values()["riser"]
    assert panel.step_base() == pytest.approx(base) and panel.step_box.value() == 100
    assert (panel.step_box.minimum(), panel.step_box.maximum()) == (60, 150)  # the riser's own 0.1 .. 0.25 m
    assert panel.form.labelForField(panel.step_box.parentWidget()).text() == "Step height"
    seen = []
    panel.sizes_changed.connect(lambda: seen.append(panel.values()["riser"]))
    panel.step_box.setValue(150)
    assert steps.value() == 12 and riser.value() == pytest.approx(0.25) and climb.value() == 3.0
    assert seen and seen[-1] == pytest.approx(0.25)  # the preview, the ghost and the placing follow
    panel.step_slider.triggerAction(QAbstractSlider.SliderSingleStepSub)  # a key: one whole step lower
    assert steps.value() == 13 and panel.step_slider.value() == panel.step_box.value() == 139  # 0.231 m
    panel.step_slider.setSliderDown(True)  # a drag: the slider stays under the mouse, the box says what it comes to
    panel.step_slider.setValue(121)
    assert panel.step_slider.value() == 121 and panel.step_box.value() == 120 and steps.value() == 15
    panel.step_slider.setSliderDown(False)
    panel._sync_step_row()
    assert panel.step_slider.value() == 120
    panel.step_reset.click()
    assert steps.value() == 18 and panel.step_box.value() == 100
    climb.setValue(4.0)  # the climb typed: the riser stays, so the row does too
    assert steps.value() == 24 and panel.step_box.value() == 100
    riser.setValue(0.2)  # the riser typed: the row follows it
    assert panel.step_box.value() == 120 and steps.value() == 20
    panel.pick("door_panel")
    assert panel.step_box is None
    panel.pick("ladder")
    assert panel.form.labelForField(panel.step_box.parentWidget()).text() == "Rung spacing"
    panel.pick("stairs_straight")  # kept for the design
    assert panel.step_box.value() == 120 and panel.values_for("stairs_straight")["steps"] == 20
    for d in ds.DESIGNS:
        if d.key in ds.LINKED and {"riser", "steps"} <= {p.key for p in d.params} and d.key != "stairs_straight":
            panel.pick(d.key)
            assert panel.step_box is not None and panel.step_box.value() == 100, d.key
    panel.deleteLater()


def test_the_size_fields_take_the_wheel_only_once_clicked(qapp):
    from postterra_sketchmapper.ui.designs_panel import DesignsPanel

    panel = DesignsPanel()
    panel.resize(320, 900)
    panel.show()
    panel.pick("stairs_straight")
    box = panel.boxes["width"]
    before = box.value()

    def wheel(w):
        pos = QtCore.QPointF(w.width() / 2, w.height() / 2)
        e = QtGui.QWheelEvent(pos, w.mapToGlobal(pos), QtCore.QPoint(0, 0), QtCore.QPoint(0, 120), Qt.NoButton,
                              Qt.NoModifier, Qt.NoScrollPhase, False)
        QtWidgets.QApplication.sendEvent(w, e)
        return e

    e = wheel(box)
    assert box.value() == before and not e.isAccepted()  # it goes on to the panel, which scrolls
    assert wheel(panel.scale_slider) is not None and panel.scale() == 1.0
    assert box.focusPolicy() == Qt.StrongFocus
    panel.close()
    panel.deleteLater()


def test_sizes_set_for_a_design_count_while_another_is_on_show(qapp):
    from postterra_sketchmapper.ui.designs_panel import DesignsPanel

    panel = DesignsPanel()
    panel.pick("stairs_straight")
    panel.boxes["width"].setValue(2.0)
    panel.turn.setValue(90)
    panel.set_scale(1.5)
    panel.show_kind("Doors")  # the panel moves on; the stairs are still the ones being placed
    assert panel.key != "stairs_straight"
    assert panel.values_for("stairs_straight")["width"] == 2.0
    assert panel.turn_for("stairs_straight") == 90 and panel.scale_for("stairs_straight") == 1.5
    assert panel.values_for("car") == ds.design("car").values() and panel.scale_for("car") == 1.0
    panel.deleteLater()


# --------------------------------------------------------------------------- in the window
@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(2200, 1100)  # room for the card between the cards (offscreen fonts make the tray wide)
    w.show()
    _settle()
    yield w
    card = getattr(w, "_design_preview", None)
    if card is not None:
        card.release()
    w._may_close = lambda: True
    w.close()


def _settle(n=6):
    for _ in range(n):
        QtWidgets.QApplication.processEvents()


def _open(win, key="stairs_straight"):
    win.open_panel("designs")
    _settle()
    win.designs_panel.pick(key)
    _settle()
    return win._design_preview


def test_picking_a_design_opens_the_card_beside_the_panel(win):
    card = _open(win)
    dock = win.tray_dock
    assert not card.isHidden() and card.parentWidget() is dock.parentWidget()
    g, d = card.geometry(), dock.geometry()
    assert g.right() < d.left() and g.top() == d.top()  # just left of the Designs card, at its top
    free = win.free_view_rect()
    assert g.left() >= free.left()
    assert card.title.text() == "Preview · Straight stairs"
    assert card.caption.text().startswith("1.2 × 3 × 0.167 × 0.28 m")  # riser = 3 m / 18 steps
    if not card.renderer.failed:
        img = card.image
        assert img is not None and not img.isNull()
        assert img.pixelColor(2, 2).alpha() == 0  # clear round the design: the glass shows through
        alpha = np.array([[img.pixelColor(x, y).alpha() for x in range(0, img.width(), 6)]
                          for y in range(0, img.height(), 6)])
        assert (alpha > 0).mean() > 0.05  # the stairs are drawn


def test_the_card_follows_the_sizes_scale_and_design(win):
    card = _open(win)
    panel = win.designs_panel
    before = card.renderer.renders
    panel.scale_slider.setValue(150)
    card._build_timer.timeout.emit()  # (the pause after the changes)
    assert "150 %" in card.caption.text() and card.caption.text().startswith("1.8 × 4.5")
    assert card.renderer.renders > before or card.renderer.failed
    panel.boxes["width"].setValue(2.0)
    card._build()
    assert card.caption.text().startswith("3 × 4.5")
    panel.show_kind("Doors")  # another kind: the card shows its first design
    _settle()
    assert card.title.text() == "Preview · " + ds.design(panel.key).name and not card.isHidden()
    panel.show_kind("Community")
    _settle()
    assert card.isHidden()  # nothing of the library to show
    panel.show_kind("Stairs")
    _settle()
    assert not card.isHidden()
    panel.real.setChecked(False)
    assert card._spec[3] is False  # the look follows Real textures


def test_the_card_closes_with_the_panel_and_its_own_close(win):
    card = _open(win)
    win.open_panel("materials")  # another tray panel
    _settle()
    assert card.isHidden()
    win.open_panel("designs")
    _settle()
    assert card.isHidden()  # back only when a design is picked again
    win.designs_panel.pick("bench")
    _settle()
    assert not card.isHidden() and card.title.text().endswith("Bench")
    card.close_btn.click()
    _settle()
    assert card.isHidden() and not win._design_preview_wanted
    win.designs_panel.boxes[next(iter(win.designs_panel.boxes))].setValue(1.0)
    _settle()
    assert card.isHidden()  # a size change does not bring it back
    win.designs_panel.pick("bench")
    _settle()
    assert not card.isHidden()
    win.tray_dock.hide()  # the panel's own ×
    _settle()
    assert card.isHidden() and not win._design_preview_wanted


def test_present_hides_the_card_for_a_while(win):
    card = _open(win)
    win.enter_present()
    _settle()
    assert card.isHidden()
    win.leave_present()
    _settle()
    assert not card.isHidden()


def test_the_card_turns_and_zooms_with_the_mouse(win):
    from postterra_sketchmapper.ui.design_preview import FRONT

    card = _open(win)
    pic = card.picture
    mid = QtCore.QPoint(pic.width() // 2, pic.height() // 2)
    from PySide6.QtTest import QTest

    card.draw()
    first = card.image.copy()
    QTest.mousePress(pic, Qt.LeftButton, Qt.NoModifier, mid)
    QTest.mouseMove(pic, mid + QtCore.QPoint(40, 20))
    QTest.mouseRelease(pic, Qt.LeftButton, Qt.NoModifier, mid + QtCore.QPoint(40, 20))
    assert card.az != FRONT[0] and card.el != FRONT[1]
    card.draw()
    if not card.renderer.failed:
        assert card.image != first  # seen from another way round
    e = QtGui.QWheelEvent(QtCore.QPointF(mid), QtCore.QPointF(pic.mapToGlobal(mid)), QtCore.QPoint(0, 0),
                          QtCore.QPoint(0, 240), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    QtWidgets.QApplication.sendEvent(pic, e)
    assert card.zoom > 1.0 and e.isAccepted()  # the 3D view under it does not zoom
    QTest.mouseDClick(pic, Qt.LeftButton, Qt.NoModifier, mid)
    assert (card.az, card.el, card.zoom) == (*FRONT, 1.0)


def test_placing_follows_the_scale_and_the_sizes_set_for_it(win):
    card = _open(win)
    panel = win.designs_panel
    assert win.click_mode == "design" and win._design_key == "stairs_straight"
    panel.boxes["width"].setValue(2.0)
    panel.turn.setValue(30)
    panel.set_scale(1.5)
    panel.show_kind("Doors")  # the panel shows doors now: the stairs keep their sizes, turn and scale
    assert win._design_values()["width"] == 2.0 and win._design_turn() == 30 and win._design_scale() == 1.5
    win._design_hint()
    assert "3 m × 4.5 m" in win._last_hint and "at 150 %" in win._last_hint and "turned 30°" in win._last_hint
    ok = win.place_design("stairs_straight", position=(0.0, 0.0, 0.0), values=win._design_values(),
                          turn_deg=win._design_turn(), scale=win._design_scale())
    assert ok
    g = win.project.groups[-1]
    size = _model_size(win.project, g)
    plain = Project()
    plain.new_scene()
    g0, _ = ds.place_model(plain, "stairs_straight", (0, 0, 0), {"width": 2.0}, 30)
    assert np.allclose(size, _model_size(plain, g0) * 1.5, atol=1e-6)
    assert card is not None


def test_a_design_started_elsewhere_shows_its_sizes_in_the_panel(win):
    win.open_panel("designs")
    _settle()
    panel = win.designs_panel
    panel.pick("stairs_straight")
    assert win.start_design("bench")  # as the 3D Warehouse's Designs page does
    assert panel.key == "bench" and win._design_values() == ds.design("bench").values()


def test_a_typed_percent_is_taken_on_enter(win):
    """Typing a Scale or Step height and pressing Enter: the window's Enter shortcut dropped the typed %."""
    from PySide6.QtTest import QTest

    win.open_panel("designs")
    _settle()
    panel = win.designs_panel
    panel.pick("stairs_straight")
    _settle()
    for box, typed, want in ((panel.scale_box, "130", 130), (panel.step_box, "130", 128)):  # (14 whole steps)
        win.activateWindow()
        box.setFocus()
        box.selectAll()
        QTest.keyClicks(box, typed)
        QTest.keyClick(box, Qt.Key_Return)
        _settle()
        assert box.value() == want
    assert win._design_scale() == 1.3 and win._design_values()["steps"] == 14
