"""The window part MoreLooks (ui/more_looks.py) on a real main window: looks, colour by tag, sun study, keys, scripts."""
import dataclasses
import datetime as dt
import json

import numpy as np
import pytest
import trimesh
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import cad, command_scripts as cs, gui, saved_looks, soft_shading, sun_study, view_mark
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, _translation
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.solid import Solid
from postterra_sketchmapper.ui import graphics, store


Win = gui.MainWindow


@pytest.fixture
def win(qapp):
    was = graphics._current  # the quality a test sets is put back: the festive tests after it need their animation
    w = Win()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    w.calls = {name: run for word, (name, run) in w._more_runners.items() if word == name}
    yield w
    w._may_close = lambda *a: True
    w.close()
    graphics._current = was


def _model(prj, x, y, name, textured=False):
    tm = trimesh.creation.box((2.0, 3.0, 1.0))
    v = np.asarray(tm.vertices, float)
    part = MeshPart(v, np.asarray(tm.faces), color=(90, 160, 220), name="p")
    if textured:
        part.uv, part.image = v[:, :2].astype(np.float32), np.full((8, 8, 3), (40, 200, 90), np.uint8)
    m = ModelObject(id=prj._next_model_id(), name=name, parts=[part], matrix=_translation(x, y, 0.5))
    prj.models.append(m)
    return m


@pytest.fixture
def town(win):
    """A flat block, one with a courtyard, a shaped solid, one with a roof of its own, a plain and a textured model,
    and a group."""
    prj = win.project
    win.run_command("rectangle")
    win._tool_typed("0,0"), win._tool_typed("@10,8")
    prj.add_building(Polygon(box(20, 0, 34, 14).exterior, [box(24, 4, 30, 10).exterior]), 5.0)
    prj.add_building(box(0, 20, 12, 30), 4.0)
    prj.add_building(box(40, 0, 50, 8), 6.0)
    shaped = prj.buildings[2]
    prj.buildings[2] = dataclasses.replace(shaped, solid=Solid.from_prism(shaped.polygon, shaped.base_z, shaped.roof_z))
    prj.set_roof(prj.buildings[3].id, RoofSpec("gable"))
    bench, crate = _model(prj, 60, 0, "Bench"), _model(prj, 70, 0, "Crate", textured=True)
    prj.make_group([prj.buildings[0].id], [bench.id], "Corner")
    assert prj.buildings[2].solid is not None and prj.buildings[3].roof is not None and crate.id != bench.id
    win._after_model_change()
    return prj


def _actor_state(win):
    out = []
    for a in win.model_actors:
        p, m = a.GetProperty(), a.GetMapper()
        out.append((p.GetColor(), p.GetOpacity(), p.GetAmbient(), p.GetDiffuse(), p.GetSpecular(), p.GetInterpolation(),
                    None if a.GetTexture() is None else a.GetTexture().__this__, m.GetScalarVisibility(),
                    m.GetInput().GetCellData().GetScalars() is None))
    return out


# ------------------------------------------------------------------ wiring
def test_names_menus_and_keys_are_new(win, qapp):
    from postterra_sketchmapper.ui.script_parts import _menu_actions

    for key in ("view > looks > soft shading in corners", "view > looks > watermark", "view > looks > colour by tag",
                "view > looks > saved looks > night", "view > sun study", "edit > shortcut keys",
                "tools > command scripts > record what i do"):
        assert key in _menu_actions(win), key


# ------------------------------------------------------------------ soft shading
def test_soft_shading_follows_views_theme_and_quality(win, town):
    ren = win.main_view.renderer
    props, passes = ren.GetViewProps().GetNumberOfItems(), ren.GetPass()
    assert not ren.GetUseSSAO()
    graphics.set_level("balanced")
    assert win.show_soft_shading(True, 60) and ren.GetUseSSAO()
    win.set_view_count(3)
    assert all(v.renderer.GetUseSSAO() != win._is_plan(v) for v in win.order)
    win.resize(1200, 800)
    win.set_theme("dark")
    assert ren.GetUseSSAO()
    win.set_graphics_quality("low")
    assert not any(v.renderer.GetUseSSAO() for v in win.order) and win._ml_shade_want
    win.set_graphics_quality("balanced")
    assert ren.GetUseSSAO()
    win.set_view_count(1)
    win._ml_shade_act.trigger()
    assert not ren.GetUseSSAO() and not any(v.renderer.GetUseSSAO() for v in win.extra_views)
    assert ren.GetPass() is passes and win._ml_shade_tag is None
    win.set_theme("light")
    assert ren.GetViewProps().GetNumberOfItems() == props


def test_soft_shading_stays_off_at_low_and_on_bad_graphics(win, town, monkeypatch):
    win.set_graphics_quality("low")
    assert win.show_soft_shading(True) is False and not win.main_view.renderer.GetUseSSAO()
    assert "Low" in win.cmd_bar.history.toPlainText()
    win.set_graphics_quality("balanced")
    win.show_soft_shading(False)
    monkeypatch.setattr(soft_shading, "works", lambda again=False: (False, "no such thing"))
    assert win.show_soft_shading(True) is False and not win._ml_shade_act.isChecked()
    win.calls["occlusion"]("frog")
    assert "5 to 100" in win.cmd_bar.history.toPlainText()


# ------------------------------------------------------------------ watermark
def test_watermark_comes_and_goes(win, town, tmp_path):
    ren = win.main_view.renderer
    n = ren.GetViewProps().GetNumberOfItems()
    win.calls["watermark"]("Draft 1")
    assert win._ml_mark.mark["text"] == "Draft 1" and ren.GetViewProps().GetNumberOfItems() == n + 1
    win.set_view_count(2)
    win.render_model()
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"no picture")
    with pytest.raises(view_mark.MarkError):
        win.show_watermark({"kind": "picture", "path": str(bad)})
    assert win._ml_mark.mark["text"] == "Draft 1"  # the one there before stays
    win.set_view_count(1)
    win.calls["watermark"]("off")
    assert ren.GetViewProps().GetNumberOfItems() == n and win._ml_mark.mark is None


def test_watermark_box_shows_at_once_and_cancel_puts_back(win):
    from postterra_sketchmapper.ui.looks_boxes import MarkBox

    win.show_watermark("Before")
    box_ = MarkBox(win, win._ml_mark.mark)
    box_.text.setText("After")
    assert box_.show_now() and win._ml_mark.mark["text"] == "After"
    box_.reject()
    assert win._ml_mark.mark["text"] == "Before"
    box_ = MarkBox(win, None)
    assert not box_.show_now() and "Type a text" in box_.note.text()
    box_.off.click()
    assert win._ml_mark.mark is None


# ------------------------------------------------------------------ looks
def test_every_ready_look_and_back(win, town):
    start = win.look_now()
    rev = win.project._rev
    for name in saved_looks.READY:
        win.use_look(name)
        want, got = saved_looks.READY[name], win.look_now()
        assert {k: got[k] for k in want if k != "soft_shading"} == {k: want[k] for k in want if k != "soft_shading"}
    for _ in saved_looks.READY:
        assert win.look_back()
    assert win.look_now() == start and not win.look_back()
    assert win.view_style is gui.th.view_style(win.theme_name)
    assert win.project._rev >= rev


def test_blueprint_colours_the_view_and_survives_a_theme_change(win, town):
    ren = win.main_view.renderer
    plain = (ren.GetBackground(), ren.GetBackground2())
    win.use_look("Blueprint")
    blue = tuple(QtGui.QColor("#173f70").getRgbF()[:3])
    assert np.allclose(ren.GetBackground(), blue, atol=0.01)
    assert np.allclose(win.model_actors[0].GetProperty().GetColor(), QtGui.QColor("#215590").getRgbF()[:3], atol=0.01)
    win.set_view_count(2)
    win.set_theme("dark")
    assert np.allclose(ren.GetBackground(), blue, atol=0.01)
    win.set_theme("light")
    win.look_back()
    assert np.allclose(ren.GetBackground(), plain[0]) and np.allclose(ren.GetBackground2(), plain[1])


def test_own_looks_are_kept_for_the_user(win, town):
    win.set_face_style("xray")
    win.set_fog(True, start=10, end=90)
    win.save_look("Glass town")
    win.use_look("Plain white")
    win.calls["savedlook"]("glass TOWN")
    assert win.face_style == "xray" and win.fog_settings()["enabled"]
    with pytest.raises(saved_looks.LookError):
        win.save_look("Night")
    win.calls["savedlook"]("nothing like it")
    assert "no look called" in win.cmd_bar.history.toPlainText()
    book = saved_looks.LookBook(lambda: store.settings().value("looks/saved", "", type=str))
    assert list(book.own) == ["Glass town"] and book.get("Glass town")["face_style"] == "xray"
    assert "Glass town" in [a.text() for a in win._ml_saved_menu.actions()]
    from postterra_sketchmapper.ui.looks_boxes import LooksBox

    b = LooksBox(win)
    b._fill("Glass town")
    b.update_look()
    b._do(win._ml_book.rename, "Glass town", "Ice")
    b._put_colours({"edges": "#ff0000"})
    assert win._ml_colours["edges"] == "#ff0000" and win.view_style.outline == "#ff0000"
    b._put_colours({})
    assert win._ml_colours is None


def test_a_look_with_a_lost_logo_still_works(win, tmp_path):
    from PIL import Image

    logo = tmp_path / "logo.png"
    Image.new("RGBA", (40, 20), (255, 0, 0, 255)).save(logo)
    win.show_watermark({"kind": "picture", "path": str(logo)})
    win.save_look("Logo")
    win.show_watermark(None)
    logo.unlink()
    win.use_look("Logo")
    assert win._ml_mark.mark is None and "left out" in win.cmd_bar.history.toPlainText()


# ------------------------------------------------------------------ colour by tag
def test_colour_by_tag_and_exactly_back(win, town):
    prj = town
    lay = prj.add_layer("Shops", (200, 30, 40))
    prj.buildings[1].layer = lay.name
    prj.models[1].layer = lay.name
    win.use_look("Plain white"), win.look_back()
    win.set_face_style("textured")
    before = _actor_state(win)
    actors = list(win.model_actors)
    win.show_tag_colours(True)
    seen = set()
    for a, o in zip(win.model_actors, win.model_objs):
        data = a.GetMapper().GetInput().GetCellData().GetScalars()
        if data is None:
            seen.add(tuple(round(c * 255) for c in a.GetProperty().GetColor()))
        else:
            seen |= {tuple(int(c) for c in data.GetTuple(i)) for i in range(data.GetNumberOfTuples())}
    zero = tuple(prj.layer("0").color)
    assert seen == {(200, 30, 40), tuple(int(c) for c in zero)}
    prj.set_layer_color("Shops", (1, 2, 3))
    win._layers_changed()
    again = set()
    for a in win.model_actors:
        data = a.GetMapper().GetInput().GetCellData().GetScalars()
        if data is not None:
            again |= {tuple(int(c) for c in data.GetTuple(i)) for i in range(data.GetNumberOfTuples())}
        else:
            again.add(tuple(round(c * 255) for c in a.GetProperty().GetColor()))
    assert (1, 2, 3) in again and (200, 30, 40) not in again
    win.calls["colortag"]("off")
    assert _actor_state(win) == before and all(a is b for a, b in zip(win.model_actors, actors))


# ------------------------------------------------------------------ sun study
def test_sun_study_from_the_window(win, town, tmp_path):
    win.project.location.lat, win.project.location.lon, win.project.location.north = 1.55, 110.35, 25.0
    place = win._ml_place()
    assert place["lat"] == pytest.approx(1.55, abs=0.01) and place["lon"] == pytest.approx(110.35, abs=0.01)
    assert place["north"] == pytest.approx(25.0, abs=0.1)
    from postterra_sketchmapper.ui.sun_study_part import PageBox, StudyBox

    b = StudyBox(win, place)
    assert b.zone.value() == 8.0
    study, above, size = b.wanted()
    assert [d[1] for d in study.days] == ["June solstice", "December solstice"] and len(study.hours) == 6
    for s in b.seasons.values():
        s.setChecked(False)
    assert not b.make.isEnabled() and "day" in b.note.text()
    study.hours = [9.0, 12.0]
    for above in (True, False):
        page = win.make_sun_study(study, above, (240, 160))
        assert page.width > 480 and page.height > 320
    for name in ("a.png", "a.pdf"):
        assert PageBox(win, page).save(tmp_path / name).stat().st_size > 1000


def test_sun_study_in_steps_and_cancel(win, town):
    win.synchronous = False
    study = sun_study.Study(1.55, 110.35, 8, 0, [(dt.date(2026, 6, 21), "")], [9.0, 12.0, 15.0]).check()
    pages = []
    win.make_sun_study(study, True, (160, 120), pages.append)
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(60000, loop.quit)
    win._ml_study.finished.connect(loop.quit)
    loop.exec()
    assert len(pages) == 1 and win._ml_study is None
    win.make_sun_study(study, True, (160, 120), pages.append)
    win._ml_study.progress.connect(lambda n: win._ml_study and win._ml_study.stop())
    win._ml_study.stopped.connect(loop.quit)
    loop.exec()
    assert len(pages) == 1 and win._ml_study is None
    win.synchronous = True


def test_sun_study_of_nothing(win):
    win.sun_study()
    assert "nothing to cast a shadow" in win.cmd_bar.history.toPlainText()


# ------------------------------------------------------------------ keys
def _act(win, key):
    from postterra_sketchmapper.ui.script_parts import _menu_actions

    return _menu_actions(win)[key][0]


def _box(win, cid):
    from postterra_sketchmapper.ui.keys_part import KeysBox

    b = KeysBox(win)
    b.tree.setCurrentItem(b.rows[cid])
    return b


def test_keys_are_changed_kept_and_put_back(win, qapp):
    tip = _act(win, "tools > push/pull").toolTip()
    b = _box(win, "view > looks > colour by tag")
    assert b.give("shift+k") and "now runs" in b.note.text()
    win._ml_keep_keys(b.book)
    assert _act(win, "view > looks > colour by tag").shortcut().toString() == "Shift+K"
    b = _box(win, "tools > push/pull")
    assert b.give("M", ask=False)  # Move loses it
    win._ml_keep_keys(b.book)
    assert _act(win, "tools > move").shortcuts() == [] and "(M)" in _act(win, "tools > push/pull").toolTip()
    assert "M" not in _box(win, "tools > move").book.clashes()
    other = Win()  # the next start
    assert _act(other, "tools > push/pull").shortcut().toString() == "M"
    other._may_close = lambda *a: True
    other.close()
    b = _box(win, "tools > push/pull")
    b.reset_all()
    win._ml_keep_keys(b.book)
    assert _act(win, "tools > push/pull").shortcut().toString() == "P"
    assert _act(win, "tools > move").shortcut().toString() == "M" and _act(win, "tools > push/pull").toolTip() == tip


def test_keys_that_cannot_be_given(win, monkeypatch):
    b = _box(win, "view > looks > colour by tag")
    for key, why in (("5", "typed value"), ("Esc", "stops"), ("", "press a key"), ("Frog", "not a key"),
                     ("Ctrl+Alt+Shift+D", "itself"), ("Space", "Select")):
        assert not b.give(key) and why in b.note.text(), (key, b.note.text())
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a: asked.append(a[2]) or QtWidgets.QMessageBox.No)
    assert not b.give("P") and "Push/Pull" in asked[0] and b.book.keys("tools > push/pull") == ["P"]
    b.edit.setKeySequence(QtGui.QKeySequence("P"))
    assert "works for neither" in b.note.text()
    b.find.setText("zoom extents")
    assert not b.rows["view > camera > zoom extents"].isHidden() and b.rows["tools > move"].isHidden()


def test_a_single_letter_does_not_fire_while_typing(win, qapp):
    b = _box(win, "view > looks > colour by tag")
    assert b.give("N")
    win._ml_keep_keys(b.book)
    act, hits = _act(win, "view > looks > colour by tag"), []
    act.triggered.connect(lambda *_: hits.append(1))
    win.show()
    qapp.setActiveWindow(win)
    win.activateWindow()
    qapp.processEvents()
    win.cmd_bar.edit.setFocus()
    qapp.processEvents()
    QTest.keyClick(win.cmd_bar.edit, Qt.Key_N)
    assert win.cmd_bar.edit.text().startswith("n") and not hits
    win.cmd_bar.edit.clear()
    win.cmd_bar.edit.clearFocus()
    win.setFocus()
    QTest.keyClick(win, Qt.Key_N)
    qapp.processEvents()
    assert hits == [1]


def test_keys_from_files(win, tmp_path):
    f = tmp_path / "Preferences.dat"
    f.write_text(json.dumps({"Shortcuts": [
        {"command": "Draw/Line", "shortcut": "Shift+F5"}, {"command": "Tools/Tape Measure", "shortcut": "W"},
        {"command": "Camera/Zoom Extents", "shortcut": "Shift+Z"}, {"command": "File/Trimble Connect", "shortcut": "Y"},
        {"command": "Tools/Move", "shortcut": "5"}]}), encoding="utf-8")
    b = _box(win, "tools > move")
    good, bad = b.import_file(f)
    assert {c for _n, _k, c in good} == {"tools > line", "tools > measure", "view > camera > zoom extents"}
    assert [n for n, _k, _w in bad] == ["File/Trimble Connect", "Tools/Move"]
    assert b.book.keys("tools > measure") == ["W"] and not b.book.clashes()
    out = tmp_path / "mine.json"
    b.export_file(out)
    b2 = _box(win, "tools > move")
    b2.import_file(out)
    assert {c: b2.book.keys(c) for c in b2.book.commands} == {c: b.book.keys(c) for c in b.book.commands}
    junk = tmp_path / "junk.dat"
    junk.write_bytes(bytes(range(256)) * 4)
    assert b.import_file(junk) is None and "No shortcut keys" in b.note.text()


# ------------------------------------------------------------------ scripts
SCRIPT = """# a street
set: new height = 5
rectangle ; 0,0 ; @10,8
height ; 9.5
copy ; 0,0 ; @15,0 ; @0,20
polygon ; 40,0 ; @10,0 ; @0,10
circle 60,0 4
pick new building 1
move ; 0,0 ; @1,1
rotate ; 0,0 ; 90
menu: View > Dimensions = off
pick all
array ; r ; 1 ; 2 ; 100
pick none
"""


def test_a_script_is_played_as_one_undo_step(win):
    prj = win.project
    steps = len(prj._undo)
    player = win.play_script(SCRIPT)
    assert player.done == 13 and len(prj.buildings) == 10 and len(prj._undo) == steps + 1
    first = prj.buildings[0]
    assert first.height == pytest.approx(9.5) and first.polygon.bounds == pytest.approx((-9, 1, -1, 11))
    assert not win.synchronous or win.click_mode == "select"
    win.undo()
    assert prj.buildings == [] and prj.can_redo
    win.redo()
    assert len(prj.buildings) == 10


@pytest.mark.parametrize("line, why", [
    ("move ; 0,0 ; @5,0", "selected"), ("erase", "selected"), ("rectangle ; 0,0", "opposite corner"),
    ("rectangle ; 10,0 ; 5,5 ; 6,6", "finished before"), ("rectangle ; 0,0 ; 5,5", "cannot overlap"), ("rectangle ; frog ; 1,1", "Can't read"),
    ("polygon ; 0,0", "three"), ("frobnicate 1", "no command"), ("pick building 99", "no building 99"),
    ("pick new building 2", "so far"), ("menu: View > Nothing", "no such menu"), ("set: colour = red", "no setting"),
    ("set: new height = -1", "from 0 to 500"), ("save", "tick"), ("menu: File > Quit", "cannot be used"),
    ("menu: File > Save project", "tick"), ("menu: View > Theme studio", "box"), ("mykeys", "cannot be used"),
    ("menu: Edit > Group = on", "no such menu"), ("sunstudy", "box"), ("export", "tick"),
    ("menu: Extensions > Developer > Python Console", "cannot be used")])
def test_a_script_stops_at_the_first_line_that_does_not_work(win, line, why):
    with pytest.raises(cs.ScriptError) as e:
        win.play_script("set: new height = 4\nrectangle ; 0,0 ; @4,4\npick none\n" + line + "\nrectangle ; 50,0 ; @4,4\n")
    assert e.value.line == 4 and why.lower() in e.value.told().lower(), e.value.told()
    assert len(win.project.buildings) == (e.value.line == 4 and bool(win.project.can_undo)) and win._cmd is None and not win._draw_pts
    if win.project.buildings:
        win.undo()
        assert not win.project.buildings


def test_a_script_that_changes_nothing_leaves_no_undo_step(win, town):
    prj, steps, rev = win.project, len(win.project._undo), win.project._rev
    win.undo()
    redo, rev = len(prj._redo), prj._rev
    win.play_script("pick all\northo\northo\nmenu: View > Dimensions = on")
    assert len(prj._undo) == steps - 1 and len(prj._redo) == redo and prj._rev == rev


def test_what_is_recorded_plays_back_the_same(win, qapp):
    prj = win.project
    win.calls["recordscript"]("on")
    win.new_h.setValue(7.0)
    win.run_command("rectangle")
    win._tool_typed("2,3"), win._tool_typed("@10,8")
    win.set_mode("poly")
    for p in ((20, 0), (30, 0), (33.3333, 12)):
        win._poly_xy(np.array(p, float))
    win.finish_polygon()
    win.set_mode("circle")
    win._circle_xy((50, 5)), win._circle_xy((54, 5))
    bids = [b.id for b in prj.buildings]
    win._set_selection({bids[0]}, set())
    win._cmd_submit("copy")
    win._cmd_submit("0,0"), win._cmd_submit("@0,30"), win._cmd_submit("@0,60"), win._cmd_submit("")
    win._set_selection({bids[1]}, set())
    qapp.processEvents()
    win._ml_recorder.look()
    _act(win, "edit > select all").trigger()
    qapp.processEvents()
    win._cmd_submit("mirror")
    win._cmd_submit("0,-5"), win._cmd_submit("10,-5"), win._cmd_submit("yes")
    b = prj.building(bids[1])
    prj.checkpoint()
    prj.buildings[prj.buildings.index(b)] = dataclasses.replace(b, roof_z=b.base_z + 12.0)
    win._after_model_change()
    text = win.record_script(False)
    assert "run_command" not in win.__dict__ and "#  here" not in text and "with the mouse" not in text, text
    assert "set: new height = 7" in text and "rectangle ; 2,3 ; @10,8" in text and "circle ; 50,5 ; 4" in text
    assert "pick new building 1" in text and "height ; 12" in text and "menu: Edit > Select All" in text
    want = sorted((round(x.polygon.area, 2), round(x.height, 3), *np.round(x.polygon.bounds, 2)) for x in prj.buildings)
    while prj.can_undo:
        win.undo()
    win.new_h.setValue(3.0)
    win.play_script(text)
    got = sorted((round(x.polygon.area, 2), round(x.height, 3), *np.round(x.polygon.bounds, 2)) for x in prj.buildings)
    assert len(got) == len(want) and np.allclose(got, want, atol=0.02), text


def test_mouse_work_and_boxes_leave_a_remark(win, town, qapp, monkeypatch):
    win.record_script(True)
    with pytest.raises(cs.ScriptError):
        win.play_script("pick all")
    win.project.checkpoint()
    win.project.buildings.pop()
    win._after_model_change()
    win._cmd_submit("undo")
    monkeypatch.setattr(win, "make_group_dialog", lambda *a, **k: None)
    win._set_selection({town.buildings[0].id}, set())
    win._ml_recorder.look()
    qapp.processEvents()
    _act(win, "edit > make group").trigger()
    text = win.record_script(False)
    assert "with the mouse" in text and "\nundo\n" in text and "# menu: Edit > Make Group" in text, text


def test_the_script_box(win, tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("rectangle ; 0,0 ; @4,4\npick building 77\n", encoding="utf-8")
    win.calls["script"](f'"{f}"')
    b = win._ml_script_box
    b.play()
    assert b.note.text().startswith("Line 2:") and b.body.textCursor().selectedText() == "pick building 77"
    b.put("rectangle ; 10,0 ; @4,4")
    b.play()
    assert "Done: 1" in b.note.text() and len(win.project.buildings) == 2
    b.save_file(tmp_path / "out.txt")
    assert cs.read_script_file(tmp_path / "out.txt") == "rectangle ; 10,0 ; @4,4"
    b.close()


def test_on_the_command_line_they_take_their_text(win, town):
    win.set_graphics_quality("balanced")
    win.record_script(True)
    assert win.run_command("ao 40") and win._ml_shade_strength == 40 and win._ml_shade.active
    assert win.run_command("colourtag on") and win._ml_by_tag
    assert win.run_command("looks Sketch paper") and win.face_style == "hidden"
    text = win.record_script(False)
    assert "occlusion ; 40" in text and "savedlook ; Sketch paper" in text, text
    win.look_back(), win.run_command("occlusion off"), win.run_command("colortag off")
    win.play_script(text)
    assert win._ml_by_tag and win.face_style == "hidden"
    with pytest.raises(cs.ScriptError):
        win.play_script("recordscript")
    win.record_script(True)  # the other new commands can be recorded and played too
    win._set_selection({win.project.buildings[0].id}, set())
    assert win.run_command("CHAMFER 0.5")
    win.record_script(False)
    with pytest.raises(cs.ScriptError):  # it writes a file: only with the box ticked
        win.play_script("webpage ; out.html")
