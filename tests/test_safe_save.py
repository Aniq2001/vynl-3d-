"""Ctrl+S to the open file, the backup, the automatic copy and the work offered after a crash (ui/safe_save.py)."""
import json

import pytest
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui import safe_save, save_as


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    return tmp_path


@pytest.fixture
def win(qapp, home):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.new_scene()
    yield w
    w._may_close = lambda *a: True
    w.close()


def _asks(monkeypatch, *paths):
    """The Save as window gives these paths one after the other; returns how often it was shown."""
    left, shown = list(paths), []

    def ask(_win):
        shown.append(1)
        return (str(left.pop(0)), ".ptsm") if left else ("", "")

    monkeypatch.setattr(save_as, "ask_path", ask)
    return shown


def test_the_second_save_goes_straight_to_the_file(win, home, monkeypatch):
    f, g = home / "house.ptsm", home / "other.ptsm"
    shown = _asks(monkeypatch, f, g)
    win.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    win._create_building(box(0, 0, 10, 6))
    win.save_project()
    assert len(shown) == 1 and not win.project.has_unsaved_changes
    win._create_building(box(20, 0, 26, 8))
    win.save_project()
    assert len(shown) == 1 and len(Project.open(f).buildings) == 2
    assert len(Project.open(home / "house.backup.ptsm").buildings) == 1
    win.save_project()  # nothing new: the backup stays the version before
    assert len(Project.open(home / "house.backup.ptsm").buildings) == 1
    win.save_project_as()
    assert len(shown) == 2 and g.exists()
    win._create_building(box(40, 0, 46, 8))
    win.save_project()  # to the new name from now on
    assert len(Project.open(g).buildings) == 3 and len(Project.open(f).buildings) == 2
    win.new_scene()
    win._create_building(box(0, 0, 5, 5))
    win.save_project()
    assert len(shown) == 3  # a new design asks for its name (this time the window was closed)
    assert win.project.has_unsaved_changes and len(Project.open(g).buildings) == 3


def test_opened_files_and_what_is_never_saved_over(win, home, monkeypatch):
    shown = _asks(monkeypatch)
    for name, straight in (("a.ptsm", True), ("a.backup.ptsm", False), ("old.vynl", False)):
        Project().save(home / name)
        win.open_project(str(home / name))
        before = len(shown)
        win.save_project()
        assert (len(shown) == before) is straight, name


def test_a_failed_save_says_so_and_stays_unsaved(win, home, monkeypatch):
    _asks(monkeypatch, home / "a.ptsm")
    win._create_building(box(0, 0, 10, 6))
    monkeypatch.setattr(Project, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(RuntimeError, match="not saved: disk full"):  # a synchronous window raises its messages
        win.save_project()
    assert win.project.has_unsaved_changes and win.project.file_path is None


def _copying(win):
    """The window with automatic copies due straight away."""
    win.start_autosave()
    a = win.autosaver
    a.timer.stop()
    a.every = a.took = 0.0
    win.synchronous = False
    return a


def _copies(home):
    return sorted(p.name.split(".", 1)[-1] for p in (home / "home" / "data" / "autosave").iterdir())


def test_the_automatic_copy(win, home, monkeypatch):
    a = _copying(win)
    assert not a.tick()  # nothing unsaved
    win.project.add_building(box(0, 0, 10, 6), 6.0)
    a.last -= 1
    assert a.tick()
    a.wait()
    a.took = 0.0
    assert _copies(home) == ["json", "lock", "ptsm"] and not a.error
    assert win.project.has_unsaved_changes  # a copy is not a save
    assert len(Project.open(a.slot.with_suffix(".ptsm")).buildings) == 1
    assert not a.tick()  # nothing new since
    win.project.add_scene({"position": [1, 2, 3]})
    assert a.tick()
    a.wait()
    assert safe_save.left_behind() == []  # a running app's copy is not offered
    _asks(monkeypatch, home / "x.ptsm")
    win.save_project()
    assert _copies(home) == ["lock"]
    win.synchronous = True


def test_a_copy_finished_after_the_save_does_not_come_back(win, home):
    a = _copying(win)
    win.project.add_building(box(0, 0, 10, 6), 6.0)
    old, go = Project.save, __import__("threading").Event()

    def slow(self, path, backup=None):
        go.wait(10)
        return old(self, path, backup)

    Project.save = slow
    try:
        assert a.write()
        a.clear()
        go.set()
        a.wait()
    finally:
        Project.save = old
        win.synchronous = True
    assert _copies(home) == ["lock"]


def test_a_copy_that_cannot_be_written_is_said_once(win, home, monkeypatch):
    a = _copying(win)
    win.project.add_building(box(0, 0, 10, 6), 6.0)
    monkeypatch.setattr(Project, "save", lambda *x, **k: (_ for _ in ()).throw(OSError("disk full")))
    assert a.write()
    a.wait()
    a.tick()
    assert "disk full" in win.statusBar().currentMessage() and _copies(home) == ["lock"]
    win.synchronous = True


def _crashed(home, n=2, path=None, slot="999-dead"):
    here = home / "home" / "data" / "autosave"
    here.mkdir(parents=True, exist_ok=True)
    prj = Project()
    prj.new_scene()
    for i in range(n):
        prj.add_building(box(20 * i, 0, 20 * i + 10, 6), 6.0)
    prj.save(here / f"{slot}.ptsm")
    (here / f"{slot}.json").write_text(json.dumps({"name": "house.ptsm", "path": path, "time": 1.7e9 + n}))


def test_work_left_by_a_crash_opens_and_saves_to_its_file(win, home, monkeypatch):
    f = home / "house.ptsm"
    Project().save(f)
    _crashed(home, 2, str(f))
    win.start_autosave()
    monkeypatch.setattr(win, "_ask_recovered", lambda r: "open")
    assert win.offer_recovered()
    assert len(win.project.buildings) == 2 and win.project.has_unsaved_changes
    assert win.top_bar.file_label.toolTip() == "house.ptsm (recovered)"
    assert _copies(home) == ["json", "lock", "ptsm"]  # still kept, as this app's own copy
    shown = _asks(monkeypatch)
    win.save_project()
    assert not shown and len(Project.open(f).buildings) == 2 and _copies(home) == ["lock"]
    assert not win.offer_recovered()


def test_not_now_keeps_it_and_delete_goes_to_the_next(win, home, monkeypatch):
    _crashed(home, 1, slot="1-a")
    _crashed(home, 2, slot="2-b")
    monkeypatch.setattr(win, "_ask_recovered", lambda r: "")
    assert not win.offer_recovered() and len(_copies(home)) == 4
    asked = []
    monkeypatch.setattr(win, "_ask_recovered", lambda r: asked.append(r.when) or "delete")
    assert not win.offer_recovered() and _copies(home) == []
    assert asked == sorted(asked, reverse=True) and len(asked) == 2  # the newest first


def test_a_damaged_entry_is_not_offered(win, home):
    here = home / "home" / "data" / "autosave"
    here.mkdir(parents=True)
    (here / "3-c.json").write_text("{")
    (here / "4-d.json").write_text("{}")  # its copy is gone
    assert safe_save.left_behind() == []


def test_closing_takes_the_copy_away(qapp, home):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    a = _copying(w)
    w.project.add_building(box(0, 0, 10, 6), 6.0)
    a.write()
    a.wait()
    w._may_close = lambda *x: False
    w.close()
    assert "json" in _copies(home)  # it stayed open
    w._may_close = lambda *x: True
    w.close()
    assert _copies(home) == []


def test_new_open_and_recent_ask_about_unsaved_work(win, home, monkeypatch):
    asked = []
    monkeypatch.setattr(win, "_may_close", lambda what="": asked.append(what) or False)
    f = home / "b.ptsm"
    Project().save(f)
    prj = win.project
    monkeypatch.setattr(win, "_ask_open_paths", lambda *a, **k: [str(f)])
    win.open_project()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", staticmethod(lambda *a: (str(home / "c.las"), "")))
    win.open_scan()
    assert win.new_model_dialog() is False
    item = QtWidgets.QListWidgetItem()
    item.setData(0x0100, str(f))
    win._open_recent(item)
    assert asked == ["b.ptsm", "c.las", "a new model", "b.ptsm"] and win.project is prj


def test_the_question_and_the_menu(win, monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda self: 0)
    r = type("R", (), {"name": "house.ptsm", "when": 1.7e9})()
    assert win._ask_recovered(r) == ""
    menu = next(a.menu() for a in win.main_menu.actions() if a.menu() and a.text() == "&File")
    acts = {a.text(): a for a in menu.actions()}
    assert acts["Save project…"].shortcut().toString() == "Ctrl+S"
    assert acts["Save as…"].shortcut().toString() == "Ctrl+Shift+S"
