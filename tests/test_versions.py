"""Earlier versions of a project file (versions.py, ui/versions_dialog.py)."""
import os
import shutil
import time

import pytest
from shapely.geometry import box

from postterra_sketchmapper import versions
from postterra_sketchmapper.project import Project


def saved(path, n, when=None):
    p = Project()
    for i in range(n):
        p.add_building(box(i * 10, 0, i * 10 + 5, 5), 3)
    p.save(path)
    if when:
        os.utime(path, (when, when))
    return p


def test_each_save_keeps_the_file_before_and_only_when_it_is_another(tmp_path):
    home, path = tmp_path / "versions", tmp_path / "house.ptsm"
    assert versions.keep(home, path) is None  # nothing there yet
    base = time.time() - 10_000
    for n in range(1, 4):
        saved(path, n, base + n * 60)
        assert versions.keep(home, path) is not None
        assert versions.keep(home, path) is None  # the same once more
    rows = versions.versions(home, path)
    assert [len(Project.open(v.file).buildings) for v in rows] == [3, 2, 1]
    assert rows[0].when > rows[1].when > rows[2].when
    saved(path, 9)  # writing the project again doesn't reach the kept ones
    assert len(Project.open(rows[0].file).buildings) == 3
    (known, newest), = versions.projects(home)
    assert known == str(path) and newest == rows[0]
    assert versions.versions(home, tmp_path / "other" / "house.ptsm") == []


def test_at_most_ten_and_a_total_size_oldest_first(tmp_path, monkeypatch):
    home, a, b = tmp_path / "v", tmp_path / "a.ptsm", tmp_path / "b.ptsm"
    base = time.time() - 100_000
    for n in range(1, 14):
        saved(a, n, base + n * 60)
        versions.keep(home, a)
    rows = versions.versions(home, a)
    assert len(rows) == 10 and len(Project.open(rows[-1].file).buildings) == 4
    saved(b, 1, base + 99_000)
    versions.keep(home, b)
    size = versions.versions(home, b)[0].size
    monkeypatch.setattr(versions, "LIMIT", size + rows[0].size + rows[1].size + 10)
    versions.tidy(home)
    assert len(versions.versions(home, b)) == 1 and versions.versions(home, a) == rows[:2]


def test_without_hard_links_it_copies_and_trouble_never_stops_a_save(tmp_path, monkeypatch):
    home, path = tmp_path / "v", tmp_path / "a.ptsm"
    saved(path, 2)

    def no(*_a, **_k):
        raise OSError("no links here")

    monkeypatch.setattr(os, "link", no)
    assert versions.keep(home, path).read_bytes() == path.read_bytes()
    saved(path, 3)
    monkeypatch.setattr(shutil, "copy2", no)
    assert versions.keep(home, path) is None and len(versions.versions(home, path)) == 1
    (tmp_path / "file").write_text("x")
    assert versions.keep(tmp_path / "file" / "v", path) is None
    (tmp_path / "odd.ptsm").write_bytes(b"not a project")
    assert versions.keep(home, tmp_path / "odd.ptsm") is None


def test_the_window_keeps_lists_and_opens_one_as_an_unsaved_copy(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui import save_as, store, versions_dialog

    monkeypatch.setattr(store, "app_data_dir", lambda: tmp_path / "data")
    win = gui.MainWindow()
    win.synchronous = True
    path = tmp_path / "house.ptsm"
    assert versions_dialog.VersionsDialog(None, win).open_btn.isEnabled() is False
    win.project.add_building(box(0, 0, 5, 5), 3)
    save_as.save_as(win, path)
    save_as.save_as(win, path)  # nothing changed: nothing to keep
    assert versions.versions(versions_dialog.folder(), path) == []
    win.project.add_building(box(10, 0, 15, 5), 3)
    win.save_project()
    dlg = versions_dialog.VersionsDialog(win.project.file_path, win)
    assert dlg.list.topLevelItemCount() == 1 and "kB" in dlg.list.topLevelItem(0).text(1)
    assert dlg.empty.isHidden() and dlg.open_btn.isEnabled()
    monkeypatch.setattr(versions_dialog.VersionsDialog, "exec", lambda self: QDialog.Accepted)
    win.run_command("versions")
    assert len(win.project.buildings) == 1 and win.project.file_path is None and win.project.has_unsaved_changes
    assert len(Project.open(path).buildings) == 2
    monkeypatch.setattr(versions, "keep", lambda *_a: (_ for _ in ()).throw(OSError("full")))
    save_as.save_as(win, path)  # over the project file, and keeping fails
    assert len(Project.open(path).buildings) == 1
    win._may_close = lambda *a: True
    win.close()
