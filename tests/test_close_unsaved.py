"""Closing with work that isn't saved asks first (gui.MainWindow._may_close); the project knows what isn't saved."""
from types import SimpleNamespace

from PySide6 import QtGui
from shapely.geometry import box

from postterra_sketchmapper import gui
from postterra_sketchmapper.project import Project


def _drawn() -> Project:
    prj = Project()
    prj.add_building(box(0, 0, 10, 8), 6.0)
    return prj


def test_a_new_project_has_nothing_unsaved():
    assert not Project().has_unsaved_changes


def test_a_change_stays_unsaved_until_the_project_is_saved(tmp_path):
    prj = _drawn()
    assert prj.has_unsaved_changes
    prj.save(tmp_path / "a.ptsm")
    assert not prj.has_unsaved_changes
    assert not Project.open(tmp_path / "a.ptsm").has_unsaved_changes


def test_undo_back_to_what_was_saved_leaves_nothing_unsaved(tmp_path):
    prj = _drawn()
    prj.save(tmp_path / "a.ptsm")
    prj.add_building(box(20, 0, 30, 8), 4.0)
    assert prj.has_unsaved_changes
    prj.undo()
    assert not prj.has_unsaved_changes
    prj.redo()
    assert prj.has_unsaved_changes


def test_undo_past_what_was_saved_is_a_change(tmp_path):
    prj = _drawn()
    prj.save(tmp_path / "a.ptsm")
    prj.undo()
    assert prj.has_unsaved_changes


def _host(tmp_path, unsaved: bool, answer: str | None = None, saves: bool = True):
    """A stand-in window: *answer* is what the person picks in the question; *saves* False is a Save as window
    that was closed without saving."""
    prj = _drawn() if unsaved else Project()
    host = SimpleNamespace(project=prj, synchronous=False, asked=0)

    def ask(opening=""):  # opening: the file a drop would open over the design
        host.asked += 1
        return answer

    def save_project():
        if saves:
            prj.save(tmp_path / "saved.ptsm")

    host._ask_before_close, host.save_project = ask, save_project
    return host


def test_closing_with_nothing_unsaved_asks_nothing(tmp_path):
    h = _host(tmp_path, unsaved=False)
    assert gui.MainWindow._may_close(h) and h.asked == 0


def test_closing_with_unsaved_work_asks_and_cancel_keeps_the_window(tmp_path):
    h = _host(tmp_path, unsaved=True, answer="cancel")
    assert not gui.MainWindow._may_close(h) and h.asked == 1


def test_close_without_saving_closes(tmp_path):
    assert gui.MainWindow._may_close(_host(tmp_path, unsaved=True, answer="close"))


def test_save_first_closes_once_the_project_is_saved(tmp_path):
    h = _host(tmp_path, unsaved=True, answer="save")
    assert gui.MainWindow._may_close(h) and not h.project.has_unsaved_changes


def test_save_first_keeps_the_window_when_nothing_was_saved(tmp_path):
    assert not gui.MainWindow._may_close(_host(tmp_path, unsaved=True, answer="save", saves=False))


def test_the_self_test_is_never_asked(tmp_path):
    h = _host(tmp_path, unsaved=True, answer="cancel")
    h.synchronous = True
    assert gui.MainWindow._may_close(h) and h.asked == 0


def test_a_refused_close_keeps_the_window_and_its_view(qapp):
    closed = []
    host = SimpleNamespace(_may_close=lambda: False, plotter=SimpleNamespace(close=lambda: closed.append(1)))
    e = QtGui.QCloseEvent()
    gui.MainWindow.closeEvent(host, e)
    assert not e.isAccepted() and not closed
