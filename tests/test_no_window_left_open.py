"""A test's main window is gone before the next test starts.

Every window left alive is restyled again on each change of look (about 1,000 widgets a window), so a full run
that kept them got slower with every test and stalled at about 90 %.
"""
import pytest
from PySide6 import QtWidgets

_opened = []


def _main_windows():
    from postterra_sketchmapper import gui

    return [w for w in QtWidgets.QApplication.allWidgets() if isinstance(w, gui.MainWindow)]


def test_a_test_opens_a_window_and_closes_it_like_the_window_tests_do(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    _opened.append(w.objectName())
    w._may_close = lambda *a: True
    w.close()  # closed, not deleted


def test_a_test_also_leaves_a_window_it_never_closed(qapp):
    from postterra_sketchmapper import gui

    gui.MainWindow()  # forgotten: the tidy-up after the test closes it too
    _opened.append("unclosed")


def test_the_next_test_finds_no_main_window_left(qapp):
    if not _opened:
        pytest.skip("runs after the two tests above")
    assert _main_windows() == []
