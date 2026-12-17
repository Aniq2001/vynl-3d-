"""tests/conftest.py: a widget a test gave to deleteLater() is gone before the next test starts.

No event loop runs between tests, so nothing deleted it. Once another test had cleared the app's look, the next change
of look read the widget after it was freed, and the whole run ended with an access violation (2026-12-17).
"""
import shiboken6

_WAITING = []


def test_one_test_leaves_a_widget_waiting_to_be_deleted(qapp):
    from PySide6 import QtWidgets

    w = QtWidgets.QWidget()
    w.deleteLater()
    _WAITING.append(w)
    assert shiboken6.isValid(w)  # still there: only an event loop, or the shared setup, deletes it


def test_and_the_next_test_finds_it_gone(qapp):
    if not _WAITING:  # run alone: there is nothing to look at
        import pytest

        pytest.skip("needs the test above")
    assert not shiboken6.isValid(_WAITING.pop())
