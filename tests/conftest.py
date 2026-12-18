"""Shared test setup: widgets are created off-screen, and the app never writes to the real profile."""
import sys

from postterra_sketchmapper.qt_env import configure_qt_env

configure_qt_env(default_platform="offscreen")

import pytest  # noqa: E402
import shiboken6  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    from PySide6 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _postterra_home(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "postterra_home"))
    monkeypatch.setenv("POSTTERRA_TODAY", "2027-07-15")  # no festival: the festive themes don't switch by themselves


def _main_windows(app):
    gui = sys.modules.get("postterra_sketchmapper.gui")  # not imported by this file: most tests never open a window
    if app is None or gui is None:
        return []
    return [w for w in app.topLevelWidgets() if isinstance(w, gui.MainWindow)]


@pytest.fixture(autouse=True)
def _no_window_left_open(_postterra_home):
    """Each main window a test opened is closed and deleted before the next test starts.

    A window left alive (about 1,000 widgets) is restyled again on every change of look, so a full run that kept
    them got slower with every test and stalled at about 90 %.

    Any other widget a test gave to deleteLater() goes too: no event loop runs between tests, and a panel still waiting
    while the next test cleared the app's look crashed the run at a later change of look.
    """
    from PySide6 import QtCore, QtWidgets

    before = {shiboken6.getCppPointer(w)[0] for w in _main_windows(QtWidgets.QApplication.instance())}
    yield
    app = QtWidgets.QApplication.instance()
    left = [w for w in _main_windows(app) if shiboken6.getCppPointer(w)[0] not in before]
    for w in left:
        w._may_close = lambda *a: True
        w.close()  # a window the test closed already: its 3D view is only closed once
    if left:
        app.processEvents()  # the windows' queued calls run while the windows still exist
    for w in left:
        w.deleteLater()
    if app is not None:
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


@pytest.fixture(autouse=True, scope="module")
def _no_shared_window_left_open():
    """A main window that a whole test file shares (its own fixture closes it) is deleted once the file is done.

    Not closed here: the file's own settings folder is gone by now, and closing writes settings.
    """
    yield
    from PySide6 import QtCore, QtWidgets

    app = QtWidgets.QApplication.instance()
    for w in _main_windows(app):
        w.deleteLater()
    if app is not None:
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


@pytest.fixture(autouse=True)
def _no_real_feedback_page(monkeypatch):
    """Tests never send to the team's real feedback page: no receiving address unless a test sets its own."""
    from postterra_sketchmapper import feedback
    monkeypatch.setattr(feedback, "RECEIVER_URL", "")


@pytest.fixture(autouse=True)
def _survey_sheet_kinds_unregistered():
    """A main window registers Survey's Long profile view and site-plan drawing (survey/sheet_views.py) with the
    sheets package; drop them after each test so the next one starts from the built-in view kinds."""
    yield
    import sys

    mod = sys.modules.get("postterra_sketchmapper.survey.sheet_views")
    if mod is not None and hasattr(mod, "unregister"):  # a test may put a stand-in module there
        mod.unregister()
