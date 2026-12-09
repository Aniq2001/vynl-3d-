"""Shared test setup: widgets are created off-screen, and the app never writes to the real profile."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    from PySide6 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _postterra_home(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "postterra_home"))
    monkeypatch.setenv("POSTTERRA_TODAY", "2027-07-15")  # no festival: the festive themes don't switch by themselves


@pytest.fixture(autouse=True)
def _no_real_feedback_page(monkeypatch):
    """Tests never send to the team's real feedback page: no receiving address unless a test sets its own."""
    from postterra_sketchmapper import feedback
    monkeypatch.setattr(feedback, "RECEIVER_URL", "")
