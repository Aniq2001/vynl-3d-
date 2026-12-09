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
