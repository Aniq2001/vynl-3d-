"""Shared test setup: widgets are created off-screen, and the app never writes to the real profile."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    from PySide6 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _vynl_home(tmp_path, monkeypatch):
    monkeypatch.setenv("VYNL3D_HOME", str(tmp_path / "vynl_home"))
