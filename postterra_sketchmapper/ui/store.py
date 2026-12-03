"""Where the app keeps its settings and data (theme, recent files, sticker library).

Setting the environment variable ``POSTTERRA_HOME`` moves everything into that folder, so tests and the
window self-test never touch the user's real profile.
"""
from __future__ import annotations

import os
from pathlib import Path

from PySide6 import QtCore

MAX_RECENT = 8


def _home() -> Path | None:
    home = os.environ.get("POSTTERRA_HOME")
    return Path(home) if home else None


def settings() -> QtCore.QSettings:
    home = _home()
    if home is not None:
        home.mkdir(parents=True, exist_ok=True)
        return QtCore.QSettings(str(home / "settings.ini"), QtCore.QSettings.IniFormat)
    return QtCore.QSettings("Vynl3D", "PostTerra SketchMapper")


def app_data_dir() -> Path:
    home = _home()
    if home is not None:
        path = home / "data"
    else:
        loc = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.AppDataLocation)
        path = Path(loc) if loc else Path.home() / ".postterra_sketchmapper"
    path.mkdir(parents=True, exist_ok=True)
    return path


def theme() -> str:
    return "dark" if settings().value("theme", "light") == "dark" else "light"


def set_theme(name: str) -> None:
    s = settings()
    s.setValue("theme", "dark" if name == "dark" else "light")
    s.sync()


def recent_files() -> list[str]:
    value = settings().value("recent", [])
    if isinstance(value, str):  # QSettings returns a single-item list as a plain string
        value = [value]
    return [str(v) for v in (value or [])]


def add_recent_file(path: str) -> None:
    key = os.path.normcase(str(Path(path)))
    files = [str(Path(path))] + [f for f in recent_files() if os.path.normcase(f) != key]
    s = settings()
    s.setValue("recent", files[:MAX_RECENT])
    s.sync()
