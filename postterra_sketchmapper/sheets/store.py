"""Sheets in the project, and the "drawn by" name the app remembers (no windows here).

The project keeps its sheets as plain dicts (Project.sheets, saved under "sheets"); this module turns them into
Sheet objects and back, and makes one undo step per change. "Drawn by" is typed by the user and kept in the app's
settings (key sheets/drawn_by); it is never taken from the Windows user name.
"""
from __future__ import annotations

from .model import Sheet, sheet_from_dict, sheet_to_dict

DRAWN_BY_KEY = "sheets/drawn_by"


def sheets_of(prj) -> list[Sheet]:
    return [sheet_from_dict(d) for d in prj.sheets]


def set_sheets(prj, sheets) -> bool:
    """Replace the project's sheets; one undo step, and only when something differs. True when it changed."""
    new = [sheet_to_dict(s) for s in sheets]
    if new == prj.sheets:
        return False
    prj.checkpoint()
    prj.sheets = new
    return True


def last_drawn_by() -> str:
    from ..ui import store as ui_store

    v = ui_store.settings().value(DRAWN_BY_KEY, "")
    return v if isinstance(v, str) else ""


def remember_drawn_by(name: str) -> None:
    from ..ui import store as ui_store

    s = ui_store.settings()
    s.setValue(DRAWN_BY_KEY, str(name or "").strip())
    s.sync()
