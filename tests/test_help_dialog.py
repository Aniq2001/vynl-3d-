"""Automated QA tests for the Searchable User Manual & Keyboard Shortcuts Help Page
(ui/help_dialog.py + gui.py + ui/cadtools.py).

Verifies (offscreen MainWindow):
- Opening Help via `win.show_guide()` (`F1` / `user_manual_act`), `win.open_keyboard_shortcuts()`
  (`shortcuts_act`), and CAD commands (`MANUAL`, `SHORTCUTS`, `KEYS`).
- Dialog `objectName`s (`HelpManualDialog`, `HelpNavList`, `HelpSearchEdit`, `HelpContentBrowser`)
  and all 7 structured manual sections.
- Essential manual & shortcut keywords (`Draw Wing`, `Extrude Profile`, `Split Face`,
  `Ctrl+Shift+C`, `Ctrl+Shift+V`, `Alt+Click`, `TIFFSTUDIO`, `ESCANIM`, `WASD`, `Solid`,
  `F5`, `Shift+R`).
- Live search filtering (`set_search("roof")`, `set_search("Ctrl+Shift+C")`,
  `set_search("WASD")`, no-match query, and `set_search("")` reset).
- Light and Dark theme rendering (both direct `apply_theme` and live `MainWindow.apply_ui_theme`).
"""
from __future__ import annotations

from PySide6 import QtGui, QtWidgets

from postterra_sketchmapper.ui import help_dialog
from postterra_sketchmapper.ui.help_dialog import (
    CAD_COMMANDS_GUIDE,
    MANUAL_SECTIONS,
    SHORTCUT_GROUPS,
    HelpDialog,
    render_section_html,
)


EXPECTED_SECTION_KEYS = [
    "quickstart",
    "modeling",
    "roofs",
    "textures",
    "floorplan",
    "present",
    "shortcuts",
]

REQUIRED_KEYWORDS = [
    "Draw Wing",
    "Extrude Profile",
    "Split Face",
    "Ctrl+Shift+C",
    "Ctrl+Shift+V",
    "Alt+Click",
    "TIFFSTUDIO",
    "ESCANIM",
    "WASD",
    "Solid",
    "F5",
    "Shift+R",
]


def test_manual_structure_and_required_content():
    assert len(MANUAL_SECTIONS) == 7
    assert [sec[0] for sec in MANUAL_SECTIONS] == EXPECTED_SECTION_KEYS
    assert len(SHORTCUT_GROUPS) >= 5
    assert len(CAD_COMMANDS_GUIDE) >= 10

    # Render every section in both light and dark themes and check all required keywords exist across the manual
    combined_light = "\n".join(render_section_html(key, "light") for key in EXPECTED_SECTION_KEYS)
    combined_dark = "\n".join(render_section_html(key, "dark") for key in EXPECTED_SECTION_KEYS)
    assert combined_light and combined_dark and combined_light != combined_dark

    for kw in REQUIRED_KEYWORDS:
        assert kw in combined_light, f"Keyword {kw!r} missing from rendered User Manual"
        assert kw in combined_dark, f"Keyword {kw!r} missing from dark-theme User Manual"


def test_mainwindow_help_dialog_triggers_sections_search_and_themes(qapp):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    try:
        # 1. Verify Help menu actions & F1 shortcut
        assert hasattr(win, "user_manual_act")
        assert hasattr(win, "shortcuts_act")
        f1_seq = QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.HelpContents)
        assert win.user_manual_act.shortcut() == f1_seq or win.user_manual_act.shortcut().toString() == "F1"

        # 2. Open via win.show_guide() (F1)
        dlg = win.show_guide()
        qapp.processEvents()
        assert isinstance(dlg, HelpDialog)
        assert dlg.isVisible()
        assert dlg.objectName() == "HelpManualDialog"
        assert dlg.current_section() == "quickstart"

        nav = dlg.findChild(QtWidgets.QListWidget, "HelpNavList")
        search = dlg.findChild(QtWidgets.QLineEdit, "HelpSearchEdit")
        browser = dlg.findChild(QtWidgets.QTextBrowser, "HelpContentBrowser")
        assert nav is not None, "Missing HelpNavList widget"
        assert search is not None, "Missing HelpSearchEdit widget"
        assert browser is not None, "Missing HelpContentBrowser widget"

        # Verify all 7 manual sections appear in HelpNavList in order
        assert nav.count() == 7
        nav_keys = [nav.item(i).data(help_dialog.Qt.ItemDataRole.UserRole) for i in range(nav.count())]
        assert nav_keys == EXPECTED_SECTION_KEYS

        nav_labels = [nav.item(i).text().lower() for i in range(nav.count())]
        for expected_fragment in (
            "quick start",
            "drawing",
            "roof",
            "texture",
            "floor plan",
            "present",
            "shortcut",
        ):
            assert any(expected_fragment in lbl for lbl in nav_labels), (
                f"Expected nav section matching {expected_fragment!r}; got {nav_labels}"
            )

        # Visit every section via select_section and collect rendered plain text
        all_plain_chunks: list[str] = []
        for key in EXPECTED_SECTION_KEYS:
            assert dlg.select_section(key) is True
            assert dlg.current_section() == key
            plain = dlg.content_plain_text()
            assert len(plain.strip()) > 100
            all_plain_chunks.append(plain)
        full_plain = "\n".join(all_plain_chunks)
        for kw in REQUIRED_KEYWORDS:
            assert kw in full_plain, f"Keyword {kw!r} missing from HelpDialog rendered sections"

        # 3. Open Keyboard Shortcuts via win.open_keyboard_shortcuts() (reuses same singleton dialog)
        dlg_sc = win.open_keyboard_shortcuts()
        qapp.processEvents()
        assert dlg_sc is dlg
        assert dlg.current_section() == "shortcuts"
        shortcuts_plain = dlg.content_plain_text()
        assert "Ctrl+Shift+C" in shortcuts_plain
        assert "Shift+R" in shortcuts_plain
        assert "F5" in shortcuts_plain

        # 4. Open via CAD commands MANUAL and SHORTCUTS
        assert win.run_command("MANUAL") is True
        qapp.processEvents()
        assert win._help_dialog is dlg
        assert dlg.current_section() == "quickstart"

        assert win.run_command("SHORTCUTS") is True
        qapp.processEvents()
        assert dlg.current_section() == "shortcuts"

        assert win.run_command("MANUAL roofs") is True
        qapp.processEvents()
        assert dlg.current_section() == "roofs"
        roofs_plain = dlg.content_plain_text()
        assert "Draw Wing" in roofs_plain
        assert "Extrude Profile" in roofs_plain
        assert "Split Face" in roofs_plain

        # 5. Test live search filtering and clearing
        for query in ("roof", "Ctrl+Shift+C", "WASD"):
            count = dlg.set_search(query)
            qapp.processEvents()
            assert count > 0, f"Expected live search hits for {query!r}"
            assert dlg.last_match_count() == count
            assert search.text() == query
            assert query.lower() in dlg.content_plain_text().lower()

        # Non-matching query returns 0 cleanly without error
        assert dlg.set_search("nonexistent_xyz_999") == 0
        assert dlg.last_match_count() == 0

        # Clearing search restores clean section rendering
        assert dlg.set_search("") == 0
        qapp.processEvents()
        assert search.text() == ""
        assert dlg.current_section() == "roofs"
        assert "Draw Wing" in dlg.content_plain_text()

        # 6. Light and Dark theme rendering (direct + MainWindow live sync)
        dlg.apply_theme("light")
        qapp.processEvents()
        assert dlg.is_dark_theme() is False
        light_html = dlg.content_html()
        assert light_html and "Draw Wing" in light_html

        dlg.apply_theme("dark")
        qapp.processEvents()
        assert dlg.is_dark_theme() is True
        dark_html = dlg.content_html()
        assert dark_html and "Draw Wing" in dark_html
        assert dark_html != light_html

        from postterra_sketchmapper.ui import appearance

        if hasattr(win, "apply_ui_theme"):
            win.apply_ui_theme(appearance.preset("light"), by_calendar=True)
            qapp.processEvents()
            assert dlg.is_dark_theme() is False
            win.apply_ui_theme(appearance.preset("dark"), by_calendar=True)
            qapp.processEvents()
            assert dlg.is_dark_theme() is True
            win.apply_ui_theme(appearance.preset("light"), by_calendar=True)
            qapp.processEvents()
    finally:
        if getattr(win, "_help_dialog", None) is not None:
            win._help_dialog.close()
        win._may_close = lambda: True
        win.close()
        qapp.processEvents()
