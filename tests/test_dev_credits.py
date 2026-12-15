"""Tests for the hidden coder-only developer credits script (_dev_credits.py)."""
from __future__ import annotations

import subprocess
import sys

from PySide6 import QtWidgets

from postterra_sketchmapper import _dev_credits, cad


def test_only_coder_tokens_trigger_and_hidden_from_cad_help():
    # Regular words must NOT trigger it
    for normal in ("credits", "devs", "about", "help", "anthony", "aniq", ""):
        assert not _dev_credits.is_secret_trigger(normal)

    # Coder-only tokens DO trigger it
    for secret in ("__devs__", "__credits__", "0x032001", "dev::credits", "  0X032001  "):
        assert _dev_credits.is_secret_trigger(secret)
        assert cad.resolve_command(secret) is None

    # Both developers are properly credited
    handles = {d.handle for d in _dev_credits.DEVELOPERS}
    githubs = {d.github for d in _dev_credits.DEVELOPERS}
    assert handles == {"Anthony03", "Aniq2001"}
    assert githubs == {"Anthony03s", "Aniq2001"}


def test_cli_invocation_prints_developer_banner():
    proc = subprocess.run(
        [sys.executable, "-m", "postterra_sketchmapper._dev_credits"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    assert "Anthony03" in out and "@Anthony03s" in out
    assert "Aniq2001" in out and "@Aniq2001" in out
    assert "https://github.com/Anthony03s" in out
    assert "https://github.com/Aniq2001" in out


def test_mainwindow_hidden_trigger_and_invisible_shortcut():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    try:
        # Shortcut installed on window, NOT exposed in any top-level menu
        assert hasattr(win, "_hidden_dev_credits_act")
        assert win._hidden_dev_credits_act.shortcut().toString() == "Ctrl+Alt+Shift+D"
        menu_texts = [
            sub.text()
            for a in win.main_menu.actions()
            if a.menu() is not None
            for sub in a.menu().actions()
        ]
        assert not any("0x032001" in t or "__devs__" in t for t in menu_texts)

        # Normal unknown word still reports Unknown command
        assert win.run_command("credits") is False

        # Coder-only command opens hidden credits dialog cleanly
        assert win.run_command("0x032001") is True
        dlg = getattr(win, "_last_dev_credits_dialog", None)
        assert dlg is not None
        assert dlg.objectName() == "HiddenDevCreditsDialog"
    finally:
        win._may_close = lambda: True
        win.close()
        app.processEvents()
