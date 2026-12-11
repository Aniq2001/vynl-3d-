"""postterra_sketchmapper/start_check.py and gui.main's check mode: the publisher starts a new build the real way
(python -m postterra_sketchmapper with POSTTERRA_START_CHECK) and reads the result file.

Each start runs off-screen in its own Python, with a throw-away profile folder and updates off."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from postterra_sketchmapper import start_check

ROOT = Path(__file__).resolve().parent.parent

# the real start (__main__.py: the start card, then gui.main), with what needs a person made to say so when it is used
_START = textwrap.dedent("""
    import runpy, sys
    from PySide6 import QtWidgets
    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui import feedback_dialog, graphics, welcome_tour

    def said(what):
        def called(*a, **kw):
            print("CALLED", what, flush=True)
        return called

    welcome_tour.welcome_new_user = said("welcome tour")
    gui.MainWindow.greet_new_design = said("greeting")
    feedback_dialog.flush_outbox_later = said("feedback flush")
    for box in ("critical", "warning", "information", "question"):
        setattr(QtWidgets.QMessageBox, box, staticmethod(said("message box " + box)))
    QtWidgets.QMessageBox.exec = said("message box exec")
    if sys.argv[1] == "no-gl":  # a PC where OpenGL can't start
        real_start = graphics.start
        graphics.start = lambda gl=None: real_start({"ok": False})
    sys.argv = [sys.argv[0]]
    runpy.run_module("postterra_sketchmapper", run_name="__main__", alter_sys=True)
""")


def _start(tmp_path: Path, how: str = "normal", timeout: float = 240) -> tuple[int, str, str]:
    result = tmp_path / "start-check.txt"
    env = dict(os.environ, POSTTERRA_HOME=str(tmp_path / "home"), QT_QPA_PLATFORM="offscreen",
               POSTTERRA_NO_UPDATES="1", POSTTERRA_TODAY="2027-07-15", **{start_check.ENV: str(result)})
    out = subprocess.run([sys.executable, "-c", _START, how], capture_output=True, text=True, timeout=timeout,
                         env=env, cwd=str(ROOT))
    text = result.read_text(encoding="utf-8") if result.exists() else ""
    return out.returncode, text, out.stdout + out.stderr


def test_the_real_start_draws_saves_opens_and_ends_with_ok(tmp_path):
    code, text, out = _start(tmp_path)
    assert text.splitlines()[:1] == [start_check.OK], (text, out[-3000:])
    assert code == 0, out[-3000:]
    assert "CALLED" not in out, out[-3000:]  # no tour, greeting, feedback or message box: nobody is there


def test_without_opengl_the_check_fails_without_a_message_box(tmp_path):
    code, text, out = _start(tmp_path, "no-gl", timeout=120)
    assert code == 1, out[-3000:]
    lines = text.splitlines()
    assert lines[0] == start_check.FAILED and len(lines) > 1 and lines[1], text
    assert "CALLED" not in out, out[-3000:]


# ---------------------------------------------------------------------------------------------- the module alone
@pytest.fixture
def ended(monkeypatch):
    codes = []
    monkeypatch.setattr(start_check, "_end", codes.append)
    return codes


def test_run_writes_ok_and_ends_with_0(tmp_path, monkeypatch, ended):
    done = []
    monkeypatch.setattr(start_check, "steps", done.append)
    path = tmp_path / "r.txt"
    start_check.run("the window", str(path))
    assert done == ["the window"] and ended == [0]
    assert path.read_text(encoding="utf-8") == start_check.OK + "\n"


def test_run_writes_what_went_wrong_and_ends_with_1(tmp_path, monkeypatch, ended):
    def broken(win):
        raise AssertionError("the saved project opened with 0 buildings")

    monkeypatch.setattr(start_check, "steps", broken)
    path = tmp_path / "r.txt"
    start_check.run(object(), str(path))
    text = path.read_text(encoding="utf-8")
    assert ended == [1] and text.startswith(start_check.FAILED + "\nTraceback")
    assert "AssertionError: the saved project opened with 0 buildings" in text


def test_a_normal_start_is_no_check(monkeypatch):
    monkeypatch.delenv(start_check.ENV, raising=False)
    assert start_check.result_file() is None
    monkeypatch.setenv(start_check.ENV, "  ")
    assert start_check.result_file() is None
    monkeypatch.setenv(start_check.ENV, "C:\\t\\r.txt")
    assert start_check.result_file() == "C:\\t\\r.txt"


def test_fail_says_why_and_gives_1(tmp_path):
    path = tmp_path / "r.txt"
    assert start_check.fail(str(path), "This computer's graphics can't show 3D.") == 1
    assert path.read_text(encoding="utf-8") == f"{start_check.FAILED}\nThis computer's graphics can't show 3D.\n"
