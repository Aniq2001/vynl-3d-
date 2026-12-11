"""The memory display at the bottom left: how much of the PC's memory is in use, what this app takes, and the status
messages beside it (never hidden by them)."""
import sys

import pytest

from postterra_sketchmapper.ui import memorymeter as mm

GB = 1024 ** 3


def test_the_text_reads_like_task_manager():
    assert mm.memory_text(int(12.5 * GB), int(15.7 * GB)) == "Memory 12.5 / 15.7 GB"
    assert mm.memory_text(int(0.04 * GB), int(7.9 * GB)) == "Memory 0.0 / 7.9 GB"


@pytest.mark.parametrize("used,level", [(0.50, "ok"), (0.849, "ok"), (0.851, "high"), (0.949, "high"),
                                        (0.951, "full"), (1.0, "full")])
def test_the_level_says_when_memory_runs_short(used, level):
    assert mm.memory_level(int(used * 16 * GB), 16 * GB) == level


def test_the_tooltip_says_what_this_app_takes():
    tip = mm.memory_tip(int(12.5 * GB), int(15.7 * GB), int(1.2 * GB))
    assert "12.5 GB of 15.7 GB" in tip and "80 %" in tip and "PostTerra SketchMapper: 1.2 GB" in tip
    assert "close other programs" in mm.memory_tip(int(15.2 * GB), int(15.7 * GB), GB).lower()
    assert "SketchMapper" not in mm.memory_tip(GB, 2 * GB, None)


@pytest.mark.skipif(sys.platform != "win32", reason="read from Windows")
def test_this_pc_reports_its_memory():
    used, total = mm.system_memory()
    assert 1 * GB < total < 4096 * GB and 0 < used <= total
    app = mm.app_memory()
    assert app is not None and 10 * 1024 ** 2 < app < total


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1200, 800)
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_the_meter_sits_bottom_left_with_the_messages_beside_it(qapp, win, monkeypatch):
    monkeypatch.setattr(mm, "system_memory", lambda: (int(12.5 * GB), int(15.7 * GB)))
    monkeypatch.setattr(mm, "app_memory", lambda: int(1.2 * GB))
    win.resize(1500, 800)  # the row also holds the command line now (2026-12-11), and off-screen letters are wide
    win.show()
    meter = win.memory_meter
    meter.refresh()
    qapp.processEvents()
    assert meter.text() == "Memory 12.5 / 15.7 GB" and "1.2 GB" in meter.toolTip()
    win.statusBar().showMessage("Imported 'chair' (12 triangles)")
    qapp.processEvents()
    assert meter.isVisible(), "a message never hides the meter"
    assert win.status_message.text() == "Imported 'chair' (12 triangles)"
    bar = win.statusBar()
    left_of = meter.mapTo(bar, meter.rect().topLeft()).x()
    assert left_of < 40 and left_of < win.status_message.mapTo(bar, win.status_message.rect().topLeft()).x()
    win.statusBar().clearMessage()
    qapp.processEvents()
    assert win.status_message.text() == "" and meter.isVisible()


def test_the_meter_turns_amber_then_red(qapp, win, monkeypatch):
    meter = win.memory_meter
    monkeypatch.setattr(mm, "system_memory", lambda: (int(14 * GB), 16 * GB))
    meter.refresh()
    assert meter.property("level") == "high"
    monkeypatch.setattr(mm, "system_memory", lambda: (int(15.5 * GB), 16 * GB))
    meter.refresh()
    assert meter.property("level") == "full"


def test_with_no_reading_the_meter_hides(qapp, win, monkeypatch):
    monkeypatch.setattr(mm, "system_memory", lambda: None)
    win.show()
    win.memory_meter.refresh()
    assert not win.memory_meter.isVisible()
