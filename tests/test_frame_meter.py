"""View › Frame rate: a small meter over the 3D view with frames per second and the time each frame takes to draw.
Off by default; while off it does not listen to the view at all, so it costs nothing."""
import pytest

from postterra_sketchmapper.ui.framemeter import FrameStats


def test_the_stats_count_the_frames_of_the_last_second():
    s = FrameStats()
    for k in range(30):  # 30 frames over 1.5 s, each 4 ms to draw except one slow one
        t = k * 0.05
        s.add(t, t + (0.020 if k == 25 else 0.004))
    fps, mean_ms, worst_ms = s.summary(now=1.5)
    assert fps == 20  # the frames that ended in the last second (0.5 s .. 1.5 s)
    assert worst_ms == pytest.approx(20.0)
    assert mean_ms == pytest.approx((19 * 4 + 20) / 20)


def test_no_frames_reads_zero():
    assert FrameStats().summary(now=10.0) == (0, 0.0, 0.0)
    assert "fps" in FrameStats().text(now=10.0)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    monkeypatch.delenv("POSTTERRA_FPS", raising=False)
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    yield w
    w._may_close = lambda: True
    w.close()


def _frame(win):
    rw = win.plotter.ren_win
    rw.InvokeEvent("StartEvent")
    rw.InvokeEvent("EndEvent")


def test_the_meter_is_off_until_turned_on_from_the_view_menu(win):
    meter = win.frame_meter
    assert not win.frame_meter_act.isChecked()
    assert meter.label.isHidden()
    _frame(win)
    assert meter.stats.count == 0  # not listening while off
    win.frame_meter_act.setChecked(True)
    assert not meter.label.isHidden()
    _frame(win)
    _frame(win)
    assert meter.stats.count == 2
    win.frame_meter_act.setChecked(False)
    _frame(win)
    assert meter.label.isHidden() and meter.stats.count == 0
