"""The live file for other programs (ui/live_file.py)."""
import pytest
import trimesh
from shapely.geometry import box

from postterra_sketchmapper import gui
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui import live_file


@pytest.fixture
def win(qapp):
    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def volume(path):
    return trimesh.load(path, force="mesh").volume


def test_it_follows_the_changes_and_stops_with_the_project(win, tmp_path):
    path = tmp_path / "live.glb"
    assert win._fx_live is None and not win._fx_live_act.isChecked()
    win.run_command(f'livefile "{path}"')
    live = win._fx_live
    live.timer.stop()  # the test says when to look
    assert win._fx_live_act.isChecked()
    assert not live.tick(0.0) and not live.tick(100.0) and not path.exists()  # nothing to write yet
    win.project.add_building(box(0, 0, 10, 10), 3)
    assert not live.tick(200.0) and not live.tick(201.0)  # just changed
    assert live.tick(203.0) and volume(path) == pytest.approx(300)
    assert not live.tick(300.0)  # nothing new
    win.project.add_building(box(20, 0, 30, 10), 3)
    live.tick(400.0)
    assert not live.tick(401.0) and live.tick(410.0)
    assert live.written == 2 and volume(path) == pytest.approx(600)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("~")]
    win._project_opened(Project())
    live.tick(500.0)
    assert win._fx_live is None and not win._fx_live_act.isChecked() and path.exists()


def test_obj_off_and_bad_names(win, tmp_path, monkeypatch):
    win.project.add_building(box(0, 0, 10, 10), 3)
    win._fx_live_file(str(tmp_path / "a.obj"))
    live = win._fx_live
    live.timer.stop()
    live.tick(0.0)
    assert live.tick(10.0) and volume(tmp_path / "a.obj") == pytest.approx(300)
    win.project.add_building(box(20, 0, 30, 10), 3)
    real = live_file.write_live

    def locked(*_a):
        raise PermissionError("the file is open in another program")

    monkeypatch.setattr(live_file, "write_live", locked)
    live.tick(20.0)
    assert live.tick(30.0) and live.error and "tried again" in win.statusBar().currentMessage()
    assert not live.tick(31.0)
    monkeypatch.setattr(live_file, "write_live", real)
    assert live.tick(45.0) and not live.error and volume(tmp_path / "a.obj") == pytest.approx(600)
    win._fx_live_act.trigger()  # switched off in the menu
    assert win._fx_live is None and not win._fx_live_act.isChecked()
    for bad in (tmp_path / "a.txt", tmp_path / "no" / "a.glb"):
        with pytest.raises(RuntimeError, match="live file"):
            win._fx_live_file(str(bad))
    assert win._fx_live is None


def test_it_writes_on_a_helper_thread(win, tmp_path, qapp):
    win.project.add_building(box(0, 0, 10, 10), 3)
    win._fx_live_file(str(tmp_path / "t.glb"))
    live = win._fx_live
    live.timer.stop()
    win.synchronous = False
    live.tick(0.0)
    assert live.tick(10.0)
    live._thread.join(30)
    live.tick(20.0)
    assert live.written == 1 and (tmp_path / "t.glb").exists()
    win.synchronous = True
