"""Map size: how much ground the satellite map under the design covers, chosen in the Location window before modelling
(e.g. 2.5 km). Kept with the design; the map under the design and the window's small map follow it."""
import json
import zipfile

import numpy as np
import pytest

from postterra_sketchmapper.project import Project


# ---------------------------------------------------------------------------------------------- kept with the design
def test_a_new_project_has_no_map_size():
    prj = Project()
    assert prj.map_size == 0.0  # 0: just round the design, as before
    prj.map_size = 2500.0
    prj.new_scene()
    assert prj.map_size == 0.0, "a new scene kept the last design's map size"


def test_the_map_size_is_saved_with_the_design(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.set_location(lat=1.5597561, lon=110.345397)
    prj.map_size = 2500.0
    path = tmp_path / "site.ptsm"
    prj.save(path)
    assert Project.open(path).map_size == 2500.0


def test_an_older_file_without_a_map_size_opens_round_the_design(tmp_path):
    prj = Project()
    prj.new_scene()
    path = tmp_path / "old.ptsm"
    prj.save(path)
    with zipfile.ZipFile(path) as z:
        assert "map_size" not in json.loads(z.read("project.json")), "a design with no map size wrote one"
    assert Project.open(path).map_size == 0.0


# ---------------------------------------------------------------------------------------------- the map under the design
KUCHING = (1.5597561, 110.345397)


def _png():
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (60, 140, 70)).save(buf, format="PNG")
    return buf.getvalue()


class _Tiles:
    """Stands in for the satellite map service: every tile is a plain green picture, and each request is counted."""

    def __init__(self):
        self.calls = 0
        self.png = _png()

    def __call__(self, req, timeout=None):
        self.calls += 1
        data = self.png

        class Reply:
            def read(self):
                return data

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return Reply()


@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._map_opener = _Tiles()  # never the network
    w.map_wanted = True
    w.error = lambda msg, details="": (_ for _ in ()).throw(AssertionError(msg))
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_the_map_under_the_design_covers_the_map_size(win):
    from postterra_sketchmapper.osm import design_area
    from postterra_sketchmapper.ui.maplayer import MAP_NAME

    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    win.project.map_size = 2500.0
    win.map_follow(now=True)
    x0, y0, x1, y1 = win._map_area
    assert x1 - x0 >= 2500 and y1 - y0 >= 2500, "the map is smaller than the Map size"
    assert win.plotter.actors.get(MAP_NAME) is not None
    win.project.map_size = 0.0  # only the size changed: a new map, just round the (empty) design
    win.map_follow(now=True)
    assert win._map_area == design_area(win._design_xy()) != (x0, y0, x1, y1)


def test_a_big_map_says_it_is_loading_until_it_is_in(win, monkeypatch):
    from PySide6 import QtCore

    jobs = []
    monkeypatch.setattr(QtCore.QThreadPool, "globalInstance", staticmethod(lambda: _Pool(jobs)))
    win.synchronous = False
    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    win.project.map_size = 2500.0
    win.map_follow(now=True)
    assert len(jobs) == 1
    assert "2.5 km" in win.statusBar().currentMessage(), "no word that a big map is on its way"
    jobs[0].run()  # the helper thread's work, here: done() runs straight away
    assert "Getting the map" not in win.statusBar().currentMessage(), "the message stayed after the map came"


class _Pool:
    def __init__(self, jobs):
        self.jobs = jobs

    def start(self, job):
        self.jobs.append(job)


# ---------------------------------------------------------------------------------------------- the Location window
class _Fetcher:
    """The Location window's small map without the internet: no tiles, no answers."""

    def tile(self, key, url, done):
        done(None, True)

    def get(self, url, done):
        done(None, True)

    def keep_only(self, keys):
        return []

    def stop(self):
        pass


@pytest.fixture
def host(qapp):
    from PySide6 import QtWidgets

    from postterra_sketchmapper.ui.maptools import MapTools

    class Log:
        def log(self, text):
            pass

    class Host(MapTools, QtWidgets.QMainWindow):
        synchronous = True

        def __init__(self):
            super().__init__()
            self.project = Project()
            self.project.new_scene()
            self.cmd_bar = Log()
            self.map_fetcher = _Fetcher()

        def error(self, msg, details=""):
            raise AssertionError(msg)

    h = Host()
    yield h
    h.deleteLater()


def _placed(host, size_km=0.0):
    dlg = host.location_dialog()
    dlg.lat.setValue(KUCHING[0])
    dlg.lon.setValue(KUCHING[1])
    dlg.map_size.setValue(size_km)
    return dlg


def test_the_location_window_has_a_map_size_box(host):
    host.project.map_size = 1500.0
    dlg = host.location_dialog()
    box = dlg.map_size
    assert (box.minimum(), box.maximum()) == (0.0, 10.0) and box.suffix() == " km"
    assert box.value() == 1.5, "the box doesn't start at the design's map size"
    box.setValue(0)
    assert box.text() == "Round the design"


def test_ok_keeps_the_map_size(host):
    dlg = _placed(host, 2.5)
    host.apply_location_dialog(dlg)
    assert host.project.map_size == 2500.0


def test_cancel_leaves_the_map_size(host):
    dlg = _placed(host, 2.5)
    dlg.reject()
    assert host.project.map_size == 0.0


def test_the_map_size_box_works_in_coordinate_system_mode(host):
    dlg = host.location_dialog()
    dlg.advanced.setChecked(True)
    dlg.by_epsg.setChecked(True)
    assert dlg.map_size.isEnabled() and not dlg.lat.isEnabled()


def test_the_small_map_shows_the_area_as_a_square(host):
    dlg = _placed(host, 2.5)
    dlg.resize(1100, 720)
    area = dlg.map._geometry().area
    assert area is not None, "no square for the Map size"
    r = area.boundingRect()
    assert r.width() > 20 and abs(r.width() / r.height() - 1) < 0.02, "the area is not a square"


# ---------------------------------------------------------------------------------------------- dragging the square
def _mouse(widget, kind, pos, buttons=None):
    from PySide6 import QtCore, QtGui

    left = QtCore.Qt.LeftButton
    types = {"press": QtCore.QEvent.MouseButtonPress, "move": QtCore.QEvent.MouseMove,
             "release": QtCore.QEvent.MouseButtonRelease}
    held = QtCore.Qt.NoButton if kind == "release" else left
    e = QtGui.QMouseEvent(types[kind], QtCore.QPointF(pos), QtCore.QPointF(widget.mapToGlobal(pos.toPoint())),
                          QtCore.Qt.NoButton if kind == "move" else left, held, QtCore.Qt.NoModifier)
    {"press": widget.mousePressEvent, "move": widget.mouseMoveEvent, "release": widget.mouseReleaseEvent}[kind](e)


def _drag_corner(dlg, factor):
    """Drag the square's first corner to *factor* times its distance from the square's middle."""
    from PySide6 import QtCore

    g = dlg.map._geometry()
    assert len(g.corners) == 4, "the square has no corner handles"
    mid = QtCore.QPointF(sum(c.x() for c in g.corners) / 4, sum(c.y() for c in g.corners) / 4)
    c = g.corners[0]
    to = QtCore.QPointF(mid.x() + (c.x() - mid.x()) * factor, mid.y() + (c.y() - mid.y()) * factor)
    _mouse(dlg.map, "press", c)
    for t in (0.5, 1.0):
        _mouse(dlg.map, "move", QtCore.QPointF(c.x() + (to.x() - c.x()) * t, c.y() + (to.y() - c.y()) * t))
    _mouse(dlg.map, "release", to)


def test_the_square_shows_even_round_the_design(host):
    dlg = _placed(host, 0.0)
    dlg.resize(1100, 720)
    dlg.map.center_on(*KUCHING, 18)
    assert dlg.map_size.text() == "Round the design"
    g = dlg.map._geometry()
    assert g.area is not None and len(g.corners) == 4, "nothing to drag at Round the design"
    s, n, w, e = dlg.map.area_box()
    assert abs((n - s) * 111320.0 - 80.0) < 1.0, "the square isn't the 80 m round an empty design"


def test_dragging_a_corner_sets_the_map_size(host):
    dlg = _placed(host, 2.5)
    dlg.resize(1100, 720)
    view = (dlg.map.zoom, dlg.map.center())
    _drag_corner(dlg, 1.6)
    assert dlg.map_size.value() == 4.0, "the Map size didn't follow the drag"  # 2.5 km x 1.6
    assert (dlg.map.zoom, dlg.map.center()) == view, "the view moved while dragging"
    _drag_corner(dlg, 0.001)  # right into the middle: the smallest size, not 0
    assert dlg.map_size.value() == 0.1


def test_dragging_works_on_a_turned_design(host):
    dlg = _placed(host, 2.5)
    dlg.north.setValue(30.0)
    dlg.resize(1100, 720)
    _drag_corner(dlg, 1.6)
    assert dlg.map_size.value() == 4.0


def test_dragging_from_round_the_design_gives_a_size(host):
    dlg = _placed(host, 0.0)
    dlg.resize(1100, 720)
    dlg.map.center_on(*KUCHING, 18)
    _drag_corner(dlg, 10.0)  # the 80 m square pulled out ten times: 0.8 km
    assert dlg.map_size.value() == 0.8


def test_a_corner_shows_a_resize_cursor(host):
    from PySide6 import QtCore

    dlg = _placed(host, 2.5)
    dlg.resize(1100, 720)
    _mouse(dlg.map, "move", dlg.map._geometry().corners[2])
    assert dlg.map.cursor().shape() in (QtCore.Qt.SizeFDiagCursor, QtCore.Qt.SizeBDiagCursor)
    assert "Map size" in dlg.map.toolTip()


def test_the_hint_says_the_square_can_be_dragged(host):
    dlg = host.location_dialog()
    assert "corner" in dlg.map_hint.text() and "map size" in dlg.map_hint.text()


# ---------------------------------------------------------------------------------------------- review fixes
def test_a_saved_map_size_shows_its_square_when_the_window_opens(host):
    host.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    host.project.map_size = 2500.0
    dlg = host.location_dialog()
    assert dlg.map._geometry().area is not None, "the saved Map size has no square"
    dlg.advanced.setChecked(True)
    dlg.by_epsg.setChecked(True)
    dlg.by_lat_lon.setChecked(True)  # and back
    assert dlg.map._geometry().area is not None, "the square went away after the coordinate system and back"


def test_a_map_size_keeps_the_wrong_coordinate_system_warning(host):
    import numpy as np
    from PySide6 import QtWidgets
    from shapely.geometry import box

    host.project.offset = np.array([90000000.0, 5000000.0, 0.0])  # real-world numbers...
    host.project.add_building(box(0, 0, 10, 10), 6.0)
    dlg = host.location_dialog()
    assert dlg.by_epsg.isChecked()
    dlg.epsg.setText("32633")  # ...that don't land on Earth in UTM 33N (an easting of 90,000 km)
    dlg.map_size.setValue(2.5)
    texts = [w.text() for w in dlg.findChildren(QtWidgets.QLabel)]
    assert any("don't land on Earth" in t for t in texts), "the Map size hid the wrong-system warning"



# ---------------------------------------------------------------------------------------------- review leftovers
def test_a_hand_edited_map_size_over_10_km_opens_as_10_km(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.map_size = 50000.0
    path = tmp_path / "big.ptsm"
    prj.save(path)
    assert Project.open(path).map_size == 10000.0


def test_the_window_shows_where_the_map_is_after_modelling(win):
    from shapely.geometry import box

    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    win.project.map_size = 2500.0
    win.map_follow(now=True)
    made = win._map_area
    win.project.add_building(box(500, 0, 520, 20), 6.0)  # modelled to one side, still on the map: it stays put
    win.map_follow(now=True)
    assert win._map_area == made
    dlg = win.location_dialog()
    assert np.allclose(dlg.map._area.min(axis=0), made[:2]) and np.allclose(dlg.map._area.max(axis=0), made[2:]),         "the window's square isn't where the 3D map is"
    calls = win._map_opener.calls
    win.apply_location_dialog(dlg)  # nothing changed: the map isn't made again
    assert win._map_opener.calls == calls


def test_a_design_away_from_the_pin_gets_a_map_of_its_size_round_it(win):
    from shapely.geometry import box

    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    win.project.add_building(box(3000, 0, 3500, 20), 6.0)  # e.g. a file whose numbers start at its corner
    win.project.map_size = 1000.0
    win.map_follow(now=True)
    x0, y0, x1, y1 = win._map_area
    assert (x1 - x0, (x0 + x1) / 2) == (1000, 3250), "the map reached back to the pin"


def test_grabbing_a_corner_without_moving_keeps_the_size(host):
    from shapely.geometry import box

    host.project.add_building(box(0, 0, 400, 20), 6.0)  # pokes out of a 0.6 km square on its long side
    dlg = _placed(host, 0.6)
    _drag_corner(dlg, 1.0)
    assert dlg.map_size.value() == pytest.approx(0.6), "the size jumped when a corner was grabbed"


def test_turning_the_map_off_stops_the_map_on_its_way(win, monkeypatch):
    from PySide6 import QtCore

    jobs = []
    monkeypatch.setattr(QtCore.QThreadPool, "globalInstance", staticmethod(lambda: _Pool(jobs)))
    win.synchronous = False
    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    win.project.map_size = 10000.0
    win.map_follow(now=True)
    win.set_map_wanted(False, save=False)
    jobs[0].run()
    assert win._map_opener.calls == 0, "the map kept fetching tiles after it was turned off"


def test_a_map_that_failed_still_lets_the_next_one_start(win, monkeypatch):
    from PySide6 import QtCore

    from postterra_sketchmapper import osm

    jobs = []
    monkeypatch.setattr(QtCore.QThreadPool, "globalInstance", staticmethod(lambda: _Pool(jobs)))
    win.synchronous = False
    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    win.project.map_size = 2500.0
    real = osm.map_image
    monkeypatch.setattr(osm, "map_image", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("broken tile store")))
    win.map_follow(now=True)
    win.project.map_size = 3000.0  # changed while the first is on its way, and that one then fails
    win.map_follow(now=True)
    jobs[0].run()
    monkeypatch.setattr(osm, "map_image", real)
    assert len(jobs) == 2, "the new size's map never started"

def test_changing_the_size_stops_the_map_on_its_way(win, monkeypatch):
    from PySide6 import QtCore

    jobs = []
    monkeypatch.setattr(QtCore.QThreadPool, "globalInstance", staticmethod(lambda: _Pool(jobs)))
    win.synchronous = False
    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    win.project.map_size = 10000.0
    win.map_follow(now=True)
    assert len(jobs) == 1
    win.project.map_size = 2500.0  # changed while the 10 km map is on its way
    win.map_follow(now=True)
    calls = win._map_opener.calls
    jobs[0].run()  # the old job: stops before fetching anything
    assert win._map_opener.calls == calls, "the old map kept fetching tiles"
    assert len(jobs) == 2, "the new size's map didn't start"
    jobs[1].run()
    x0, y0, x1, y1 = win._map_area
    assert x1 - x0 == 2500


def test_resizing_the_window_keeps_the_view_on_the_square(host):
    from PySide6 import QtCore, QtGui

    host.project.set_location(lat=KUCHING[0], lon=KUCHING[1])  # placed before: the window opens on the design
    dlg = host.location_dialog()
    dlg.map_size.setValue(2.5)  # the view goes to the square
    view = (dlg.map.zoom, dlg.map.center())
    dlg.map.resizeEvent(QtGui.QResizeEvent(QtCore.QSize(900, 600), QtCore.QSize(800, 500)))
    assert (dlg.map.zoom, dlg.map.center()) == view, "resizing went back to the design"


def test_a_broken_design_box_leaves_the_small_map_working(host):
    import math

    host._design_xy = lambda: (math.nan,) * 4  # e.g. a model with broken points
    dlg = _placed(host, 2.5)
    lat, lon = dlg.map.center()
    assert math.isfinite(lat) and math.isfinite(lon), "the small map's view broke"
    assert dlg.map._geometry().area is None


def test_the_square_of_a_scan_placed_by_its_system_is_round_the_scan(host):
    import numpy as np
    from shapely.geometry import box

    from postterra_sketchmapper.geo import GeoFrame, Location

    host.project.offset = np.array([500000.0, 172000.0, 0.0])  # UTM 49N, near Kuching
    host.project.add_building(box(-10, -10, 10, 10), 6.0)
    dlg = host.location_dialog()
    dlg.epsg.setText("32649")
    dlg.map_size.setValue(2.5)
    s, n, w, e = dlg.map.area_box()
    lon, lat = GeoFrame(Location(epsg=32649), offset=host.project.offset).lonlat(np.zeros((1, 3)))[0][:2]
    assert abs((s + n) / 2 - lat) < 1e-4 and abs((w + e) / 2 - lon) < 1e-4, "the square isn't round the scan"
    assert abs((n - s) * 111320.0 - 2500.0) < 60.0


_CLOSE_WHILE_LOADING = r'''
import io, sys, time
from PIL import Image
from PySide6 import QtCore, QtWidgets
from postterra_sketchmapper import gui

buf = io.BytesIO()
Image.new("RGB", (256, 256), (10, 200, 30)).save(buf, format="PNG")
PNG = buf.getvalue()
fetched = []


class Reply:
    def read(self):
        return PNG

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def slow_network(req, timeout=None):  # half a second a tile: a 10 km map takes over a minute
    time.sleep(0.5)
    fetched.append(req)
    return Reply()


app = QtWidgets.QApplication(sys.argv)
win = gui.MainWindow()
win._may_close = lambda *a: True
win._map_opener = slow_network
win.project.set_location(lat=1.5597561, lon=110.345397)
win.project.map_size = 10000.0
win.show()
win.set_map_wanted(True, save=False)
QtCore.QTimer.singleShot(1500, win.close)  # the user closes the app while the map is on its way
app.exec()
t = time.perf_counter()
QtCore.QThreadPool.globalInstance().waitForDone()  # what Qt does before the app is gone
print(f"WAITED {time.perf_counter() - t:.2f} FETCHED {len(fetched)}", flush=True)
'''


def test_closing_the_app_doesnt_wait_for_a_big_map_on_its_way(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    env = dict(os.environ, POSTTERRA_HOME=str(tmp_path), QT_QPA_PLATFORM="offscreen")
    done = subprocess.run([sys.executable, "-c", _CLOSE_WHILE_LOADING], cwd=Path(__file__).resolve().parent.parent,
                          capture_output=True, text=True, timeout=180, env=env)
    line = next((s for s in done.stdout.splitlines() if s.startswith("WAITED")), None)
    assert line, done.stdout + done.stderr
    waited, fetched = float(line.split()[1]), int(line.split()[3])
    assert fetched >= 1, "the map never started, so this test proves nothing"
    assert waited < 3.0, f"after the window closed, the app waited {waited:.0f} s for the map ({fetched} tiles)"
