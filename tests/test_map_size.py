"""Map size: how much ground the satellite map under the design covers, chosen in the Location window before modelling
(e.g. 2.5 km). Kept with the design; the map under the design and the window's small map follow it."""
import json
import zipfile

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
    dlg.map_size.setValue(0)
    assert dlg.map._geometry().area is None, "a square with no Map size"
