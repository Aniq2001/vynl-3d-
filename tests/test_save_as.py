"""Save as: the project, or the design as GDB, SLPK, OBJ, KMZ, DAE or SKP (ui/save_as.py)."""
import zipfile

import pytest
from PySide6 import QtWidgets
from shapely.geometry import box

pytest.importorskip("pyproj")

from postterra_sketchmapper import features, skp  # noqa: E402
from postterra_sketchmapper.geo import LocationError  # noqa: E402
from postterra_sketchmapper.loaders import collada_available  # noqa: E402
from postterra_sketchmapper.project import Project  # noqa: E402
from postterra_sketchmapper.ui import save_as  # noqa: E402
from postterra_sketchmapper.ui.maptools import MapTools  # noqa: E402


class _Log:
    def __init__(self):
        self.lines = []

    def log(self, text):
        self.lines.append(text)


class Host(MapTools, QtWidgets.QMainWindow):
    """Just enough of the main window: the map tools, a task runner and an error list."""
    synchronous = True

    def __init__(self):
        super().__init__()
        self.project = Project()
        self.project.new_scene()
        self.cmd_bar = _Log()
        self.errors = []

    def run_task(self, label, fn, on_done):
        on_done(fn())

    def error(self, msg, details=""):
        self.errors.append(msg)


@pytest.fixture
def host(qapp):
    w = Host()
    w.project.add_building(box(0, 0, 10, 8), 6.0)
    w.project.build_3d()
    yield w
    w.deleteLater()


def test_the_save_as_type_list_has_the_project_and_the_seven_formats_in_order():
    assert list(save_as.SAVE_TYPES) == [".ptsm", ".gdb", ".slpk", ".obj", ".kmz", ".dae", ".skp", ".3dml"]
    assert save_as.filters().split(";;") == list(save_as.SAVE_TYPES.values())
    assert all(f"(*{ext})" in line for ext, line in save_as.SAVE_TYPES.items())


def test_the_typed_extension_wins_else_the_chosen_type():
    skp_line = save_as.SAVE_TYPES[".skp"]
    assert save_as.ext_for("C:/a/church", skp_line) == ".skp"
    assert save_as.ext_for("C:/a/church.SKP", "") == ".skp"
    assert save_as.ext_for("C:/a/church.obj", skp_line) == ".obj"  # typed on purpose
    assert save_as.ext_for("C:/a/st.peter", save_as.SAVE_TYPES[".gdb"]) == ".gdb"  # a dot in the name
    assert save_as.ext_for("C:/a/church", "") == ".ptsm"
    assert save_as.with_ext("C:/a/st.peter", ".gdb") == "C:/a/st.peter.gdb"
    assert save_as.with_ext("C:/a/x.KMZ", ".kmz") == "C:/a/x.KMZ"


def test_ask_path_adds_the_chosen_types_extension(host, monkeypatch):
    seen = {}

    def fake(parent, title, name, filters, selected):
        seen.update(title=title, name=name, filters=filters, selected=selected)
        return "C:/out/church", save_as.SAVE_TYPES[".slpk"]

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(fake))
    assert save_as.ask_path(host) == ("C:/out/church.slpk", ".slpk")
    assert seen["title"] == "Save as" and seen["name"].endswith(".ptsm")
    assert seen["filters"] == save_as.filters() and seen["selected"] == save_as.SAVE_TYPES[".ptsm"]
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a: ("", "")))
    assert save_as.ask_path(host) == ("", "")


def test_the_project_and_the_3d_model_formats_are_written(host, tmp_path):
    save_as.save_as(host, tmp_path / "site", ".ptsm")
    assert Project.open(tmp_path / "site.ptsm").buildings
    save_as.save_as(host, tmp_path / "site.obj")
    assert (tmp_path / "site.obj").stat().st_size > 0
    if collada_available():
        save_as.save_as(host, tmp_path / "site.dae")
        assert b"COLLADA" in (tmp_path / "site.dae").read_bytes()[:400]
    assert not host.errors
    assert host.cmd_bar.lines[0] == "Saved site.ptsm" and "Saved site.obj" in host.cmd_bar.lines


def test_map_formats_need_the_place_on_earth_then_are_written(host, tmp_path):
    with pytest.raises(LocationError):
        save_as.save_as(host, tmp_path / "site.kmz")
    host.project.set_location(lat=1.55, lon=110.35)
    save_as.save_as(host, tmp_path / "site.kmz")
    assert zipfile.ZipFile(tmp_path / "site.kmz").namelist()[0] == "doc.kml"
    save_as.save_as(host, tmp_path / "site.slpk")
    assert (tmp_path / "site.slpk").stat().st_size > 0
    pytest.importorskip("pyogrio")
    save_as.save_as(host, tmp_path / "site.gdb")
    save_as.save_as(host, tmp_path / "site.gdb")  # replaced (asked first in the real window)
    assert (tmp_path / "site.gdb").is_dir()


def test_skp_needs_the_sketchup_sdk_and_is_saved_centred(host, tmp_path, monkeypatch):
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    monkeypatch.setitem(features.DEFAULTS, "skp_open", False)  # the old path: the SDK is required
    monkeypatch.setattr(skp, "status", lambda: (False, "Needs the SketchUp C SDK."))
    with pytest.raises(skp.SketchUpUnavailable, match="SDK"):
        save_as.save_as(host, tmp_path / "site.skp")
    calls = []
    monkeypatch.setattr(skp, "status", lambda: (True, "SketchUp SDK found"))
    monkeypatch.setattr(host.project, "export_3d", lambda path, georeferenced=False: calls.append(
        (path, georeferenced)))
    host.georef = QtWidgets.QCheckBox()
    host.georef.setChecked(True)
    save_as.save_as(host, tmp_path / "site.skp")
    save_as.save_as(host, tmp_path / "site.obj")
    assert calls == [(str(tmp_path / "site.skp"), False), (str(tmp_path / "site.obj"), True)]


def test_an_unknown_extension_is_refused(host, tmp_path):
    save_as.save_as(host, tmp_path / "site.fbx")
    assert host.errors and "FBX" not in host.errors[0] and "SKP" in host.errors[0]
