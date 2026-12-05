"""Import File Geodatabase in the window (ui/maptools.py): the folder picker, the report, errors."""
import pytest
from PySide6 import QtWidgets

pytest.importorskip("pyogrio")

from test_gdb_import import _design  # noqa: E402
from test_ui_maptools import Host  # noqa: E402


class GdbHost(Host):
    """The map mixin plus what the import report uses."""

    def __init__(self):
        super().__init__()
        self.new_h = QtWidgets.QDoubleSpinBox(maximum=500, value=6.0)
        self.selected_models, self.changes, self.remembered, self.steps = set(), [], [], []

    def _remember_file(self, path):
        self.remembered.append(path)

    def _after_model_change(self, select=None):
        self.changes.append(select)

    def _model_selection_changed(self):
        pass

    def _update_info(self):
        pass

    def reset_view(self):
        pass

    def go_to_step(self, n):
        self.steps.append(n)


@pytest.fixture
def host(qapp):
    w = GdbHost()
    yield w
    w.deleteLater()


def test_choosing_the_gdb_folder_brings_in_its_buildings_and_models_and_says_so(host, tmp_path, monkeypatch):
    _design(tmp_path).export_map(tmp_path / "site.gdb")
    asked = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: asked.append(a[1]) or str(tmp_path / "site.gdb"))
    host.import_gdb_dialog()
    assert asked and ".gdb folder" in asked[0]
    prj = host.project
    assert len(prj.buildings) == 3 and len(prj.models) == 2 and prj.location.epsg == 32633
    assert host.cmd_bar.lines[0] == "Imported 2 3D models and 3 buildings from site.gdb · Ctrl+Z to undo"
    assert any("same buildings as the outlines" in line for line in host.cmd_bar.lines)
    assert host.changes == [[b.id for b in prj.buildings]] and host.selected_models == {m.id for m in prj.models}
    assert host.remembered == [str(tmp_path / "site.gdb")] and host.steps == [1] and not host.errors


def test_a_folder_that_is_not_a_geodatabase_is_said_and_cancel_does_nothing(host, tmp_path, monkeypatch):
    (tmp_path / "photos").mkdir()
    host.import_gdb_dialog(tmp_path / "photos")
    assert host.errors and host.errors[0].startswith("Couldn't import photos: photos is not a File Geodatabase")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *a, **k: "")
    host.import_gdb_dialog()
    assert not host.project.buildings and len(host.errors) == 1


def test_outlines_with_no_height_get_the_new_height(host, tmp_path):
    from test_gdb_import import _lonlat_square, _wkb_polygon, _write

    gdb = tmp_path / "plots.gdb"
    _write(gdb, "Plots", [_wkb_polygon([_lonlat_square(110.344, 1.558, 12.0)])], "Polygon", {"LOT": ["A1"]},
           "EPSG:4326")
    host.new_h.setValue(11.0)
    host.import_gdb_dialog(gdb)
    b = host.project.buildings[0]
    assert b.roof_z - b.base_z == pytest.approx(11.0)
    assert any("made 11 m tall" in line for line in host.cmd_bar.lines)
