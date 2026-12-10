"""One Export window: tick the formats, pick a folder and a name, export them all in one go."""
import zipfile

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.loaders import collada_available
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui.export_dialog import EXPORT_KINDS, ExportDialog, write_exports


def _project(located=True, offset=None):
    prj = Project()
    prj.new_scene()
    if offset is not None:
        prj.offset = np.array(offset, float)
    if located:
        prj.set_location(lat=3.139, lon=101.687)
    prj.add_building(box(0, 0, 10, 6), 5.0, base_z=0.0)
    prj.build_3d()
    return prj


def _dialog(tmp_path, ticks=(".obj",), name="house", located=True, offset=None):
    dlg = ExportDialog(_project(located, offset))
    for ext, cb in dlg.formats.items():
        cb.setChecked(ext in ticks)
    dlg.folder.setText(str(tmp_path))
    dlg.name.setText(name)
    dlg.refresh()
    return dlg


def test_the_window_offers_the_six_formats(qapp, tmp_path):
    dlg = _dialog(tmp_path)
    assert tuple(dlg.formats) == EXPORT_KINDS == (".obj", ".dae", ".kmz", ".gdb", ".slpk", ".3dml")


def test_targets_name_every_file(qapp, tmp_path):
    dlg = _dialog(tmp_path, ticks=(".obj", ".gdb"), name="house")
    assert dlg.targets() == [tmp_path / "house.obj", tmp_path / "house.gdb", tmp_path / "house.gdb.zip"]
    dlg.zip_gdb.setChecked(False)
    assert dlg.targets() == [tmp_path / "house.obj", tmp_path / "house.gdb"]


def test_map_formats_ask_for_the_place_in_the_window_not_in_a_popup(qapp, tmp_path):
    dlg = _dialog(tmp_path, ticks=(".gdb",), located=False)
    assert dlg.place_note.isVisibleTo(dlg) and dlg.place_btn.isVisibleTo(dlg) and not dlg.export_btn.isEnabled()
    dlg.formats[".gdb"].setChecked(False)
    dlg.formats[".obj"].setChecked(True)
    dlg.refresh()
    assert not dlg.place_note.isVisibleTo(dlg) and dlg.export_btn.isEnabled()
    assert dlg.export_btn.text() == "Export 1 file"


def test_the_files_that_will_be_replaced_are_listed(qapp, tmp_path):
    (tmp_path / "house.obj").write_text("x")
    dlg = _dialog(tmp_path, ticks=(".obj",), name="house")
    assert "house.obj" in dlg.replace_note.text() and dlg.export_btn.text() == "Replace and export 1 file"


def test_nothing_ticked_or_no_folder_cannot_export(qapp, tmp_path):
    dlg = _dialog(tmp_path, ticks=())
    assert not dlg.export_btn.isEnabled()
    dlg = _dialog(tmp_path / "missing", ticks=(".obj",))
    assert not dlg.export_btn.isEnabled()


def test_the_choice_is_remembered(qapp, tmp_path):
    dlg = _dialog(tmp_path, ticks=(".kmz", ".slpk"))
    dlg.zip_gdb.setChecked(False)
    dlg.remember()
    again = ExportDialog(_project())
    assert [e for e, cb in again.formats.items() if cb.isChecked()] == [".kmz", ".slpk"]
    assert again.folder.text() == str(tmp_path) and not again.zip_gdb.isChecked()


def test_real_world_coordinates_are_offered_only_with_an_offset(qapp, tmp_path):
    plain = _dialog(tmp_path)
    assert not plain.real_coords.isVisibleTo(plain)
    dlg = _dialog(tmp_path, offset=(450000.0, 170000.0, 0.0))
    assert dlg.real_coords.isVisibleTo(dlg)


def test_the_geodatabase_zip_unzips_to_one_gdb_folder(qapp, tmp_path):
    dlg = _dialog(tmp_path, ticks=(".gdb",), name="house")
    written = write_exports(dlg.project, dlg.choice())
    assert written == [tmp_path / "house.gdb", tmp_path / "house.gdb.zip"] and (tmp_path / "house.gdb").is_dir()
    with zipfile.ZipFile(tmp_path / "house.gdb.zip") as z:
        names = z.namelist()
    assert names and all(n.startswith("house.gdb/") for n in names)
    assert len(names) == len(list((tmp_path / "house.gdb").iterdir()))


@pytest.mark.skipif(not collada_available(), reason="pycollada is not installed")
def test_every_format_is_written_and_old_ones_replaced(qapp, tmp_path):
    (tmp_path / "house.obj").write_text("old")
    dlg = _dialog(tmp_path, ticks=[k for k in EXPORT_KINDS if k != ".3dml"], name="house")  # 3DML: test_skyline_3dml
    written = write_exports(dlg.project, dlg.choice())
    assert [p.name for p in written] == ["house.obj", "house.dae", "house.kmz", "house.gdb", "house.gdb.zip",
                                         "house.slpk"]
    assert all(p.exists() and (p.is_dir() or p.stat().st_size > 0) for p in written)
    assert (tmp_path / "house.obj").read_text() != "old"
    write_exports(dlg.project, dlg.choice())  # again: the geodatabase is replaced, not refused


def test_an_error_names_the_format(qapp, tmp_path):
    dlg = _dialog(tmp_path, ticks=(".kmz",), located=False)
    with pytest.raises(ValueError, match="KMZ"):
        write_exports(dlg.project, dlg.choice())
