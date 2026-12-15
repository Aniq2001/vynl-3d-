"""Regression tests for application-wide bug fixes (export UTF-8, atomic save, dropEvent URLs, timer safety)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtCore
from shapely.geometry import box

from postterra_sketchmapper import design_sw_geo as geo
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import export as exp
from postterra_sketchmapper.project import Project


def _tri_object(name: str = "tri", color=(200, 120, 80)) -> exp.SceneObject:
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], float)
    f = np.array([[0, 1, 2]], np.int64)
    return exp.SceneObject(name=name, vertices=v, faces=f, color=color)


def test_export_writes_utf8_even_under_ascii_default_encoding(tmp_path, monkeypatch):
    """Exporting OBJ/MTL, DXF, GeoJSON, and OFF explicitly passes encoding='utf-8' (no cp1252 crash on Windows)."""
    orig_write_text = Path.write_text

    def strict_write_text(self, data, encoding=None, errors=None, newline=None):
        assert encoding == "utf-8", f"{self.name}: write_text called without encoding='utf-8'"
        return orig_write_text(self, data, encoding=encoding, errors=errors, newline=newline)

    monkeypatch.setattr(Path, "write_text", strict_write_text)

    obj = _tri_object(name="福德祠 Temple — 1")
    exp.export_obj([obj], tmp_path / "庙_model.obj")
    assert "福德祠" in (tmp_path / "庙_model.obj").read_text(encoding="utf-8")
    assert "福德祠" in (tmp_path / "庙_model.mtl").read_text(encoding="utf-8")

    exp.export_mesh([obj], tmp_path / "庙_model.off")
    assert (tmp_path / "庙_model.off").read_text(encoding="utf-8").startswith("OFF\n")

    prj = Project()
    b = prj.add_building(box(0, 0, 5, 4), 3.0)
    b.name = "廟宇 — Main"
    exp.export_dxf(prj.buildings, tmp_path / "footprints.dxf", layer="廟宇")
    exp.export_dxf_3d(prj.buildings, tmp_path / "outlines3d.dxf")
    exp.export_geojson(prj.buildings, tmp_path / "footprints.geojson")
    exp.export_geojson_3d(prj.buildings, tmp_path / "outlines3d.geojson")


def test_gltf_scene_accepts_four_channel_color_safely(tmp_path):
    """A 4-tuple RGBA color on SceneObject must not break PBRMaterial(baseColorFactor)."""
    obj = _tri_object(name="rgba_box", color=(180, 90, 40, 255))
    exp.export_glb([obj], tmp_path / "rgba.glb")
    assert (tmp_path / "rgba.glb").stat().st_size > 0


def test_project_save_is_atomic_on_write_failure(tmp_path, monkeypatch):
    """If saving fails mid-write, an existing .ptsm file stays completely intact and no temp file is left behind."""
    path = tmp_path / "design.ptsm"
    prj = Project()
    prj.add_building(box(0, 0, 10, 8), 6.0)
    prj.save(path)
    original_bytes = path.read_bytes()

    prj.add_building(box(12, 0, 20, 8), 5.0)
    from postterra_sketchmapper import projectzip

    def boom(*_a, **_kw):
        raise OSError("disk full")

    monkeypatch.setattr(projectzip.ZipWriter, "model", boom)
    ds.place_model(prj, "cross_budded", (0.0, 0.0, 0.0))

    with pytest.raises(OSError, match="disk full"):
        prj.save(path)

    assert path.read_bytes() == original_bytes
    assert list(tmp_path.glob("*.tmp")) == []


def test_drop_event_ignores_non_local_urls():
    """Dropping a web URL (empty toLocalFile) must not pass '.' to open_many."""
    from postterra_sketchmapper.gui import MainWindow

    opened = []
    fake_win = SimpleNamespace(
        lib_list=object(),
        open_many=lambda files, fn: opened.extend(files),
        open_dropped=lambda *_a: None,
    )
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl("https://example.com/model.skp")])
    ev = SimpleNamespace(source=lambda: None, mimeData=lambda: mime)
    MainWindow.dropEvent(fake_win, ev)
    assert opened == []


def test_splash_call_later_ignores_deleted_card(qapp):
    """A delayed splash callback after C++ deletion must safely no-op."""
    from postterra_sketchmapper.ui.splash import StartCard

    card = StartCard("light", animate=False)
    cb = card._call_later("_close")
    card.close()
    card.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    cb()  # must not raise RuntimeError or crash


def test_crescent_finial_handles_zero_or_negative_balls():
    """add_crescent_finial guards balls <= 0 without negative/degenerate bulb fractions."""
    for balls in (0, -1, 3):
        m = ds._Mesh()
        geo.add_crescent_finial(m, (212, 170, 60), 0.0, 0.0, 0.0, 1.5, balls=balls)
        parts = m.parts("finial")
        assert len(parts) >= 1
        V = np.vstack([p.vertices for p in parts])
        assert float(V[:, 2].min()) >= -0.05
