"""Export only the selection (part_export.py) and the 3D DXF and selection entries of the File menu."""
import ezdxf
import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon

from postterra_sketchmapper import export_nodes, gui, part_export
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project


def design():
    p = Project()
    p.add_layer("Hidden")
    a = p.add_building(Polygon([(0, 0), (8, 0), (8, 6), (0, 6)]), 5)
    b = p.add_building(Polygon([(20, 0), (28, 0), (28, 6), (20, 6)]), 4)
    made = []
    for k in range(3):
        box = trimesh.creation.box((1, 2, 3))
        box.apply_translation((k * 5, -10, 1.5))
        made.append(p._add_geo_model(f"Box{k}", [MeshPart(np.asarray(box.vertices), np.asarray(box.faces),
                                                          color=(10, 200, 30), name="box")], "x", None))
    p.make_group([a.id], [made[0].id], "Pair")
    return p, a, b, made


def test_only_the_chosen_things_and_the_open_project_stays():
    p, a, b, made = design()
    before = (len(p.buildings), len(p.models), len(p.groups), p._rev, p.has_unsaved_changes)
    q = part_export.only(p, [a.id], [made[1].id])
    assert [x.id for x in q.buildings] == [a.id] and [m.id for m in q.models] == [made[1].id]
    assert {n.name for n in export_nodes.scene_nodes(q)} == {export_nodes.building_name(a), "Box1"}
    assert before == (len(p.buildings), len(p.models), len(p.groups), p._rev, p.has_unsaved_changes)
    assert len(p.group_items(p.groups[0].id)[1]) == 1 and not q.groups or q.groups[0].models == []
    with pytest.raises(ValueError, match="Select"):
        part_export.only(p, [], [])


@pytest.mark.parametrize("ext", [".obj", ".glb", ".skp", ".ifc", ".fbx", ".usdz", ".html", ".dxf", ".stl"])
def test_every_kind_is_written(tmp_path, ext):
    p, a, b, made = design()
    q = part_export.only(p, [b.id], [made[2].id])
    path = tmp_path / f"part{ext}"
    part_export.write(q, path)
    assert path.stat().st_size > 200
    if ext in (".glb", ".obj", ".stl"):
        t = trimesh.load(path, force="mesh")
        assert t.volume == pytest.approx(8 * 6 * 4 + 6, rel=1e-3)
    with pytest.raises(ValueError, match="Can't export"):
        part_export.write(q, tmp_path / "x.xyz")


@pytest.fixture
def win(qapp):
    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_the_window_exports_the_selection_and_the_faces(win, tmp_path, monkeypatch):
    from PySide6 import QtWidgets

    p, a, b, made = design()
    win._project_opened(p)
    win.selected_models = set()
    with pytest.raises(RuntimeError, match="Select"):
        win.run_command(f'exportselection "{tmp_path / "s.glb"}"')
    win._after_model_change(select=[b.id])
    win.run_command(f'exportselection "{tmp_path / "s.glb"}"')
    assert trimesh.load(tmp_path / "s.glb", force="mesh").volume == pytest.approx(8 * 6 * 4, rel=1e-3)
    flat = next(f"{n} (*{e})" for n, e, _w in part_export.kinds() if "flat" in n)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "flat"), flat))
    win._fx_export_selection()
    doc = ezdxf.readfile(tmp_path / "flat.dxf")
    assert len(doc.modelspace()) >= 1 and not doc.modelspace().query("3DFACE")
    assert len(win.project.buildings) == 2
    win.run_command(f'dxffaces 3dface {tmp_path / "f.dxf"}')
    assert len(ezdxf.readfile(tmp_path / "f.dxf").modelspace().query("3DFACE")) == 12 * 5


def test_the_export_window_has_the_box(win, tmp_path):
    from postterra_sketchmapper.ui.export_dialog import ExportDialog

    p, a, b, made = design()
    win._project_opened(p)
    win.bld_list.clearSelection()
    win.selected_models = set()
    assert ExportDialog(p, win).only_selected.isHidden()
    win._after_model_change(select=[b.id])
    dlg = ExportDialog(p, win)
    assert not dlg.only_selected.isHidden() and dlg.choice()["only_selected"] is False
    dlg.only_selected.setChecked(True)
    win.export_all({**dlg.choice(), "kinds": [".obj"], "folder": str(tmp_path), "name": "one", "zip_gdb": False})
    assert trimesh.load(tmp_path / "one.obj", force="mesh").volume == pytest.approx(8 * 6 * 4, rel=1e-3)
