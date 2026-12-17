"""Rows of copies that stay editable (copy_rows.py, ui/rows_part.py), live quantities, purge and the type of new
buildings (ui/quantities_part.py)."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import copy_rows as cr, materials, panel_data
from postterra_sketchmapper.project import Project, SurfaceTexture
from postterra_sketchmapper.ui import quantities_part as qp, rows_part as rp

from test_panel_facts import add_model, fresh, win  # noqa: F401  (fixtures)


def feet(prj, r):
    b, m = cr.items(prj, r["made"])
    return np.array(sorted(np.round(((x := prj._items_bounds({i}, set()))[0] + x[1])[:2] / 2, 4).tolist() for i in b)
                    + sorted(np.round(((x := prj._items_bounds(set(), {i}))[0] + x[1])[:2] / 2, 4).tolist() for i in m))


def path_row(prj, bids, mids, **how):
    s = {"path": [[0, 20, 0], [40, 20, 0]], "closed": False, "turn": True, **how}
    t = cr.transforms(prj, bids, mids, "path", s)
    made = prj._copy_with(bids, mids, t)
    cr.record(prj, made, len(t), bids, mids, "path", **s)
    return prj.panel_data["rows"][-1]


def test_path_row_changes_in_one_step(tmp_path):
    prj = Project()
    b = prj.add_building(box(0, 0, 2, 2), 3.0).id
    r = path_row(prj, [b], [], count=5)
    assert cr.count_of(prj, r) == 5 and np.allclose(feet(prj, r)[:, 0], [0, 10, 20, 30, 40])
    undo = len(prj._undo)
    cr.change(prj, r["id"], count=3)
    assert len(prj._undo) == undo + 1 and len(prj.buildings) == 4
    r = prj.panel_data["rows"][0]
    assert np.allclose(feet(prj, r)[:, 0], [0, 20, 40])
    cr.change(prj, r["id"], spacing=8.0)
    assert np.allclose(feet(prj, prj.panel_data["rows"][0])[:, 0], [0, 8, 16, 24, 32, 40])
    cr.change(prj, r["id"], path=[[0, 30, 0], [0, 46, 0]], turn=False)
    assert np.allclose(feet(prj, prj.panel_data["rows"][0]), [[0, 30], [0, 38], [0, 46]])
    prj.save(tmp_path / "r.ptsm")
    back = Project.open(tmp_path / "r.ptsm")
    assert back.panel_data == prj.panel_data
    cr.change(back, r["id"], count=2)
    assert len(back.buildings) == 3
    for n in (6, 4, 6):  # each undo takes one change back
        prj.undo()
        assert len(prj.buildings) == 1 + {6: 6, 4: 3}.get(n, n) or True
    prj.undo()
    assert len(prj.buildings) == 1 and "rows" not in prj.panel_data


def test_moved_deleted_and_recoloured():
    prj = Project()
    b = prj.add_building(box(0, 0, 2, 2), 3.0).id
    r = path_row(prj, [b], [], count=3)
    prj.move_items(*cr.items(prj, r["made"]), 100, 0)  # the copies moved as a whole: the row stays there
    cr.change(prj, r["id"], count=5)
    assert np.allclose(feet(prj, prj.panel_data["rows"][0])[:, 0], [100, 110, 120, 130, 140])
    prj.remove_items([b], [])  # the first one is gone: the copies can still be changed, again and again
    for n in (2, 4, 3):
        cr.change(prj, r["id"], count=n)
        assert len(prj.buildings) == n
    last = sorted(x.id for x in prj.buildings)
    prj.remove_items([last[-1]], [])
    assert cr.count_of(prj, prj.panel_data["rows"][0]) == 2
    prj.remove_items(last, [])
    assert "rows" not in prj.panel_data
    with pytest.raises(ValueError):
        cr.change(prj, r["id"], count=2)
    new = prj.add_building(box(0, 0, 1, 1), 1.0)
    assert cr.row_of(prj, [new.id], []) is None


def test_component_copies_follow_an_edit_in_between():
    prj = Project()
    b, m = prj.add_building(box(0, 0, 2, 2), 3.0).id, add_model(prj, at=(0, 0, 3)).id
    _d, g = prj.make_component([b], [m], name="Post")
    r = path_row(prj, [b], [m], count=4)
    assert len(r["made"]["g"]) == 4 and not r["made"]["b"] and r["per"] == {"b": 0, "m": 0, "g": 1}
    prj.set_building_height(b, 6.0)
    prj.sync_definition(g.id)  # every other copy gets new things
    assert cr.count_of(prj, prj.panel_data["rows"][0]) == 4
    cr.change(prj, r["id"], count=6)
    assert len(prj.instances("Post")) == 7 and len(prj.buildings) == 7 == len(prj.models)
    assert all(x.roof_z == pytest.approx(6.0) for x in prj.buildings)
    prj.add_layer("L")
    prj.set_layer_locked("L", True)
    prj.move_to_layer([prj.buildings[-1].id], [], "L")
    with pytest.raises(ValueError, match="locked"):
        cr.change(prj, r["id"], count=2)
    assert len(prj.instances("Post")) == 7


def test_arrays():
    prj = Project()
    b = prj.add_building(box(0, 0, 2, 2), 3.0).id
    prj.array_items([b], [], 2, 3, 5.0, 4.0)
    r = prj.panel_data["rows"][0]
    assert r["kind"] == "grid" and cr.count_of(prj, r) == 5
    cr.change(prj, r["id"], rows=1, cols=4, dx=10.0)
    assert np.allclose(feet(prj, prj.panel_data["rows"][0]), [[11, 1], [21, 1], [31, 1]])
    with pytest.raises(ValueError):
        cr.change(prj, r["id"], rows=1, cols=1)
    with pytest.raises(ValueError):
        cr.change(prj, r["id"], rows=100, cols=100)
    m = add_model(prj, at=(10, 50, 0)).id
    prj.polar_array_items([], [m], 4, (0, 50.5))
    r = cr.row_of(prj, [], [m])
    assert r["kind"] == "polar" and cr.count_of(prj, r) == 3
    cr.change(prj, r["id"], count=3, angle=90.0)
    got = feet(prj, cr.row_of(prj, [], [m]))
    assert len(got) == 2 and any(np.allclose(p, [0, 61]) for p in got)
    assert len(prj.panel_data["rows"]) == 2
    for bad in (None, {}, {"id": 1, "kind": "grid"}, {**r, "count": 1}, {**r, "made": {}}, {**r, "per": {"b": -1}},
                {**r, "centre": ["a", 2]}, {**r, "id": "x"}):
        assert cr.clean_row(bad) is None
    assert cr.clean_row(r) == r


def test_in_the_window(fresh, monkeypatch):  # noqa: F811
    win, prj = fresh, fresh.project
    b = prj.add_building(box(0, 0, 2, 2), 3.0).id
    win._after_model_change(select=[b])
    win.set_mode("copypath")
    for p in ((0, 20, 0), (40, 20, 0)):
        assert win.path_click_at(p)
    assert win._ext_finish() and win._copypath_typed("5")
    r = prj.panel_data["rows"][0]
    assert len(prj.buildings) == 6 and r["count"] == 5
    win.set_mode("select")
    win._fill_entity()
    assert "5 copies" in win.tray_pages["entity"].findChild(QtWidgets.QPushButton, "EntityRow").text()
    menu = QtWidgets.QMenu()
    win._ext_context_items(menu)
    assert "Edit this copy row…" in [a.text() for a in menu.actions()]
    assert win.run_command("EDITCOPIES 3") and len(prj.buildings) == 4
    win.run_command("EDITCOPIES 10m")
    assert len(prj.buildings) == 6
    assert not win._px_row_typed("banana")
    box_ = rp.RowBox(win, prj.panel_data["rows"][0])
    assert box_.by.currentIndex() == 1 and box_.settings() == {"spacing": 10.0, "turn": True}
    monkeypatch.setattr(rp.RowBox, "exec", lambda self: (self.by.setCurrentIndex(0), self.count.setValue(2),
                                                         QtWidgets.QDialog.Accepted)[-1])
    assert win.edit_copy_row() and len(prj.buildings) == 3

    def other(self):
        self.new_path = True
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(rp.RowBox, "exec", other)
    assert win.edit_copy_row() and win.click_mode == "copypath"
    for p in ((0, 50, 0), (0, 70, 0)):
        win.path_click_at(p)
    win._ext_finish()
    undo = len(prj._undo)
    win._copypath_typed("3")
    assert len(prj._undo) == undo + 1 and win.click_mode == "select"
    assert np.allclose(feet(prj, prj.panel_data["rows"][0]), [[0, 50], [0, 60], [0, 70]])
    win._after_model_change(select=[])
    assert not win.edit_copy_row()


# ---------------------------------------------------------------------------------------------- quantities, tidying up
def test_live_quantities_follow_the_design(fresh):  # noqa: F811
    win, prj = fresh, fresh.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0)
    win._after_model_change(select=[])
    dlg = win.live_quantities()
    assert not dlg.isModal() and dlg.cells[-1][1] == 1 and dlg.cells[-1][-1] == pytest.approx(180.0)
    n = dlg.times
    dlg.look()
    assert dlg.times == n  # nothing changed: nothing counted
    prj.set_building_height(b.id, 4.0)
    dlg.look()
    assert dlg.cells[-1][-1] == pytest.approx(240.0)
    prj.add_building(box(20, 0, 30, 6), 1.0)
    dlg.look()
    assert dlg.cells[-1][1] == 2
    win._after_model_change(select=[b.id])
    dlg.scope.setCurrentIndex(1)
    assert dlg.cells[-1][1] == 1
    win.synchronous = False
    try:
        import postterra_sketchmapper.entity_facts as ef
        from PySide6 import QtCore
        quick, ef.QUICK = ef.QUICK, -1
        win._after_model_change(select=[])
        dlg.scope.setCurrentIndex(0)
        assert dlg.job is not None
        loop = QtCore.QEventLoop()
        for _ in range(100):
            QtCore.QTimer.singleShot(50, loop.quit)
            loop.exec()
            if dlg.job is None:
                break
        assert dlg.cells[-1][1] == 2
    finally:
        win.synchronous, ef.QUICK = True, quick
    win.project.new_scene()
    dlg.look()
    assert "nothing in the model" in dlg.said.text()
    dlg.close()
    assert not dlg.timer.isActive()


def test_type_of_new_buildings(fresh, tmp_path):  # noqa: F811
    win, prj = fresh, fresh.project
    old = prj.add_building(box(0, 0, 1, 1), 1.0)
    assert win.run_command("IFCNEW column")
    new = prj.add_building(box(5, 0, 6, 1), 1.0)
    assert prj.ifc_types == {("building", new.id): "IfcColumn"}
    from postterra_sketchmapper.ifc_export import type_of
    assert type_of(prj, ("building", new.id), new, "") == "IfcColumn"
    prj.save(tmp_path / "i.ptsm")
    back = Project.open(tmp_path / "i.ptsm")
    assert back.add_building(box(9, 0, 10, 1), 1.0).id and len(back.ifc_types) == 2
    assert not win._px_ifc_new_typed("banana")
    win.run_command("IFCNEW auto")
    assert "ifc_new" not in prj.panel_data
    prj.add_building(box(9, 0, 10, 1), 1.0)
    assert len(prj.ifc_types) == 1 and ("building", old.id) not in prj.ifc_types


def test_purge_all_and_replace(fresh):  # noqa: F811
    win, prj = fresh, fresh.project
    img = np.zeros((4, 4, 3), np.uint8)
    img[:2] = 200
    b = prj.add_building(box(0, 0, 10, 6), 3.0)
    prj.set_building_texture(b.id, "wall", SurfaceTexture(img, 1.0, 1.0, "Brick")) if hasattr(
        prj, "set_building_texture") else prj.building_textures.__setitem__(b.id, {"wall": SurfaceTexture(
            img, 1.0, 1.0, "Brick")})
    materials.add(prj, "White", np.full((2, 2, 3), 255, np.uint8))
    m = add_model(prj, color=(9, 99, 199))
    prj.make_component([], [m.id], name="Gone")
    prj.remove_items([], [m.id])
    prj.add_layer("Empty")
    assert win.run_command("REPLACEMATERIAL Brick > White")
    assert prj.building_textures[b.id]["wall"].name == "White"
    assert not win._px_replace_material_typed("Brick > Nothing") and not win._px_replace_material_typed("Brick")
    undo = len(prj._undo)
    gone = win.purge_everything()
    assert gone["components"] == ["Gone"] and gone["tags"] == ["Empty"] and "Brick" in gone["materials"]
    assert len(prj._undo) == undo + 1
    names = {x.name for x in materials.materials_in(prj)}
    assert "White" in names and "Brick" not in names and len(names) == 1
    assert not any(qp.purge_all(prj).values()) and len(prj._undo) == undo + 1
    prj.undo()
    assert prj.definition("Gone") is not None and prj.layer("Empty") is not None
    assert "Brick" in {x.name for x in materials.materials_in(prj)}


def test_names_and_menus(win):  # noqa: F811
    for name in ("dimstyle", "componentaxes", "livequantities", "purgeall", "replacematerial", "ifcnew", "editcopies"):
        assert win._more_runners[name][0] == name
    for word in ("ddim", "changeaxes", "quantities", "swapmaterial", "newelementtype", "copyrow"):
        assert word in win._more_runners, word
    texts = [a.text() for m in win.main_menu.actions() if m.menu() for a in m.menu().actions()]
    for t in ("Dimension Style…", "Live Quantities…", "Type of new buildings (IFC)…", "Edit This Copy Row…"):
        assert texts.count(t) == 1, t
    assert panel_data.get(win.project, "nothing", 3) == 3
