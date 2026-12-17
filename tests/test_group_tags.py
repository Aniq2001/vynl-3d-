"""Tags on groups and component copies (group_tags.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import group_tags as gt, model_report, quick_ops as qo
from postterra_sketchmapper.project import Project

from test_panel_facts import add_model, fresh, win  # noqa: F401  (fixtures)


def design():
    """A building and a model in a group, a building beside them."""
    prj = Project()
    a, b = prj.add_building(box(0, 0, 10, 6), 3.0), prj.add_building(box(20, 0, 30, 6), 3.0)
    m = add_model(prj, at=(0, 10, 0))
    prj.add_layer("House")
    prj.add_layer("Walls")
    g = prj.make_group([a.id], [m.id], "G")
    return prj, a.id, b.id, m.id, g


def test_a_groups_tag_hides_and_locks_what_is_in_it(tmp_path):
    prj, a, b, m, g = design()
    prj.move_to_layer([a], [], "Walls")
    assert gt.put(prj, [a], [m], "House") == 2
    g = prj.group(g.id)
    assert g.tag == "House" and prj.building(a).layer == "Walls" and prj.model(m).layer == "0"
    assert gt.on_tag(prj, "House") == ({a}, {m}) and gt.on_tag(prj, "Walls") == ({a}, set())
    assert gt.tag_of(prj, "building", a) == "Walls" and gt.tag_of(prj, "model", m) == "House"
    prj.set_layer_visible("House", False)
    assert prj.hidden_items() == ({a}, {m})
    prj.set_layer_visible("House", True)
    prj.set_layer_visible("Walls", False)
    assert prj.hidden_items() == ({a}, set())
    prj.set_layer_visible("Walls", True)
    prj.set_layer_locked("House", True)
    assert prj.locked_items() == ({a}, {m})
    prj.remove_items([a], [])
    assert prj.building(a) is not None
    prj.undo()
    prj.set_layer_locked("House", False)
    back = None
    for back in (Project.from_dict(prj.to_dict()), (prj.save(tmp_path / "t.ptsm"), Project.open(tmp_path / "t.ptsm"))[1]):
        assert back.groups[0].tag == "House"
    prj.rename_layer("House", "Home")
    assert prj.group(g.id).tag == "Home"
    prj.remove_layer("Home")
    assert prj.group(g.id).tag == ""
    prj.undo()
    prj.undo()
    assert prj.group(g.id).tag == "House"
    doc = prj.to_dict()
    doc["layers"] = []
    assert Project.from_dict(doc).layer("House") is not None


def test_things_put_on_a_tag_the_old_way():
    prj, a, b, m, g = design()
    prj.move_to_layer([a], [m], "House")  # as before groups had tags
    assert gt.of_group(prj, prj.group(g.id)) == "House"
    gt.put(prj, [a], [m], "Walls")
    assert prj.group(g.id).tag == "Walls" and prj.building(a).layer == "0" == prj.model(m).layer
    gt.put(prj, [a, b], [m], "0")
    assert prj.group(g.id).tag == "" and gt.shown(prj) == ({a: "0", b: "0"}, {m: "0"})
    gt.put(prj, [a], [], "Walls", context=g.id)  # inside the open group: the thing itself
    assert prj.building(a).layer == "Walls" and not prj.group(g.id).tag


def test_components_copies_and_groups_in_groups():
    prj, a, b, m, g = design()
    gt.put(prj, [a], [m], "Walls")
    outer_d, outer = prj.make_component([a, b], [m], name="Block")
    assert gt.tag_of(prj, "model", m) == "Walls"
    gt.put(prj, [a, b], [m], "House")
    assert prj.group(outer.id).tag == "House" and prj.group(g.id).tag == "Walls"
    assert gt.tag_of(prj, "building", b) == "House" and gt.tag_of(prj, "building", a) == "Walls"
    nb, nm = prj.copy_items([a, b], [m], 0, 40)
    assert gt.on_tag(prj, "House") == ({a, b, *nb}, {m, *nm})
    new = prj.place_component("Block", np.eye(4))  # its inner group has its tag, the copy itself none
    bids, mids = prj.group_items(new.id)
    assert prj.group(new.id).tag == "" and {gt.tag_of(prj, "model", i) for i in mids} == {"Walls"}
    prj.rename_layer("Walls", "Shell")
    assert "Shell" in gt.names_in(prj.definition("Block").content)
    again = prj.place_component("Block", np.eye(4))
    assert {gt.tag_of(prj, "model", i) for i in prj.group_items(again.id)[1]} == {"Shell"}
    assert prj.layer("Walls") is None
    assert qo.purge_unused(prj)["tags"] == []
    b_, m_, kids = prj.explode(outer.id)
    assert prj.building(b).layer == "House" and prj.group(g.id).tag == "Shell"  # still hidden with their tag


def test_tag_tool_select_and_report():
    prj, a, b, m, g = design()
    assert qo.tag_items(prj, {a}, {m}, "House") == 2 and prj.group(g.id).tag == "House"
    assert qo.tag_items(prj, {a}, {m}, "House") == 0
    assert qo.same_tag(prj, "building", a) == ({a}, {m}) and qo.tag_of(prj, "model", m) == "House"
    with pytest.raises(ValueError):
        gt.put(prj, [a], [m], "nope")
    with pytest.raises(ValueError):
        gt.put(prj, [], [], "House")
    assert {row.name for row in model_report.build_report(prj, by="tag")} == {"House", "Untagged"}


def test_exports_use_the_groups_tag(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    from postterra_sketchmapper import dxf_faces, lines3d, skp_groups, skp_structure
    from postterra_sketchmapper.sheets import scene, view3d

    prj, a, b, m, g = design()
    line = lines3d.add_lines(prj, [(np.array([[0, 0, 9], [5, 0, 9.0]]), False)])
    g2 = prj.make_group([], [line.id], "L")
    gt.put(prj, [a], [m, line.id], "House")
    assert prj.group(g2.id).tag == prj.group(g.id).tag == "House"
    dxf_faces.export_faces(prj, tmp_path / "f.dxf")
    doc = ezdxf.readfile(tmp_path / "f.dxf")
    on = [e.dxf.layer for e in doc.modelspace()]
    assert set(on) == {"House", "0"} and on.count("House") > on.count("0")  # a building, a model and a line; a building
    rows = lines3d.dxf_rows(prj)
    assert rows[rows.index("8") + 1].upper() == "HOUSE"
    assert {i.key: i.tag for i in scene.gather(prj).items}[("m", m)] == "House"
    tags = {"House": False, "0": True, "Walls": True}
    hb, hm, _r = view3d.hidden_for(prj, {"tags": tags})
    assert a in hb and {m, line.id} <= hm and b not in hb
    assert [x.layer for x in gt.as_shown(prj)[0]] == ["House", "0"]
    skp_groups.save(prj, tmp_path / "g.skp")
    q = Project()
    skp_structure.bring_in(q, tmp_path / "g.skp")
    tags = {x.name: {q.model(i).layer for i in q.group_items(x.id)[1]} for x in q.groups}
    assert tags["G"] == {"House"}


def test_the_window(fresh):  # noqa: F811
    win, prj = fresh, fresh.project
    a, b = prj.add_building(box(0, 0, 10, 6), 3.0).id, prj.add_building(box(20, 0, 30, 6), 3.0).id
    g = prj.make_group([a], [], "G")
    prj.add_layer("House")
    win._after_model_change(select=[])
    win.select_group(g.id)
    win._fill_entity()
    from PySide6 import QtWidgets
    combo = next(c for c in win.tray_pages["entity"].findChildren(QtWidgets.QComboBox) if c.findText("House") >= 0)
    assert combo.currentText() == "0"
    win._move_selection_to_layer("House")
    assert prj.group(g.id).tag == "House" and prj.building(a).layer == "0"
    win._fill_entity()
    combo = [c for c in win.tray_pages["entity"].findChildren(QtWidgets.QComboBox) if c.findText("House") >= 0][-1]
    assert combo.currentText() == "House"
    assert win.layer_items("House") == ([a], [])
    prj.set_layer_visible("House", False)
    win._after_model_change(select=[])
    assert a in win._hidden_now()[0] and b not in win._hidden_now()[0]


def test_copy_and_paste_keep_tag_and_softening():
    from postterra_sketchmapper import soft_look
    from postterra_sketchmapper.ui.clipboard_tools import paste_snapshot, snapshot_selection

    prj, a, b, m, g = design()
    gt.put(prj, [a], [m], "House")
    soft_look.put(prj, [a], [m], 45, True, False)
    snap = snapshot_selection(prj, [a], [m])
    other = Project()
    for where in (prj, other):
        nb, nm = paste_snapshot(where, snap, offset=(50, 0, 0))
        assert gt.on_tag(where, "House")[0] >= set(nb) and where.layer("House") is not None
        assert soft_look.of(where, "b", nb[0])["angle"] == 45 == soft_look.of(where, "m", nm[0])["angle"]
