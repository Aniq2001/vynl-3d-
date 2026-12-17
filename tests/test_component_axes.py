"""Change the axes of a component later (component_axes.py, ui/component_part.py)."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import component_axes as ca
from postterra_sketchmapper.project import Project

from test_panel_facts import add_model, fresh, win  # noqa: F401  (fixtures)


def corners(prj):
    return {("b", b.id): np.array(b.polygon.bounds + (b.base_z, b.roof_z)) for b in prj.buildings} | {
        ("m", m.id): m.world_parts()[0][1] for m in prj.models}


def same(a, b):
    return a.keys() == b.keys() and all(np.allclose(a[k], b[k], atol=1e-6) for k in a)


def design():
    prj = Project()
    b, m = prj.add_building(box(0, 0, 10, 6), 3.0), add_model(prj, at=(2, 8, 0))
    d, g = prj.make_component([b.id], [m.id], name="Block")
    prj.copy_items([b.id], [m.id], 30, 0)
    other = prj.instances("Block")[1]
    prj.rotate_items(*prj.group_items(other.id), 35)
    return prj, g


@pytest.mark.parametrize("axes", [ca.frame((5, 3, 0)), ca.frame((1, -2, 0.5), 40)])
def test_copies_stay_and_new_ones_come_by_the_new_axes(axes, tmp_path):
    prj, g = design()
    before = corners(prj)
    old = {x.id: x.matrix.copy() for x in prj.instances("Block")}
    assert ca.change(prj, "Block", axes) == 2
    assert same(before, corners(prj))
    for x in prj.instances("Block"):
        assert np.allclose(x.matrix, old[x.id] @ axes)
    new = prj.place_component("Block", np.eye(4))  # its new origin lands on the world's
    lo, _hi = prj.group_bounds(new.id)
    q = Project()
    q.definitions = prj.definitions
    inner = np.linalg.inv(axes) @ np.array([0, 0, 0, 1.0])
    b = prj.building(next(iter(prj.group_items(new.id)[0])))
    assert min(np.linalg.norm(np.array(c) - inner[:2]) for c in b.polygon.exterior.coords) < 1e-6
    prj.undo()
    assert ca.change(prj, "Block", np.eye(4)) == 0
    prj.save(tmp_path / "a.ptsm")
    back = Project.open(tmp_path / "a.ptsm")
    assert np.allclose(back.instances("Block")[0].matrix, prj.instances("Block")[0].matrix)
    prj.undo()
    assert np.allclose(prj.instances("Block")[0].matrix, old[g.id]) and same(before, corners(prj))


def test_editing_a_copy_after_it_reaches_the_others():
    prj, g = design()
    ca.change(prj, "Block", ca.frame((5, 3, 0), 90))
    before = corners(prj)
    other = prj.instances("Block")[1]
    b = next(iter(prj.group_items(g.id)[0]))
    prj.set_building_height(b, 8.0)
    prj.sync_definition(g.id)
    ob = prj.building(next(iter(prj.group_items(other.id)[0])))
    assert ob.roof_z == pytest.approx(8.0)
    assert np.allclose(np.array(ob.polygon.bounds), next(v for k, v in before.items() if k[0] == "b" and k[1] != b)[:4],
                       atol=1e-6)


def test_inside_another_component_and_with_no_copy():
    prj = Project()
    m = add_model(prj, at=(0, 0, 0))
    prj.make_component([], [m.id], name="Inner")
    n = add_model(prj, at=(5, 0, 0), name="Other")
    _d, outer = prj.make_component([], [m.id, n.id], name="Outer")
    ca.change(prj, "Inner", ca.frame((0.5, 0.5, 1), 0, 90))
    new = prj.place_component("Outer", np.eye(4))
    P = np.vstack([prj.model(i).world_parts()[0][1] for i in prj.group_items(new.id)[1]])
    Q = np.vstack([prj.model(i).world_parts()[0][1] for i in prj.group_items(outer.id)[1]])
    assert np.allclose(np.ptp(P, axis=0), np.ptp(Q, axis=0))
    order = lambda X: np.array(sorted(np.round(X - X.min(0), 6).tolist()))  # noqa: E731  (the models in any order)
    assert np.allclose(order(P), order(Q))
    k = add_model(prj, at=(0, 20, 0))
    _d, g = prj.make_component([], [k.id], name="Loose")
    prj.remove_items([], [k.id])
    assert not prj.instances("Loose")
    ca.change(prj, "Loose", ca.frame((0.5, 0.5, 0.5)))
    lo, hi = ca.box_of(prj, "Loose")
    assert np.allclose(lo, -0.5) and np.allclose(hi, 0.5)


def test_what_is_refused():
    prj, g = design()
    rev = prj._rev
    for bad in (ca.frame((0, 0, 0), 0, 20), np.diag([2, 2, 2, 1.0]), np.full((4, 4), np.nan), np.eye(3),
                np.diag([-1, 1, 1, 1.0])):
        with pytest.raises(ValueError):
            ca.change(prj, "Block", bad)
    with pytest.raises(ValueError):
        ca.change(prj, "Nothing", np.eye(4))
    prj.definition("Block").attributes["options"] = "{}"
    with pytest.raises(ValueError, match="sizes or options"):
        ca.change(prj, "Block", ca.frame((1, 0, 0)))
    assert prj._rev == rev


def test_the_box_the_clicks_and_the_command(fresh):  # noqa: F811
    win, prj = fresh, fresh.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0)
    _d, g = prj.make_component([b.id], [], name="Hall")
    win._after_model_change(select=[])
    win.select_group(g.id)
    win._fill_entity()
    page = win.tray_pages["entity"]
    assert page.findChild(QtWidgets.QPushButton, "EntityAxes").isEnabled()
    desc = next(e for e in page.findChildren(QtWidgets.QLineEdit) if e.placeholderText().startswith("What it is"))
    desc.setText("A hall")
    desc.editingFinished.emit()
    assert prj.definition("Hall").description == "A hall"
    assert win.change_component_axes_dialog()
    box_ = win._px_axes_box
    box_.spot.setCurrentIndex(2)
    box_.spot.activated.emit(2)
    assert [w.value() for w in box_.at] == [5.0, 3.0, 0.0] and not box_.tilt.isEnabled()
    win._start_axes_pick(box_)
    assert win._axes_pick["dialog"] is box_
    world = np.eye(4)
    world[:3, 3] = (10, 0, 0)
    world[:2, :2] = [[0, -1], [1, 0]]
    win._end_axes_pick()
    box_.set_axes(world)
    assert [w.value() for w in box_.at] == [10.0, 0.0, 0.0] and box_.turn.value() == 90.0
    box_.accept()
    assert np.allclose(prj.instances("Hall")[0].matrix, world)
    win.select_group(prj.instances("Hall")[0].id)
    assert win.run_command("COMPONENTAXES 0 0 0 -90")
    assert np.allclose(prj.instances("Hall")[0].matrix[:3, :3], np.eye(3), atol=1e-9)
    win.run_command("COMPONENTAXES a b")
    win._after_model_change(select=[])
    assert not win.change_component_axes_dialog()
