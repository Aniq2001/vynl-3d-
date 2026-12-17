"""Entity Info's numbers, Soften / Smooth of the selection, and the dimension style (ui/panel_extras.py)."""
import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets
from shapely.geometry import Polygon, box

from postterra_sketchmapper import dimension_style as ds, dimensions as dims, entity_facts as ef, lines3d, panel_data
from postterra_sketchmapper import round_dims, soft_look
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project
from postterra_sketchmapper.roofs import RoofSpec


@pytest.fixture(scope="module")
def win(qapp, tmp_path_factory):
    import os

    os.environ["POSTTERRA_HOME"] = str(tmp_path_factory.mktemp("home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


@pytest.fixture
def fresh(win):
    win.project.new_scene()
    win._reset_scene_state() if hasattr(win, "_reset_scene_state") else None
    win.selected_models = set()
    win.soften_angle, win.smooth_normals, win.soften_coplanar = 20.0, False, False
    win._after_model_change(select=[])
    return win


CUBE_V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
CUBE_F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                   [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])


def add_model(prj, F=CUBE_F, name="Cube", at=(20, 0, 0), color=(10, 20, 30)):
    a = np.eye(4)
    a[:3, 3] = at
    m = ModelObject(id=prj._next_model_id(), name=name, parts=[MeshPart(CUBE_V.copy(), np.array(F), color=color)],
                    matrix=a)
    prj.models.append(m)
    return m


# ---------------------------------------------------------------------------------------------- the numbers
def test_numbers_of_buildings_models_lines_and_faces():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0)
    f = ef.facts_of(prj, [b.id], [])
    assert f.volume == pytest.approx(180.0) and f.solid and not f.why
    assert f.surface == pytest.approx(2 * 60 + 2 * 3 * 16)
    assert f.materials and all(m.startswith("Colour") for m in f.materials)
    holed = prj.add_building(Polygon(box(20, 0, 30, 10).exterior, [box(23, 3, 27, 7).exterior]), 2.0)
    assert ef.facts_of(prj, [holed.id], []).volume == pytest.approx((100 - 16) * 2)
    roofed = prj.add_building(box(40, 0, 50, 6), 3.0)
    prj.set_roof(roofed.id, RoofSpec(kind="gable"))
    assert ef.facts_of(prj, [roofed.id], []).volume > 180
    cube, gap, turned = add_model(prj), add_model(prj, CUBE_F[:-1], "Gap"), add_model(
        prj, np.vstack([CUBE_F[:-1], CUBE_F[-1:, ::-1]]), "Turned")
    assert ef.facts_of(prj, [], [cube.id]).volume == pytest.approx(1.0)
    f = ef.facts_of(prj, [], [gap.id])
    assert f.solid is False and f.volume is None and f.why == "3 open edges" and f.surface == pytest.approx(5.5)
    f = ef.facts_of(prj, [], [turned.id])
    assert f.solid is False and "turned round" in f.why
    f = ef.facts_of(prj, [b.id], [cube.id, gap.id])
    assert f.volume is None and "1 of 3 are not closed: Gap" == f.why
    line = lines3d.add_lines(prj, [(np.array([[0, 0, 5], [3, 0, 5], [3, 4, 5.0]]), False)])
    f = ef.facts_of(prj, [], [line.id])
    assert f.length == pytest.approx(7.0) and f.surface is None and f.solid is None and not f.materials
    flat = ModelObject(id=prj._next_model_id(), name="Face", matrix=np.eye(4),
                       parts=[MeshPart(np.array([[0, 0, 9], [2, 0, 9], [2, 3, 9], [0, 3, 9.0]]),
                                       np.array([[0, 1, 2], [0, 2, 3]]), color=(1, 2, 3))])
    prj.models.append(flat)
    f = ef.facts_of(prj, [], [flat.id])
    assert f.flat and f.surface == pytest.approx(6.0) and f.solid is None
    empty = ef.facts_of(Project(), [], [])
    assert empty.surface is None and empty.volume is None


def rows(win):
    page = win.tray_pages["entity"]
    return {w.objectName().split("_", 1)[1]: w.text() for w in page.findChildren(QtWidgets.QLabel)
            if w.objectName().startswith("EntityFact_")}


def test_entity_info_shows_them(fresh):
    win, prj = fresh, fresh.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0)
    gap = add_model(prj, CUBE_F[:-1], "Gap")
    win._after_model_change(select=[b.id])
    win._fill_entity()
    got = rows(win)
    assert got["volume"] == "180.000 m³" and got["solid"] == "Yes" and got["surface"].startswith("216")
    assert "length" not in got and got["materials"].startswith("Colour")
    prj.display_unit = "ft"
    win._fill_entity()
    assert rows(win)["volume"].endswith("cu ft")
    prj.display_unit = "m"
    win._after_model_change(select=[])
    win.selected_models = {gap.id}
    win._fill_entity()
    assert rows(win)["solid"] == "No: 3 open edges" and "volume" not in rows(win)
    d, g = prj.make_component([b.id], [], name="Block")
    prj.copy_items([b.id], [], 20, 0)
    win.selected_models = set()
    win.select_group(g.id)
    win._fill_entity()
    assert rows(win)["copies"] == "2 in the model"
    win._after_model_change(select=[])
    win._fill_entity()
    assert not rows(win)


def test_big_things_do_not_hold_up_the_click(fresh, qapp, monkeypatch):
    win, prj = fresh, fresh.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0)
    win._after_model_change(select=[b.id])
    monkeypatch.setattr(ef, "QUICK", 0)
    win.synchronous = False
    win.__dict__.pop("_px_facts_kept", None)
    try:
        win._fill_entity()
        assert rows(win)["volume"] == "…"
        loop = QtCore.QEventLoop()
        for _ in range(100):
            QtCore.QTimer.singleShot(50, loop.quit)
            loop.exec()
            if rows(win).get("volume") != "…":
                break
        assert rows(win)["volume"] == "180.000 m³"
        monkeypatch.setattr(ef, "MOST", 1)
        win.__dict__.pop("_px_facts_kept", None)
        win._fill_entity()
        assert not rows(win)
        ask = win.tray_pages["entity"].findChild(QtWidgets.QPushButton, "EntityFact_ask")
        win.synchronous = True
        ask.click()
        QtCore.QTimer.singleShot(50, loop.quit)
        loop.exec()
        assert rows(win)["volume"] == "180.000 m³"
    finally:
        win.synchronous = True


# ---------------------------------------------------------------------------------------------- Soften / Smooth
def ring(n=12, r=5.0, at=(0, 0)):
    t = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    return Polygon(np.column_stack([at[0] + r * np.cos(t), at[1] + r * np.sin(t)]))


def upright(lines):
    return sum(len(x) == 2 and abs(x[0][2] - x[1][2]) > 1 for x in map(np.asarray, lines))


def test_soften_only_what_is_selected(fresh, tmp_path):
    win, prj = fresh, fresh.project
    a, b = prj.add_building(ring(), 4.0), prj.add_building(ring(at=(20, 0)), 4.0)  # folds of 30 degrees
    win._after_model_change(select=[])
    assert upright(win._outline_polylines([a])) == 12
    win._after_model_change(select=[a.id])
    win._fill_soften()
    assert "selected thing only" in win.soft_for.text() and win.soft_back.isHidden()
    undo = len(prj._undo)
    win.soft_slider.setValue(45)
    win.smooth_box.setChecked(True)
    win._soften_changed()
    assert prj.panel_data["soft"] == {f"b{a.id}": {"angle": 45.0, "smooth": True, "coplanar": False}}
    assert win.soften_angle == 20.0 and not win.smooth_normals and len(prj._undo) >= undo + 1
    assert upright(win._outline_polylines([prj.building(a.id)])) == 0
    assert upright(win._outline_polylines([prj.building(b.id)])) == 12
    kept = win._edge_blocks._kept
    assert len(kept[a.id][3]) < len(kept[b.id][3])
    # its faces are shaded round, the other's stay flat
    from vtkmodules.util.numpy_support import vtk_to_numpy
    seen = {}
    for actor, o in zip(win.model_actors, win.model_objs):
        n = actor.GetMapper().GetInput().GetPointData().GetNormals()
        if o.name != "walls" or n is None:
            continue
        N = vtk_to_numpy(n).reshape(-1, 3, 3)
        for bid in (a.id, b.id):
            on = N[np.asarray(o.building_ids) == bid]
            seen[bid] = float(np.abs(on - on[:, :1]).max())
    assert seen[a.id] > 0.1 and seen[b.id] < 1e-5
    # saved, opened, copied, erased, undone
    prj.save(tmp_path / "s.ptsm")
    back = Project.open(tmp_path / "s.ptsm")
    assert back.panel_data == prj.panel_data and Project.from_dict(prj.to_dict()).panel_data == prj.panel_data
    new, _ = prj.copy_items([a.id], [], 0, 30)
    assert soft_look.of(prj, "b", new[0])["angle"] == 45.0
    prj.remove_items(new, [])
    assert f"b{new[0]}" not in prj.panel_data["soft"]
    win._after_model_change(select=[a.id])
    win._fill_soften()
    assert win.soft_slider.value() == 45 and not win.soft_back.isHidden()
    win.soft_back.click()
    assert soft_look.of(prj, "b", a.id) is None
    prj.undo()
    assert soft_look.of(prj, "b", a.id)["angle"] == 45.0
    win._after_model_change(select=[])  # nothing selected: the view, as before
    win._fill_soften()
    win.soft_slider.setValue(35)
    win._soften_changed()
    assert win.soften_angle == 35.0 and upright(win._outline_polylines([prj.building(b.id)])) == 0


def test_soften_coplanar_and_models(fresh):
    win, prj = fresh, fresh.project
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    prj.draw_on_face(b.id, (5, 0, 2), (0, -1, 0), [(3, 0, 1), (6, 0, 1), (6, 0, 3), (3, 0, 3)])
    b = prj.building(b.id)
    win._after_model_change(select=[b.id])
    long = lambda: sum(np.linalg.norm(np.diff(np.asarray(x), axis=0), axis=1).sum()  # noqa: E731
                       for x in win._outline_polylines([prj.building(b.id)]))
    full = long()
    assert win.soften_selection(20, True, True)
    assert full - long() == pytest.approx(10.0)
    solid = prj.building(b.id).solid
    assert not solid.marks  # the shape itself did not change
    win.soften_selection(None)
    assert long() == pytest.approx(full)
    win._after_model_change(select=[])
    win.soften_coplanar = True
    assert full - long() == pytest.approx(10.0)
    win.soften_coplanar = False
    m = add_model(prj)
    win._after_model_change(select=[])
    win.selected_models = {m.id}
    assert win.soften_selection(100, False)
    assert prj.soft_models == {m.id: 100.0} and soft_look.of(prj, "m", m.id)["smooth"] is False
    assert not win._model_edges(lambda x: x.id == m.id)
    win.soften_selection(100, True)
    assert f"m{m.id}" not in (panel_data.get(prj, "soft") or {}) and soft_look.of(prj, "m", m.id)["smooth"]
    line = lines3d.add_lines(prj, [(np.array([[0, 0, 5], [3, 0, 5.0]]), False)])
    win.selected_models = {line.id}
    assert not win.soften_selection(30)


def test_all_copies_of_a_component_are_softened(fresh, tmp_path):
    win, prj = fresh, fresh.project
    b = prj.add_building(ring(), 4.0)
    m = add_model(prj)
    d, g = prj.make_component([b.id], [m.id], name="Round")
    prj.copy_items([b.id], [m.id], 30, 0)
    win._after_model_change(select=[])
    win.select_group(g.id)
    assert win.soften_selection(50)
    assert len(prj.instances("Round")) == 2
    for x in prj.instances("Round"):
        bids, mids = prj.group_items(x.id)
        assert all(soft_look.of(prj, "b", i)["angle"] == 50 for i in bids)
        assert all(soft_look.of(prj, "m", i)["angle"] == 50 for i in mids) and bids and mids
    prj.save(tmp_path / "c.ptsm")
    back = Project.open(tmp_path / "c.ptsm")
    assert back.definition("Round").content["soft"] == prj.definition("Round").content["soft"]
    new = back.place_component("Round")
    bids, mids = back.group_items(new.id)
    assert soft_look.of(back, "b", next(iter(bids)))["angle"] == 50


def test_a_damaged_file_does_not_stop_it():
    assert panel_data.clean({"soft": {"b1": {"angle": "x"}, "q": 3, "m2": {"angle": 900}}, "dims": 5, "rows": "no",
                             "ifc_new": 4}) == {"soft": {"m2": {"angle": 180.0, "smooth": True, "coplanar": False}}}
    assert panel_data.clean(None) == {} and panel_data.clean([1]) == {}
    assert ds.clean({"ends": ["x"], "size": float("nan"), "decimals": True, "colour": "red", "unit": "mile"}) == {}


# ---------------------------------------------------------------------------------------------- dimension style
def test_dimension_texts_and_who_gets_the_style(tmp_path):
    prj = Project()
    for k in range(3):
        prj.add_dimension((0, k, 0), (3.2004, k, 0), (0, -1, 0))
    d = prj.dimensions
    assert ds.text(prj, d[0]) == "3.20 m"
    assert ds.put(prj, {"unit": "mm", "ends": "arrow"}) == 3 and ds.text(prj, prj.dimensions[0]) == "3200 mm"
    assert ds.put(prj, {"unit": "mm", "ends": "arrow"}) == 0
    ds.put(prj, {"unit": "ft_in", "decimals": 2}, [1])
    assert ds.text(prj, prj.dimensions[1]) == "10'-6\"" and ds.text(prj, prj.dimensions[2]) == "3200 mm"
    assert ds.full(prj, prj.dimensions[1])["ends"] == "tick"
    ds.put(prj, {"unit": "cm", "suffix": False, "colour": "#CC0000"}, "new")
    assert [ds.text(prj, x) for x in prj.dimensions] == ["3200 mm", "10'-6\"", "3200 mm"]
    assert ds.full(prj, prj.dimensions[0])["colour"] is None
    prj.add_dimension((0, 9, 0), (1, 9, 0), (0, -1, 0), text="Wide <>")
    assert ds.text(prj, prj.dimensions[3]) == "Wide 100.0" and ds.of(prj, prj.dimensions[3])["colour"] == "#cc0000"
    prj.save(tmp_path / "d.ptsm")
    back = Project.open(tmp_path / "d.ptsm")
    assert [ds.text(back, x) for x in back.dimensions] == [ds.text(prj, x) for x in prj.dimensions]
    prj.undo()
    prj.undo()
    prj.undo()
    assert [ds.text(prj, x) for x in prj.dimensions] == ["3200 mm"] * 3
    prj.undo()
    assert [ds.text(prj, x) for x in prj.dimensions] == ["3.20 m"] * 3 and "dims" not in prj.panel_data
    with pytest.raises(ValueError):
        ds.put(prj, {"ends": "dot"}, [])
    prj.display_unit = "ft"
    ds.put(prj, {"unit": "model"})
    assert ds.text(prj, prj.dimensions[0]) == "10.50 ft"


def test_the_style_goes_with_the_dimension():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0)
    prj.add_dimension((0, 0, 0), (10, 0, 0), (0, -1, 0), owner=("b", b.id))
    ds.put(prj, {"ends": "dot"}, [0])
    prj.move_items([b.id], [], 5, 0)
    assert prj.dimensions[0]["style"] == {"ends": "dot"} and prj.dimensions[0]["a"][0] == pytest.approx(5)
    prj.push_pull_wall(b.id, 0, 1, 2.0)
    assert prj.dimensions[0]["style"] == {"ends": "dot"}
    from postterra_sketchmapper import more_editing
    kept = more_editing.cut_extras(prj, [b.id], [])
    more_editing.put_extras(prj, dict(kept, follow={}, finishes={}), {b.id: b.id}, {}, (1, 0, 0))
    assert prj.dimensions[-1]["style"] == {"ends": "dot"} and prj.dimensions[-1]["owner"] == ["b", b.id]


@pytest.mark.parametrize("ends,lines,triangles", [("tick", 5, 0), ("arrow", 3, 2), ("dot", 3, 24), ("none", 3, 0)])
def test_the_ends_are_drawn(ends, lines, triangles):
    d = dims.make_dimension((0, 0, 0), (10, 0, 0), (0, -2, 0))
    L, T = ds.drawn(d, ends, 13)
    assert len(L) == lines and len(T) == triangles
    if len(T):
        assert np.allclose(T[:, :, 2], 0) and T[..., 0].min() >= -0.2 and T[..., 0].max() <= 10.2
    if ends == "arrow":
        assert np.allclose(T[0][0], (0, -2, 0)) and np.allclose(T[1][0], (10, -2, 0))
        assert np.ptp(ds.drawn(d, ends, 26)[1][0][:, 0]) == pytest.approx(2 * np.ptp(T[0][:, 0]))
        short = dims.make_dimension((0, 0, 0), (0.1, 0, 0), (0, -2, 0))
        L, T = ds.drawn(short, ends)
        assert len(L) == 5 and T[0][:, 0].max() <= 1e-9  # from outside, pointing in
    a = round_dims.make_angle((0, 0, 0), (5, 0, 0), (0, 5, 0))
    L, T = ds.drawn(a, ends)
    assert len(T) == triangles and (ends != "arrow" or np.allclose(T[0][0], (2.5, 0, 0)))


def test_the_window_draws_and_changes_styles(fresh):
    win, prj = fresh, fresh.project
    b = prj.add_building(box(0, 0, 10, 6), 3.0)
    prj.add_dimension((0, 0, 0), (10, 0, 0), (0, -1, 0), owner=("b", b.id))
    prj.add_dimension((0, 6, 0), (10, 6, 0), (0, 1, 0))
    win._after_model_change(select=[])
    names = lambda: {n for n in win.plotter.actors if n.startswith("dimension")}  # noqa: E731
    assert names() == {"dimensions", "dimension_labels-labels"}
    assert win.run_command("DIMSTYLE arrow mm 0 above 16 #cc0000")
    assert prj.panel_data["dims"] == {"ends": "arrow", "unit": "mm", "decimals": 0, "place": "above", "size": 16,
                                      "colour": "#cc0000"}
    assert names() == {"dimensions", "dimension_ends", "dimension_labels-labels"}
    assert win._dimension_labels() == ["10000 mm", "10000 mm"]
    win._after_model_change(select=[b.id])
    assert win._px_dims_picked() == [0]
    win.set_dimension_style({"ends": "dot"}, "chosen")
    assert prj.dimensions[0]["style"]["ends"] == "dot" and "style" not in prj.dimensions[1]
    assert {"dimensions_1", "dimension_ends_1", "dimension_labels_1-labels"} <= names()
    win.show_dims_act.setChecked(False)
    assert not names()
    win.show_dims_act.setChecked(True)
    assert not win.run_command("DIMSTYLE banana") or prj.panel_data["dims"]["ends"] == "arrow"
    win.run_command("DIMSTYLE usual")
    assert names() == {"dimensions", "dimension_labels-labels"} and "dims" not in prj.panel_data


def test_the_style_box(fresh, monkeypatch):
    from postterra_sketchmapper.ui import dimension_part as dp

    win, prj = fresh, fresh.project
    box_ = dp.DimensionStyleBox(win, ds.full(prj), 0)
    assert box_.chosen_style() == {}
    box_.unit.setCurrentIndex(box_.unit.findData("mm"))
    assert box_.decimals.value() == 0 and box_.example.text() == "3200 mm"
    box_.colour.setText("nonsense")
    box_._ok()
    assert box_.note.text() and box_.result() == 0
    box_.colour.setText("12, 34, 56")
    assert box_.chosen_style() == {"unit": "mm", "decimals": 0, "colour": "#0c2238"}
    prj.add_dimension((0, 0, 0), (10, 0, 0), (0, -1, 0))
    monkeypatch.setattr(dp.DimensionStyleBox, "exec", lambda self: (
        self.ends.setCurrentIndex(self.ends.findData("none")), QtWidgets.QDialog.Accepted)[1])
    win.dimension_style_dialog()
    assert prj.panel_data["dims"] == {"ends": "none"}


def test_sheets_and_dxf_show_the_style(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    from postterra_sketchmapper.sheets import annotate, dxfout
    from postterra_sketchmapper.sheets.model import Sheet, ViewSpec

    plain = annotate.arrow_dimension((0, 0), (40, 0), (0, -1), "10.00 m")
    same = annotate.arrow_dimension((0, 0), (40, 0), (0, -1), "10.00 m", look={})
    assert len(plain.prims) == len(same.prims) and plain.prims[0].dim.look is None
    for ends, fills in (("arrow", 2), ("tick", 0), ("dot", 2), ("none", 0)):
        d = annotate.arrow_dimension((0, 0), (40, 0), (0, -1), "10.00 m", look={"ends": ends, "size": 26})
        assert sum(type(p).__name__ == type(plain.prims[1]).__name__ for p in d.prims) == fills, ends
    texts = lambda d: [p for p in d.prims if hasattr(p, "height")]  # noqa: E731
    big = annotate.arrow_dimension((0, 0), (40, 0), (0, -1), "10.00 m", look={"size": 26, "place": "centre"})
    assert texts(big)[0].height == pytest.approx(2 * texts(plain)[0].height)
    assert texts(big)[0].corners().mean(0)[1] == pytest.approx(0, abs=0.6)

    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 3.0)
    prj.add_dimension((0, 0, 0), (10, 0, 0), (0, -2, 0))
    prj.add_dimension((0, 0, 0), (0, 6, 0), (-2, 0, 0))
    ds.put(prj, {"ends": "tick", "unit": "mm", "decimals": 0, "size": 26, "colour": "#cc0000"}, [0])
    sheet = Sheet(name="Plan", views=[ViewSpec("plan", 100)])
    from postterra_sketchmapper.sheets import layout

    prims = layout.compose(prj, sheet).drawing.prims
    said = [p.text for p in prims if hasattr(p, "text")]
    assert "10000 mm" in said and "6.00 m" in said
    assert any(getattr(p, "rgb", None) == (204, 0, 0) for p in prims)
    doc = ezdxf.readfile(str(dxfout.export_dxf(prj, [sheet], tmp_path / "s.dxf", real_dims=True)))
    all_ = [e for lay in doc.layouts for e in lay if e.dxftype() == "DIMENSION"]
    mine = [e for e in all_ if e.override().get("dimblk") == "ARCHTICK"]
    assert len(mine) == 1 and len(all_) > 1
    over = mine[0].override()
    assert mine[0].dxf.text == "10000 mm" and over.get("dimclrd") not in (1, 256)
    other = next(e for e in all_ if e is not mine[0]).override()
    assert over.get("dimtxt") == pytest.approx(2 * other.get("dimtxt"))
