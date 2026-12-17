"""An AutoCAD drawing "everything as drawn" (dxf_all.py, the choice in ui/dxf_dialog.py)."""
import math

import ezdxf
import numpy as np
import pytest
from ezdxf.render import MeshBuilder, forms

from postterra_sketchmapper import dxf_all, dxf_import, lines3d
from postterra_sketchmapper.project import Project


def drawing(tmp_path, fill, units=6, name="d.dxf", version="R2010"):
    doc = ezdxf.new(version)
    doc.units = units
    fill(doc, doc.modelspace())
    doc.saveas(tmp_path / name)
    return dxf_import.read_dxf(tmp_path / name)


def everything(doc, m):
    doc.layers.add("WALLS", color=1)
    off = doc.layers.add("OLD", color=3)
    off.off()
    doc.layers.add("ROOF", true_color=ezdxf.colors.rgb2int((10, 20, 30)))
    m.add_line((0, 0, 1), (4, 0, 3), {"layer": "WALLS"})
    m.add_lwpolyline([(0, 0), (4, 0), (4, 4)], dxfattribs={"layer": "WALLS", "elevation": 2.5})
    m.add_polyline3d([(0, 0, 0), (1, 1, 1), (2, 0, 5)], dxfattribs={"layer": "OLD"})
    m.add_circle((10, 0, 2), 2, {"layer": "WALLS"})
    m.add_arc((10, 0, 0), 2, 0, 90, dxfattribs={"layer": "WALLS", "color": 5})
    m.add_ellipse((20, 0, 1), (3, 0, 0), 0.5)
    m.add_spline([(0, 0, 0), (2, 2, 1), (4, 0, 2), (6, 2, 3)])
    m.add_3dface([(0, 0, 3), (4, 0, 3), (4, 4, 5), (0, 4, 5)], {"layer": "ROOF"})
    forms.cube().render_polyface(m, {"layer": "ROOF"})
    forms.cube().render_mesh(m, {"layer": "ROOF", "color": 2})
    m.add_text("Kitchen", height=0.2, dxfattribs={"layer": "WALLS"}).set_placement((1, 2, 0.5))
    m.add_mtext("Level 1\\PFFL 3.20", {"insert": (5, 6, 7)})
    m.add_text("gone", dxfattribs={"layer": "OLD"})
    m.add_hatch().paths.add_polyline_path([(0, 0), (1, 0), (1, 1)])
    m.add_point((1, 1))
    m.add_line((1, 1, 1), (1, 1, 1))


def test_every_kind_comes_in_with_its_heights_layers_and_colours(tmp_path):
    d = drawing(tmp_path, everything)
    p = Project()
    got = dxf_all.bring_in(p, d)
    kinds = {m.name: m for m in p.models}
    assert {"Line", "Polyline", "Circle", "Arc", "Ellipse", "Curve", "Mesh", "ROOF faces"} <= set(kinds)
    (line, closed), = lines3d.runs_of(kinds["Line"])
    assert np.allclose(line, [[0, 0, 1], [4, 0, 3]]) and not closed and kinds["Line"].layer == "WALLS"
    (poly, _), = lines3d.runs_of(kinds["Polyline"])
    assert np.allclose(poly[:, 2], 2.5)
    (ring, closed), = lines3d.runs_of(kinds["Circle"])
    assert closed and np.allclose(np.linalg.norm(ring - (10, 0, 2), axis=1), 2.0, atol=0.001)
    assert lines3d.run_length(ring, True) == pytest.approx(4 * math.pi, rel=0.01)
    assert tuple(kinds["Arc"].parts[0].color) == (0, 0, 255) and tuple(kinds["Line"].parts[0].color) == (255, 0, 0)
    tags = {lay.name: lay for lay in p.layers}
    assert tags["OLD"].visible is False and tags["WALLS"].visible and tags["ROOF"].color == (10, 20, 30)
    lo, hi = kinds["ROOF faces"].bounds()
    assert np.allclose(lo, (0, 0, 3)) and np.allclose(hi, (4, 4, 5))
    assert {a["text"] for a in p.annotations} == {"Kitchen", "Level 1 FFL 3.20"}
    assert next(a for a in p.annotations if a["text"] == "Kitchen")["point"] == [1.0, 2.0, 0.5]
    assert got.contents.left_out == {"hatches": 1, "points": 1, "texts on layers that are off": 1,
                                     "lines without a length": 1}
    assert got.contents.said() == "1 hatch, 1 line without a length, 1 point and 1 text on layers that are off"
    p.undo()
    assert not p.models and not p.annotations and len(p.layers) == 1


def door(doc, m):
    doc.layers.add("A-DOOR", color=4)
    doc.layers.add("B-DOOR", color=6)
    b = doc.blocks.new("Door", base_point=(1, 0))
    b.add_line((1, 0), (2, 0))
    b.add_line((1, 0), (1, 1), {"layer": "SWING"})
    b.add_text("D1").set_placement((1.5, 0))
    knob = doc.blocks.new("Knob")
    knob.add_circle((0, 0), 0.1, {"color": 0})
    b.add_blockref("Knob", (1.9, 0.1))
    m.add_blockref("Door", (10, 0), {"layer": "A-DOOR"})
    m.add_blockref("Door", (20, 0), {"layer": "A-DOOR", "rotation": 90})
    m.add_blockref("Door", (30, 0, 3), {"layer": "A-DOOR", "xscale": -2, "yscale": 2, "zscale": 2})
    m.add_blockref("Door", (40, 0), {"layer": "B-DOOR"})
    r = m.add_blockref("Knob", (0, 50))
    r.grid(size=(2, 3), spacing=(1, 2))
    m.add_blockref("Nothing", (0, 0))


def test_blocks_are_components_whose_copies_share_their_lines(tmp_path):
    d = drawing(tmp_path, door, units=4)  # millimetres
    p = Project()
    got = dxf_all.bring_in(p, d, unit_scale=1.0)
    a = p.instances("Door")
    assert len(a) == 3 and len(p.instances("Door#1")) == 1  # the same block on another layer
    assert not got.contents.left_out  # reading repairs the insert of a block that is not there
    ends = []
    for g in a:
        mids = p.group_items(g.id)[1]
        leaf = next(m for m in p.models if m.id in mids and m.layer == "A-DOOR" and m.name.startswith("A-DOOR"))
        ends.append(lines3d.runs_of(leaf)[0][0])
    assert np.allclose(ends[0], [[10, 0, 0], [11, 0, 0]])
    assert np.allclose(ends[1], [[20, 0, 0], [20, 1, 0]])
    assert np.allclose(ends[2], [[30, 0, 3], [28, 0, 3]])
    parts = {id(m.parts[0]) for g in a for m in p.models if m.id in p.group_items(g.id)[1] and "SWING" in m.name}
    assert len(parts) == 1
    assert sorted(g.parent is None for g in p.instances("Knob")).count(False) == 3  # inside the doors of one layer
    assert len([g for g in p.groups if g.parent is None]) == 4 + 6
    assert sorted(round(t["point"][0], 3) for t in p.annotations) == [10.5, 20.0, 29.0, 40.5]
    # an edit in one copy reaches the others, and the file keeps it all
    p.move_to_layer([], p.group_items(a[0].id)[1], "B-DOOR")
    assert p.sync_definition(a[0].id)
    assert all(m.layer == "B-DOOR" for m in p.models if m.id in p.group(a[1].id).models)
    p.save(tmp_path / "p.ptsm")
    q = Project.open(tmp_path / "p.ptsm")
    assert len(q.instances("Door")) == 3 and len(q.models) == len(p.models)


def test_units_layers_and_real_world_coordinates(tmp_path):
    def fill(doc, m):
        m.add_line((350_000_000, 180_000_000, 5000), (350_010_000, 180_000_000, 5000), {"layer": "A"})
        m.add_line((0, 0), (1, 0), {"layer": "B"})

    d = drawing(tmp_path, fill, units=4)
    p = Project()
    dxf_all.bring_in(p, d, ["A"])
    assert len(p.models) == 1 and np.allclose(p.offset, (350_005, 180_000, 0))
    assert np.allclose(lines3d.runs_of(p.models[0])[0][0], [[-5, 0, 5], [5, 0, 5]])
    with pytest.raises(ValueError, match="nothing to bring in"):
        dxf_all.bring_in(Project(), d, ["C"])


def test_dimensions_leaders_thickness_and_solids(tmp_path):
    def fill(doc, m):
        m.add_aligned_dim(p1=(0, 0), p2=(3, 4), distance=1).render()
        m.add_linear_dim(base=(0, 5), p1=(0, 0), p2=(6, 3)).render()  # measured along X only: drawn as it looks
        m.add_line((0, 0), (5, 0), {"thickness": 3})
        m.add_circle((20, 0), 1, {"thickness": 2})
        m.add_solid([(30, 0), (32, 0), (30, 1), (32, 1)], {"thickness": 4})
        forms.cube().render_3dsolid(m)

    p = Project()
    got = dxf_all.bring_in(p, drawing(tmp_path, fill))
    (dim,) = p.dimensions
    assert np.allclose(dim["a"], (0, 0, 0)) and np.allclose(dim["b"], (3, 4, 0))
    assert np.linalg.norm(dim["offset"]) == pytest.approx(1.0)
    walls = next(m for m in p.models if m.name == "Faces")
    lo, hi = walls.bounds()
    assert np.allclose(lo, (0, -1, 0)) and np.allclose(hi, (32, 1, 4))
    assert any(m.name == "Solid" for m in p.models), got.contents.left_out
    assert any(lines3d.is_lines(m) for m in p.models) and any(a["text"].startswith("6") for a in p.annotations)


def test_a_huge_drawing_is_held_in_bounds(tmp_path, monkeypatch):
    monkeypatch.setattr(dxf_all, "MAX_COPIES", 20)
    monkeypatch.setattr(dxf_all, "MAX_PIECES", 700)
    monkeypatch.setattr(dxf_all, "MAX_TEXTS", 5)

    def fill(doc, m):
        b = doc.blocks.new("T")
        b.add_line((0, 0), (1, 0))
        for i in range(50):
            m.add_blockref("T", (i, 0))
            m.add_text(f"t{i}")
        for i in range(900):
            m.add_line((i, 1), (i, 2))
        loop = doc.blocks.new("LOOP")
        loop.add_line((0, 0), (0, 1))
        loop.add_blockref("LOOP", (1, 0))
        m.add_blockref("LOOP", (0, 9))

    p = Project()
    got = dxf_all.bring_in(p, drawing(tmp_path, fill))
    assert len(p.groups) == 20 and len(p.annotations) == 5
    c = got.contents.left_out
    assert c["texts past the limit"] == 45 and c["lines past the limit"] > 200
    plain = [m for m in p.models if p.owner_of("model", m.id) is None]
    assert len(plain) == 1 and len(lines3d.runs_of(plain[0])) > 600  # joined, not 600 things


def test_a_thousand_copies_are_quick(tmp_path):
    import time

    def fill(doc, m):
        b = doc.blocks.new("Tree")
        forms.cube().render_mesh(b)
        b.add_circle((0, 0), 1)
        for i in range(1000):
            m.add_blockref("Tree", (i % 40 * 3, i // 40 * 3))

    d = drawing(tmp_path, fill)
    t = time.perf_counter()
    p = Project()
    dxf_all.bring_in(p, d)
    assert len(p.groups) == 1000 and len(p.models) == 2000
    assert time.perf_counter() - t < 20


def test_an_empty_or_odd_drawing_says_so(tmp_path):
    with pytest.raises(ValueError, match="nothing to bring in"):
        dxf_all.bring_in(Project(), drawing(tmp_path, lambda doc, m: None))
    with pytest.raises(ValueError, match="left out: 2 points"):
        dxf_all.bring_in(Project(), drawing(tmp_path, lambda doc, m: [m.add_point((0, i)) for i in range(2)]))

    def nan(doc, m):
        m.add_line((0, 0), (1, 0))
        mb = MeshBuilder()
        mb.add_mesh(vertices=[(0, 0, 0), (1, 0, 0), (2, 0, 0)], faces=[(0, 1, 2)])
        mb.render_mesh(m)

    p = Project()
    got = dxf_all.bring_in(p, drawing(tmp_path, nan))
    assert len(p.models) == 1 and got.contents.left_out == {"faces without an area": 1}


# ---------------------------------------------------------------- the window
@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_the_dialog_offers_both_ways(win, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog

    from postterra_sketchmapper.ui import dxf_dialog

    drawing(tmp_path, everything)
    seen = {}

    def exec_(dlg):
        assert dlg.as_buildings.isChecked() and not dlg.everything()
        seen["before"] = dlg.chosen_layers()
        dlg.as_drawn.setChecked(True)
        seen["after"] = dlg.chosen_layers()
        assert not dlg.height_box.isEnabled() and dlg.ok_button.isEnabled() and "thing" in dlg.summary.text()
        dlg.as_buildings.setChecked(True)
        assert dlg.chosen_layers() == seen["before"] and dlg.height_box.isEnabled()
        dlg.as_drawn.setChecked(True)
        for it in dlg._items():
            if it.data(Qt.UserRole) == "OLD":
                it.setCheckState(Qt.Unchecked)
        dlg.refresh()
        return QDialog.Accepted

    monkeypatch.setattr(dxf_dialog.DxfImportDialog, "exec", exec_)
    win.import_dxf_dialog(str(tmp_path / "d.dxf"))
    assert {"0", "WALLS", "ROOF", "OLD"} == set(seen["after"])
    assert len(win.project.models) == 9 and not win.project.buildings
    assert "Left out: 1 hatch" in win.statusBar().currentMessage()
    win.undo()
    assert not win.project.models
