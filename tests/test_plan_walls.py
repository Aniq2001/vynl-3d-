"""Solid walls from the double lines of an AutoCAD plan (plan_walls.py)."""
import ezdxf
import numpy as np
import pytest
from shapely.geometry import Polygon

from postterra_sketchmapper import dxf_import
from postterra_sketchmapper import plan_walls as pw
from postterra_sketchmapper.project import Project

ROLES = {"A-WALL": "wall", "A-DOOR": "door", "A-WINDOW": "window"}


def drawing(tmp_path, fill, units=6, name="plan.dxf"):
    doc = ezdxf.new("R2010")
    doc.units = units
    for lay, c in (("A-WALL", 1), ("A-DOOR", 3), ("A-WINDOW", 5)):
        doc.layers.add(lay, color=c)
    fill(doc, doc.modelspace())
    doc.saveas(tmp_path / name)
    return dxf_import.read_dxf(tmp_path / name)


def house(doc, m, k=1.0, at=(0.0, 0.0)):
    """8 x 5 m outside, 0.2 m walls, a 0.1 m partition at x = 4 with a door; the front door is in a gap whose ends are
    not closed, a window runs over the wall lines, one gap has no symbol."""
    def line(a, b, layer="A-WALL"):
        m.add_line(*[((p[0] + at[0]) * k, (p[1] + at[1]) * k) for p in (a, b)], {"layer": layer})

    for a, b in (((0, 0), (1, 0)), ((1.9, 0), (8, 0)), ((8, 0), (8, 5)), ((8, 5), (6, 5)), ((5, 5), (0, 5)),
                 ((0, 5), (0, 0))):
        line(a, b)
    for a, b in (((0.2, 0.2), (1, 0.2)), ((1.9, 0.2), (4, 0.2)), ((4.1, 0.2), (7.8, 0.2)), ((7.8, 0.2), (7.8, 4.8)),
                 ((7.8, 4.8), (6, 4.8)), ((5, 4.8), (4.1, 4.8)), ((4, 4.8), (0.2, 4.8)), ((0.2, 4.8), (0.2, 0.2)),
                 ((5, 4.8), (5, 5)), ((6, 4.8), (6, 5))):
        line(a, b)
    for x in (4, 4.1):
        line((x, 0.2), (x, 2))
        line((x, 2.8), (x, 4.8))
    d = doc.blocks.new("DOOR90")
    d.add_line((0, 0), (0, 0.9))
    d.add_arc((0, 0), 0.9, 0, 90)
    m.add_blockref("DOOR90", ((1 + at[0]) * k, (0.2 + at[1]) * k), {"layer": "A-DOOR", "xscale": k, "yscale": k,
                                                                     "zscale": k})
    line((4, 2), (3.2, 2), "A-DOOR")  # a door drawn loose
    m.add_arc(((4 + at[0]) * k, (2 + at[1]) * k), 0.8 * k, 90, 180, dxfattribs={"layer": "A-DOOR"})
    for y in (0.0, 0.1, 0.2):  # the window over a wall that runs on
        line((5, y), (6.5, y), "A-WINDOW")


def settings(**kw):
    return pw.Settings(**{"layers": dict(ROLES), **kw})


def test_the_walls_doors_and_windows_of_a_small_house(tmp_path):
    d = drawing(tmp_path, house)
    plan = pw.find(d, settings())
    assert len(plan.walls) == 1 and plan.unused == 0, plan.said()
    kinds = sorted((o.kind, round(o.width, 2)) for o in plan.openings)
    assert kinds == [("door", 0.8), ("door", 0.9), ("window", 1.5)]
    assert [round(w, 2) for _g, w in plan.gaps] == [1.0]
    assert plan.said() == "1 wall piece, 2 doors, 1 window, 1 gap left open"
    p = Project()
    b, = pw.build(p, d, settings(height=3.0), plan)
    assert b.layer == "A-WALL" and b.solid.is_closed()
    ring = 8 * 5 - 7.6 * 4.6 - 1.0 * 0.2 + 4.6 * 0.1  # doors filled in, the open gap not
    gone = 0.9 * 0.2 * 2.1 + 0.8 * 0.1 * 2.1 + 1.5 * 0.2 * 1.2
    assert b.solid.volume() == pytest.approx(ring * 3.0 - gone, rel=1e-3)
    mesh = p._building_mesh_now()
    import trimesh

    t = trimesh.Trimesh(mesh.vertices, mesh.faces)
    assert t.is_watertight and t.volume == pytest.approx(b.solid.volume(), rel=1e-6)
    # you can look through the window and the door, not through the wall under and over them
    import pyvista as pv

    seen = [pv.wrap(t).ray_trace((x, -1, z), (x, 9, z))[0][:, 1].min() for x, z in
            ((6.3, 1.5), (6.3, 0.5), (1.4, 1.0), (1.4, 2.5))]
    assert seen[0] > 1 and seen[1] == pytest.approx(0) and seen[2] > 1 and seen[3] == pytest.approx(0)
    p.save(tmp_path / "w.ptsm")
    assert Project.open(tmp_path / "w.ptsm").buildings[0].solid.volume() == pytest.approx(b.solid.volume())
    p.undo()
    assert not p.buildings and len(p.layers) == 1


def test_millimetres_and_real_world_coordinates(tmp_path):
    d = drawing(tmp_path, lambda doc, m: house(doc, m, 1000.0, (350_000.0, 180_000.0)), units=4)
    p = Project()
    b, = pw.build(p, d, settings(unit_scale=d.unit_scale))
    assert np.allclose(p.offset[:2], (350_004, 180_002), atol=1)
    assert b.solid.volume() == pytest.approx(5.3 * 3 - 0.906, rel=1e-3)


def test_turned_curved_and_closed_outline_walls(tmp_path):
    def fill(doc, m):
        m.add_lwpolyline([(0, 0), (6, 0), (6, 0.2), (0, 0.2)], close=True, dxfattribs={"layer": "A-WALL"})
        m.add_lwpolyline([(5.8, 0), (6, 0), (6, 4), (5.8, 4)], close=True, dxfattribs={"layer": "A-WALL"})
        m.add_circle((20, 0), 3, {"layer": "A-WALL"})
        m.add_circle((20, 0), 2.8, {"layer": "A-WALL"})
        c, s = np.cos(0.5), np.sin(0.5)
        for off in (0, 0.15):
            for a, b in ((0, 2), (3, 6)):
                m.add_line((30 + c * a - s * off, s * a + c * off), (30 + c * b - s * off, s * b + c * off),
                           {"layer": "A-WALL"})
        m.add_line((30 + c * 2, s * 2), (30 + c * 3, s * 3), {"layer": "A-WINDOW"})

    plan = pw.find(drawing(tmp_path, fill), settings())
    areas = sorted(g.area for g in plan.walls)
    assert areas == pytest.approx([0.9, 1.96, np.pi * (9 - 2.8 ** 2)], rel=0.01)
    assert len(plan.openings) == 1 and plan.openings[0].width == pytest.approx(1.0, abs=1e-3)


def test_a_tall_door_goes_to_the_top_and_bad_settings_are_told(tmp_path):
    d = drawing(tmp_path, house)
    p = Project()
    new = pw.build(p, d, settings(height=2.0, door_head=2.1, window_head=1.8))
    assert len(new) == 1 and new[0].solid.is_closed()
    for bad, said in (({"height": 0}, "wall height"), ({"window_sill": 3}, "higher than its sill"),
                      ({"layers": {"A-DOOR": "door"}}, "at least one layer"), ({"thickest": 0.05}, "No walls")):
        with pytest.raises(ValueError, match=said):
            pw.find(d, settings(**bad))
    assert pw.guess_role("A-WALL") == "wall" and pw.guess_role("I_Door_2") == "door"
    assert pw.guess_role("TINGKAP") == "window" and pw.guess_role("Furniture") == ""
    assert pw.blocks_used(d) == [("DOOR90", 1)]


def test_wall_solid_without_openings_and_with_neighbours():
    ring = Polygon([(0, 0), (10, 0), (10, 0.2), (0, 0.2)])
    assert pw.wall_solid(ring, 0, 3, []) is None
    cuts = [(Polygon([(x, 0), (x + 1, 0), (x + 1, 0.2), (x, 0.2)]), lo, hi)
            for x, lo, hi in ((1, 0, 2), (2.5, 0.9, 2), (2.5, 2.2, 2.6), (3.5, 0.9, 2), (9, 0, 3))]
    s = pw.wall_solid(ring, 0, 3, cuts)
    assert s.is_closed()
    assert s.volume() == pytest.approx(0.2 * (30 - 2 - 1.1 - 0.4 - 1.1 - 3), rel=1e-3)


def test_the_window_asks_shows_what_it_finds_and_makes_the_walls(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui import plan_walls_dialog as dlg_mod

    drawing(tmp_path, house)
    win = gui.MainWindow()
    win.synchronous = True

    def exec_(dlg):
        s = dlg.settings()
        assert s.layers == ROLES and s.blocks == {"DOOR90": "door"}
        assert dlg.summary.text() == "1 wall piece, 2 doors, 1 window, 1 gap left open."
        dlg.set_role("A-WALL", "")
        dlg.refresh()
        assert not dlg.ok_button.isEnabled() and "at least one layer" in dlg.summary.text()
        dlg.set_role("A-WALL", "wall")
        dlg.height_m.setValue(2.5)
        dlg._accept()
        assert dlg.result() == QDialog.Accepted
        return QDialog.Accepted

    monkeypatch.setattr(dlg_mod.PlanWallsDialog, "exec", exec_)
    win.run_command(f'planwalls "{tmp_path / "plan.dxf"}"') if hasattr(win, "run_command") else win._fx_plan_walls(
        str(tmp_path / "plan.dxf"))
    b, = win.project.buildings
    assert b.height == pytest.approx(2.5) and win._selection()[0] == [b.id]
    with pytest.raises(RuntimeError, match="no file"):
        win._fx_plan_walls(str(tmp_path / "gone.dxf"))
    win._may_close = lambda *a: True
    win.close()
