"""The design as a 3D DXF with faces (dxf_faces.py), read back with ezdxf."""
import ezdxf
import numpy as np
import pytest
import trimesh
from ezdxf.render import MeshBuilder
from shapely.geometry import Point, Polygon

from postterra_sketchmapper import dxf_faces, lines3d
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec


def design():
    p = Project()
    p.add_layer("Houses")
    p.add_layer("Gar/den")
    p.current_layer = "Houses"
    a = p.add_building(Polygon([(0, 0), (8, 0), (8, 6), (0, 6)], [[(3, 2), (3, 4), (5, 4), (5, 2)]]), 5)
    b = p.add_building(Polygon([(20, 0), (28, 0), (28, 6), (20, 6)]), 4)
    p.set_roof(b.id, RoofSpec("gable", pitch=30.0))
    box = trimesh.creation.box((1, 2, 3))
    part = MeshPart(np.asarray(box.vertices), np.asarray(box.faces), color=(10, 200, 30), name="box")
    m = p._add_geo_model("Box", [part], "x", None)
    p.move_to_layer([], [m.id], "Gar/den")
    p._rebuild()
    return p, a, b, m


def meshes(doc, layer):
    out = []
    for e in doc.modelspace().query(f'POLYLINE[layer=="{layer}"]'):
        if e.is_poly_face_mesh:
            mb = MeshBuilder.from_polyface(e)
            out.append((e, trimesh.Trimesh([tuple(v) for v in mb.vertices], [tuple(f) for f in mb.faces])))
    return out


def test_polyfaces_by_tag_with_colours_and_the_true_place(tmp_path):
    p, a, b, m = design()
    p.offset = np.array([350_000.0, 180_000.0, 10.0])
    got = dxf_faces.export_faces(p, tmp_path / "d.dxf")
    doc = ezdxf.readfile(tmp_path / "d.dxf")
    assert not doc.audit().has_errors
    assert doc.units == 6 and {"Houses", "Gar_den"} <= {x.dxf.name for x in doc.layers}
    houses = next(lay for lay in p.layers if lay.name == "Houses")
    assert tuple(doc.layers.get("Houses").rgb) == tuple(houses.color)
    (e, box), = meshes(doc, "Gar_den")
    assert box.is_watertight and box.volume == pytest.approx(6.0)
    assert ezdxf.colors.int2rgb(e.dxf.true_color) == (10, 200, 30)
    lo, hi = m.bounds()
    assert np.allclose(box.bounds, [lo + p.offset, hi + p.offset])
    whole = trimesh.util.concatenate([t for _e, t in meshes(doc, "Houses")])
    whole.merge_vertices()
    mesh = p._building_mesh_now()
    drawn = trimesh.Trimesh(mesh.vertices, mesh.faces)
    assert whole.is_watertight == drawn.is_watertight and whole.area == pytest.approx(drawn.area, rel=1e-6)
    assert whole.volume == pytest.approx(drawn.volume, rel=1e-3)
    assert got["things"] == 3 and got["faces"] == sum(len(t.faces) for _e, t in meshes(doc, "Houses")) + 12


def test_hidden_lines_are_the_ones_inside_flat_faces(tmp_path):
    p, *_ = design()
    dxf_faces.export_faces(p, tmp_path / "d.dxf")
    (e, _box), = meshes(ezdxf.readfile(tmp_path / "d.dxf"), "Gar_den")
    hidden = []
    corners = [v for v in e.vertices if v.is_poly_face_mesh_vertex]
    for v in e.vertices:
        if v.is_face_record:
            i = [v.dxf.vtx0, v.dxf.vtx1, v.dxf.vtx2]
            for k in range(3):
                if i[k] < 0:
                    a, b = corners[abs(i[k]) - 1].dxf.location, corners[abs(i[(k + 1) % 3]) - 1].dxf.location
                    hidden.append(sum(abs(x) > 1e-6 for x in (b - a)))
    assert len(hidden) == 12 and set(hidden) == {2}  # the two sides of the six diagonals


def test_3dfaces_free_lines_and_hidden_tags(tmp_path):
    p, a, b, m = design()
    lines3d.add_lines(p, [(np.array([[0, 0, 5.0], [1, 0, 6], [2, 2, 7]]), False)], "Line", "Houses", (255, 0, 0))
    p.layer("Gar/den").visible = False
    got = dxf_faces.export_faces(p, tmp_path / "d.dxf", "3dface")
    doc = ezdxf.readfile(tmp_path / "d.dxf")
    faces = doc.modelspace().query("3DFACE")
    assert len(faces) == got["faces"] and {f.dxf.layer for f in faces} == {"Houses"}
    assert any(f.dxf.get("invisible_edges", 0) for f in faces)
    line, = doc.modelspace().query("POLYLINE")
    assert line.is_3d_polyline and [tuple(v.dxf.location) for v in line.vertices][1] == (1, 0, 6)
    assert ezdxf.colors.int2rgb(line.dxf.true_color) == (255, 0, 0)


def test_a_big_mesh_is_split_and_an_empty_design_says_so(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="nothing to export"):
        dxf_faces.export_faces(Project(), tmp_path / "no.dxf")
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(dxf_faces, "MAX_FACES", 100)
    p = Project()
    ball = trimesh.creation.icosphere(3)
    p._add_geo_model("Ball", [MeshPart(np.asarray(ball.vertices), np.asarray(ball.faces), color=(1, 2, 3))], "x", None)
    p.add_building(Point(20, 0).buffer(4), 3)
    dxf_faces.export_faces(p, tmp_path / "b.dxf")
    doc = ezdxf.readfile(tmp_path / "b.dxf")
    parts = [MeshBuilder.from_polyface(e) for e in doc.modelspace().query("POLYLINE")]
    assert len(parts) > 10 and max(len({tuple(v) for v in x.vertices}) for x in parts) <= 100
    with pytest.raises(ValueError, match="kind"):
        dxf_faces.export_faces(p, tmp_path / "b.dxf", "solid")
    monkeypatch.setattr(dxf_faces, "MAX_ALL", 100)
    with pytest.raises(ValueError, match="triangles"):
        dxf_faces.export_faces(p, tmp_path / "b.dxf")
