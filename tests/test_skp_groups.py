"""Saving a .skp with groups, components and tags (skp_groups.py), read back with the own readers."""
import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon

from postterra_sketchmapper import lines3d, skp_groups, skp_open
from postterra_sketchmapper import skp_structure as ss
from postterra_sketchmapper.export_nodes import area
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec


def total(prj):
    out = 0.0
    for m in prj.models:
        for p in m.parts:
            out += area(np.asarray(p.vertices) @ m.matrix[:3, :3].T + m.matrix[:3, 3], p.faces)
    return out


def box(p, name, at=(0, 0, 0), size=(1, 2, 3), colour=(10, 200, 30), textured=False):
    b = trimesh.creation.box(size)
    b.apply_translation(np.array(at) + (0, 0, size[2] / 2))
    kw = {}
    if textured:
        V, F = np.asarray(b.vertices)[b.faces].reshape(-1, 3), np.arange(36).reshape(-1, 3)
        kw = {"uv": V[:, [0, 2]] + V[:, [1, 1]], "image": np.random.default_rng(1).integers(0, 255, (8, 8, 3), np.uint8)}
    else:
        V, F = np.asarray(b.vertices), np.asarray(b.faces)
    return p._add_geo_model(name, [MeshPart(V, F, color=colour, name=name, **kw)], "x", None)


def design():
    p = Project()
    p.add_layer("Houses", (200, 10, 20))
    p.add_layer("Hidden", (1, 2, 3))
    house = p.add_building(Polygon([(0, 0), (8, 0), (8, 6), (0, 6)], [[(3, 2), (3, 4), (5, 4), (5, 2)]]), 5)
    p.set_roof(p.add_building(Polygon([(0, 20), (8, 20), (8, 26), (0, 26)]), 4).id, RoofSpec("gable", pitch=30.0))
    p.move_to_layer([house.id], [], "Houses")
    seat, back = box(p, "Seat", (20, 0, 0)), box(p, "Back", (20, 2, 1), (1, 0.2, 1), textured=True)
    _d, g = p.make_component([], [seat.id, back.id], "Chair")
    p.copy_items([], list(p.group_items(g.id)[1]), 5, 0)
    secret = box(p, "Secret", (40, 0, 0))
    p.move_to_layer([], [secret.id], "Hidden")
    p.layer("Hidden").visible = False
    lines3d.add_lines(p, [(np.array([[0, 0, 9.0], [1, 0, 9], [2, 2, 9]]), False)], "String", "Houses", (255, 0, 0))
    p.add_dimension((0, 0, 0), (8, 0, 0), (0, -1, 0))
    p.add_annotation("Front", (4, -2, 3), anchor=(4, 0, 2), leader_end=(4, -2, 3))
    p.add_scene({"position": [0, -50, 20], "focal_point": [4, 3, 2], "up": [0, 0, 1], "view_angle": 30.0}, "South",
                tags={"0": True, "Houses": False, "Hidden": False})
    p._rebuild()
    return p


def test_components_tags_and_the_rest_come_back(tmp_path):
    p = design()
    before = p._rev
    n = skp_groups.save(p, tmp_path / "d.skp")
    assert p._rev == before and p.layer("Hidden").visible is False
    chairs = p.instances("Chair")
    assert len(chairs) == 2 and n["components"] == 1 and n["copies"] == 2 and not n["left out"]
    q = Project()
    ss.bring_in(q, tmp_path / "d.skp")
    back = q.instances("Chair")
    assert len(back) == 2 and len(q.definitions) == 1
    shift = chairs[1].matrix[:3, 3] - chairs[0].matrix[:3, 3]
    assert np.allclose(np.abs(back[1].matrix[:3, 3] - back[0].matrix[:3, 3]), np.abs(shift), atol=1e-6)
    tags = {lay.name: lay for lay in q.layers}
    assert tags["Hidden"].visible is False and tuple(tags["Houses"].color) == (200, 10, 20)
    by = {g.name: {m.layer for m in q.models if m.id in q.group_items(g.id)[1]} for g in q.groups}
    assert by["Secret"] == {"Hidden"} and by["Building 1"] == {"Houses"} and by["String"] == {"Houses"}
    p.layer("Hidden").visible = True
    want = sum(area(*n.mesh()) for n in skp_groups.en.scene_nodes(p))
    assert total(q) == pytest.approx(want, rel=1e-5)
    flat = skp_open.load(tmp_path / "d.skp")  # today's import opens it too
    assert sum(area(x.vertices, x.faces) for x in flat.parts) == pytest.approx(want, rel=1e-5)
    assert any(x.image is not None for m in q.models for x in m.parts)
    s, = q.scenes
    assert s["name"] == "South" and np.allclose(s["camera"]["position"], (0, -50, 20))
    assert s["tags"]["Houses"] is False and s["camera"]["view_angle"] == pytest.approx(30)
    d, = q.dimensions
    assert np.allclose(d["b"], (8, 0, 0)) and np.allclose(d["offset"], (0, -1, 0))
    a, = q.annotations
    assert a["text"] == "Front" and np.allclose(a["anchor"], (4, 0, 2)) and np.allclose(a["point"], (4, -2, 3))


def test_nested_turned_and_mirrored_copies(tmp_path):
    p = Project()
    a, b = box(p, "A"), box(p, "B", (3, 0, 0), (1, 1, 1), (200, 0, 0))
    _d, inner = p.make_component([], [a.id], "Inner")
    _d, outer = p.make_component([], [*p.group_items(inner.id)[1], b.id], "Outer")
    ids = list(p.group_items(outer.id)[1])
    p.copy_items([], ids, 10, 0)
    p.rotate_items([], ids, 30.0)
    p.mirror_items([], ids, (0, 0), (0, 1), keep_original=False)
    n = skp_groups.save(p, tmp_path / "n.skp")
    assert n["components"] == 2
    q = Project()
    ss.bring_in(q, tmp_path / "n.skp")
    assert len(q.instances("Outer")) == 2 and len(q.instances("Inner")) == 2
    assert total(q) == pytest.approx(total(p), rel=1e-6)

    def boxes(prj):
        rows = [np.round(np.concatenate(m.bounds()), 5).tolist() for m in prj.models]
        return sorted(rows)

    assert np.allclose(boxes(p), boxes(q), atol=2e-5)
    vol = sum(trimesh.Trimesh(np.asarray(x.vertices) @ m.matrix[:3, :3].T + m.matrix[:3, 3],
                              x.faces if np.linalg.det(m.matrix[:3, :3]) > 0 else x.faces[:, ::-1]).volume
              for m in q.models for x in m.parts)
    assert vol == pytest.approx(2 * 7, rel=1e-5)  # every face looks outwards


def test_real_coordinates_and_an_empty_design(tmp_path):
    with pytest.raises(ValueError, match="nothing to export"):
        skp_groups.save(Project(), tmp_path / "e.skp")
    assert not list(tmp_path.iterdir())
    p = Project()
    box(p, "A")
    p.offset = np.array([500.0, 700.0, 3.0])
    skp_groups.save(p, tmp_path / "r.skp", real_coords=True)
    q = Project()
    ss.bring_in(q, tmp_path / "r.skp")
    assert np.allclose(q.scene_bounds()[0], (499.5, 699, 3), atol=1e-5)


def test_the_window_saves_it(qapp, tmp_path):
    from postterra_sketchmapper import gui

    win = gui.MainWindow()
    win.synchronous = True
    win._project_opened(design())
    win.run_command(f'skpout "{tmp_path / "w"}"')
    assert "1 component" in win.statusBar().currentMessage()
    q = Project()
    ss.bring_in(q, tmp_path / "w.skp")
    assert len(q.instances("Chair")) == 2
    win._may_close = lambda *a: True
    win.close()
