"""A model whose every face comes twice (owner, 14 Dec, Oggy's house from a .glb: "fix"). Two-sided exports (SketchUp's
Collada, Sketchfab's glTF) write each face again, reversed, with its back material. Drawn together, the two copies
fight for the same pixels: the purple roof showed in speckled patches mixed with the plain back copy. On import, one
copy of each such pair is kept: the textured one, else the one facing out of the model."""
import numpy as np
import trimesh

from postterra_sketchmapper.loaders import MeshPart, drop_back_twins, load_mesh


def _coincident(parts) -> int:
    keys = {}
    for pi, p in enumerate(parts):
        for t in np.round(p.vertices[p.faces], 5):
            keys.setdefault(tuple(sorted(map(tuple, t))), []).append(pi)
    return sum(len(v) - 1 for v in keys.values())


def _box_parts():
    box = trimesh.creation.box((4.0, 3.0, 2.0))  # outward faces
    roof = box.faces[box.face_normals[:, 2] > 0.9]
    rest = box.faces[box.face_normals[:, 2] <= 0.9]
    V = np.asarray(box.vertices, float)
    uv = V[:, :2] / 4.0
    img = np.full((4, 4, 3), (110, 40, 220), np.uint8)
    return [MeshPart(V, roof.copy(), uv, img, None, "roof"),  # textured roof, its front
            MeshPart(V, rest.copy(), None, None, (222, 214, 200), "walls"),
            MeshPart(V, roof[:, ::-1].copy(), None, None, (255, 255, 240), "roof_back"),  # back copies, plain
            MeshPart(V, rest[:, ::-1].copy(), None, None, (36, 47, 66), "walls_back")]


def test_back_copies_go_and_the_front_stays():
    parts = drop_back_twins(_box_parts())
    assert _coincident(parts) == 0
    names = {p.name: len(p.faces) for p in parts}
    assert names == {"roof": 2, "walls": 10}  # the textured roof and the outward walls, every face once


def test_a_textured_back_copy_wins_over_a_plain_front():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    plain = MeshPart(V, np.array([[0, 1, 2]]), None, None, (200, 200, 200), "front")
    tex = MeshPart(V, np.array([[0, 2, 1]]), V[:, :2], np.zeros((2, 2, 3), np.uint8), None, "back")
    assert [p.name for p in drop_back_twins([plain, tex])] == ["back"]


def test_single_sided_faces_are_kept():
    parts = _box_parts()[:2]
    out = drop_back_twins(parts)
    assert sum(len(p.faces) for p in out) == 12


def test_a_two_sided_glb_imports_each_face_once(tmp_path):
    scene = trimesh.Scene()
    for name, faces, colour in [(p.name, p.faces, p.color or (110, 40, 220)) for p in _box_parts()]:
        m = trimesh.Trimesh(_box_parts()[0].vertices, faces, process=False)
        m.visual.face_colors = (*colour, 255)
        scene.add_geometry(m, node_name=name, geom_name=name)
    path = tmp_path / "two_sided.glb"
    scene.export(str(path))
    model = load_mesh(path)
    assert sum(len(p.faces) for p in model.parts) == 12
    assert _coincident(model.parts) == 0


def test_a_saved_two_sided_model_opens_with_each_face_once(tmp_path):
    from postterra_sketchmapper.project import Project

    path = tmp_path / "two_sided.glb"
    scene = trimesh.Scene()
    for p in _box_parts():
        m = trimesh.Trimesh(p.vertices, p.faces, process=False)
        m.visual.face_colors = (*(p.color or (110, 40, 220)), 255)
        scene.add_geometry(m, node_name=p.name, geom_name=p.name)
    scene.export(str(path))
    prj = Project()
    prj.import_model(path)
    prj.models[0].parts = _box_parts()  # as a model imported before the fix was saved
    out = tmp_path / "c.ptsm"
    prj.save(out)
    again = Project.open(out)
    assert _coincident(again.models[0].parts) == 0
    assert len(again.models[0].parts) == 4  # parts stay in order (a part left empty stays, with no faces)
