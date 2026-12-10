"""Models made on a building (curtain walls, lattices, pipes) belong to it: Project.attached moves, turns, mirrors,
copies and deletes them with the building."""
import json
import zipfile

import numpy as np
from shapely.geometry import box

from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project


def _scene():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    v = np.array([[0, -0.2, 0], [10, -0.2, 0], [10, -0.2, 3], [0, -0.2, 3]], float)
    m = prj._add_geo_model("Curtain wall", [MeshPart(vertices=v, faces=np.array([[0, 1, 2], [0, 2, 3]]),
                                                     name="glass")], "curtain")
    prj.attach_model(m.id, b.id)
    return prj, b.id, m.id


def _lo(prj, mid):
    return np.asarray(prj.model(mid).bounds()[0], float)


def test_attached_model_moves_turns_and_mirrors_with_its_building():
    prj, bid, mid = _scene()
    assert prj.attached_models(bid) == [mid]
    prj.move_items([bid], [], 5.0, 2.0)
    assert np.allclose(_lo(prj, mid), (5, 1.8, 0))
    prj.rotate_items([bid], [], 180.0, origin=(10.0, 5.0))
    assert np.allclose(prj.model(mid).bounds()[1], (15, 8.2, 3))
    prj.mirror_items([bid], [], (0, 5), (1, 5), keep_original=False)  # mirror in the line y = 5
    assert np.allclose(_lo(prj, mid), (5, 1.8, 0))


def test_attached_model_is_deleted_with_its_building():
    prj, bid, mid = _scene()
    prj.remove_items([bid], [])
    assert prj.model(mid) is None and prj.attached == {}
    prj.undo()
    assert prj.model(mid) is not None and prj.attached == {mid: bid}


def test_moving_the_model_alone_keeps_the_link():
    prj, bid, mid = _scene()
    prj.move_items([], [mid], 0.0, -1.0)
    assert np.allclose(_lo(prj, mid), (0, -1.2, 0))
    assert prj.attached == {mid: bid}
    assert np.allclose(prj.building(bid).polygon.bounds, (0, 0, 10, 6))
    prj.remove_items([], [mid])
    assert prj.attached == {} and prj.building(bid) is not None


def test_copying_a_building_copies_its_attached_models():
    prj, bid, mid = _scene()
    new_b, new_m = prj.copy_items([bid], [], 20.0, 0.0)
    assert len(new_b) == 1 and len(new_m) == 1
    assert prj.attached == {mid: bid, new_m[0]: new_b[0]}
    assert np.allclose(_lo(prj, new_m[0]), (20, -0.2, 0))


def test_attached_round_trip_and_old_files(tmp_path):
    prj, bid, mid = _scene()
    path = tmp_path / "att.ptsm"
    prj.save(path)
    assert Project.open(path).attached == {mid: bid}
    with zipfile.ZipFile(path) as z:
        names = {n: z.read(n) for n in z.namelist()}
    doc = json.loads(names["project.json"])
    doc.pop("attached")
    names["project.json"] = json.dumps(doc).encode()
    with zipfile.ZipFile(path, "w") as z:
        for n, data in names.items():
            z.writestr(n, data)
    assert Project.open(path).attached == {}
