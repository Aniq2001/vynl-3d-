"""A .skp file with its groups, components, tags and scenes (skp_structure.py), read with the own reader only."""
import numpy as np
import pytest
from skp_helpers import DATA, INCH

from postterra_sketchmapper import lines3d, skp_open
from postterra_sketchmapper import skp_structure as ss
from postterra_sketchmapper.export_nodes import area
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.third_party.openskp import create


def total(parts, m=None):
    m = np.eye(4) if m is None else m
    return sum(area(np.asarray(p.vertices) @ m[:3, :3].T + m[:3, 3], p.faces) for p in parts)


@pytest.mark.parametrize("path", sorted(DATA.glob("*.skp")), ids=lambda p: p.stem)
def test_every_fixture_has_the_faces_the_flat_import_has(path):
    p = Project()
    try:
        flat = skp_open.load(path)
    except ValueError:
        with pytest.raises(ValueError, match="No faces or lines"):
            ss.bring_in(p, path)
        return
    ss.bring_in(p, path)
    assert sum(total(m.parts, m.matrix) for m in p.models) == pytest.approx(total(flat.parts), rel=1e-6)
    lo = np.min([m.bounds()[0] for m in p.models if not lines3d.is_lines(m)], axis=0)
    v = np.vstack([np.asarray(q.vertices) for q in flat.parts]) + flat.offset
    assert np.allclose(lo, v.min(axis=0), atol=1e-5)


def square(b, z=0.0, **kw):
    b.add_face([(0, 0, z), (10, 0, z), (10, 10, z), (0, 10, z)], **kw)


def file(tmp_path):
    b = create.create()
    red, blue = b.add_material("Red", (255, 0, 0)), b.add_material("Blue", (0, 0, 255))
    walls, off = b.add_layer("Walls", (1, 2, 3)), b.add_layer("Off", (9, 9, 9), hidden=True)
    with b.add_component_definition("Leaf") as leaf:
        square(leaf)
        square(leaf, 5, material=red)
    with b.add_component_definition("Tree") as tree_:
        tree_.add_instance(leaf, name="low")
        tree_.add_instance(leaf, name="high", translation=(0, 0, 100), layer=off)
    with b.add_group("Room", translation=(0, 300, 0), layer=walls) as g:
        square(g)
    b.add_instance(tree_, name="T1", layer=walls)
    b.add_instance(tree_, name="T2", translation=(200, 0, 0), layer=walls)
    b.add_instance(tree_, name="T3", translation=(400, 0, 0), material=blue)
    b.add_instance(leaf, name="Gone", hidden=True)
    square(b, 20)
    b.add_polyline([(0, 0, 50), (10, 0, 50), (10, 10, 60)], layer=walls)
    b.add_dimension((0, 0, 0), (100, 0, 0), offset=(0, 20, 0))
    b.add_text("Hello", (10, 20, 30), (0, 0, 40))
    b.add_scene("Front", (0, -500, 100), (0, 0, 100), hidden_layers=[walls])
    b.add_scene("Flat", (0, 0, 900), (0, 0, 0), (0, 1, 0), perspective=False, ortho_height=400)
    path = tmp_path / "made.skp"
    path.write_bytes(b.to_bytes())
    return path


def test_groups_components_tags_scenes_and_labels(tmp_path):
    path = file(tmp_path)
    p = Project()
    got = ss.bring_in(p, path)
    names = {d.name for d in p.definitions}
    assert len(p.instances("Tree")) + len(p.instances("Tree#1")) == 3 and {"Tree", "Leaf"} <= names
    assert got.contents.left_out["hidden groups and components"] == 1
    by_name = {g.name: g for g in p.groups}
    assert set(by_name) >= {"T1", "T2", "T3", "low", "high", "Room"} and not by_name["Room"].is_component
    t1 = by_name["T1"]
    tags = {m.layer for m in p.models if m.id in p.group_items(t1.id)[1]}
    assert tags == {"Walls", "Off"}  # things on no tag take the copy's tag; under "Off" everything is off
    assert p.layer("Off").visible is False and tuple(p.layer("Walls").color) == (1, 2, 3)
    assert p.group(by_name["T2"].id).definition == t1.definition
    assert np.allclose(by_name["T2"].matrix[:3, 3], (200 * INCH, 0, 0))
    t3 = {tuple(q.color) for m in p.models if m.id in p.group_items(by_name["T3"].id)[1] for q in m.parts}
    assert t3 == {(0, 0, 255), (255, 0, 0)}  # the copy's paint on what has none of its own
    line = next(m for m in p.models if lines3d.is_lines(m))
    (run, closed), = lines3d.runs_of(line)
    assert line.layer == "Walls" and len(run) == 3 and not closed and np.allclose(run[-1] / INCH, (10, 10, 60))
    assert [s["name"] for s in p.scenes] == ["Front", "Flat"]
    front, flat = p.scenes
    assert np.allclose(front["camera"]["position"], np.array([0, -500, 100]) * INCH)
    assert front["tags"]["Walls"] is False and front["tags"]["0"] is True and flat["tags"]["Walls"] is True
    assert flat["camera"]["parallel"] and flat["camera"]["parallel_scale"] == pytest.approx(200 * INCH)
    d, = p.dimensions
    assert np.allclose(d["b"], (100 * INCH, 0, 0)) and np.allclose(d["offset"], (0, 20 * INCH, 0))
    a, = p.annotations
    assert a["text"] == "Hello" and np.allclose(a["anchor"], np.array([10, 20, 30]) * INCH)
    assert np.allclose(a["point"], np.array([10, 20, 70]) * INCH)
    p.save(tmp_path / "p.ptsm")
    assert len(Project.open(tmp_path / "p.ptsm").groups) == len(p.groups)
    p.undo()
    assert not p.models and not p.groups and not p.definitions and not p.scenes and len(p.layers) == 1


def test_a_second_file_stands_beside_the_first(tmp_path):
    path = file(tmp_path)
    p = Project()
    ss.bring_in(p, path)
    x = p.scene_bounds()[1][0]
    n = len(p.models)
    ss.bring_in(p, path)
    assert min(m.bounds()[0][0] for m in p.models[n:]) == pytest.approx(x + 2.0)
    assert len(p.layers) == 3 and len({m.name for m in p.models}) == len(p.models)


def test_too_many_copies_are_joined_and_nothing_is_lost(tmp_path, monkeypatch):
    path = file(tmp_path)
    whole = skp_open.load(path)
    for limit, groups in ((4, 4), (3, 0)):
        monkeypatch.setattr(ss, "MAX_COPIES", limit)
        p = Project()
        got = ss.bring_in(p, path)
        assert got.contents.joined and len(p.groups) == groups
        assert sum(total(m.parts, m.matrix) for m in p.models) == pytest.approx(total(whole.parts))
        assert "Off" in {m.layer for m in p.models}


def test_chains_join_edges_where_two_meet():
    runs = ss._chains([(1, 2), (2, 3), (3, 1), (4, 5), (6, 5), (6, 7), (6, 8)])
    assert sorted((len(r), c) for r, c in runs) == [(2, False), (2, False), (3, False), (3, True)]


def test_the_window_brings_it_in_and_tells_of_a_bad_file(qapp, tmp_path):
    from postterra_sketchmapper import gui

    path = file(tmp_path)
    win = gui.MainWindow()
    win.synchronous = True
    win.run_command(f'skpgroups "{path}"')
    assert len(win.project.groups) >= 8 and "Imported made.skp" in win.statusBar().currentMessage()
    (tmp_path / "bad.skp").write_bytes(b"not a drawing")
    with pytest.raises(RuntimeError, match="could not be read"):
        win._fx_import_skp(tmp_path / "bad.skp")
    win._may_close = lambda *a: True
    win.close()
