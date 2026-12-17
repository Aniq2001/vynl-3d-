"""A component as a project file and back (component_files.py)."""
import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from postterra_sketchmapper.component_files import reload_component, save_component
from postterra_sketchmapper.project import Project


def moved(x, y=0.0, turn=0.0):
    m = trimesh.transformations.rotation_matrix(np.radians(turn), [0, 0, 1])
    m[:3, 3] = x, y, 0
    return m


def design(tmp_path):
    """Two copies of "hut" (a building and a copy of "lamp") and one lamp by itself."""
    p = Project()
    f = tmp_path / "lamp.obj"
    trimesh.creation.box((1, 1, 2)).export(f)
    m = p.import_model(f)
    _d, lamp = p.make_component([], [m.id], "lamp")
    b = p.add_building(box(10, 0, 16, 5), 3)
    b = b if hasattr(b, "id") else p.buildings[-1]
    p.set_layer([b.id], [], "huts") if hasattr(p, "set_layer") else None
    p.place_component("lamp", moved(12, 8))
    inner = p.instances("lamp")[-1]
    ib, im = p.group_items(inner.id)
    p.make_component([b.id, *ib], list(im), "hut")
    p.place_component("hut", moved(50, 10, 90))
    return p


def areas(p):
    return sorted(round(b.polygon.area * (b.roof_z - b.base_z), 2) for b in p.buildings)


def test_out_changed_and_back_in_every_copy(tmp_path):
    p = design(tmp_path)
    assert len(p.instances("hut")) == 2 and len(p.instances("lamp")) == 3 and areas(p) == [90, 90]
    path = tmp_path / "hut.ptsm"
    before = (len(p.groups), p._rev)
    save_component(p, "hut", path)
    assert (len(p.groups), p._rev) == before
    q = Project.open(path)
    assert areas(q) == [90] and len(q.models) == 1 and [d.name for d in q.definitions] == ["lamp"]
    assert q.title == "hut" and len(q.instances("lamp")) == 1

    places = [g.matrix.copy() for g in p.instances("hut")]
    assert reload_component(p, "hut", path) == 2  # nothing changed in the file
    assert areas(p) == [90, 90] and [d.name for d in p.definitions] == ["lamp", "hut"]
    assert len(p.instances("lamp")) == 3

    q.add_building(box(0, 20, 2, 22), 5)  # changed there
    q.save(path)
    reload_component(p, "hut", path)
    assert areas(p) == [20, 20, 90, 90] and [d.name for d in p.definitions] == ["lamp", "hut"]
    for g, was in zip(p.instances("hut"), places):
        assert np.allclose(g.matrix, was)
        new = next(b for b in p.buildings if b.id in g.buildings and round(b.polygon.area) == 4)
        want = (g.matrix @ [1, 21, 0, 1])[:2]
        assert np.allclose([new.polygon.centroid.x, new.polygon.centroid.y], want, atol=1e-6)
    p.undo()
    assert areas(p) == [90, 90]
    p.redo()
    p.save(tmp_path / "all.ptsm")
    assert areas(Project.open(tmp_path / "all.ptsm")) == [20, 20, 90, 90]
    p.place_component("hut", moved(100))  # new copies are the new one
    assert areas(p).count(20) == 3


def test_another_component_with_the_same_name_comes_in_beside_it(tmp_path):
    p = design(tmp_path)
    path = tmp_path / "hut.ptsm"
    save_component(p, "hut", path)
    q = Project.open(path)
    f = tmp_path / "ball.obj"
    trimesh.creation.icosphere(1).export(f)
    lamp = q.instances("lamp")[0]
    q.checkpoint()
    m = q.import_model(f)
    lamp.models.append(m.id)
    q.sync_definition(lamp.id)
    q.save(path)
    reload_component(p, "hut", path)
    names = [d.name for d in p.definitions]
    assert len(names) == 3 and {"lamp", "hut"} < set(names)
    assert len(p.instances("lamp")) == 1  # the one by itself is still the old lamp
    other = next(n for n in names if n not in ("lamp", "hut"))
    assert len(p.instances(other)) == 2 and len(p.models) == 5


def test_a_component_is_never_put_inside_itself(tmp_path):
    p = design(tmp_path)
    path = tmp_path / "all.ptsm"
    p.save(path)  # this project holds huts and lamps
    n = reload_component(p, "lamp", path)
    assert n == 3 and len(p.definitions) == 4
    p.save(tmp_path / "x.ptsm")
    assert areas(Project.open(tmp_path / "x.ptsm")) == areas(p) == [90] * 8  # 2 huts, and 2 in each of the 3 lamps


def test_trouble_changes_nothing(tmp_path):
    p = design(tmp_path)
    rev = p._rev
    (tmp_path / "bad.ptsm").write_bytes(b"hello")
    Project().save(tmp_path / "empty.ptsm")
    for name, text in (("no.ptsm", "no file"), ("bad.ptsm", "not a project"), ("empty.ptsm", "no buildings")):
        with pytest.raises(ValueError, match=text):
            reload_component(p, "hut", tmp_path / name)
    with pytest.raises(ValueError, match="no component called"):
        reload_component(p, "tree", tmp_path / "empty.ptsm")
    g = p.instances("lamp")[0]
    g.matrix = trimesh.transformations.rotation_matrix(0.5, [1, 0, 0])
    save_component(p, "hut", tmp_path / "hut.ptsm")
    with pytest.raises(ValueError, match="tilted"):
        reload_component(p, "lamp", tmp_path / "hut.ptsm")
    assert p._rev == rev


def test_the_window(qapp, tmp_path):
    from postterra_sketchmapper import gui

    win = gui.MainWindow()
    win.synchronous = True
    with pytest.raises(RuntimeError, match="no component"):
        win.run_command("savecomponent")
    win._project_opened(design(tmp_path))
    prj = win.project
    b, m = prj.group_items(prj.instances("hut")[0].id)
    win._set_selection(b, m)
    path = tmp_path / "out.ptsm"
    win.run_command(f'savecomponent "{path}"')
    q = Project.open(path)
    q.add_building(box(0, 20, 2, 22), 5)
    q.save(path)
    win.run_command(f'reloadcomponent "{path}"')
    assert areas(prj) == [20, 20, 90, 90] and "2 copies" in win.statusBar().currentMessage()
    assert len(win._selection()[0]) == 4
    edit = next(a.menu() for a in win.main_menu.actions() if a.text().replace("&", "") == "Edit")
    texts = [a.text() for a in edit.actions()]
    assert texts.index("Reload Component…") == texts.index("Save Component as a File…") + 1
    prj.file_path = str(path.resolve())
    with pytest.raises(RuntimeError, match="have open"):
        win.run_command(f'savecomponent "{path}"')
    win._may_close = lambda *a: True
    win.close()
