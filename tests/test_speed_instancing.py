"""Copies of a component share one mapper (ui/instancing.py) and move as glyphs (ui/copy_glyphs.py)."""
import numpy as np
import pytest

from postterra_sketchmapper.gui import MainWindow, _world_to_display
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project


def _parts():
    """A textured plate and a plain box above it, 1 m across."""
    import pyvista as pv

    image = np.zeros((16, 16, 3), np.uint8)
    image[:8] = (200, 60, 40)
    v = np.array([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], float)
    plate = MeshPart(vertices=v, faces=np.array([(0, 1, 2), (0, 2, 3)], np.int64),
                     uv=np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float), image=image, name="plate")
    box = pv.Box(bounds=(-0.3, 0.3, -0.2, 0.2, 0.5, 1.0)).triangulate()
    block = MeshPart(vertices=np.asarray(box.points, float),
                     faces=np.asarray(box.faces, np.int64).reshape(-1, 4)[:, 1:], color=(90, 140, 190), name="box")
    return [plate, block]


def _project(path, copies):
    """One component placed *copies* times in a row, 3 m apart, each turned and sized a little differently."""
    prj = Project()
    mid = prj._next_model_id()
    prj.models.append(ModelObject(id=mid, name="Post", parts=_parts(), matrix=np.eye(4)))
    d, _first = prj.make_component([], [mid], name="Post")
    for i in range(1, copies):
        a = np.eye(4)
        c, s = np.cos(0.3 * i), np.sin(0.3 * i)
        a[:3, :3] = np.array([(c, -s, 0), (s, c, 0), (0, 0, 1)]) * (1.0 + 0.01 * i)
        a[:3, 3] = (3.0 * i, 0.0, 0.0)
        prj.place_component(d.name, a)
    prj.save(path)
    return path


@pytest.fixture
def open_window(qapp, tmp_path, monkeypatch):
    def make(copies=3, speed=True):
        monkeypatch.setenv("POSTTERRA_FEATURES", "speed" if speed else "")
        win = MainWindow()
        win.synchronous = True
        win.open_data(str(_project(tmp_path / f"copies{copies}.ptsm", copies)))
        return win

    return make


def _actors(win, mid):
    return [a for a, o in zip(win.model_actors, win.model_objs) if o.model_id == mid]


def _mids(win):
    return [m.id for m in win.project.models]


def _mapper(actor):
    return actor.GetMapper().__this__


def _matrix(actor):
    m = actor.GetMatrix()
    return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])


def _world_points(actor):
    """Where the actor draws its mesh's points."""
    p = np.asarray(actor.mapper.dataset.points, float)
    m = _matrix(actor)
    return p @ m[:3, :3].T + m[:3, 3]


def _box(points):
    return np.concatenate([points.min(axis=0), points.max(axis=0)])


def _check_places(win):
    """Every surface is drawn exactly where its SceneObject says (that is where it is drawn with the switch off)."""
    for a, o in zip(win.model_actors, win.model_objs):
        assert np.allclose(_box(_world_points(a)), _box(o.vertices), atol=1e-6), o.name


def test_copies_share_one_mapper_and_stay_where_they_are(open_window):
    win = open_window()
    mids = _mids(win)
    assert len(mids) == 3 and len(win.model_actors) == 6
    for part in (0, 1):
        assert len({_mapper(_actors(win, mid)[part]) for mid in mids}) == 1
        assert len({tuple(_box(_world_points(_actors(win, mid)[part])).round(3)) for mid in mids}) == 3
    assert _mapper(_actors(win, mids[0])[0]) != _mapper(_actors(win, mids[0])[1])
    _check_places(win)
    looks = [(a.GetTexture() is not None, a.GetProperty().GetColor(), a.GetProperty().GetAmbient(),
              a.GetProperty().GetInterpolation()) for a in win.model_actors]
    places = [_box(o.vertices) for o in win.model_objs]
    off = open_window(speed=False)
    assert len({_mapper(a) for a in off.model_actors}) == 6
    assert all(np.allclose(_matrix(a), np.eye(4)) for a in off.model_actors)
    assert looks == [(a.GetTexture() is not None, a.GetProperty().GetColor(), a.GetProperty().GetAmbient(),
                      a.GetProperty().GetInterpolation()) for a in off.model_actors]
    for a, box in zip(off.model_actors, places):
        assert np.allclose(_box(_world_points(a)), box, atol=1e-6)


def test_picking_names_the_copy_clicked(open_window):
    win = open_window()
    win.plotter.render()
    for mid in _mids(win):
        box = next(o for o in win.model_objs if o.model_id == mid and o.name.endswith("box"))
        top = box.vertices[box.vertices[:, 2] > box.vertices[:, 2].max() - 1e-6].mean(axis=0)
        cam = win.plotter.renderer.GetActiveCamera()
        cam.SetFocalPoint(*top)
        cam.SetPosition(*(top + (0.0, -0.001, 12.0)))
        cam.SetViewUp(0.0, 1.0, 0.0)
        win.plotter.renderer.ResetCameraClippingRange()
        x, y = _world_to_display(win.plotter, top)[:2]
        hit = win._model_hit(int(x), int(y))
        assert hit is not None and hit["mid"] == mid and hit["part"] == 1
        assert abs(hit["pos"][2] - top[2]) < 0.01
        assert np.allclose(hit["normal"], (0.0, 0.0, 1.0), atol=1e-6)


def test_mirrored_and_stretched_copies_are_not_shared(open_window):
    win = open_window(4)
    prj = win.project
    mirrored, stretched = prj.models[1], prj.models[2]
    mirrored.matrix = mirrored.matrix @ np.diag((-1.0, 1.0, 1.0, 1.0))
    stretched.matrix = stretched.matrix @ np.diag((1.0, 1.0, 2.0, 1.0))
    win.render_model()
    shared = _mapper(_actors(win, prj.models[0].id)[1])
    for m in (mirrored, stretched):
        actor = _actors(win, m.id)[1]
        assert _mapper(actor) != shared and np.allclose(_matrix(actor), np.eye(4))
    assert _mapper(_actors(win, prj.models[3].id)[1]) == shared
    _check_places(win)


def test_one_copy_moved_painted_hidden_or_deleted_leaves_the_others(open_window):
    win = open_window(4)
    prj = win.project
    a, b, c, d = _mids(win)
    before = {mid: _box(_world_points(_actors(win, mid)[1])) for mid in (a, b, c, d)}
    prj.move_items([], [b], 0.0, 5.0)
    prj.model(c).color = (10, 20, 30)
    win.render_model()
    _check_places(win)
    assert np.allclose(_box(_world_points(_actors(win, b)[1])), before[b] + (0, 5, 0, 0, 5, 0), atol=1e-6)
    assert np.allclose(_box(_world_points(_actors(win, a)[1])), before[a], atol=1e-6)
    shared = _mapper(_actors(win, a)[1])
    assert _mapper(_actors(win, b)[1]) == shared and _mapper(_actors(win, d)[1]) == shared
    assert np.allclose(_actors(win, c)[1].prop.GetColor(), np.array((10, 20, 30)) / 255)
    assert _actors(win, c)[0].GetTexture() is None and _actors(win, a)[0].GetTexture() is not None
    assert np.allclose(_actors(win, a)[1].prop.GetColor(), np.array((90, 140, 190)) / 255)

    win.hidden_models = {b}
    win.render_model()
    assert not _actors(win, b) and len(win.model_actors) == 6
    win.hidden_models = set()
    prj.remove_models([d])
    win.render_model()
    assert len(win.model_actors) == 6
    _check_places(win)


def test_undo_draws_the_copy_back(open_window):
    win = open_window()
    mid = _mids(win)[1]
    before = _box(_world_points(_actors(win, mid)[1]))
    win.project.move_items([], [mid], 0.0, 5.0)
    win.render_model()
    win.undo()
    assert np.allclose(_box(_world_points(_actors(win, mid)[1])), before, atol=1e-6)
    _check_places(win)
    assert len({_mapper(_actors(win, m)[1]) for m in _mids(win)}) == 1


def test_section_cut_reaches_the_shared_mapper(open_window):
    win = open_window()
    win.section = {"origin": np.array([0.0, 0.0, 0.7]), "normal": np.array([0.0, 0.0, -1.0])}
    win.section_on = True
    win.render_model()
    for a in win.model_actors:
        planes = a.GetMapper().GetClippingPlanes()
        assert planes.GetNumberOfItems() == 1 and planes.GetItem(0).GetOrigin()[2] == pytest.approx(0.7)
    win.section_on = False
    win.render_model()
    for a in win.model_actors:
        planes = a.GetMapper().GetClippingPlanes()
        assert planes is None or planes.GetNumberOfItems() == 0


def test_another_face_style_keeps_the_actors_and_the_sharing(open_window):
    win = open_window()
    first = list(win.model_actors)
    win.set_face_style("mono")
    win.project.move_items([], [_mids(win)[0]], 0.0, 1.0)
    win.render_model()
    assert [id(a) for a in win.model_actors][2:] == [id(a) for a in first][2:]
    assert len({_mapper(a) for a in win.model_actors}) == 2
    assert all(a.GetTexture() is None for a in win.model_actors)
    win.set_face_style("textured")
    _check_places(win)


def _glyphs(win):
    return [g for g, _group in win.batch.copies._groups]


def _glyph_points(glyph):
    """Every point the glyph actor draws."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkMath

    mapper = glyph.GetMapper()
    data = mapper.GetInputDataObject(0, 0)
    src = vtk_to_numpy(mapper.GetSource(0).GetPoints().GetData()).astype(float)
    at = vtk_to_numpy(data.GetPoints().GetData())
    turns = vtk_to_numpy(data.GetPointData().GetArray("turn"))
    sizes = vtk_to_numpy(data.GetPointData().GetArray("size"))
    out = []
    for p, q, s in zip(at, turns, sizes):
        r = [[0.0] * 3 for _ in range(3)]
        vtkMath.QuaternionToMatrix3x3(list(q), r)
        out.append(src @ np.array(r).T * s + p)
    return np.vstack(out)


def test_thirty_copies_move_as_glyphs(open_window):
    win = open_window(30)
    copies = list(win.model_actors)
    win.batch.moving(win.model_actors)
    win.batch.moving(win.model_actors)  # the drag goes on
    glyphs = _glyphs(win)
    assert len(glyphs) == 2  # the textured plate and the box
    assert all(g.GetVisibility() and not g.GetPickable() for g in glyphs)
    assert not any(a.GetVisibility() for a in copies)
    assert sum(g.GetTexture() is not None for g in glyphs) == 1
    for glyph, group in win.batch.copies._groups:
        want = _box(np.vstack([_world_points(a) for a in group]))
        assert np.allclose(_box(_glyph_points(glyph)), want, atol=0.01)
        drawn = np.array(glyph.GetBounds())[[0, 2, 4, 1, 3, 5]]  # VTK's own may be a little roomy, never small
        assert (drawn[:3] <= want[:3] + 0.01).all() and (drawn[3:] >= want[3:] - 0.01).all()
    win.batch.stopped()
    assert all(a.GetVisibility() for a in copies) and not any(g.GetVisibility() for g in glyphs)
    win.batch.moving(win.model_actors)
    assert _glyphs(win) == glyphs  # nothing changed: the same ones again
    win.batch.stopped()

    mid = _mids(win)[3]
    win.hidden_models = {mid}
    win.render_model()
    assert not _glyphs(win) and not win.plotter.renderer.GetActors().IsItemPresent(glyphs[0])
    win.batch.moving(win.model_actors)
    assert [len(group) for _g, group in win.batch.copies._groups] == [29, 29]
    win.batch.stopped()
    assert all(a.GetVisibility() for a in win.model_actors)


def test_few_copies_and_cut_copies_stay_as_they_are(open_window):
    win = open_window(19)
    win.batch.moving(win.model_actors)
    assert not _glyphs(win) and all(a.GetVisibility() for a in win.model_actors)
    win.batch.stopped()
    win = open_window(30)
    win.section = {"origin": np.array([0.0, 0.0, 0.7]), "normal": np.array([0.0, 0.0, -1.0])}
    win.section_on = True
    win.render_model()
    win.batch.moving(win.model_actors)
    assert not _glyphs(win) and all(a.GetVisibility() for a in win.model_actors)
    win.batch.stopped()
    win.section_on = False
    win.set_face_style("xray")  # see-through copies are not glyphed
    win.batch.moving(win.model_actors)
    assert not _glyphs(win) and all(a.GetVisibility() for a in win.model_actors)
    win.batch.stopped()
