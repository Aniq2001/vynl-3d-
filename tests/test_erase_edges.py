"""The Eraser: only a click right on an edge, line or label erases; a click on a face never deletes a whole thing, and a
line of a building goes alone (test_erase_the_line_draw_flat.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import lines3d
from postterra_sketchmapper.loaders import MeshPart


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def aim(win, position, focal, size=(800, 600)):
    win.plotter.ren_win.SetSize(*size)
    cam = win.plotter.camera  # (the first use of it sets a view of its own)
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()


def px(win, p):
    from postterra_sketchmapper.gui import _world_to_display

    return tuple(float(v) for v in _world_to_display(win.plotter, p, win.plotter.renderer))


def box_model(prj, at=(0, 0, 0), size=(4, 4, 4), name="Box"):
    import trimesh

    m = trimesh.creation.box(size)
    V = np.asarray(m.vertices) + np.asarray(size) / 2 + np.asarray(at, float)
    from postterra_sketchmapper.project import ModelObject

    mo = ModelObject(id=prj._next_model_id(), name=name, parts=[MeshPart(V, np.asarray(m.faces), color=(200, 0, 0))],
                     matrix=np.eye(4))
    prj.models.append(mo)
    return mo


def sweep(win, a, b):
    assert win._begin_eraser_drag(*a)
    win._drag_update(*b)
    win._end_drag()


def gone_lines(prj, bid):
    from postterra_sketchmapper.project import _solid_of

    b = prj.building(bid)
    return [k for s in (_solid_of(b), b.roof and b.roof.solid) if s for k, v in (s.marks or {}).items() if v == "hidden"]


def opened(prj, bid, n):
    """Building *bid* lost one edge with the two faces that met on it, as SketchUp's Eraser (the owner's video of
    18 December): it is taken apart into loose faces, *n* - 2 of them left."""
    from postterra_sketchmapper.project import _solid_of

    b = prj.building(bid)
    return b is not None and b.exploded and len(_solid_of(b).faces) == n - 2


def faces(prj, bid):
    return len(prj.view_solid(bid).faces)


def test_a_click_on_a_face_takes_only_that_face_and_an_edge_takes_its_two_faces(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (5, -18, 8), (5, 0, 2))
    win.set_mode("eraser")
    n = len(prj._undo)
    k = faces(prj, b.id)
    # the owner, 18 December: a click on a face erases that face only, its edges stay (one step); the back edge of
    # the floor shows through the middle of the front wall, but the wall is what the mouse is on
    for p in ((5, 0, 2), (5, 6, 0)):
        assert win.click_at(*px(win, p))
        nb = prj.building(b.id)
        assert nb.exploded and faces(prj, b.id) == k - 1 and len(prj._undo) == n + 1
        assert not any(abs(nb.solid.normal(f)[1] + 1) < 1e-6 for f in range(len(nb.solid.faces)))  # the front wall
        win.undo()
        assert not prj.building(b.id).exploded and faces(prj, b.id) == k
    for p in ((0, 0, 2), (5, 0, 4), (5, 6, 4)):  # a corner line, the top edge of the wall, the far edge of the roof
        x, y = px(win, p)
        assert win.click_at(x + 2, y - 2), p
        assert opened(prj, b.id, k) and len(prj._undo) == n + 1, p  # the edge and its two faces: one step
        win.undo()
        assert not prj.building(b.id).exploded and faces(prj, b.id) == k


def test_just_outside_the_outline_still_is_the_edge(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (5, -18, 2), (5, 0, 2))
    win.set_mode("eraser")
    x, y = px(win, (0, 0, 2))
    assert win._model_hit(x - 4, y) is None
    k = faces(prj, b.id)
    assert not win.click_at(x - 25, y) and not prj.building(b.id).exploded
    assert win.click_at(x - 4, y) and opened(prj, b.id, k)


def test_models_groups_and_the_one_in_front(win):
    prj = win.project
    b = prj.add_building(box(-2, 10, 20, 16), 12.0)
    m = box_model(prj)
    m2 = box_model(prj, at=(6, 0, 0), name="Two")
    win._after_model_change()
    aim(win, (5, -25, 4), (5, 0, 4))
    win.set_mode("eraser")
    assert not win.click_at(*px(win, (2, 0, 2))) and len(prj.models) == 2
    x, y = px(win, (0, 0, 2))
    assert win.click_at(x - 4, y)  # beside the model the building behind is hit: the model in front goes
    assert [q.id for q in prj.models] == [m2.id] and prj.building(b.id) is not None
    win.undo()
    g = prj.make_group([], [m.id, m2.id])
    win._after_model_change()
    assert not win.click_at(*px(win, (8, 0, 2))) and len(prj.models) == 2
    assert win.click_at(*px(win, (10, 0, 2))) and not prj.models, g
    win.undo()
    assert len(prj.models) == 2


def test_a_round_model_has_its_outline_as_its_edge(win):
    import trimesh

    prj = win.project
    ball = trimesh.creation.icosphere(subdivisions=4, radius=2.0)
    m = box_model(prj)
    m.parts = [MeshPart(np.asarray(ball.vertices) + (0, 0, 2), np.asarray(ball.faces), color=(0, 200, 0))]
    win._after_model_change()
    aim(win, (0, -20, 2), (0, 0, 2))
    win.set_mode("eraser")
    assert not win.click_at(*px(win, (0, -2, 2))) and len(prj.models) == 1
    x, y = px(win, (2.01, 0, 2))
    assert win.click_at(x, y) and not prj.models


def test_a_roof_edge_takes_that_edge_and_its_two_roof_faces(win):
    from postterra_sketchmapper.roofs import RoofSpec

    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    prj.set_roof(b.id, RoofSpec(kind="gable", pitch=35.0))
    win._after_model_change()
    s = prj.building(b.id).roof.solid
    ridge = s.vertices[s.vertices[:, 2] > s.vertices[:, 2].max() - 1e-6]
    aim(win, (5, -18, 12), (5, 3, 5))
    win.set_mode("eraser")
    k = faces(prj, b.id)
    assert win.click_at(*px(win, ridge.mean(axis=0)))
    assert opened(prj, b.id, k)  # the ridge goes with both slopes, the walls and gables stay


def test_a_sweep_takes_what_its_edge_crosses_in_one_step(win):
    prj = win.project
    box_model(prj)
    two = box_model(prj, at=(8, 0, 0), name="Two")
    prj.add_guide((6.0, 0.0), (0.0, 1.0), 0.0)
    win._after_model_change()
    win.render_guides()
    aim(win, (6, -30, 6), (6, 0, 2))
    win.set_mode("eraser")
    n = len(prj._undo)
    sweep(win, px(win, (1, 0, 2)), px(win, (3, 0, 2)))  # over a face only
    assert len(prj.models) == 2 and len(prj._undo) == n
    a, c = px(win, (2, 0, 0.2)), px(win, (9, 0, 0.2))
    sweep(win, a, c)
    assert not prj.models and not prj.guides and len(prj._undo) == n + 1
    win.undo()
    assert len(prj.models) == 2 and len(prj.guides) == 1
    win.set_mode("eraser")
    n = len(prj._undo)
    win._begin_eraser_drag(*a)
    win._drag_update(*c)
    assert win._drag["ig_marks"] and len(prj.guides) == 1  # marked now, erased on release (inge_eraser)
    win.escape_pressed()
    assert len(prj.models) == 2 and len(prj.guides) == 1 and len(prj._undo) == n and not win._selection()[1]
    assert "ig_er_marks" not in win.plotter.actors
    assert two.id in [m.id for m in prj.models]


def test_ctrl_and_shift_sweeps_mark_the_edges(win, monkeypatch):
    from postterra_sketchmapper.project import _solid_of

    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (14, -18, 8), (6, 0, 2))
    win.set_mode("eraser")
    n = len(prj._undo)
    for keys, kind in (((True, False, False), "soft"), ((False, False, True), "hard"), ((False, True, False), "hidden")):
        monkeypatch.setattr(win, "_er_keys_now", lambda k=keys: k)
        sweep(win, px(win, (9, 0, 2)), px(win, (10, 1, 2)))
        marks = _solid_of(prj.building(b.id)).marks
        assert list(marks.values()) == [kind], (kind, marks)
        n += 1
        assert len(prj._undo) == n
    assert prj.building(b.id) is not None


def test_a_3d_line_a_plan_wall_and_an_empty_design(win):
    prj = win.project
    win.set_mode("eraser")
    assert not win.click_at(400, 300)
    m = lines3d.add_lines(prj, [(np.array([[0, 0, 0], [5, 0, 3.0]]), False)])
    win._after_model_change()
    aim(win, (2, -15, 2), (2, 0, 2))
    assert win.click_at(*px(win, (2.5, 0, 1.5))) and prj.model(m.id) is None


def test_a_locked_thing_stays(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    prj.layer(b.layer).locked = True
    assert prj.locked_items()[0]
    aim(win, (5, -18, 2), (5, 0, 2))
    win.set_mode("eraser")
    win.click_at(*px(win, (0, 0, 2)))
    assert prj.building(b.id) is not None and "locked" in win.statusBar().currentMessage()
