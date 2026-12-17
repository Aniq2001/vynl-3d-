"""The buildings' edges joined from kept blocks (ui/edge_blocks.py): the same lines and colours, less work."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.ui.edge_blocks import EdgeBlocks, joined


def test_joined_is_the_same_as_the_lines_one_by_one():
    from postterra_sketchmapper.gui import lines_mesh

    rng = np.random.default_rng(3)
    lines = [[rng.random((k, 3)) for k in ks] for ks in ((5, 5, 2, 2), (4, 2), (2,))]
    cols = [(1.0, 0.2, 0.1), (0.5, 0.5, 0.5), (0.0, 1.0, 0.3)]
    blocks = [(np.vstack(ls), np.array([len(x) for x in ls])) for ls in lines]
    blocks.insert(1, (np.zeros((0, 3)), np.zeros(0, np.int64)))  # a building with no line to draw
    m = joined(blocks, [cols[0], (9, 9, 9), cols[1], cols[2]])
    old = lines_mesh([x for ls in lines for x in ls])
    assert np.allclose(m.points, old.points) and np.array_equal(m.lines, old.lines)
    want = np.vstack([np.tile(c, (len(x), 1)) for ls, c in zip(lines, cols) for x in ls])
    assert np.array_equal(m["rgb"], (want * 255).astype(np.uint8))
    assert joined([], []) is None


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    made = []  # the meshes as they are handed to the view

    def keep(blocks, colours):
        made.append(joined(blocks, colours))
        return made[-1]

    monkeypatch.setattr(gui, "joined", keep)
    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.made = made
    w.synchronous = True
    w._create_building(box(0, 0, 10, 6))
    w._create_building(box(20, 0, 26, 8))
    w._create_building(Polygon([(40, 0), (50, 0), (50, 9), (45, 12), (40, 9)]))
    yield w
    w._may_close = lambda *a: True
    w.close()


def _drawn(w):
    assert w.outline_actor is not None
    return w.made[-1]


def _fresh(w):
    """What the old way draws: every line worked out again."""
    from postterra_sketchmapper.gui import lines_mesh

    w._outline_cache.clear()
    hidden = w._hidden_now()[0]
    return lines_mesh(w._outline_polylines([b for b in w.project.buildings if b.id not in hidden]))


def _same(w):
    import pyvista as pv

    m, old = pv.wrap(_drawn(w)), _fresh(w)
    return m.n_points == old.n_points and np.allclose(m.points, old.points) and np.array_equal(m.lines, old.lines)


def test_every_change_shows_in_the_edges(win):
    prj = win.project
    a, b, c = (x.id for x in prj.buildings)
    assert _same(win)
    prj.checkpoint()
    prj.building(a).roof_z += 2.0  # a height
    win._after_model_change()
    assert _same(win)
    prj.move_items([b], [], 3.0, 1.0, 0.5)  # a move
    win._after_model_change()
    assert _same(win)
    prj.set_roof(a, RoofSpec(kind="gable"))
    win._after_model_change()
    assert _same(win)
    win.set_building_hidden(a, True)
    win.render_outlines()
    assert _same(win)
    win.set_building_hidden(a, False)
    win.delete_items([b], [])
    assert _same(win)
    win.undo()
    win.undo()
    assert _same(win)


def test_a_click_works_out_no_line_again(win, monkeypatch):
    win._set_selection(set(), set())
    asked = []
    real = win._outline_polylines
    monkeypatch.setattr(win, "_outline_polylines", lambda bs: asked.append([b.id for b in bs]) or real(bs))
    a = win.project.buildings[0].id
    win._set_selection({a}, set())
    assert asked and all(x == [a] for x in asked), "the other buildings' edges were worked out again"
    assert win.highlight_actor is not None and _drawn(win).n_points > 0


def test_tag_colours_still_follow(win):
    import pyvista as pv

    from postterra_sketchmapper.project import Layer

    win.project.layers.append(Layer("Red", (255, 0, 0)))
    win.project.buildings[1].layer = "Red"
    win._after_model_change()
    rgb = pv.wrap(_drawn(win))["rgb"]
    assert (rgb == (255, 0, 0)).all(axis=1).any() and not (rgb == (255, 0, 0)).all()


def test_the_outliner_is_only_rebuilt_when_it_shows(win, monkeypatch):
    calls = []
    monkeypatch.setattr(win, "refresh_outliner", lambda: calls.append(1))
    win.synchronous = False
    monkeypatch.setattr(type(win.outliner_tree), "isVisible", lambda self: False)
    win._after_model_change()
    win._refresh_scene_tree()
    assert not calls and win._outliner_stale
    win._outliner_shown()  # the panel is opened
    assert len(calls) == 1
    monkeypatch.setattr(type(win.outliner_tree), "isVisible", lambda self: True)
    win._after_model_change()
    win._refresh_scene_tree()
    assert len(calls) == 2, "once for an edit, not twice"


# ------------------------------------------------------------------ the walls and roofs (outlines.extrude_buildings)
def _meshes_equal(a, b):
    return all(np.array_equal(getattr(a, k), getattr(b, k)) and getattr(a, k).dtype == getattr(b, k).dtype
               for k in ("vertices", "faces", "kinds", "building_ids", "parts"))


def test_kept_building_pieces_give_the_same_mesh(win, monkeypatch):
    from postterra_sketchmapper import outlines

    prj = win.project
    a, b, c = (x.id for x in prj.buildings)
    made = []
    real = outlines._building_block
    monkeypatch.setattr(outlines, "_building_block", lambda x: made.append(x.id) or real(x))

    def check():
        prj._rebuild()  # (a move shifts the drawn mesh and works its building out at the next rebuild)
        made.clear()
        got = prj._building_mesh_now()
        assert made == [], "something was worked out twice"
        assert _meshes_equal(got, outlines.extrude_buildings(prj.buildings))
        made.clear()

    prj._rebuild()
    check()
    prj.set_building_height(b, 9.0)
    assert made == [b], "one edit worked out more than its building"
    check()
    prj.set_roof(c, RoofSpec(kind="gable"))
    assert set(made) == {c}
    check()
    prj.move_items([a], [], 2.0, 0.0, 0.0)
    check()
    prj.undo()
    check()
    prj.buildings.pop(1)
    prj._rebuild()
    check()


def test_openings_do_not_spoil_the_kept_pieces():
    from postterra_sketchmapper import outlines
    from postterra_sketchmapper.outlines import Building

    blds = [Building(box(0, 0, 4, 4), 0.0, 3.0, id=1), Building(box(6, 0, 9, 4), 0.0, 5.0, id=7)]
    kept = {}
    first = outlines.extrude_buildings(blds, kept)
    want = [np.array(x) for x in (first.vertices, first.faces)]
    first.vertices += 100.0
    first.faces += 5
    again = outlines.extrude_buildings(blds, kept)
    assert np.array_equal(again.vertices, want[0]) and np.array_equal(again.faces, want[1])
    assert set(again.building_ids.tolist()) == {1, 7}
    assert len(outlines.extrude_buildings([], kept).faces) == 0
