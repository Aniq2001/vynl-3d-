"""Terrain platforms that stay editable (terrain_platform.py, ui/terrain_platform_part.py): a level pad with a sloping
skirt pressed into a terrain, remembered with the design; its corners and level dragged later, typed, taken away."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import sandbox as sb, terrain_platform as tp
from postterra_sketchmapper.project import Project

PAD = [[12, 12], [24, 12], [24, 20], [12, 20]]


def _hill():
    V, F = sb.grid_terrain(0, 0, 40, 40, 0.0, 1.0)
    return sb.smoove(V, (20, 20), 15.0, 4.0), F


def _slope():
    V, F = sb.grid_terrain(0, 0, 40, 40, 0.0, 1.0)
    V[:, 2] = 0.2 * V[:, 0] + 0.05 * V[:, 1]
    return V, F


def _h(V, F, *xy):
    return sb.heights(V, F, np.asarray(xy, float))


# ------------------------------------------------------------------ the record
def test_a_record_is_checked_and_typed_values_read():
    rec = tp.make(1, 7, PAD, 2.5, 2.0)
    assert rec == {"id": 1, "terrain": 7, "outline": PAD, "level": 2.5, "skirt": 2.0}
    assert tp.make(1, 7, [[0, 0], [4, 4], [4, 0], [0, 4]], 0, 1) is None  # crosses itself
    assert tp.make(1, 7, [[0, 0], [1, 0]], 0, 1) is None
    assert tp.make(2, 7, PAD[::-1], 1.0, 0.0)["skirt"] == tp.MIN_SKIRT  # turned counter-clockwise, some skirt
    assert tp.make(3, 7, [[0, 0], [2, 0], [4, 0], [4, 3], [0, 3]], 0, 1)["outline"] == [[0, 0], [4, 0], [4, 3], [0, 3]]
    raw = {"platforms": [rec, {"id": 1, "terrain": 7, "outline": PAD, "level": 9}, {"id": "x"}, "junk"],
           "bases": {"7": [[1, 2, 3], [1, "a", 3]], "8": [[0, 0, 0]]}}
    assert tp.clean_store(raw) == {"platforms": [rec], "bases": {"7": [[1.0, 2.0, 3.0]]}}
    assert tp.clean_store("junk") == {} and tp.clean_store({"platforms": []}) == {}
    assert tp.parse_typed("3") == {"level": 3.0} and tp.parse_typed("2o") == {"skirt": 2.0}
    assert tp.parse_typed("3 2o") == {"level": 3.0, "skirt": 2.0}
    assert tp.parse_typed("-150cm;0,5 o") == {"level": -1.5, "skirt": 0.5}
    assert tp.parse_typed("abc") == {} and tp.parse_typed("-2o") == {}


# ------------------------------------------------------------------ the ground
def test_a_platform_is_level_inside_slopes_in_its_skirt_and_leaves_the_rest():
    V, F = _slope()
    rec = tp.make(1, 7, PAD, 3.0, 2.0)
    V2, F2, base = tp.rebuild(V, F, [], None, [rec])
    assert len(base) > 0
    assert np.allclose(_h(V2, F2, (13, 13), (18, 16), (23.9, 19.9)), 3.0)
    far = [(5, 5), (35, 35), (2, 30), (30, 3)]
    assert np.allclose(_h(V2, F2, *far), _h(V, F, *far))
    # in the skirt: between the pad and the ground, steadily on the way out
    ground = _h(V, F, (25, 16))[0]  # 5.8 m: the pad (3 m) is cut in here
    line = _h(V2, F2, *[(24 + d, 16) for d in (0.25, 0.75, 1.25, 1.75)])
    assert (np.diff(line) > 0).all() and 3.0 < line[0] < line[-1] < ground + 1e-6
    assert np.allclose(_h(V2, F2, (26.5, 16)), _h(V, F, (26.5, 16)))
    # the outline of the terrain is the same, every triangle faces up
    assert np.isfinite(_h(V2, F2, (0.1, 0.1), (39.9, 39.9))).all()
    a, b, c = (V2[F2[:, i], :2] for i in range(3))
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    assert (cross > 0).all() and cross.sum() / 2 == pytest.approx(1600)


def test_moving_a_corner_and_taking_the_platform_away_give_the_ground_back():
    V, F = _hill()
    rec = tp.make(1, 7, PAD, 2.5, 2.0)
    V2, F2, base = tp.rebuild(V, F, [], None, [rec])
    moved = tp.corner_moved(rec, 2, (28, 26))
    assert tp.corner_moved(rec, 2, (10, 15)) is None  # the outline would cross itself
    V3, F3, base3 = tp.rebuild(V2, F2, [rec], base, [moved])
    assert np.allclose(_h(V3, F3, (27, 25), (13, 13)), 2.5)
    # the corner pulled in: where the old pad stood and the new one doesn't reach, the hill is back
    inward = tp.corner_moved(rec, 2, (18, 15))
    Vi, Fi, _bi = tp.rebuild(V3, F3, [moved], base3, [inward])
    assert np.allclose(_h(Vi, Fi, (13, 13)), 2.5)
    assert _h(Vi, Fi, (23.5, 19.5))[0] == pytest.approx(_h(V, F, (23.5, 19.5))[0], abs=0.05)
    assert abs(_h(V, F, (23.5, 19.5))[0] - 2.5) > 0.5
    V4, F4, base4 = tp.rebuild(V3, F3, [moved], base3, [])
    assert len(base4) == 0
    xy = np.random.default_rng(0).uniform(0.5, 39.5, (2000, 2))
    assert np.nanmax(np.abs(sb.heights(V4, F4, xy) - sb.heights(V, F, xy))) < 0.05
    # again and again: the ground does not wear out
    Vn, Fn, bn, r = V2, F2, base, rec
    for k in range(4):
        r2 = tp.changed(r, level=1.0 + k)
        Vn, Fn, bn = tp.rebuild(Vn, Fn, [r], bn, [r2])
        r = r2
    Vn, Fn, _ = tp.rebuild(Vn, Fn, [r], bn, [])
    assert np.nanmax(np.abs(sb.heights(Vn, Fn, xy) - sb.heights(V, F, xy))) < 0.05


def test_two_platforms_in_one_terrain_change_one_at_a_time():
    V, F = _hill()
    a = tp.make(1, 7, [[8, 8], [16, 8], [16, 14], [8, 14]], 1.0, 1.5)
    b = tp.make(2, 7, [[22, 22], [30, 22], [30, 30], [22, 30]], 3.0, 1.0)
    V2, F2, base = tp.rebuild(V, F, [], None, [a, b])
    assert np.allclose(_h(V2, F2, (12, 11), (26, 26)), [1.0, 3.0])
    a2 = tp.changed(a, level=0.5)
    V3, F3, base3 = tp.rebuild(V2, F2, [a, b], base, [a2, b])
    assert np.allclose(_h(V3, F3, (12, 11), (26, 26)), [0.5, 3.0])
    V4, F4, base4 = tp.rebuild(V3, F3, [a2, b], base3, [b])
    assert np.allclose(_h(V4, F4, (26, 26)), 3.0)
    assert _h(V4, F4, (12, 11))[0] == pytest.approx(_h(V, F, (12, 11))[0], abs=0.05)


def test_the_record_is_undone_and_saved_with_the_design(tmp_path):
    prj = Project()
    rec = tp.make(1, 7, PAD, 2.5, 2.0)
    st = tp.with_terrain({}, 7, [rec], [[1.0, 2.0, 3.0]])
    assert tp.put(prj, st)
    assert tp.get(prj) == st and prj.extra_doc[tp.KEY] == st
    assert tp.platforms_on(st, 7) == [rec] and tp.find(st, 1) == rec and tp.next_id(st) == 2
    assert np.allclose(tp.base_of(st, 7), [[1, 2, 3]])
    prj.undo()
    tp.sync_saved(prj)
    assert tp.get(prj) == {} and tp.KEY not in prj.extra_doc
    prj.redo()
    tp.sync_saved(prj)
    assert tp.get(prj) == st
    path = tmp_path / "pads.ptsm"
    prj.save(path)
    opened = Project.open(path)
    tp.adopt(opened)
    assert tp.get(opened) == st and not opened.can_undo
    assert tp.tidy(st, [8]) == {} and tp.tidy(st, [7]) is st


# ------------------------------------------------------------------ in the window
@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui
    w = gui.MainWindow()  # (ui/more_tools.py gives it the platforms)
    w.synchronous = True
    w._may_close = lambda *a: True
    specs = [s for s in w._more_specs if s[0] == "platform"]
    runners = {n: r for word, (n, r) in w._more_runners.items() if word == n}
    w._tp_run = runners["platform"]
    assert [s[0] for s in specs] == ["platform"]
    qapp.processEvents()
    yield w
    w.close()


def _site(w):
    """A hilly terrain, and a building standing on it at 2 m."""
    t = w.terrain_from_scratch((0, 0), (40, 40), z=0.0, spacing=1.0)
    w.smoove_at(t.id, (20, 20), 4.0, radius=15.0)
    w.project.mark_changed()
    V0, F0 = t.world_mesh()
    b = w.project.add_building(box(12, 12, 24, 20), 3.0, base_z=2.0)
    w._after_model_change()
    return t, b, V0, F0


def _top_view(w):
    """The hidden window has no size: a plan seen from above, 10 pixels a metre."""
    w._label_display = lambda p: (float(p[0]) * 10, float(p[1]) * 10)
    w._display_ray = lambda x, y: (np.array([x / 10, y / 10, 100.0]), np.array([0.0, 0, -1]))


def _side_view(w):
    """Seen from the front (looking along +y), 10 pixels a metre."""
    w._label_display = lambda p: (float(p[0]) * 10, float(p[2]) * 10)
    w._display_ray = lambda x, y: (np.array([x / 10, -100.0, y / 10]), np.array([0.0, 1, 0]))


def test_make_drag_type_and_remove_a_platform_in_the_window(win, tmp_path):
    w = win
    t, b, V0, F0 = _site(w)
    pid = w.make_platform(bid=b.id, skirt=2.0)
    assert pid == 1 and w._tp_sel == 1
    assert w.project.building(b.id) is not None  # a building stays on its pad
    V, F = w.project.model(t.id).world_mesh()
    assert np.allclose(_h(V, F, (13, 13), (23, 19)), 2.0)
    assert np.allclose(_h(V, F, (3, 3), (37, 4)), _h(V0, F0, (3, 3), (37, 4)))
    # Select: a click on the terrain off the pad shows no handles, a click on the pad shows them
    w.set_mode("select")
    w._set_selection(set(), set())
    assert w._tp_sel is None and "tp_pad" not in w.plotter.actors
    w._model_hit = lambda x, y: {"bid": None, "mid": t.id, "pos": np.array([x, y, 0.0])}
    w._photo_place_press(3, 3)
    w._select_model(t.id)  # what the click does
    assert w._tp_sel is None
    w._photo_place_press(18, 16)
    assert w._tp_sel == pid  # the terrain was selected already: the press picks the platform
    w._set_selection(set(), set())
    w._photo_place_press(15, 13)
    w._select_model(t.id)
    assert w._tp_sel == pid and {"tp_pad", "tp_corners", "tp_tip"} <= set(w.plotter.actors)
    del w._model_hit
    steps = len(w.project._undo)

    # a typed level, then a typed skirt: one undo step each
    assert w._su_draw_typed("1.5")
    V, F = w.project.model(t.id).world_mesh()
    assert np.allclose(_h(V, F, (18, 16)), 1.5) and len(w.project._undo) == steps + 1
    assert w._su_draw_typed("3o") and w._tp_record()["skirt"] == 3.0
    w.undo()
    w.undo()
    V, F = w.project.model(t.id).world_mesh()
    assert np.allclose(_h(V, F, (18, 16)), 2.0) and w.project.extra_doc[tp.KEY]["platforms"][0]["level"] == 2.0

    # drag the corner at (24, 20) out to (28, 24), seen from above
    _top_view(w)
    w._tp_sel = pid
    w._tp_draw(force=True)
    x0, y0 = w._label_display((24, 20, 2.05))
    x1, y1 = w._label_display((28, 24, 2.0))
    assert w._photo_place_press(x0, y0) and w._tool_busy()
    assert w._photo_place_move((x0 + x1) / 2, (y0 + y1) / 2)
    assert w._photo_place_release(x1, y1) and not w._tool_busy()
    rec = w._tp_record(pid)
    C = tp.corners(rec) + t.matrix[:2, 3]  # the world corners
    assert np.linalg.norm(C - (28, 24), axis=1).min() < 0.05 and np.linalg.norm(C - (24, 20), axis=1).min() > 1
    assert len(C) == 4
    V, F = w.project.model(t.id).world_mesh()
    assert np.allclose(_h(V, F, (27, 23)), 2.0)

    # drag the level handle up by about a metre
    _corners, _foot, tip = w._tp_handles(rec)
    _side_view(w)
    x0, y0 = w._label_display(tip)
    x1, y1 = w._label_display(tip + [0, 0, 1.0])
    assert w._photo_place_press(x0, y0)
    assert w._photo_place_release(x1, y1)
    lv = w.platform_level(w._tp_record(pid))
    assert lv == pytest.approx(3.0, abs=0.15)
    V, F = w.project.model(t.id).world_mesh()
    assert np.allclose(_h(V, F, (18, 16)), lv)

    # saved and opened again: still there, still editable
    path = tmp_path / "site.ptsm"
    w.project.save(path)
    w._project_opened(Project.open(path), str(path))
    assert [p["id"] for p in w.terrain_platforms()] == [pid]
    t = w.project.model(t.id)

    # Delete with the platform selected: the platform goes, the hill comes back
    w.set_mode("select")
    w.select_platform(pid)
    w.delete_selection()
    assert w.terrain_platforms() == [] and w.project.model(t.id) is not None
    V, F = w.project.model(t.id).world_mesh()
    xy = np.random.default_rng(2).uniform(1, 39, (500, 2))
    assert np.nanmax(np.abs(sb.heights(V, F, xy) - sb.heights(V0, F0, xy))) < 0.05
    assert tp.KEY not in w.project.extra_doc
    w.undo()
    assert [p["id"] for p in w.terrain_platforms()] == [pid] and tp.KEY in w.project.extra_doc


def test_the_tool_and_the_command_make_platforms_from_shapes(win):
    w = win
    t, b, V0, F0 = _site(w)
    flat = w.project.add_building(box(4, 26, 10, 32), 0.0, base_z=1.0)  # a shape drawn flat on the ground
    w._after_model_change()
    w.set_mode("platform")
    assert w.click_mode == "platform"
    assert w._su_draw_typed("2.5o") and w._tp_skirt == 2.5
    w._model_hit = lambda x, y: {"bid": flat.id, "mid": None, "pos": np.array([7.0, 29.0, 1.0])}
    assert w._cad_click(5, 5)
    pid = w._tp_sel
    rec = w._tp_record(pid)
    assert rec is not None and rec["skirt"] == 2.5 and w.project.building(flat.id) is None  # the shape became it
    V, F = w.project.model(t.id).world_mesh()
    assert np.allclose(_h(V, F, (7, 29)), 1.0)
    assert w._su_draw_typed("0.5")  # right after: the level of the one just made
    V, F = w.project.model(t.id).world_mesh()
    assert np.allclose(_h(V, F, (7, 29)), 0.5)
    w.undo()
    w.undo()
    assert w.project.building(flat.id) is not None and w.terrain_platforms() == []
    # a click on the terrain itself makes nothing
    w._model_hit = lambda x, y: {"bid": None, "mid": t.id, "pos": np.array([7.0, 29.0, 1.0])}
    assert w._cad_click(5, 5) and w.terrain_platforms() == []
    del w._model_hit
    # the command with the building selected: level 3, skirt 1.5
    w.set_mode("select")
    w._set_selection({b.id}, set())
    assert w._tp_run("3 1.5o")
    (rec,) = w.terrain_platforms(t.id)
    assert w.platform_level(rec) == pytest.approx(3.0) and rec["skirt"] == 1.5
    assert w._tp_run("remove") and w.terrain_platforms() == []
    # the terrain deleted: its platforms are forgotten in the same step
    w.make_platform(bid=b.id)
    w.delete_items([], [t.id])
    assert tp.get(w.project) == {}
    w.undo()
    assert len(w.terrain_platforms(t.id)) == 1


# ------------------------------------------------------------------ the terrain's outline
def test_the_outline_is_read_off_the_rim_and_the_ground_laid_again_inside_a_new_one():
    V, F = _hill()
    assert tp.rim(V, F).tolist() == [[0, 0], [40, 0], [40, 40], [0, 40]] and tp.cell_of(V, F) == 1.0
    L = [[0, 0], [40, 0], [46, 44], [15.3, 40], [14.6, 20.5], [0, 40]]  # a corner out, a bay in
    V2, F2 = tp.reshaped(V, F, L)
    a, b, c = (V2[F2[:, i], :2] for i in range(3))
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    assert (cross > 0).all() and cross.sum() / 2 == pytest.approx(tp.polygon(L).area)  # exactly the new outline
    assert tp.rim(V2, F2).tolist() == L  # read back, from the lowest corner
    xy = np.random.default_rng(3).uniform(1, 13, (300, 2))  # where the ground was: its heights kept
    assert np.nanmax(np.abs(sb.heights(V2, F2, xy) - sb.heights(V, F, xy))) < 0.05
    assert _h(V2, F2, (44, 41))[0] == pytest.approx(0.0, abs=1e-9)  # off the old ground: the nearest old point's
    # a rim too ragged to drag gives no outline
    from shapely.geometry import Point
    ring = np.asarray(Point(20, 20).buffer(15, quad_segs=40).exterior.coords)[:-1]
    assert tp.rim(*tp.reshaped(V, F, ring, 1.0)) is None
    assert tp.outline_ok([[0, 0], [4, 4], [4, 0], [0, 4]])[0] is None
    assert tp.outline_ok([[0, 0], [2, 0], [4, 0], [4, 3]])[0] is None  # a corner on a straight side
    assert tp.parse_point("12,8") == (12.0, 8.0, False) and tp.parse_point(" @-2.5 ; 0") == (-2.5, 0.0, True)
    assert tp.parse_point("3") is None and tp.parse_point("3o") is None


def test_a_reshaped_terrain_keeps_its_platforms():
    V, F = _hill()
    rec = tp.make(1, 7, PAD, 2.5, 2.0)
    V2, F2, base = tp.rebuild(V, F, [], None, [rec])
    out = [[0, 0], [40, 0], [50, 45], [0, 40]]
    assert tp.platforms_outside([rec], out) == [] and tp.platforms_outside([rec], [[0, 0], [14, 0], [14, 40]]) == [rec]
    V3, F3, base3 = tp.reshape_terrain(V2, F2, out, [rec], base)
    assert np.allclose(_h(V3, F3, (13, 13), (23, 19)), 2.5)
    assert np.isfinite(_h(V3, F3, (45, 40))).all()
    V4, F4, _b = tp.rebuild(V3, F3, [rec], base3, [])  # and taken away later: the hill is still there
    xy = np.random.default_rng(4).uniform(1, 39, (500, 2))
    assert np.nanmax(np.abs(sb.heights(V4, F4, xy) - sb.heights(V, F, xy))) < 0.06


def test_drag_add_type_and_delete_corners_of_a_terrain_in_the_window(win):
    w = win
    t = w.terrain_from_scratch((0, 0), (40, 40), z=0.0, spacing=1.0)
    w.smoove_at(t.id, (20, 20), 4.0, radius=15.0)
    w._after_model_change()
    V0, F0 = w.project.model(t.id).world_mesh()
    _top_view(w)
    w.set_mode("select")
    w._set_selection(set(), {t.id})
    assert {"tp_rim", "tp_rim_corners", "tp_rim_sides"} <= set(w.plotter.actors)
    assert np.allclose(w.terrain_outline(t.id), [[0, 0], [40, 0], [40, 40], [0, 40]])

    def outline():
        return w.terrain_outline(t.id)

    def has(p):
        return np.linalg.norm(outline() - p, axis=1).min() < 1e-6

    # drag the corner (40, 40) out to (46, 44): the grid is laid again, the hill kept, one undo step
    steps = len(w.project._undo)
    assert w._photo_place_press(400, 400) and w._tool_busy()
    assert w._photo_place_move(430, 420)
    assert "tp_rim_hot" in w.plotter.actors and "tp_rim_sides" not in w.plotter.actors
    assert w._photo_place_release(460, 440) and not w._tool_busy()
    assert len(outline()) == 4 and has((46, 44)) and not has((40, 40)) and len(w.project._undo) == steps + 1
    V, F = w.project.model(t.id).world_mesh()
    xy = np.random.default_rng(5).uniform(1, 39, (300, 2))
    assert np.nanmax(np.abs(sb.heights(V, F, xy) - sb.heights(V0, F0, xy))) < 0.05
    w.undo()
    assert has((40, 40)) and not has((46, 44))

    # a green square: a new corner on the side (20, 0), dragged out to (20, -5)
    w._set_selection(set(), {t.id})
    assert w._photo_place_press(200, 0) and w._photo_place_release(200, -50)
    assert len(outline()) == 5 and has((20, -5))

    # a click picks a corner up; typed x,y puts it down exactly
    assert w._photo_place_press(0, 400) and w._photo_place_release(0, 400) and w._tool_busy()
    assert w._photo_place_move(-30, 420)  # it follows the mouse
    w._cmd_submit("-3,42")
    assert not w._tool_busy() and has((-3, 42)) and not has((0, 40))
    # @dx,dy: that far from where it was
    w._photo_place_press(-30, 420), w._photo_place_release(-30, 420)
    w._cmd_submit("@1,-2")
    assert has((-2, 40))

    # picked up, then Delete: the corner goes (the terrain stays); Esc puts a corner back
    w._photo_place_press(200, -50), w._photo_place_release(200, -50)
    w.delete_selection()
    assert len(outline()) == 4 and not has((20, -5)) and w.project.model(t.id) is not None
    before = outline().copy()
    w._photo_place_press(0, 0), w._photo_place_release(0, 0)
    w._photo_place_move(-50, -50)
    w.escape_pressed()
    assert not w._tool_busy() and np.allclose(outline(), before)

    # refused: an outline that crosses itself, or one that leaves a platform outside
    steps = len(w.project._undo)
    w._photo_place_press(0, 0), w._photo_place_release(0, 0)
    w._cmd_submit("20,50")  # (0, 0) beyond the far side: two sides cross
    assert "cross" in w.statusBar().currentMessage()
    assert len(w.project._undo) == steps and np.allclose(outline(), before)
    b = w.project.add_building(box(12, 12, 24, 20), 3.0, base_z=2.0)
    w._after_model_change()
    pid = w.make_platform(bid=b.id)
    assert w._tp_sel == pid and "tp_rim" not in w.plotter.actors  # the platform's handles, not the outline's
    w._model_hit = lambda x, y: {"bid": None, "mid": t.id, "pos": np.array([x / 10, y / 10, 0.0])}
    w._photo_place_press(300, 50), w._photo_place_release(300, 50)  # a click on the terrain off the pad
    del w._model_hit
    assert w._tp_sel is None and "tp_rim" in w.plotter.actors and "tp_pad" not in w.plotter.actors
    steps = len(w.project._undo)
    w._photo_place_press(0, 0), w._photo_place_release(0, 0)
    w._cmd_submit("30,30")  # the terrain would no longer reach the pad's corner (12, 12)
    assert len(w.project._undo) == steps and "platform" in w.statusBar().currentMessage().lower()
    # a reshape the pad fits in: the platform is pressed in again, still level
    w._photo_place_press(0, 0), w._photo_place_release(0, 0)
    w._cmd_submit("-4,-4")
    V, F = w.project.model(t.id).world_mesh()
    assert has((-4, -4)) and np.allclose(_h(V, F, (13, 13), (23, 19)), 2.0)
    assert [p["id"] for p in w.terrain_platforms(t.id)] == [pid]


def test_right_click_on_a_corner_offers_to_remove_it(win):
    w = win
    t = w.terrain_from_scratch((0, 0), (40, 40), z=0.0, spacing=1.0)
    w._after_model_change()
    _top_view(w)
    w.set_mode("select")
    w._set_selection(set(), {t.id})
    w._model_hit = lambda x, y: None  # the right-click lands on the handle, not on a model

    def first(x, y):
        return w.view_menu_at(x, y).actions()[0]

    def outline():
        return w.terrain_outline(t.id)

    assert first(200, 200).text() != "Remove corner"  # elsewhere: the menu as it was
    assert first(200, 0).text() != "Remove corner"  # a green square is no corner
    steps = len(w.project._undo)
    act = first(400, 400)
    assert act.text() == "Remove corner"
    act.trigger()
    assert len(outline()) == 3 and len(w.project._undo) == steps + 1
    assert np.linalg.norm(outline() - (40, 40), axis=1).min() > 1
    first(0, 400).trigger()  # three corners: refused
    assert len(outline()) == 3 and "three corners" in w.statusBar().currentMessage()
    w.undo()
    assert len(outline()) == 4

    # a platform's corner (a pad of five corners), and a terrain corner a platform needs: refused
    w._set_selection(set(), {t.id})
    pad = w.project.add_building(box(12, 12, 24, 20).union(box(20, 20, 24, 24)), 1.0, base_z=0.0)
    w._after_model_change()
    pid = w.make_platform(bid=pad.id, skirt=1.0)
    w.set_mode("select")
    w.select_platform(pid)
    assert len(tp.corners(w._tp_record(pid))) == 6
    act = first(240, 240)
    assert act.text() == "Remove corner"
    act.trigger()
    assert len(tp.corners(w._tp_record(pid))) == 5 and w._tp_sel == pid
    w._tp_sel = None
    w._tp_draw(force=True)
    steps = len(w.project._undo)
    w.reshape_terrain(t.id, [[0, 0], [30, -5], [40, 40], [0, 40], [-5, 20]])  # five corners
    assert len(outline()) == 5 and len(w.project._undo) == steps + 1
    w._tp_sel = None
    w._tp_draw(force=True)
    steps = len(w.project._undo)
    first(400, 400).trigger()  # (40, 40) away: the side (30, -5)-(0, 40) would cut across the pad
    assert len(outline()) == 5 and len(w.project._undo) == steps
    assert "platform" in w.statusBar().currentMessage().lower()
    del w._model_hit


def _event(w, name, xy):
    iren = w.plotter.iren.interactor
    iren.SetEventInformation(int(round(xy[0])), int(round(xy[1])), 0, 0)
    {"press": w._on_left_press, "move": w._on_mouse_move, "release": w._on_left_release}[name](iren, name)


def test_the_click_that_selects_never_grabs_a_handle(win, qapp):
    """SketchUp: a click on a corner (or a green square) of a terrain or a platform not selected yet only selects
    it; its handles work from the next press on."""
    w = win
    t = w.terrain_from_scratch((0, 0), (40, 40), z=0.0, spacing=1.0)
    b = w.project.add_building(box(12, 12, 24, 20), 1.0, base_z=0.0)
    w._after_model_change()
    pid = w.make_platform(bid=b.id)
    _top_view(w)
    w._model_hit = lambda x, y: {"bid": None, "mid": t.id, "pos": np.array([x / 10, y / 10, 0.0]),
                                 "normal": np.array([0.0, 0, 1])}
    w.set_mode("select")
    before, steps = w.terrain_outline(t.id).copy(), len(w.project._undo)

    def click(xy):
        _event(w, "press", xy)
        _event(w, "release", xy)
        qapp.processEvents()
        if not w.selected_models:  # (the click's own selecting, as the window does it)
            w._select_model(t.id)

    for xy in ((400, 400), (200, 0)):  # a corner, a green square: the terrain not selected
        w._set_selection(set(), set())
        assert w._tp_drag is None
        click(xy)
        assert w.selected_models == {t.id} and w._tp_sel is None
        assert w._tp_drag is None and not w._tool_busy()  # selected only: nothing picked up, no corner added
        assert np.allclose(w.terrain_outline(t.id), before) and len(w.project._undo) == steps
    _event(w, "press", (400, 400))  # selected before the press: now the corner is taken
    assert w._tp_drag is not None and w._tp_drag["kind"] == "tcorner"
    w.escape_pressed()
    assert w._tp_drag is None and np.allclose(w.terrain_outline(t.id), before)

    # a platform: the click on its corner picks the platform, and does not take the corner
    w._set_selection(set(), {t.id})
    assert w._tp_sel is None
    click((120, 120))
    assert w._tp_sel == pid and w._tp_drag is None and not w._tool_busy()
    assert len(w.project._undo) == steps
    _event(w, "press", (120, 120))  # picked before the press: the corner is taken
    assert w._tp_drag is not None and w._tp_drag["kind"] == "corner"
    _event(w, "release", (120, 120))
    assert w._tp_drag is None and len(w.project._undo) == steps  # a click on it: nothing changed
    del w._model_hit
