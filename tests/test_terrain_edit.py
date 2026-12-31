"""SketchUp's Add Detail, Flip Edge and Toggle Terrain: geometry, tools and the map with the place's real heights."""
import io
import json
import zipfile

import numpy as np
import pytest

from postterra_sketchmapper import mapheights, osm, sandbox as sb, terrain_edit as te
from postterra_sketchmapper.project import Project


def _area(V, F):
    a, b, c = (np.asarray(V)[F[:, i], :2] for i in range(3))
    return ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2


def _refined(V, F, chosen=None):
    parents, F2, source = te.add_detail(V, F, chosen)
    return np.vstack([V, V[parents].mean(axis=1)]), F2, source


def _open_edges(V, F):
    """Edges with one triangle only, by place."""
    W = te.weld(V)[F]
    E, n = np.unique(np.sort(np.vstack([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]), axis=1), axis=0,
                     return_counts=True)
    assert n.max() <= 2
    return int((n == 1).sum())


def _hill():
    V, F = sb.grid_terrain(0, 0, 20, 20, 0.0, 2.0)
    return sb.smoove(V, (10, 10), 8.0, 4.0), F


# ------------------------------------------------------------------ Add Detail
def test_add_detail_everywhere_cuts_each_triangle_in_four():
    V, F = _hill()
    V2, F2, source = _refined(V, F)
    assert len(F2) == 4 * len(F) and (np.bincount(source) == 4).all()
    assert (_area(V2, F2) > 0).all() and _area(V2, F2).sum() == pytest.approx(400)


def test_add_detail_round_a_point_keeps_the_shape_and_leaves_no_cracks():
    V, F = _hill()
    near = te.faces_near(V, F, (10, 10), 3.0)
    assert 0 < len(near) < len(F)
    V2, F2, source = _refined(V, F, near)
    assert len(F) < len(F2) < 4 * len(F)
    assert (_area(V2, F2) > 0).all() and _area(V2, F2).sum() == pytest.approx(400)
    assert _open_edges(V2, F2) == _open_edges(V, F) == 40  # the rim, nothing else
    xy = np.random.default_rng(1).uniform(0.1, 19.9, (200, 2))
    assert np.allclose(sb.heights(V2, F2, xy), sb.heights(V, F, xy))
    assert np.array_equal(V2[:len(V)], V)
    far = np.linalg.norm(V[F].mean(axis=1)[:, :2] - (10, 10), axis=1) > 9
    assert (np.bincount(source, minlength=len(F))[far] == 1).all(), "triangles far away were cut too"


def test_add_detail_again_and_again_stays_whole():
    V, F = _hill()
    for _ in range(4):
        V, F, _s = _refined(V, F, te.faces_near(V, F, (7.3, 11.1), 1.5))
    assert (_area(V, F) > 0).all() and _open_edges(V, F) == 40


def test_add_detail_takes_the_triangle_under_a_small_circle():
    V, F = sb.grid_terrain(0, 0, 20, 20, 0.0, 10.0)
    assert len(te.faces_near(V, F, (7.0, 2.0), 0.01)) == 1
    assert len(te.faces_near(V, F, (50.0, 2.0), 1.0)) == 0


def test_add_detail_matches_across_a_seam():
    # two halves that do not share their points (a terrain in two parts): cut the same on both sides
    V1, F1 = sb.grid_terrain(0, 0, 10, 10, 0.0, 2.0)
    V2, F2 = sb.grid_terrain(10, 0, 20, 10, 0.0, 2.0)
    V, F = np.vstack([V1, V2]), np.vstack([F1, F2 + len(V1)])
    V3, F3, _s = _refined(V, F, te.faces_near(V, F, (9.0, 5.0), 0.5))
    assert _open_edges(V3, F3) == 30


# ------------------------------------------------------------------ Flip Edge
SQUARE = np.array([[0, 0, 0], [4, 0, 1], [4, 4, 5], [0, 4, 2]], float)


def test_flip_edge_turns_the_diagonal_and_back():
    F = np.array([[0, 1, 2], [0, 2, 3]])
    e = te.edge_at(SQUARE, F, (2.1, 1.9))
    assert set(e.ends) == {0, 2} and set(e.across) == {1, 3} and not e.why
    F2 = e.turned(F)
    assert (_area(SQUARE, F2) > 0).all() and _area(SQUARE, F2).sum() == pytest.approx(16)
    assert all({1, 3} <= set(f) for f in F2.tolist())
    assert sb.terrain_height(SQUARE, F, (2, 2)) == pytest.approx(2.5)
    assert sb.terrain_height(SQUARE, F2, (2, 2)) == pytest.approx(1.5)  # a ridge became a valley
    back = te.edge_at(SQUARE, F2, (2.1, 1.9)).turned(F2)
    assert {frozenset(f) for f in back.tolist()} == {frozenset(f) for f in F.tolist()}


def test_the_rim_and_folds_are_refused():
    F = np.array([[0, 1, 2], [0, 2, 3]])
    e = te.edge_at(SQUARE, F, (2.0, 0.01))
    assert e.why == te.RIM
    with pytest.raises(ValueError, match="rim"):
        e.turned(F)
    dart = np.array([[0, 0, 0], [4, 0, 0], [1, 1, 0], [0, 4, 0]], float)  # turned, its edge would lie outside
    assert te.edge_at(dart, F, (0.5, 0.5)).why == te.FOLD
    assert te.edge_at(SQUARE, F, (9, 9)) is None


def test_flip_edge_on_a_terrain_facing_down():
    F = np.array([[0, 2, 1], [0, 3, 2]])
    e = te.edge_at(SQUARE, F, (2.1, 1.9))
    assert not e.why and (_area(SQUARE, e.turned(F)) < 0).all()


# ------------------------------------------------------------------ the tools
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    w._map_opener = _Service()  # never the network
    w.show_ground.setChecked(True)  # off at the start: these tests look at it
    yield w
    w._may_close = lambda *a: True
    w.close()


@pytest.fixture
def terrain(win, monkeypatch):
    """A terrain, and click(x, y): the tool's click with the mouse over that plan point."""
    m = win.terrain_from_scratch((0, 0), (20, 20), z=0.0, spacing=2.0)
    win.smoove_at(m.id, (10, 10), 4.0, radius=8.0)

    def hit(x, y):
        V, F = win._model_mesh(win.project.model(m.id))
        z = sb.terrain_height(V, F, (x, y))
        return None if np.isnan(z) else {"bid": None, "mid": m.id, "pos": np.array([x, y, z])}

    monkeypatch.setattr(win, "_model_hit", hit)
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    return m


def _mesh(win, m):
    return win._model_mesh(win.project.model(m.id))


def test_add_detail_tool(win, terrain):
    win.run_command("adddetail")
    assert win.click_mode == "adddetail"
    V, F = _mesh(win, terrain)
    assert win._su_typed("3") and win.sb_radius == 3.0
    steps = len(win.project._undo)
    win._su_tools_move(10, 10)
    assert win.plotter.actors.get("preview") is not None
    assert win._su_tools_click("adddetail", 10, 10)
    V2, F2 = _mesh(win, terrain)
    assert len(F2) > len(F) and len(win.project._undo) == steps + 1
    assert np.allclose(sb.heights(V2, F2, [(10, 10), (3, 4)]), sb.heights(V, F, [(10, 10), (3, 4)]))
    assert win._su_typed("all")  # the whole terrain
    assert len(_mesh(win, terrain)[1]) == 4 * len(F2)
    win.undo()
    win.undo()
    assert len(_mesh(win, terrain)[1]) == len(F)
    assert not win._su_tools_click("adddetail", 99, 99)  # off the terrain


def test_add_detail_keeps_the_photo_in_place(win, terrain):
    from dataclasses import replace

    m = win.project.model(terrain.id)
    V = np.asarray(m.parts[0].vertices, float)
    picture = np.zeros((4, 4, 3), np.uint8)
    m.parts = [replace(m.parts[0], uv=V[:, :2] / 20.0, image=picture)]
    assert win.add_detail_at(m.id, (10, 10), 4.0) > 0
    p = win.project.model(m.id).parts[0]
    assert len(p.uv) == len(p.vertices) and np.allclose(p.uv, p.vertices[:, :2] / 20.0)
    assert p.image is not None and p.name == "terrain"


def test_add_detail_stops_at_the_most_triangles(win, terrain, monkeypatch):
    monkeypatch.setattr(te, "MAX_FACES", 300)
    n, steps = len(_mesh(win, terrain)[1]), len(win.project._undo)
    assert win.add_detail_at(terrain.id) == 0
    assert len(_mesh(win, terrain)[1]) == n and len(win.project._undo) == steps
    assert "triangles" in win._last_hint


def test_flip_edge_tool(win, terrain):
    win.run_command("flipedge")
    assert win.click_mode == "flipedge"
    V, F = _mesh(win, terrain)
    e = te.edge_at(V, F, (11.1, 10.9))
    win._su_tools_move(11.1, 10.9)
    assert win.plotter.actors.get("preview") is not None
    steps = len(win.project._undo)
    assert win._su_tools_click("flipedge", 11.1, 10.9)
    V2, F2 = _mesh(win, terrain)
    assert np.allclose(V2, V) and np.array_equal(F2, e.turned(F)) and len(win.project._undo) == steps + 1
    assert not win._su_tools_click("flipedge", 11.0, 0.01)  # the rim
    assert "rim" in win._last_hint and len(win.project._undo) == steps + 1
    win.undo()
    assert np.array_equal(_mesh(win, terrain)[1], F)


def test_they_only_work_on_a_terrain(win, monkeypatch):
    from shapely.geometry import box

    win._create_building(box(0, 0, 5, 5))
    monkeypatch.setattr(win, "_model_hit", lambda x, y: {"bid": win.project.buildings[0].id, "mid": None,
                                                         "pos": np.array([1.0, 1.0, 3.0])})
    for mode in ("adddetail", "flipedge"):
        win.set_mode(mode)
        win._su_tools_move(1, 1)
        assert not win._su_tools_click(mode, 1, 1)
        assert "terrain" in win._last_hint


def test_both_are_in_the_sandbox_menu(win):
    names = [a.text() for a in win.sandbox_menu.actions()]
    assert "Add Detail" in names and "Flip Edge" in names


# ------------------------------------------------------------------ Toggle Terrain
KUCHING = (1.5597561, 110.345397)


def _png(a):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(a, np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _height_tile(tx, ty, z):
    """Heights that rise 0.1 m a pixel to the east, 50 m at the place."""
    px = osm.lonlat_to_pixel(KUCHING[1], KUCHING[0], z)[0]
    h = 50.0 + 0.1 * (tx * 256 + np.arange(256) + 0.5 - px)
    v = np.round((np.tile(h, (256, 1)) + 32768.0) * 256).astype(np.int64)
    return _png(np.dstack([v // 65536, v // 256 % 256, v % 256]))


class _Service:
    """Stands in for the satellite map and the height service."""

    def __init__(self, heights=True):
        self.heights, self.asked = heights, []

    def __call__(self, req, timeout=None):
        url = req.full_url
        self.asked.append(url)
        if "terrarium" in url:
            if not self.heights:
                raise OSError("no network")
            z, x, y = (int(v) for v in url[:-4].split("/")[-3:])
            data = _height_tile(x, y, z)
        else:
            data = _png(np.full((256, 256, 3), 120))
        return io.BytesIO(data)


def _map_z(win):
    from postterra_sketchmapper.ui.maplayer import MAP_NAME

    mesh = win._map_drawn[0]
    assert win.plotter.actors.get(MAP_NAME) is not None
    return np.asarray(mesh.points)


@pytest.fixture
def placed(win):
    win.map_wanted = True
    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    win.map_follow(now=True)
    return win


def test_decode():
    assert mapheights.decode(_png([[[128, 0, 0], [128, 10, 128], [127, 255, 0]]])).tolist() == [[0.0, 10.5, -1.0]]


def test_toggle_terrain_gives_the_map_its_hills_and_takes_them_back(placed):
    win = placed
    P = _map_z(win)
    assert np.ptp(P[:, 2]) == 0 and not any("terrarium" in u for u in win._map_opener.asked)
    win.run_command("toggleterrain")
    assert win.project.map_terrain and win.terrain_act.isChecked()
    P = _map_z(win)
    z = win.project.ground_z()
    mpp = osm.metres_per_pixel(KUCHING[0], mapheights.MAX_ZOOM)
    assert np.allclose(P[:, 2] - z, 0.1 * P[:, 0] / mpp, atol=0.03)  # level with the design at its place
    assert not win.plotter.actors["ground"].GetVisibility()  # a flat ground would hide the valleys
    assert win._map_hills and not win.map_credit.GetVisibility()
    win.render_ground()
    assert not win.plotter.actors["ground"].GetVisibility()
    win.terrain_act.trigger()
    assert not win.project.map_terrain and np.ptp(_map_z(win)[:, 2]) == 0
    assert win.plotter.actors["ground"].GetVisibility() and not win._map_hills and not win.map_credit.GetVisibility()


def test_the_ground_comes_back_when_the_map_goes(placed):
    placed.set_map_terrain(True)
    placed.set_map_wanted(False, save=False)
    assert placed.plotter.actors["ground"].GetVisibility()


def test_no_heights_leaves_the_map_flat_and_says_so(win):
    win._map_opener = _Service(heights=False)
    win.map_wanted = True
    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    win.set_map_terrain(True)
    assert np.ptp(_map_z(win)[:, 2]) == 0
    assert "heights" in win.statusBar().currentMessage()
    assert not win.project.map_terrain and not win.terrain_act.isChecked()
    assert win.plotter.actors["ground"].GetVisibility()


def test_toggle_terrain_turns_the_map_on(win):
    win.map_wanted = False
    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])
    win.set_map_terrain(True)
    assert win.map_wanted and np.ptp(_map_z(win)[:, 2]) > 1


def test_the_sea_is_level():
    class Frame:
        def lonlat(self, p):
            return np.asarray(p, float)

    class Land(mapheights.HeightMap):
        def at(self, xy):
            return np.asarray(xy, float)[:, 0] + self.here

    m = Land(Frame(), 1, (0, 0), np.zeros((2, 2)))
    m.here = 5.0
    assert m.above_origin([[-100.0, 0], [2.0, 0]]).tolist() == [-5.0, 2.0]
    m.here = -400.0  # the Dead Sea
    assert m.above_origin([[-10.0, 0]]).tolist() == [-10.0]


def test_the_choice_is_kept_with_the_design(tmp_path, win):
    prj = Project()
    prj.new_scene()
    path = tmp_path / "a.ptsm"
    prj.save(path)
    with zipfile.ZipFile(path) as z:
        assert "map_terrain" not in json.loads(z.read("project.json"))
    prj.map_terrain = True
    prj.save(path)
    assert Project.open(path).map_terrain is True
    prj.new_scene()
    assert prj.map_terrain is False
