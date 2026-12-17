"""The sky picture (sky_picture.py, ui/sky_part.py) and the edge looks (edge_looks.py, ui/edge_part.py)."""
import math
import time

import numpy as np
import pytest
import pyvista as pv
from PIL import Image
from shapely.geometry import box

from postterra_sketchmapper import edge_looks as el, realism, sky_picture as sp
from postterra_sketchmapper.project import Project

from test_more_realism import block, put_model, win  # noqa: F401 - the window fixture


def compass(path, w=1024):
    """A sky with a colour of its own in each direction: north red, east green, south blue, west yellow, up white."""
    h = w // 2
    img = np.zeros((h, w, 3), np.uint8)
    for k, c in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0))):
        at = (np.arange(w // 4) + int((0.5 + k / 4 - 0.125) * w)) % w
        img[:, at] = c
    img[: h // 6], img[-h // 6:] = 255, 20
    Image.fromarray(img).save(path)
    return str(path)


def look(sky, to, size=(300, 200), turn_light=False, up=(0, 0, 1)):
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    p.set_background("grey")
    p.renderer.AddViewProp(sky.actor)
    p.add_mesh(pv.Cube(center=(0, 0, -40)), color="white", lighting=False)
    p.camera.SetPosition(0, 0, 0), p.camera.SetFocalPoint(*to), p.camera.SetViewUp(*up), p.camera.SetViewAngle(40)
    p.camera.SetClippingRange(0.5, 100)
    shown = sky.place(p.renderer)
    img = np.asarray(p.screenshot(return_img=True))[..., :3].copy()
    p.close()
    return img, shown


def test_every_direction_shows_its_part_of_the_sky(tmp_path):
    sky = sp.Sky()
    sky.set(compass(tmp_path / "c.png"))
    ways = {"n": (0, 1, 0), "e": (1, 0, 0), "s": (0, -1, 0), "w": (-1, 0, 0)}
    colours = {"n": (255, 0, 0), "e": (0, 255, 0), "s": (0, 0, 255), "w": (255, 255, 0)}
    for k, to in ways.items():
        img, _ = look(sky, to)
        assert np.abs(img[100, 150].astype(int) - colours[k]).max() < 4, k
    assert look(sky, (0, 0.01, 1), up=(0, 1, 0))[0][100, 150].min() > 250
    sky.turn = 90  # clockwise: what was north is in the east now
    assert np.abs(look(sky, (1, 0, 0))[0][100, 150].astype(int) - colours["n"]).max() < 4
    sky.turn = 0
    img, _ = look(sky, (1, 1, 0))  # the border between north and east is upright in the middle, north to the left
    assert tuple(img[100, 100]) == (255, 0, 0) and tuple(img[100, 200]) == (0, 255, 0)
    edge = np.argmax(img[100, :, 1] > 128)
    assert abs(edge - 150) <= 2
    south, _ = look(sky, (0.02, -1, 0))  # the seam of the picture: no line in it
    assert np.abs(south[60:140].astype(int) - (0, 0, 255)).max() < 4


def test_shiny_things_mirror_the_sky_where_it_is(tmp_path):
    sky = sp.Sky()
    sky.set(compass(tmp_path / "c.png"))
    for turn, right in ((0, (0, 255, 0)), (90, (255, 0, 0))):
        sky.turn = turn
        p = pv.Plotter(off_screen=True, window_size=(300, 300), lighting="none")
        p.set_background("grey")
        plane = pv.Plane(center=(0, 0, 0), direction=(1, -1, 0), i_size=4, j_size=4)  # a mirror: it shows the east
        p.add_mesh(plane, color="white", pbr=True, metallic=1.0, roughness=0.02, smooth_shading=False)
        p.camera.SetPosition(0, -10, 0), p.camera.SetFocalPoint(0, 0, 0), p.camera.SetViewUp(0, 0, 1)
        p.renderer.ResetCameraClippingRange()
        sky.light_up(p.renderer)
        img = np.asarray(p.screenshot(return_img=True))[150, 150, :3].astype(int)
        sky.light_up(p.renderer, False)
        p.render()
        off = np.asarray(p.screenshot(return_img=True))[150, 150, :3].astype(int)
        p.close()
        assert img[np.argmax(right)] > 150 and img[[i for i in range(3) if not right[i]]].max() < 90, (turn, img)
        assert np.ptp(off) < 4  # no colour of the sky any more


def test_ready_skies_and_files(tmp_path):
    for name in sp.READY:
        img = sp.ready_sky(name, 512)
        assert img.shape == (256, 512, 3) and np.isfinite(img).all() and img.min() >= 0
        seam = np.abs(img[:, 0] - img[:, -1]).mean()
        assert seam < 0.08, name
    assert sp.ready_sky("Clear day", 512).max() > 20  # a real sun for the light
    # an .hdr both plain and packed, written by hand and read back
    h, w = 16, 32
    want = np.random.default_rng(1).random((h, w, 3)) * 8
    e = np.ceil(np.log2(want.max(axis=2)))
    rgbe = np.dstack([np.clip(want / 2.0 ** e[..., None] * 256, 0, 255), e + 128]).astype(np.uint8)
    head = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 16 +X 32\n"
    (tmp_path / "a.hdr").write_bytes(head + rgbe.tobytes())
    packed = b"".join(bytes([2, 2, 0, w]) + b"".join(bytes([w]) + rgbe[y, :, c].tobytes() for c in range(4))
                      for y in range(h))
    (tmp_path / "b.hdr").write_bytes(head + packed)
    for f in ("a.hdr", "b.hdr"):
        assert np.allclose(sp.load(str(tmp_path / f)), want, atol=0.04)
    Image.new("RGB", (300, 300)).save(tmp_path / "square.png")
    (tmp_path / "bad.hdr").write_bytes(head + b"abc")
    (tmp_path / "bad.jpg").write_bytes(b"abc")
    for f, why in (("square.png", "twice as wide"), ("bad.hdr", "could not be read"), ("bad.jpg", "could not be read"),
                   ("no.png", "not there"), ("a.txt", ".hdr, .jpg")):
        with pytest.raises(sp.SkyError, match=why):
            sp.load(str(tmp_path / f))
    with pytest.raises(sp.SkyError):
        sp.ready_sky("Mars")
    assert sp.clean_sky({"picture": "ready:Mars"}) is None and sp.clean_sky({"picture": 3}) is None
    assert sp.clean_sky({"picture": "a.hdr", "turn": "x"}) == {"picture": "a.hdr", "turn": 0.0, "show": True,
                                                              "light": True}
    assert sp.clean_sky({"picture": "a.hdr", "turn": -90, "show": False, "light": False}) is None


# ------------------------------------------------------------------ edges
def test_edge_numbers_are_kept_in_range():
    assert el.clean_edges(None) == el.PLAIN and not el.lines_changed(el.PLAIN)
    got = el.clean_edges({"thick": 99, "outline": "4", "sketchy": 3.6, "extend": float("nan"), "colour": "pink",
                          "front": "#ABCDEF", "back": "red", "more": 1})
    assert got == {**el.PLAIN, "thick": 10.0, "outline": 4.0, "sketchy": 4, "front": "#abcdef"}


def test_strokes_run_past_the_corners_and_stay_where_they_are():
    P, Q = np.array([[0, 0, 0], [0, 0, 0.3], [5, 5, 0.0]]), np.array([[10, 0, 0], [0, 0, 0.6], [5, 5, 9.0]])
    a, b = el.stretched(P, Q, 0.5)
    assert np.allclose(a[0], (-0.5, 0, 0)) and np.allclose(b[0], (10.5, 0, 0)) and np.allclose(b[1], (0, 0, 0.7))
    c = np.full((3, 3), 9, np.uint8)
    pts, n, cols = el.sketched(P, Q, c, 5)
    assert len(n) == 6 and len(pts) == len(cols) == 30 and not np.allclose(pts[:5], pts[15:20])
    again = el.sketched(P[[0, 2]], Q[[0, 2]], c[:2], 5)[0]  # without the second piece the others stay the same
    assert np.allclose(again[:5], pts[:5]) and np.allclose(again[5:10], pts[10:15])
    far = np.abs(pts[:5, 1]).max()
    assert 0 < far < 0.5
    d = el.by_direction(np.zeros((4, 3)), np.array([[3, 0, 0], [0, -2, 0], [0, 0, 1], [1, 1, 0.0]]), (7, 7, 7))
    assert [tuple(x) for x in d] == [tuple(el.AXIS[0]), tuple(el.AXIS[1]), tuple(el.AXIS[2]), (7, 7, 7)]
    turned = el.by_direction(np.zeros((1, 3)), np.array([[1, 1, 0.0]]), (7, 7, 7), 45)
    assert tuple(turned[0]) == tuple(el.AXIS[0])


def test_outer_edges_of_a_box_and_speed_on_two_thousand():
    e = el.OuterEdges(*block(0, 0, 4, 3, 2))
    assert len(e.P) == 12  # no diagonals
    seen = e.seen_from((20, -20, 15))
    assert seen.sum() == 6 and e.seen_from((1, -1, 0.7), True).sum() == 6
    assert e.seen_from((2, -20, 1)).sum() == 4  # straight in front of one side
    V, F = block(0, 0, 4, 3, 2)
    at = (np.arange(2000)[:, None] * [7.0, 3.0, 0.0])[:, None]
    many = el.OuterEdges((V + at).reshape(-1, 3), (F + np.arange(2000)[:, None, None] * len(V)).reshape(-1, 3))
    t = time.perf_counter()
    for i in range(20):
        many.seen_from((20 + i, -20, 15))
    assert len(many.P) == 24000 and (time.perf_counter() - t) / 20 < 0.02
    flat = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float), np.array([[0, 1, 2], [0, 2, 3]])
    assert el.OuterEdges(*flat, open_edges=[True, True]).seen_from((0, 0, 9)).sum() == 4
    assert len(el.OuterEdges(*flat).P) == 0 and len(el.OuterEdges(np.zeros((0, 3)), np.zeros((0, 3), int)).P) == 0


# ------------------------------------------------------------------ the window
@pytest.fixture
def street(win, monkeypatch):  # noqa: F811
    from postterra_sketchmapper.roofs import RoofSpec

    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 8), 12.0)
    prj.add_building(box(14, -2, 26, 7), 5.0)
    prj.set_roof(prj.buildings[1].id, RoofSpec("gable", rise=2.5))
    put_model(prj, *block(-6, -9, 5, 5, 3), color=(180, 200, 230), name="kiosk")
    win.project = prj
    win.render_all()
    monkeypatch.setattr(win, "_rl_view_size", lambda: (900, 600), raising=False)
    cam = win.main_view.renderer.GetActiveCamera()
    cam.SetPosition(38, -48, 30), cam.SetFocalPoint(10, -2, 2), cam.SetViewUp(0, 0, 1)
    yield win
    win.set_sky(None)


def test_edge_looks_in_the_window_and_back_to_the_very_same_picture(street):
    w = street
    plain = w.view_picture(900)
    seen = {}
    for cmd in ("outline 5", "sketchy 6", "extend 0.6", "ends 5", "thick 3", "colour axis", "colour material",
                "front #ff0000 back #00ff00"):
        w.run_command("edgelook off")
        w.run_command("edgelook " + cmd)
        seen[cmd] = w.view_picture(900)
        assert (seen[cmd] != plain).any(axis=2).sum() > 60, cmd
    dark = lambda a: (np.abs(a.astype(int) - plain).max(axis=2) > 60).sum()  # noqa: E731
    assert dark(seen["outline 5"]) > 1500
    w.run_command("edgelook off")
    assert "edges" not in w.project.realism and np.array_equal(w.view_picture(900), plain)
    w.undo()
    assert w.edge_look()["front"] == "#ff0000"
    w.run_command("edgelook pencil sketch")
    assert w.edge_look()["sketchy"] == 4 and w.edge_look()["front"] is None
    before = dict(w.project.realism)
    for bad in ("edgelook what 3", "edgelook outline much", "edgelook outline"):
        w.run_command(bad)
        assert w.project.realism == before, bad
    # the section cuts the bold outline too, and hidden edges take it away
    w.run_command("edgelook outline 4")
    assert w._rl_outline is not None
    w.show_outlines.setChecked(False)
    assert w._rl_outline is None
    w.show_outlines.setChecked(True)
    assert w._rl_outline is not None


def test_the_edge_box_tries_and_keeps(street):
    from postterra_sketchmapper.ui.edge_part import EdgeBox

    b = EdgeBox(street)
    assert b.look() == el.PLAIN
    b.ready.setCurrentText("Architect")
    b._pick(b.ready.currentIndex())
    street.try_edge_look(b.look())
    assert street.edge_look()["extend"] == 0.35 and "edges" not in street.project.realism
    street._rl_edges_try = None
    b.close()


def test_a_sky_in_the_window(street, tmp_path):
    w = street
    plain = w.view_picture(600)
    assert w.run_command("sky clear day")
    assert w.project.realism["sky"]["picture"] == "ready:Clear day"
    ren = w.main_view.renderer
    assert ren.HasViewProp(w._rl_sky.actor) and ren.GetUseImageBasedLighting()
    cam = ren.GetActiveCamera()
    cam.SetFocalPoint(10, -2, 28)
    img = w.view_picture(600)
    assert img[20, 300, 2] > img[20, 300, 0] + 30  # blue above
    assert w.view_picture(600, clear=True, ground=False)[5, 300, 3] == 0
    cam.SetFocalPoint(10, -2, 2)
    w.run_command("sky turn 120")
    assert w.project.realism["sky"]["turn"] == 120
    w.set_graphics_quality("low")
    assert not ren.GetUseImageBasedLighting()
    w.set_graphics_quality("high")
    assert ren.GetUseImageBasedLighting()
    w.project.save(tmp_path / "s.ptsm")
    assert Project.open(tmp_path / "s.ptsm").realism["sky"]["turn"] == 120
    w.run_command("sky off")
    assert "sky" not in w.project.realism and not ren.HasViewProp(w._rl_sky.actor)
    assert not ren.GetUseImageBasedLighting() and np.array_equal(w.view_picture(600), plain)
    w.undo()
    assert ren.HasViewProp(w._rl_sky.actor)
    assert w.set_sky(str(tmp_path / "gone.hdr")) is False
    realism.put(w.project, sky={"picture": str(tmp_path / "gone.hdr")})  # a project from another computer
    w.render_all()
    assert not ren.HasViewProp(w._rl_sky.actor)
    assert math.isfinite(w.view_picture(300).mean())


def test_three_views_a_section_and_all_of_it_at_once(street):
    """Sky, shadow, fog, glass, thick outlines and a cut together, in split views too, and then off again."""
    w = street
    w.set_view_count(3)
    try:
        for cmd in ("sky golden", "edgelook architect", "seethrough all blue", "fog on"):
            w.run_command(cmd)
        w.sun_on.setChecked(True)
        w.project.add_section_plane((5, 4, 6), (0, 1, 0)) if hasattr(w.project, "add_section_plane") else None
        w._sync_section_from_project()
        w._sync_view_props()
        views = [v for v in w.order if not w._is_plan(v)]
        assert len(views) >= 1 and all(v.renderer.HasViewProp(w._rl_sky.actor) for v in views)
        assert len(w._rl_outline_tags) == len(views) == len(w._rl_sky_tags)
        w.set_view_count(1), w.set_view_count(3)  # views that come later have it as well
        assert len(w._rl_outline_tags) == len(w._rl_sky_tags) == len([v for v in w.order if not w._is_plan(v)])
        assert w.view_picture(500).std() > 5
        lines, _size = w.view_lines()
        assert len(lines)
    finally:
        w.set_view_count(1)
        w.sun_on.setChecked(False)
        w.set_fog(False)
    w.project = Project()
    w.project.new_scene()
    w.render_all()
    assert w._rl_outline is None and not w.main_view.renderer.HasViewProp(w._rl_sky.actor)
    assert w.view_picture(400).shape[1] == 400  # an empty project
