"""Matched photos (match_photo.py, ui/photo_part.py): proved on pictures drawn by cameras that are known."""
import math
from dataclasses import replace

import numpy as np
import pytest
import pyvista as pv
from PIL import Image
from shapely.geometry import box

from postterra_sketchmapper import match_photo as mp, realism, view_shade
from postterra_sketchmapper.project import Project

from test_more_realism import block, put_model, win  # noqa: F401 - the window fixture

W, H = 1600, 1200
RED, GREEN, TOP = (220, 40, 40), (40, 180, 60), (60, 80, 220)


def draw(cam, size=(W, H), turn=0.0, at=(0, 0, 0), dims=(10, 7, 6)):
    """A photo of a box: the faces along its length red, the others green. A corner at *at*, turned in plan."""
    V, F = block(0, 0, *dims)
    r = math.radians(turn)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    colours = np.where(np.abs(n[:, 2:]) > 1e-6, TOP, np.where(np.abs(n[:, :1]) > 1e-6, GREEN, RED)).astype(np.uint8)
    V = V @ np.array([[math.cos(r), math.sin(r), 0], [-math.sin(r), math.cos(r), 0], [0, 0, 1]]) + at
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    p.render_window.SetMultiSamples(0)
    p.set_background("white")
    p.add_mesh(pv.PolyData.from_regular_faces(V, F), scalars=colours, rgb=True, lighting=False)
    return shoot(p, cam)


def shoot(p, cam):
    p.camera.DeepCopy(mp.vtk_camera(cam))
    p.renderer.ResetCameraClippingRange()
    img = np.asarray(p.screenshot(return_img=True))[..., :3].copy()
    p.close()
    return img


def camera(pos, to, fov=45.0, roll=0.0):
    look = np.subtract(to, pos) / np.linalg.norm(np.subtract(to, pos))
    right = np.cross(look, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    r = math.radians(roll)
    return {"position": list(map(float, pos)), "focal_point": list(map(float, to)),
            "up": [float(v) for v in up * math.cos(r) + right * math.sin(r)], "view_angle": fov}


def edge(img, colour, side):
    """A line fitted to the upper or lower side of the area of one colour, as someone would draw it on the photo."""
    m = np.all(np.abs(img.astype(int) - colour) < 8, axis=2)
    cols = np.nonzero(m.sum(axis=0) > 12)[0]
    cut = len(cols) // 5 + 1
    cols = cols[cut:-cut]
    rows = np.array([np.nonzero(m[:, c])[0][0] if side == "top" else np.nonzero(m[:, c])[0][-1] + 1 for c in cols])
    h, w = img.shape[:2]
    k, b = np.polyfit(cols + 0.5, rows, 1)
    x0, x1 = cols[0], cols[-1]
    return [x0 / w, (k * x0 + b) / h, x1 / w, (k * x1 + b) / h]


def meet(p, q):
    (x0, y0, x1, y1), (a0, b0, a1, b1) = p, q
    k, m = (y1 - y0) / (x1 - x0), (b1 - b0) / (a1 - a0)
    x = (b0 - y0 + k * x0 - m * a0) / (k - m)
    return [x, y0 + k * (x - x0)]


def apart(a, b):
    """(degrees between the directions with their roll, distance between the places)."""
    R = mp.axes_of(a) @ mp.axes_of(b).T
    return math.degrees(math.acos(min(1.0, (np.trace(R) - 1) / 2))), math.dist(a["position"], b["position"])


@pytest.mark.parametrize("pos,to,fov,roll,turn,at", [
    ((-12, -16, 1.7), (4, 3, 4.0), 55, 0, 0, (0, 0, 0)),
    ((-18, -15, 14), (4, 3, 2.0), 40, 2.5, 0, (0, 0, 0)),
    ((-9, -20, 5), (5, 2, 3.0), 48, -4, 25, (3, -2, 1.5)),
    ((-40, -55, 30), (5, 2, 3.0), 12, 0, -10, (0, 0, 0)),
])
def test_the_camera_is_found_from_lines_seen_in_a_drawn_photo(pos, to, fov, roll, turn, at):
    cam = camera(pos, to, fov, roll)
    img = draw(cam, turn=turn, at=at)
    first = [edge(img, RED, "top"), edge(img, RED, "bottom")]
    second = [edge(img, GREEN, "top"), edge(img, GREEN, "bottom")]
    foot, head = meet(first[1], second[1]), meet(first[0], second[0])  # the upright edge between the two walls
    got = mp.solve((W, H), first, second, foot, head, at, 6.0, "up", turn)
    angle, away = apart(got, cam)
    far = math.dist(cam["position"], at)
    print(f"{angle:.3f} deg, {100 * away / far:.3f} %, fov {got['view_angle'] - fov:+.3f}")
    assert angle < 0.5 and away < 0.01 * far and abs(got["view_angle"] - fov) < 0.5
    r = math.radians(turn)  # the same with the length along the red wall
    tip = mp.to_photo(cam, (W, H), [np.array(at) + [10 * math.cos(r), 10 * math.sin(r), 0]])[0][0]
    other = mp.solve((W, H), first, second, foot, tip, at, 10.0, "first", turn)
    assert apart(other, cam)[1] < 0.01 * far


def test_hand_drawn_lines_a_pixel_off_still_come_close():
    cam = camera((-12, -16, 1.7), (4, 3, 4.0), 55)
    ends = np.array([[0, 0, 0], [10, 0, 0], [0, 0, 6], [10, 0, 6], [0, 7, 0], [0, 7, 6]], float)
    p = mp.to_photo(cam, (W, H), ends)[0]
    rng = np.random.default_rng(3)
    off = []
    for _ in range(60):
        q = p + rng.normal(0, 1.0, p.shape) / (W, H)
        first, second = [[*q[0], *q[1]], [*q[2], *q[3]]], [[*q[0], *q[4]], [*q[2], *q[5]]]
        off.append(apart(mp.solve((W, H), first, second, q[0], q[2], (0, 0, 0), 6.0), cam))
    angle, away = np.median(off, axis=0)
    print(f"one pixel off: {angle:.2f} deg, {100 * away / 20:.2f} %")
    assert angle < 1.0 and away < 0.4


def test_what_cannot_be_solved_says_why():
    flat = [[0.1, 0.2, 0.9, 0.2], [0.1, 0.8, 0.9, 0.8]]
    away = [[0.1, 0.1, 0.4, 0.3], [0.1, 0.9, 0.4, 0.7]]
    args = ((W, H), flat, away, (0.4, 0.8), (0.4, 0.3), (0, 0, 0), 5.0)
    with pytest.raises(mp.PhotoError, match="how wide"):
        mp.solve(*args)
    got = mp.solve(*args, fov=50)  # the camera's own note helps
    assert got["guessed"] and abs(got["view_angle"] - 50) < 1e-6
    with pytest.raises(mp.PhotoError, match="lie on each other"):
        mp.solve((W, H), [flat[0], flat[0]], away, (0, 0), (1, 1), (0, 0, 0), 5)
    with pytest.raises(mp.PhotoError, match="too short"):
        mp.solve((W, H), [flat[0], [0.5, 0.5, 0.5, 0.5]], away, (0, 0), (1, 1), (0, 0, 0), 5)
    for length in (0, -3, "x", None, float("nan")):
        with pytest.raises(mp.PhotoError):
            mp.solve((W, H), away, flat, (0, 0), (1, 1), (0, 0, 0), length, fov=50)


def photo_of(cam, img, tmp_path, name="site.png"):
    Image.fromarray(img).save(tmp_path / name)
    return {**mp.open_photo(tmp_path / name), "camera": cam, "opacity": 100}


def test_photos_open_and_damaged_ones_are_left_out(tmp_path):
    exif = Image.Exif()
    exif.get_ifd(0x8769)[41989] = 28
    exif[0x0112] = 6  # the camera was held upright
    Image.new("RGB", (4000, 3000), (9, 99, 9)).save(tmp_path / "a.jpg", exif=exif)
    p = mp.open_photo(tmp_path / "a.jpg")
    assert p["size"] == [1536, 2048] and abs(p["fov"] - 63.5) < 2  # 28 mm: 65 degrees along the long side
    good = {**p, "camera": camera((0, -9, 2), (0, 0, 2))}
    kept = mp.clean_photo(good)
    assert kept["opacity"] == 100 and mp.pixels(kept).shape == (2048, 1536, 3)
    for bad in (None, {}, {**good, "camera": None}, {**good, "image": "x" * 500}, {**good, "size": [0, 1]},
                {**good, "camera": {**good["camera"], "view_angle": float("nan")}},
                {**good, "camera": {**good["camera"], "focal_point": good["camera"]["position"]}}):
        assert mp.clean_photo(bad) is None
    (tmp_path / "b.jpg").write_text("no")
    for path in ("b.jpg", "none.jpg"):
        with pytest.raises(mp.PhotoError, match="could not be opened"):
            mp.open_photo(tmp_path / path)
    assert mp.three_numbers("3, -4.5  0") == [3.0, -4.5, 0.0] and mp.three_numbers("3, 4") is None


def test_the_photo_lies_behind_the_design_and_only_there(tmp_path):
    cam = camera((-12, -16, 3), (4, 3, 4.0), 50)
    sheet = mp.PhotoSheet()
    sheet.show(photo_of(cam, draw(cam, (800, 600)), tmp_path))
    for size in ((800, 600), (900, 500), (500, 600)):
        p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
        p.set_background("black")
        p.renderer.AddViewProp(sheet.actor)
        p.add_mesh(pv.PolyData.from_regular_faces(*block(0, 0, 10, 7, 6)), color="yellow", lighting=False,
                   style="points", point_size=1)
        p.camera.DeepCopy(mp.vtk_camera(cam))
        p.camera.SetViewAngle(mp.view_angle_for(cam, (800, 600), size))
        p.renderer.ResetCameraClippingRange()
        assert sheet.place(p.renderer)
        got = np.asarray(p.screenshot(return_img=True))[..., :3].astype(int)
        for spot, colour in (((5, 0, 2.2), RED), ((0.3, 0, 5.7), RED), ((9.7, 0, 0.3), RED), ((0, 0.3, 5.7), GREEN),
                             ((0, 6.5, 0.3), GREEN)):  # close to the corners of the walls: they lie on each other
            p.renderer.SetWorldPoint(*spot, 1)
            p.renderer.WorldToDisplay()
            x, y, _ = p.renderer.GetDisplayPoint()
            near = got[size[1] - 2 - int(y):size[1] + 1 - int(y), int(x) - 1:int(x) + 2].reshape(-1, 3)
            assert (np.abs(near - colour).max(axis=1) < 14).sum() >= 3, (size, spot)
        p.camera.Azimuth(1)
        assert not sheet.place(p.renderer) and not sheet.actor.GetVisibility()
        p.close()


def chequer(cam, size=(1600, 1200)):
    """A photo of a 10 x 7 x 6 box whose long wall has a pattern, so every spot of the wall is known."""
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    p.set_background("white")
    p.add_mesh(pv.PolyData.from_regular_faces(*block(0, 0, 10, 7, 6)), color=(40, 180, 60), lighting=False)
    for i in range(10):
        for j in range(6):
            q = np.array([[i, -0.004, j], [i + 1, -0.004, j], [i + 1, -0.004, j + 1], [i, -0.004, j + 1]], float)
            p.add_mesh(pv.PolyData(q, [4, 0, 1, 2, 3]), color=(20 * i + 30, 40 * j + 20, 128), lighting=False)
    return shoot(p, cam)


@pytest.mark.parametrize("shape", ["flat", "solid", "far"])
def test_the_photo_goes_on_the_faces_it_shows_in_true_perspective(tmp_path, shape):
    cam = camera((-9, -14, 5), (4, 2, 3.0), 60)
    photo = photo_of(cam, chequer(cam), tmp_path)
    x0, y0, z0 = (310.4, -221.7, 12.3) if shape == "far" else (0.0, 0.0, 0.0)
    photo["camera"] = {**cam, "position": list(np.add(cam["position"], (x0, y0, z0))),
                       "focal_point": list(np.add(cam["focal_point"], (x0, y0, z0)))}
    prj = Project()
    prj.new_scene()
    prj.add_building(box(x0, y0, x0 + 10, y0 + 7), 6.0, base_z=z0)
    prj.add_building(box(x0 + 12, y0 + 14, x0 + 16, y0 + 18), 2.0, base_z=z0)  # behind the first one: out of sight
    if shape == "solid":
        from postterra_sketchmapper.solid import Solid

        b = prj.buildings[0]
        prj.buildings[0] = replace(b, solid=Solid.from_prism(b.polygon, b.base_z, b.roof_z))
        prj._rebuild()
    bm = prj.building_mesh
    assert mp.paint(prj, photo, bm.vertices, bm.faces) == 2  # not the top: the camera is below it
    assert set(prj.building_face_textures) == {prj.buildings[0].id}
    objs = [o for o in prj.model_objects() if o.image is not None]
    assert len(objs) == 2
    long = next(o for o in objs if np.ptp(np.asarray(o.vertices)[:, 1]) < 0.01)
    V, uv, im = np.asarray(long.vertices) - (x0, y0, z0), np.asarray(long.uv), long.image
    to_uv = np.linalg.lstsq(np.column_stack([V[:, 0], V[:, 2], np.ones(len(V))]), uv, rcond=None)[0]
    worst = 0
    for i in range(10):
        for j in range(6):
            for dx, dz in ((0.5, 0.5), (0.15, 0.15), (0.85, 0.85)):
                u, v = np.array([i + dx, j + dz, 1.0]) @ to_uv
                px = im[int((1 - v % 1) * im.shape[0]) % im.shape[0], int((u % 1) * im.shape[1]) % im.shape[1]]
                worst = max(worst, np.abs(px[:3].astype(int) - (20 * i + 30, 40 * j + 20, 128)).max())
    assert worst < 14
    prj.undo()
    assert not prj.building_face_textures
    away = {**photo, "camera": camera((x0 - 9, y0 - 14, 5), (x0 - 40, y0 - 40, 3.0), 60)}
    with pytest.raises(mp.PhotoError, match="no face"):
        mp.paint(prj, away, bm.vertices, bm.faces)


def test_what_stands_in_front_is_not_painted_on_the_wall(tmp_path, monkeypatch):
    cam = camera((5, -20, 3), (5, 0, 3.0), 50)
    img = np.full((600, 800, 3), (200, 60, 60), np.uint8)
    img[:, 380:420] = (0, 0, 0)  # the post in front of the wall, as the photo shows it
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 7), 6.0)
    bm = prj.building_mesh
    half = 23 / (300 / math.tan(math.radians(25))) * 10
    post = block(5 - half, -10, 2 * half, 0.5, 30)
    mp.paint(prj, photo_of(cam, img, tmp_path), *view_shade.merge([(bm.vertices, bm.faces), post]))
    tex = next(iter(prj.building_face_textures[prj.buildings[0].id].values()))
    assert tex.image[..., 0].min() > 150  # no black on it
    prj.undo()
    monkeypatch.setattr(mp, "MAX_FACES", 0)
    with pytest.raises(mp.PhotoError, match="Select the buildings"):
        mp.paint(prj, photo_of(cam, img, tmp_path), bm.vertices, bm.faces)
    assert not prj.building_face_textures
    prj2 = Project()
    prj2.new_scene()
    with pytest.raises(mp.PhotoError, match="no buildings"):
        mp.paint(prj2, photo_of(cam, img, tmp_path), np.zeros((0, 3)), np.zeros((0, 3), int))


def test_photos_are_saved_and_undone(tmp_path):
    cam = camera((-9, -14, 5), (4, 2, 3.0), 60)
    photo = photo_of(cam, draw(cam, (400, 300)), tmp_path)
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 7), 6.0)
    realism.put(prj, photos=[photo])
    prj.save(tmp_path / "a.ptsm")
    again = Project.open(tmp_path / "a.ptsm")
    assert again.realism["photos"][0]["camera"] == mp.clean_photo(photo)["camera"]
    assert mp.pixels(again.realism["photos"][0]).shape == (300, 400, 3)
    prj.undo()
    assert not prj.realism


# ------------------------------------------------------------------ the window
@pytest.fixture
def house(win, tmp_path, monkeypatch):  # noqa: F811
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 7), 6.0)
    win.project = prj
    win.render_all()
    monkeypatch.setattr(win, "_rl_view_size", lambda: (900, 600), raising=False)
    cam = camera((-9, -14, 5), (4, 2, 3.0), 60)
    Image.fromarray(chequer(cam)).save(tmp_path / "site.png")
    yield win, cam, tmp_path / "site.png"
    win.leave_matched_photo()


def test_marking_the_photo_in_its_box_finds_the_camera(house, qapp):
    from postterra_sketchmapper.ui.photo_part import PhotoBox

    w, cam, path = house
    b = PhotoBox(w, mp.open_photo(path))
    at = lambda *p: list(mp.to_photo(cam, (1600, 1200), [p])[0][0])  # noqa: E731
    b.put_marks({"first": [*at(0, 0, 0), *at(10, 0, 0), *at(0, 0, 6), *at(10, 0, 6)],
                 "second": [*at(0, 0, 0), *at(0, 7, 0), *at(0, 0, 6), *at(0, 7, 6)],
                 "corner": at(0, 0, 0), "end": at(0, 0, 6)})
    corners = [b.place_box.itemData(i) for i in range(b.place_box.count())]
    b.place_box.setCurrentIndex(corners.index([0.0, 0.0, 0.0]))
    assert b.length_box.value() == 6.0
    for _ in range(4):  # one of the four ways round is the right one
        if b.camera is not None and apart(b.camera, cam)[0] < 1:
            break
        b.turn_on()
    angle, away = apart(b.camera, cam)
    assert angle < 0.1 and away < 0.05 and "camera stood at" in b.said.text() and not b.over.path().isEmpty()
    m = b.marks()
    b.length_box.setValue(12)
    assert apart(b.camera, cam)[1] > 5
    b.place_box.setEditText("what")
    assert b.camera is None and "three numbers" in b.said.text() and not b.buttons.buttons()[0].isEnabled()
    b.close()
    again = PhotoBox(w, {**mp.open_photo(path), "marks": m})
    assert apart(again.camera, cam)[1] < 0.05
    again.close()


def test_the_photo_view_comes_goes_and_paints(house):
    w, cam, path = house
    before = w._camera_state()
    assert w.add_matched_photo({**mp.open_photo(path), "camera": cam}) == 0
    ren = w.main_view.renderer
    ren.ResetCameraClippingRange()
    w._rl_photo_place()
    sheet = w._rl_sheet.actor
    ground = w.plotter.actors.get("ground")
    assert ren.HasViewProp(sheet) and sheet.GetVisibility() and (ground is None or not ground.GetVisibility())
    assert np.allclose(ren.GetActiveCamera().GetPosition(), cam["position"])
    img = w.view_picture(900, mark=False)  # the view with its photo, as a picture
    half = np.abs(img[10, 450].astype(int) - 255).max()
    assert half < 6  # the photo's white sky
    assert w.view_picture(600, clear=True, mark=False)[5, 300, 3] == 0  # no photo on a clear background
    w.run_command("matchphoto strength 40")
    assert w.project.realism["photos"][0]["opacity"] == 40 and abs(sheet.GetProperty().GetOpacity() - 0.4) < 1e-9
    assert w.run_command("MATCHPHOTO faces")
    assert len(w.project.building_face_textures[w.project.buildings[0].id]) == 2
    w.undo()
    assert not w.project.building_face_textures
    ren.GetActiveCamera().Azimuth(20)
    w._rl_photo_place()
    assert not sheet.GetVisibility() and (ground is None or w.plotter.actors["ground"].GetVisibility())
    w.run_command("matchphoto leave")
    after = w._camera_state()
    assert np.allclose(after["position"], before["position"]) and after["view_angle"] == before["view_angle"]
    assert not ren.HasViewProp(sheet) and not w.photo_on_faces(number=5)
    assert w.run_command("matchphoto 1") and w._rl_photo is not None
    w.undo(), w.undo()  # the strength, then the photo itself
    assert not w.project.realism and w._rl_photo is None
    w._rl_photo_fill(w._rl_photo_sub)
    assert [a.text() for a in w._rl_photo_sub.actions()][0] == "Match a photo…"
    assert w.show_matched_photo(6) is False and w.match_photo_box(path.with_name("no.jpg")) is None
