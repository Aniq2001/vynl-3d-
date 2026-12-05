"""Facade from a photo: finding the facade, straightening it, picking out its details and putting them on a wall."""
import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Point, Polygon, box

from postterra_sketchmapper import facade as fc
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.texturing import face_normals
from postterra_sketchmapper.walls import building_walls

WALL_W, WALL_H = fc.SAMPLE_WALL


@pytest.fixture(scope="module")
def photo():
    return fc.sample_photo()


def _truth():
    """The sample's details as facade.Detail boxes (parts of the picture, y down)."""
    return [fc.Detail(kind, (x0 / WALL_W, 1 - z1 / WALL_H, x1 / WALL_W, 1 - z0 / WALL_H))
            for kind, (x0, z0, x1, z1) in fc.SAMPLE_DETAILS]


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def _matches(found, truth, min_iou):
    """For each true detail, the IoU of the best found box of the same kind."""
    return [max([_iou(t.box, f.box) for f in found if f.kind == t.kind] or [0.0]) for t in truth]


def _project(texture=True):
    prj = Project()
    b = prj.add_building(box(0, 0, 12, 8), WALL_H, base_z=0.0)
    if texture:
        prj.set_surface_texture("walls", np.full((8, 8, 3), 170, np.uint8), 2.0, name="Brick", building_ids=[b.id])
    return prj, b


def _wall(b, name):
    return next(w for w in fc.facade_walls(b) if w.name == name)


# ------------------------------------------------------------------------------------------------ 1. corners
def test_corners_found_on_a_photo_taken_at_an_angle(photo):
    q = fc.find_corners(photo)
    err = np.hypot(*(q - np.array(fc.SAMPLE_CORNERS)).T)
    assert err.max() < 0.02 * photo.shape[1], err  # within 2 % of the photo's width


def test_a_photo_without_edges_is_the_whole_facade():
    flat = np.full((300, 400, 3), 128, np.uint8)
    assert np.allclose(fc.find_corners(flat), fc.whole_photo(flat))
    assert np.allclose(fc.whole_photo(flat), [[0, 0], [400, 0], [400, 300], [0, 300]])


def test_corners_never_leave_the_photo(photo):
    crop = photo[100:900, 400:1500]  # the facade's edges cut off by the photo's frame
    q = fc.find_corners(crop)
    assert (q >= 0).all() and (q[:, 0] <= crop.shape[1]).all() and (q[:, 1] <= crop.shape[0]).all()


# ------------------------------------------------------------------------------------------------ 2. straighten
def test_homography_maps_the_four_points():
    src = [(0, 0), (10, 0), (10, 5), (0, 5)]
    dst = [(3, 2), (40, 8), (37, 30), (1, 27)]
    H = fc.homography(src, dst)
    for (x, y), (u, v) in zip(src, dst):
        p = H @ [x, y, 1]
        assert np.allclose(p[:2] / p[2], (u, v))


def test_facade_size_has_the_walls_shape():
    w, h = fc.facade_size(fc.SAMPLE_CORNERS, 12 / 10)
    assert abs(w / h - 1.2) < 0.01 and max(w, h) <= fc.MAX_SIDE
    w, h = fc.facade_size([(0, 0), (8000, 0), (8000, 1000), (0, 1000)], 40.0)
    assert max(w, h) == fc.MAX_SIDE and abs(w / h - 40) < 1.5


def test_straightening_takes_the_perspective_out(photo):
    truth = fc.sample_facade().astype(float)  # 100 px a metre: 1200 x 1000
    got = fc.straighten(photo, fc.SAMPLE_CORNERS, (truth.shape[1], truth.shape[0])).astype(float)
    assert got.shape == truth.shape
    inner = (slice(20, -20), slice(20, -20))  # the facade's edge pixels blend with the sky and the road
    assert np.abs(got[inner] - truth[inner]).mean() < 8.0


# ------------------------------------------------------------------------------------------------ 3. details
def test_details_found_on_a_square_on_facade():
    found = fc.find_details(fc.sample_facade(), WALL_W, WALL_H)
    kinds = [d.kind for d in found]
    assert {k: kinds.count(k) for k in fc.DETAIL_KINDS} == {"window": 10, "door": 1, "sign": 1, "balcony": 1}
    assert min(_matches(found, _truth(), 0.0)) > 0.75


def test_details_found_from_the_photo_by_themselves(photo):
    wall = fc.FacadeWall(1, 0, "South wall", [(np.array([0.0, 0.0]), np.array([12.0, 0.0]))], 0.0, 10.0)
    facade, corners, found = fc.facade_from_photo(photo, wall)
    assert abs(facade.shape[1] / facade.shape[0] - 1.2) < 0.01
    kinds = [d.kind for d in found]
    assert {k: kinds.count(k) for k in fc.DETAIL_KINDS} == {"window": 10, "door": 1, "sign": 1, "balcony": 1}
    assert min(_matches(found, _truth(), 0.0)) > 0.6  # the corners are found within ~1 %


def test_classify_by_size_place_and_colour():
    assert fc.classify(1.6, 2.4, 0.0, 10, 0.2) == "door"
    assert fc.classify(1.3, 1.8, 4.4, 10, 0.1) == "window"
    assert fc.classify(10, 0.8, 2.9, 10, 0.7) == "sign"
    assert fc.classify(5, 0.8, 6.9, 10, 0.05) == "balcony"
    assert fc.classify(10, 0.5, 0.0, 10, 0.02) is None  # a grey plinth along the ground
    assert fc.classify(6, 5, 1.0, 10, 0.1) is None  # too big for a detail


def test_details_never_overlap():
    big = fc.Detail("sign", (0.1, 0.1, 0.9, 0.3))
    inside = fc.Detail("window", (0.2, 0.15, 0.3, 0.25))  # mostly inside the sign: goes
    touching = fc.Detail("window", (0.4, 0.28, 0.5, 0.6))  # just under it: trimmed back
    out = fc.separate([inside, big, touching])
    assert len(out) == 2
    for i, a in enumerate(out):
        for b in out[i + 1:]:
            assert fc._overlap(a.box, b.box) == 0
    assert next(d for d in out if d.kind == "window").box == (0.4, 0.3, 0.5, 0.6)


def test_a_detail_picture_is_its_part_of_the_facade():
    fac = fc.sample_facade()
    door = next(d for d in _truth() if d.kind == "door")
    img = fc.detail_image(fac, door)
    assert img.shape[2] == 4 and (img[..., 3] == 255).all()
    assert abs(img.shape[1] - 160) <= 1 and abs(img.shape[0] - 240) <= 1  # 1.6 x 2.4 m at 100 px a metre
    assert img[..., :3].reshape(-1, 3).mean(axis=0)[0] < 130  # brown, not the cream wall


# ------------------------------------------------------------------------------------------------ the wall
def test_a_wall_runs_from_the_viewers_left_to_right():
    prj, b = _project(texture=False)
    south = _wall(b, "South wall")  # seen from the street (y < 0): x grows to the right
    p, n = south.point(0, 0)
    assert np.allclose(p, (0, 0, 10)) and np.allclose(n, (0, -1, 0))
    assert np.allclose(south.point(1, 1)[0], (12, 0, 0))
    north = _wall(b, "North wall")  # seen from the north: x grows to the left
    assert np.allclose(north.point(0, 0)[0], (12, 8, 10)) and np.allclose(north.point(0, 0)[1], (0, 1, 0))


def test_a_wall_of_several_edges_is_one_strip():
    poly = Polygon([(0, 0), (6, -0.6), (12, 0), (12, 8), (0, 8)])  # a south wall bent a little
    prj = Project()
    b = prj.add_building(poly, 10.0, base_z=0.0)
    south = next(w for w in fc.facade_walls(b) if w.name.startswith("South"))
    assert len(south.segments) == 2 and abs(south.length - 2 * np.hypot(6, 0.6)) < 1e-9
    assert np.allclose(south.point(0.5, 0.5)[0], (6, -0.6, 5))
    assert all(not w.courtyard for w in building_walls(b.polygon) if w.index in {x.index for x in fc.facade_walls(b)})


# ------------------------------------------------------------------------------------------------ 4. on the model
def test_details_go_on_at_their_real_place_and_size():
    prj, b = _project()
    textures = dict(prj.building_textures[b.id])
    south = _wall(b, "South wall")
    steps = len(prj._undo)
    made = fc.apply_facades(prj, [fc.Placement(south, fc.sample_facade(), _truth(), "details")])
    assert len(made) == len(fc.SAMPLE_DETAILS) and len(prj._undo) == steps + 1  # one Undo step
    assert prj.building_textures[b.id] == textures  # the wall keeps its own texture
    for st, (kind, (x0, z0, x1, z1)) in zip(sorted(made, key=lambda s: (-s.center[2], s.center[0])),
                                            sorted(fc.SAMPLE_DETAILS, key=lambda t: (-(t[1][1] + t[1][3]), t[1][0]))):
        assert np.allclose(st.center, ((x0 + x1) / 2, 0, (z0 + z1) / 2), atol=1e-9), (st.name, kind)
        assert abs(st.width - (x1 - x0)) < 1e-9 and abs(st.height - (z1 - z0)) < 1e-9
        assert st.building_id == b.id and not st.backdrop and st.name.startswith("Facade ")
        n = face_normals(st.decal.vertices, st.decal.faces)
        assert (n @ [0, -1, 0] > 0.999).all()  # facing out of the building, never reversed
        assert np.allclose(st.decal.vertices[:, 1], -prj.sticker_offset)  # just in front of the wall
    names = [st.name for st in made]
    assert "Facade door 1: South wall" in names and "Facade signboard 1: South wall" in names


def test_the_whole_facade_covers_its_wall_and_nothing_else():
    prj, b = _project()
    south = _wall(b, "South wall")
    (st,) = fc.apply_facades(prj, [fc.Placement(south, fc.sample_facade(), [], "whole")])
    assert st.backdrop and st.name == "Facade: South wall"
    V = st.decal.vertices
    assert V[:, 0].min() >= 0 and V[:, 0].max() <= 12  # not round the corners
    assert V[:, 2].min() >= 0 and V[:, 2].max() <= 10  # not over the roof edge
    assert np.allclose(V[:, 1], -prj.sticker_offset)
    area = 0.5 * np.linalg.norm(np.cross(V[st.decal.faces[:, 1]] - V[st.decal.faces[:, 0]],
                                         V[st.decal.faces[:, 2]] - V[st.decal.faces[:, 0]]), axis=1).sum()
    assert abs(area - 120) < 0.1
    assert (face_normals(V, st.decal.faces) @ [0, -1, 0] > 0.999).all()


def test_the_whole_facade_follows_a_bent_wall():
    prj = Project()
    b = prj.add_building(Polygon([(0, 0), (6, -0.6), (12, 0), (12, 8), (0, 8)]), 10.0, base_z=0.0)
    south = next(w for w in fc.facade_walls(b) if w.name.startswith("South"))
    (st,) = fc.apply_facades(prj, [fc.Placement(south, fc.sample_facade(), [], "whole")])
    V = st.decal.vertices
    assert V[:, 0].min() < 0.01 and V[:, 0].max() > 11.99  # over both edges of the wall
    assert all(not b.polygon.contains(Point(*(v[:2]))) for v in V)  # always outside the building


def test_both_puts_the_details_on_top_of_the_picture():
    prj, b = _project()
    made = fc.apply_facades(prj, [fc.Placement(_wall(b, "South wall"), fc.sample_facade(), _truth(), "both")])
    assert sum(st.backdrop for st in made) == 1 and len(made) == 1 + len(fc.SAMPLE_DETAILS)
    prj.undo()
    assert prj.stickers == []
    prj.redo()
    assert len(prj.stickers) == len(made)


def test_unticked_details_stay_off():
    prj, b = _project()
    details = _truth()
    details[0].keep = False
    made = fc.apply_facades(prj, [fc.Placement(_wall(b, "South wall"), fc.sample_facade(), details, "details")])
    assert len(made) == len(details) - 1 and not any("door" in st.name for st in made)


def test_a_new_facade_replaces_the_old_one_on_that_wall_only():
    prj, b = _project()
    south, east = _wall(b, "South wall"), _wall(b, "East wall")
    fc.apply_facades(prj, [fc.Placement(south, fc.sample_facade(), _truth(), "details"),
                           fc.Placement(east, fc.sample_facade(), [], "whole")])
    logo = prj.add_sticker(np.full((4, 8, 4), 200, np.uint8), (6, 0, 5), (0, -1, 0), 2.0, name="Logo")
    assert len(fc.facade_stickers_on(prj, south)) == len(fc.SAMPLE_DETAILS)
    steps = len(prj._undo)
    fc.apply_facades(prj, [fc.Placement(south, fc.sample_facade(), [], "whole")])
    assert len(prj._undo) == steps + 1
    assert [st.name for st in fc.facade_stickers_on(prj, south)] == ["Facade: South wall"]
    assert [st.name for st in fc.facade_stickers_on(prj, east)] == ["Facade: East wall"]
    assert any(st is logo for st in prj.stickers)  # the user's own sticker stays
    fc.apply_facades(prj, [fc.Placement(south, fc.sample_facade(), _truth()[:2], "details")], replace_old=False)
    assert len(fc.facade_stickers_on(prj, south)) == 3
    prj.undo()
    prj.undo()
    assert len(fc.facade_stickers_on(prj, south)) == len(fc.SAMPLE_DETAILS)


def test_nothing_to_put_on_makes_no_undo_step():
    prj, b = _project()
    steps = len(prj._undo)
    with pytest.raises(ValueError):
        fc.apply_facades(prj, [fc.Placement(_wall(b, "South wall"), fc.sample_facade(), [], "details")])
    assert prj.add_stickers([dict(image=np.zeros((4, 4, 4), np.uint8), center=(500, 500, 5),
                                  normal=(0, -1, 0), width=1.0)]) == []
    assert len(prj._undo) == steps and prj.stickers == []


def test_facade_stickers_move_turn_and_go_with_their_building():
    prj, b = _project()
    fc.apply_facades(prj, [fc.Placement(_wall(b, "South wall"), fc.sample_facade(), _truth(), "both")])
    prj.move_buildings([b.id], 5.0, 0.0)
    assert all(st.decal.vertices[:, 0].min() >= 5 - 1e-6 for st in prj.stickers)
    prj.rotate_buildings([b.id], 90.0)
    nb = prj.building(b.id)
    for st in prj.stickers:  # still on the outside of the turned building
        assert all(not nb.polygon.contains(Point(*v[:2])) for v in st.decal.vertices)
    prj.remove_buildings([b.id])
    assert prj.stickers == []


def test_a_saved_project_keeps_the_facade(tmp_path):
    prj, b = _project()
    fc.apply_facades(prj, [fc.Placement(_wall(b, "South wall"), fc.sample_facade(), _truth(), "both")])
    path = tmp_path / "facade.ptsm"
    prj.save(path)
    back = Project.open(path)
    assert [(st.name, st.backdrop) for st in back.stickers] == [(st.name, st.backdrop) for st in prj.stickers]
    whole = next(st for st in back.stickers if st.backdrop)
    assert whole.image.shape[:2] == next(st for st in prj.stickers if st.backdrop).image.shape[:2]


# ------------------------------------------------------------------------------------------------ photos
def test_a_photo_is_turned_the_way_the_camera_was_held(tmp_path):
    img = np.zeros((40, 80, 3), np.uint8)
    img[:, :10] = 255  # a white strip on the left
    im = Image.fromarray(img)
    exif = im.getexif()
    exif[0x0112] = 6  # "turn 90 degrees clockwise to show"
    path = tmp_path / "phone.jpg"
    im.save(path, exif=exif.tobytes(), quality=95)
    got = fc.load_photo(path)
    assert got.shape[:2] == (80, 40)
    assert got[:10].mean() > 200 and got[-10:].mean() < 50  # the left strip is now along the top


def test_big_photos_are_made_smaller(tmp_path):
    path = tmp_path / "big.png"
    Image.new("RGB", (fc.MAX_PHOTO_SIDE * 2, 100), (10, 20, 30)).save(path)
    got = fc.load_photo(path)
    assert got.shape[1] == fc.MAX_PHOTO_SIDE and got.shape[2] == 3
