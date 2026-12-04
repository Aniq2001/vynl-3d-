"""Auto 3D model: a scan becomes buildings with the right roofs, colours, ground and trees, by fixed rules."""
import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, box

from postterra_sketchmapper import automodel
from postterra_sketchmapper.loaders import PointCloud
from postterra_sketchmapper.project import Project

SPACING = 0.5
ROOF_RED, WALL_GREY = (180, 60, 50), (200, 200, 190)


def _gable(x, y):  # ridge along x at y = 26, eaves 6 m, ridge 9 m (box 10..30 x 20..32)
    return 6.0 + 3.0 * (1 - np.abs(y - 26.0) / 6.0)


def _hip(x, y):  # box 50..64 x 20..30: slopes from every side, eaves 5 m
    return 5.0 + 0.6 * np.minimum.reduce([x - 50, 64 - x, y - 20, 30 - y])


BUILDINGS = [  # footprint, roof height function, colour
    (box(10, 20, 30, 32), _gable, ROOF_RED),
    (box(50, 20, 64, 30), _hip, (90, 90, 160)),
    (box(10, 50, 40, 70), lambda x, y: np.where((x > 28) & (y > 58), 24.0, 8.0), (120, 120, 120)),  # tower
    (Polygon([(55, 50), (75, 50), (75, 58), (63, 58), (63, 70), (55, 70)]), lambda x, y: np.full_like(x, 7.0),
     (150, 140, 100)),
]
TREES = [(85.0, 20.0, 3.0, 9.0), (88.0, 40.0, 3.5, 11.0)]


@pytest.fixture(scope="module")
def scan():
    rng = np.random.default_rng(1)
    pts, cls, col, rn, nr = [], [], [], [], []

    def add(p, c, colour, r=1, n=1):
        pts.append(p)
        cls.append(np.full(len(p), c))
        col.append(np.tile(np.array(colour, np.uint8), (len(p), 1)))
        rn.append(np.full(len(p), r))
        nr.append(np.full(len(p), n))

    gx, gy = np.meshgrid(np.arange(0, 100, SPACING), np.arange(0, 90, SPACING))
    g = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0, 0.05, (gx.size, 2))
    covered = np.zeros(len(g), bool)
    for poly, _f, _c in BUILDINGS:
        covered |= shapely.contains_xy(poly, g[:, 0], g[:, 1])
    g = g[~covered]
    add(np.column_stack([g, rng.normal(0, 0.02, len(g))]), 2, (110, 140, 90))
    for poly, roof, colour in BUILDINGS:
        x0, y0, x1, y1 = poly.bounds
        rx, ry = np.meshgrid(np.arange(x0, x1, SPACING), np.arange(y0, y1, SPACING))
        r = np.column_stack([rx.ravel(), ry.ravel()]) + rng.normal(0, 0.05, (rx.size, 2))
        r = r[shapely.contains_xy(poly, r[:, 0], r[:, 1])]
        add(np.column_stack([r, roof(r[:, 0], r[:, 1]) + rng.normal(0, 0.03, len(r))]), 6, colour)
        ring = poly.exterior
        for d in np.arange(0, ring.length, SPACING):
            p = ring.interpolate(d)
            top = float(roof(np.array([p.x]), np.array([p.y]))[0])
            zs = np.arange(0.5, top, SPACING)
            add(np.column_stack([np.full(len(zs), p.x), np.full(len(zs), p.y), zs]), 6, WALL_GREY)
    for tx, ty, radius, h in TREES:
        n = int(np.pi * radius ** 2 / SPACING ** 2 * 3)
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        add(np.array([tx, ty, h - radius]) + u * radius * rng.random((n, 1)) ** (1 / 3), 5, (40, 110, 40), 1, 2)
    return PointCloud(points=np.vstack(pts), classification=np.concatenate(cls).astype(np.uint8),
                      colors=np.vstack(col), return_number=np.concatenate(rn).astype(np.uint8),
                      number_of_returns=np.concatenate(nr).astype(np.uint8))


@pytest.fixture(scope="module")
def result(scan):
    return automodel.auto_model(scan)


def _at(result, x, y):
    pt = shapely.Point(x, y)
    return [b for b in result.buildings if b.polygon.buffer(0.01).contains(pt)]


def test_settings_follow_the_point_spacing(scan):
    assert automodel.point_spacing(scan.points) == pytest.approx(SPACING, rel=0.3)
    p = automodel.auto_params(scan)
    assert p.cell_size == pytest.approx(1.0, abs=0.25) and p.gap_fill >= 2 * p.cell_size


def test_plane_fitting_finds_the_two_halves_of_a_gable():
    rng = np.random.default_rng(0)
    xy = rng.random((3000, 2)) * [20, 12] + [10, 20]
    pts = np.column_stack([xy, _gable(xy[:, 0], xy[:, 1]) + rng.normal(0, 0.03, len(xy))])
    planes = automodel.fit_planes(pts)
    assert len(planes) == 2
    assert sorted(round(p[1], 2) for p in planes) == pytest.approx([-0.5, 0.5], abs=0.03)


def test_a_gable_roof_comes_out_as_a_gable(result):
    (b,) = _at(result, 20, 26)
    assert b.solid is not None and b.solid.is_closed()
    assert b.roof_z == pytest.approx(6.0, abs=0.4) and b.top_z == pytest.approx(9.0, abs=0.4)
    assert b.polygon.area == pytest.approx(240, rel=0.12)


def test_a_hip_roof_has_four_slopes(result):
    (b,) = _at(result, 57, 25)
    assert b.solid is not None and b.solid.is_closed()
    slopes = [f for f in range(len(b.solid.faces)) if 0.3 < b.solid.normal(f)[2] < 0.99]
    assert len(slopes) == 4 and b.top_z == pytest.approx(5.0 + 0.6 * 5, abs=0.5)


def test_a_tower_on_a_podium_is_one_building_with_a_step(result):
    tower = _at(result, 34, 64)
    podium = _at(result, 15, 55)
    assert len(tower) == 1 and tower[0] is podium[0]
    b = tower[0]
    assert b.solid is not None and b.solid.is_closed()
    assert b.roof_z == pytest.approx(8.0, abs=0.3) and b.top_z == pytest.approx(24.0, abs=0.3)
    flat = sorted(round(float(b.solid.centroid(f)[2])) for f in range(len(b.solid.faces))
                  if b.solid.normal(f)[2] > 0.99)
    assert flat == [8, 24]  # the podium's roof and the tower's, joined by walls
    assert result.report["roofs"]["stepped"] == 1


def test_roof_pieces_meet_exactly_along_ridges_and_hips(result):
    (b,) = _at(result, 57, 25)
    s = b.solid
    roof = [f for f in range(len(s.faces)) if s.normal(f)[2] > 0.3]
    corners = {tuple(np.round(s.vertices[i], 6)) for f in roof for loop in s.faces[f] for i in loop}
    ridge = np.array([c for c in corners if c[2] > 7.9])  # the ridge: one straight level line at 8 m
    assert len(ridge) >= 2 and np.ptp(ridge[:, 2]) < 0.02 and np.ptp(ridge[:, 1]) < 0.05
    assert ridge[:, 2].mean() == pytest.approx(8.0, abs=0.1) and np.ptp(ridge[:, 0]) == pytest.approx(4.0, abs=0.5)
    walls = [f for f in range(len(s.faces)) if abs(s.normal(f)[2]) < 0.01]
    assert all(s.loop_points(f)[:, 2].min() < 0.5 for f in walls)  # no little steps between the roof faces


def test_a_flat_l_shaped_building_stays_one_flat_block(result):
    (b,) = _at(result, 58, 66)
    assert b.solid is None and b.roof_z == pytest.approx(7.0, abs=0.3)


def test_roofs_and_walls_take_the_scan_colours(result):
    (b,) = _at(result, 20, 26)
    img, w, h = result.roof_images[b.id]
    assert np.abs(np.median(img.reshape(-1, 3), axis=0) - ROOF_RED).max() < 10
    assert np.abs(np.array(result.wall_colours[b.id]) - WALL_GREY).max() < 10


def test_ground_and_trees_are_made_too(result):
    assert result.terrain is not None and result.terrain.image is not None
    assert result.report["trees"] == 2 and len(result.trees) == 2
    crowns = result.trees[1]
    assert crowns.vertices[:, 2].max() == pytest.approx(11.0, abs=1.0)


def test_the_world_uv_roll_puts_the_picture_in_place():
    img = np.zeros((4, 8, 3), np.uint8)
    img[0, 0] = 255  # the north-west corner of the area
    out = automodel.tiled_for_world_uv(img, x0=3.0, y0=0.0, w=8.0, h=4.0)
    # u = x / w: the west edge x = 3 is u = 3/8, column 3
    assert out[0, 3, 0] == 255


def test_the_project_makes_it_all_in_one_undo_step(scan):
    prj = Project()
    prj.new_scene()
    prj.set_data(scan, "scan.las")
    report = prj.auto_model()
    assert report["blocks"] == len(prj.buildings) == 4 and report["roofs"]["gable"] == 1
    assert report["shaped"] == 3 and prj.building(3).solid is not None
    assert {m.name for m in prj.models} == {"Ground", "Trees"}
    assert {"Ground", "Trees"} <= {lay.name for lay in prj.layers}
    assert prj.building_mesh is not None and len(prj.building_mesh.faces)
    assert any("roof" in t for t in prj.building_textures.values())
    prj.auto_model()  # again: the ground and trees are replaced, not doubled
    assert len(prj.models) == 2
    prj.undo()
    prj.undo()
    assert not prj.buildings and not prj.models
