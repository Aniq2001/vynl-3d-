import math

import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon, box
from shapely import affinity

from postterra_sketchmapper import demo_data, outlines
from postterra_sketchmapper.loaders import PointCloud


def corner_angles(poly):
    pts = np.asarray(poly.exterior.coords)[:-1]
    n = len(pts)
    out = []
    for i in range(n):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        u, v = a - b, c - b
        cosang = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
        out.append(math.degrees(math.acos(np.clip(cosang, -1, 1))))
    return out


def cloud_for(footprints, **kw):
    pts, cls, rn, nr = demo_data.make_point_cloud(footprints, **kw)
    return PointCloud(points=pts, classification=cls, return_number=rn, number_of_returns=nr)


# ---------------------------------------------------------------- regularization
def test_regularize_turns_noisy_rotated_rectangle_into_right_angled_quad():
    rect = affinity.rotate(box(0, 0, 20, 12), 30, origin=(0, 0))
    pts = np.asarray(rect.exterior.coords)[:-1]
    noisy = []
    rng = np.random.default_rng(0)
    for i in range(4):  # corner + jittered mid-edge points
        a, b = pts[i], pts[(i + 1) % 4]
        noisy.append(a + rng.normal(0, 0.15, 2))
        noisy.append((a + b) / 2 + rng.normal(0, 0.15, 2))

    reg = outlines.regularize_polygon(Polygon(noisy), angle_tol=15)

    assert len(reg.exterior.coords) - 1 == 4
    assert all(abs(a - 90) < 0.5 for a in corner_angles(reg))
    assert reg.area == pytest.approx(240, rel=0.05)


# ---------------------------------------------------------------- point clouds
def test_rotated_rectangle_building_is_found_without_classification():
    fp = affinity.rotate(box(-10, -6, 10, 6), 30).buffer(0)
    fp = affinity.translate(fp, 40, 40)
    pc = cloud_for([(fp, 9.0)], extent=(0, 0, 80, 80))
    pc.classification = None

    blds = outlines.outlines_from_points(pc, outlines.OutlineParams())

    assert len(blds) == 1
    b = blds[0]
    assert b.polygon.area == pytest.approx(240, rel=0.08)
    assert len(b.polygon.exterior.coords) - 1 == 4
    assert all(abs(a - 90) < 1 for a in corner_angles(b.polygon))
    assert b.roof_z == pytest.approx(9.0, abs=0.4)
    assert b.base_z == pytest.approx(0.0, abs=0.3)
    assert b.polygon.intersection(fp).area / fp.area > 0.92


def test_l_shaped_building_gets_six_corners():
    fp = Polygon([(0, 0), (24, 0), (24, 10), (10, 10), (10, 22), (0, 22)])
    fp = affinity.translate(fp, 20, 20)
    pc = cloud_for([(fp, 6.0)], extent=(0, 0, 70, 70))

    blds = outlines.outlines_from_points(pc, outlines.OutlineParams())

    assert len(blds) == 1
    assert len(blds[0].polygon.exterior.coords) - 1 == 6
    assert blds[0].polygon.area == pytest.approx(fp.area, rel=0.08)


def test_courtyard_is_kept_as_a_hole():
    fp = box(20, 20, 50, 50).difference(box(30, 30, 40, 40))
    pc = cloud_for([(fp, 12.0)], extent=(0, 0, 70, 70))

    blds = outlines.outlines_from_points(pc, outlines.OutlineParams())

    assert len(blds) == 1
    holes = list(blds[0].polygon.interiors)
    assert len(holes) == 1
    assert Polygon(holes[0]).area == pytest.approx(100, rel=0.2)


def test_separate_buildings_give_separate_outlines():
    fps = [(box(10, 10, 25, 22), 7.0), (box(40, 15, 60, 30), 11.0)]
    pc = cloud_for(fps, extent=(0, 0, 70, 45))

    blds = sorted(outlines.outlines_from_points(pc, outlines.OutlineParams()), key=lambda b: b.polygon.centroid.x)

    assert len(blds) == 2
    assert blds[0].height == pytest.approx(7.0, abs=0.5)
    assert blds[1].height == pytest.approx(11.0, abs=0.5)


def test_building_classification_excludes_trees():
    fp = box(20, 20, 40, 35)
    pc = cloud_for([(fp, 8.0)], extent=(0, 0, 70, 60), trees=[(55, 45, 4.0, 10.0)])

    blds = outlines.outlines_from_points(pc, outlines.OutlineParams(use_classification=True))

    assert len(blds) == 1
    assert blds[0].polygon.centroid.distance(fp.centroid) < 1.0


def test_multi_return_vegetation_is_dropped_when_unclassified():
    fp = box(20, 20, 40, 35)
    pc = cloud_for([(fp, 8.0)], extent=(0, 0, 70, 60), trees=[(55, 45, 4.0, 10.0)])
    pc.classification = None

    blds = outlines.outlines_from_points(pc, outlines.OutlineParams(drop_vegetation=True))

    assert len(blds) == 1


def test_trees_are_dropped_by_roughness_when_scan_has_no_attributes():
    fp = box(20, 20, 40, 35)
    pc = cloud_for([(fp, 8.0)], extent=(0, 0, 70, 60), trees=[(55, 45, 4.0, 10.0), (10, 50, 3.5, 8.0)])
    pc.classification = pc.return_number = pc.number_of_returns = None  # like a raw KITTI .bin

    blds = outlines.outlines_from_points(pc, outlines.OutlineParams())

    assert len(blds) == 1
    assert blds[0].polygon.centroid.distance(fp.centroid) < 1.0


def test_pitched_roof_is_not_mistaken_for_a_tree():
    fp = box(20, 20, 40, 32)
    pts, cls, rn, nr = demo_data.make_point_cloud([(fp, 6.0)], extent=(0, 0, 60, 50))
    roof = (cls == 6) & (pts[:, 2] > 5.9)
    pts[roof, 2] += 6.0 - np.abs(pts[roof, 1] - 26.0)  # 45° gable roof, ridge along x at y=26
    pc = PointCloud(points=pts)

    blds = outlines.outlines_from_points(pc, outlines.OutlineParams())

    assert len(blds) == 1


def test_sloped_ground_gives_local_base_height():
    fp = box(40, 40, 60, 55)
    pc = cloud_for([(fp, 8.0)], extent=(0, 0, 100, 100), ground_slope=(0.05, 0.0))

    blds = outlines.outlines_from_points(pc, outlines.OutlineParams())

    assert len(blds) == 1
    assert blds[0].base_z == pytest.approx(0.05 * 50, abs=0.6)


# ---------------------------------------------------------------- meshes
def test_mesh_footprint_of_a_box_is_exact():
    m = trimesh.creation.box(extents=[10, 6, 8])
    m.apply_translation([5, 3, 4])

    blds = outlines.outlines_from_mesh(m.vertices, m.faces)

    assert len(blds) == 1
    assert blds[0].polygon.area == pytest.approx(60, rel=1e-3)
    assert blds[0].base_z == pytest.approx(0)
    assert blds[0].roof_z == pytest.approx(8)


def test_mesh_section_ignores_roof_overhang_but_footprint_includes_it():
    walls = trimesh.creation.box(extents=[10, 10, 6])
    walls.apply_translation([0, 0, 3])
    roof = trimesh.creation.box(extents=[12, 12, 0.5])
    roof.apply_translation([0, 0, 6.25])
    m = trimesh.util.concatenate([walls, roof])

    fp = outlines.outlines_from_mesh(m.vertices, m.faces, method="footprint")
    sec = outlines.outlines_from_mesh(m.vertices, m.faces, method="section", section_height=1.0)

    assert fp[0].polygon.area == pytest.approx(144, rel=1e-3)
    assert sec[0].polygon.area == pytest.approx(100, rel=1e-3)


# ---------------------------------------------------------------- extrusion
def test_extruded_building_is_closed_with_correct_volume():
    poly = Polygon([(0, 0), (24, 0), (24, 10), (10, 10), (10, 22), (0, 22)])
    bld = outlines.Building(polygon=poly, base_z=2.0, roof_z=10.0, id=1)

    bm = outlines.extrude_buildings([bld])

    m = trimesh.Trimesh(bm.vertices, bm.faces, process=True)
    assert m.is_watertight
    assert m.volume == pytest.approx(poly.area * 8.0, rel=1e-6)
    assert set(np.unique(bm.kinds)) == {outlines.WALL, outlines.ROOF, outlines.FLOOR}
    assert len(bm.kinds) == len(bm.faces) == len(bm.building_ids)


def test_extruded_courtyard_building_is_closed():
    poly = box(0, 0, 30, 30).difference(box(10, 10, 20, 20))
    bm = outlines.extrude_buildings([outlines.Building(polygon=poly, base_z=0, roof_z=5)])

    m = trimesh.Trimesh(bm.vertices, bm.faces, process=True)
    assert m.is_watertight
    assert m.volume == pytest.approx(800 * 5, rel=1e-6)
