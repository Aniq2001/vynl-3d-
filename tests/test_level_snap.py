"""Level snap (pure geometry): a drag along a line snaps to the level of a pointed-at point, a parallel face nearby
pulls the dragged face flush (magnet), and a building slid sideways goes flush with a neighbour's wall."""
import math
import time

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.level_snap import (
    accept_face_hit,
    box_faces,
    crossing_scene,
    drop_owners,
    edge_crosses,
    flush_slide,
    is_parallel,
    level_along,
    magnet_level,
    near_faces,
    ray_hits_polygon,
    solid_faces,
    with_level_note,
)
from postterra_sketchmapper.pinpoint3d import SceneSnap3D
from postterra_sketchmapper.solid import Solid


# --------------------------------------------------------------------------- target rules
def test_level_along_projects_a_point_on_the_drag_line():
    assert level_along((10, 3, 3), (1, 0, 0), (10.5, 0, 4)) == pytest.approx(0.5)
    assert level_along((10, 3, 3), (0, 0, 1), (10.5, 0, 4)) == pytest.approx(1.0)
    assert level_along((10, 3, 3), (2, 0, 0), (10.5, 0, 4)) == pytest.approx(0.25)  # in units of the direction


def test_is_parallel_either_way_within_one_degree():
    assert is_parallel((1, 0, 0), (-1, 0, 0))
    a = math.radians(0.9)
    assert is_parallel((math.cos(a), math.sin(a), 0), (1, 0, 0))
    a = math.radians(1.2)
    assert not is_parallel((math.cos(a), math.sin(a), 0), (1, 0, 0))
    assert not is_parallel((0, 1, 0), (1, 0, 0))


def test_edge_crosses_only_beyond_sixty_degrees():
    assert edge_crosses((0, 0, 0), (0, 1, 0), (1, 0, 0))  # 90°
    assert not edge_crosses((0, 0, 0), (1, 0, 0), (1, 0, 0))  # along the drag
    assert not edge_crosses((0, 0, 0), (-1, 0, 0), (1, 0, 0))  # along the drag, the other way
    a = math.radians(55)
    assert not edge_crosses((0, 0, 0), (math.cos(a), math.sin(a), 0), (1, 0, 0))
    a = math.radians(65)
    assert edge_crosses((0, 0, 0), (math.cos(a), math.sin(a), 0), (1, 0, 0))
    assert not edge_crosses((1, 1, 1), (1, 1, 1), (1, 0, 0))  # zero length


def _snap():
    return SceneSnap3D(
        endpoints=np.array([[5.0, 0, 6], [5.0, 6, 6], [0.0, 0, 6]]),
        midpoints=np.array([[5.0, 3, 6], [2.5, 0, 6]]),
        edges_a=np.array([[5.0, 0, 6], [0.0, 0, 6], [0.0, 6, 6]]),
        edges_b=np.array([[5.0, 6, 6], [5.0, 0, 6], [0.0, 9, 6]]),
        endpoint_owners=(("b", 1),) * 3,
        midpoint_owners=(("b", 1),) * 2,
        edge_owners=(("b", 1), ("b", 1), ("b", 2)),
    )


def test_crossing_scene_keeps_only_edges_across_the_drag():
    out = crossing_scene(_snap(), (1, 0, 0))
    assert len(out.edges_a) == 2  # the two edges along y cross a drag along x
    assert out.edge_owners == (("b", 1), ("b", 2))
    assert len(out.endpoints) == 3 and len(out.midpoints) == 2


def test_crossing_scene_drops_moved_points_and_their_edges():
    out = crossing_scene(_snap(), (1, 0, 0), drop_points=[(5, 0, 6)])
    assert not np.any(np.all(np.isclose(out.endpoints, (5, 0, 6)), axis=1))
    assert len(out.endpoints) == 2 and len(out.endpoint_owners) == 2
    assert len(out.edges_a) == 1 and out.edge_owners == (("b", 2),)  # the one touching (5, 0, 6) is gone


def test_accept_face_hit_parallel_and_not_the_moving_plane():
    assert accept_face_hit((10.5, 2, 2), (-1, 0, 0), (10, 3, 3), (1, 0, 0), t_now=1.3)
    assert not accept_face_hit((11.3, 2, 2), (1, 0, 0), (10, 3, 3), (1, 0, 0), t_now=1.3)  # the dragged face
    assert not accept_face_hit((10.5, 2, 2), (0, 1, 0), (10, 3, 3), (1, 0, 0), t_now=1.3)  # a side wall


def test_with_level_note_goes_before_the_typing_hint():
    assert (with_level_note("Face pulled out 0.50 m · type a distance to make it exact",
                            "level with Endpoint (Building #2)")
            == "Face pulled out 0.50 m · level with Endpoint (Building #2) · type a distance to make it exact")
    assert with_level_note("Edge raised 1.50 m", "flush with Building #2") == "Edge raised 1.50 m · flush with Building #2"
    assert with_level_note("x", None) == "x"
    assert with_level_note("x", "") == "x"


# --------------------------------------------------------------------------- faces, magnet, flush slide
def _faces_facing(faces, n):
    return [f for f in faces if np.allclose(f.normal, n, atol=1e-9)]


def _b1_east():
    b1 = Solid.from_prism(box(0, 0, 10, 6), 0.0, 6.0)
    return _faces_facing(solid_faces(b1, "Building #1"), (1, 0, 0))


def test_solid_faces_and_box_faces_cover_every_face():
    b1 = Solid.from_prism(box(0, 0, 10, 6), 0.0, 6.0)
    faces = solid_faces(b1, "Building #1", key_prefix=("b", 1))
    assert len(faces) == len(b1.faces) == 6
    assert [f.key for f in faces] == [("b", 1, i) for i in range(6)]
    assert sum(f.name == "Roof" for f in faces) == 1
    assert len(solid_faces(b1, "Building #1", skip=(0, 1))) == 4
    bf = box_faces((0, 0, 0), (1, 2, 3), "Model #1", key_prefix=("m", 1))
    assert len(bf) == 6 and all(f.outline.shape == (4, 3) for f in bf)
    assert sorted(round(float(f.normal @ (0, 0, 1)), 6) for f in bf) == [-1, 0, 0, 0, 0, 1]


def test_magnet_level_snaps_flush_within_tolerance():
    b2 = Solid.from_prism(box(10.5, 0, 14, 6), 0.0, 4.0)
    cands = near_faces(solid_faces(b2, "Building #2"), _b1_east(), (1, 0, 0))
    t, face = magnet_level(cands, (10, 3, 3), (1, 0, 0), 0.46, 0.08)
    assert t == pytest.approx(0.5) and face.owner == "Building #2"
    assert magnet_level(cands, (10, 3, 3), (1, 0, 0), 0.40, 0.08) is None


def test_near_faces_ignores_far_parallel_faces():
    far = Solid.from_prism(box(10.47, 50, 13, 56), 0.0, 6.0)
    assert near_faces(solid_faces(far, "Building #3"), _b1_east(), (1, 0, 0)) == []


def test_near_faces_reaches_one_metre():
    near = Solid.from_prism(box(10.5, 6.9, 13, 9), 0.0, 6.0)  # 0.9 m beside B1's east wall, seen along x
    beyond = Solid.from_prism(box(10.5, 7.2, 13, 9), 0.0, 6.0)  # 1.2 m beside
    assert len(near_faces(solid_faces(near, "N"), _b1_east(), (1, 0, 0))) == 2
    assert near_faces(solid_faces(beyond, "F"), _b1_east(), (1, 0, 0)) == []


def test_magnet_offsets_for_moving_items_and_skip_zero():
    roof_at_6 = _faces_facing(box_faces((0, 0, 0), (5, 5, 6), "Building #1"), (0, 0, 1))
    t, _ = magnet_level(roof_at_6, (0, 0, 3.0), (0, 0, 1), 0.97, 0.08, offsets=(-3.0, 2.0))
    assert t == pytest.approx(1.0)  # the moving box's top (offset 2.0) meets z = 6.0
    own_plane_face = _b1_east()
    assert magnet_level(own_plane_face, (10, 3, 3), (1, 0, 0), 0.03, 0.08) is None  # its own plane: t_f == 0
    assert magnet_level(own_plane_face, (10, 3, 3), (1, 0, 0), 0.03, 0.08, skip_zero=False)[0] == pytest.approx(0.0)


def _slide_scene():
    moving = Solid.from_prism(box(0, 0, 4, 4), 0.0, 4.0)
    other = Solid.from_prism(box(10.5, 0, 14, 4), 0.0, 4.0)
    walls_of = lambda s, o: [f for f in solid_faces(s, o) if abs(f.normal[2]) < 0.1]
    return walls_of(moving, "Moving"), walls_of(other, "Building #2")


def test_flush_slide_free_and_along_a_direction():
    moving_walls, walls = _slide_scene()
    new, w = flush_slide((6.45, 0.3), None, moving_walls, walls, lambda n: 0.08)
    assert new == pytest.approx((6.5, 0.3)) and w.owner == "Building #2"
    new, _ = flush_slide((6.45, 0.0), (1.0, 0.0), moving_walls, walls, lambda n: 0.08)  # red axis kept
    assert new == pytest.approx((6.5, 0.0))
    assert flush_slide((6.45, 0.3), (0.0, 1.0), moving_walls, walls, lambda n: 0.08) is None  # along the wall
    assert flush_slide((6.30, 0.3), None, moving_walls, walls, lambda n: 0.08) is None  # 0.2 m off: too far


def test_flush_slide_ignores_walls_beyond_reach():
    moving_walls, _ = _slide_scene()
    far = [f for f in solid_faces(Solid.from_prism(box(10.5, 30, 14, 34), 0.0, 4.0), "Far") if abs(f.normal[2]) < 0.1]
    assert flush_slide((6.45, 0.3), None, moving_walls, far, lambda n: 0.08) is None


def test_near_faces_is_fast_on_a_city():
    faces = [f for i in range(2000) for f in box_faces((i * 20.0, 0, 0), (i * 20.0 + 8, 8, 6), f"B{i}")]
    moving = _faces_facing(box_faces((0, 20, 0), (8, 28, 6), "M"), (0, 0, 1))
    t0 = time.perf_counter()
    near = near_faces(faces, moving, (0, 0, 1))
    assert time.perf_counter() - t0 < 0.5
    assert near == []  # every roof is 12 m or more away, seen from above


def test_ray_hits_polygon_gives_the_distance_along_the_ray():
    ring = np.array([[10, 0, 0], [10, 6, 0], [10, 6, 6], [10, 0, 6]], float)
    assert ray_hits_polygon((0, 3, 3), (1, 0, 0), ring) == pytest.approx(10.0)
    assert ray_hits_polygon((0, 3, 3), (2, 0, 0), ring) == pytest.approx(10.0)  # in metres, not ray units
    assert ray_hits_polygon((0, 8, 3), (1, 0, 0), ring) is None  # beside it
    assert ray_hits_polygon((0, 3, 3), (0, 1, 0), ring) is None  # along it
    assert ray_hits_polygon((20, 3, 3), (1, 0, 0), ring) is None  # behind the ray's start



# --------------------------------------------------------------------------- final review fixes
def test_crossing_scene_drops_the_dragged_faces_midpoints_and_centre():
    ring = np.array([[10, 0, 0], [10, 6, 0], [10, 6, 6], [10, 0, 6]], float)
    snap = SceneSnap3D(
        endpoints=np.vstack([ring, [[0, 0, 6]]]),
        midpoints=np.array([[10, 3, 0], [10, 6, 3], [10, 3, 6], [10, 0, 3], [5, 0, 6]], float),
        centers=np.array([[10, 3, 3], [5, 3, 6]], float),
        endpoint_owners=(("b", 1),) * 5, midpoint_owners=(("b", 1),) * 5, center_owners=(("b", 1),) * 2,
    )
    out = crossing_scene(snap, (1, 0, 0), drop_face=ring)
    assert out.endpoints.tolist() == [[0, 0, 6]] and out.endpoint_owners == (("b", 1),)
    assert out.midpoints.tolist() == [[5, 0, 6]] and out.centers.tolist() == [[5, 3, 6]]
    assert len(out.center_owners) == 1


def test_crossing_scene_drops_the_raised_edges_midpoint():
    snap = SceneSnap3D(endpoints=np.array([[10, 0, 6], [10, 6, 6]], float),
                       midpoints=np.array([[10, 3, 6], [5, 6, 6]], float),
                       endpoint_owners=(("b", 1),) * 2, midpoint_owners=(("b", 1),) * 2)
    out = crossing_scene(snap, (0, 0, 1), drop_points=[(10, 0, 6), (10, 6, 6)])
    assert out.midpoints.tolist() == [[5, 6, 6]]


def test_drop_owners_leaves_out_moving_items():
    snap = SceneSnap3D(endpoints=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float),
                       endpoint_owners=(("b", 1), ("m", 4), ("b", 2)),
                       edges_a=np.array([[0, 0, 0], [2, 0, 0]], float), edges_b=np.array([[0, 1, 0], [2, 1, 0]], float),
                       edge_owners=(("b", 1), ("b", 2)))
    out = drop_owners(snap, {("b", 1), ("m", 4)})
    assert out.endpoints.tolist() == [[2, 0, 0]] and out.endpoint_owners == (("b", 2),)
    assert out.edges_a.tolist() == [[2, 0, 0]] and out.edge_owners == (("b", 2),)


def test_crossing_scene_is_fast_on_a_city():
    rng = np.random.default_rng(1)
    n = 100_000
    snap = SceneSnap3D(edges_a=rng.random((n, 3)) * 1000, edges_b=rng.random((n, 3)) * 1000,
                       edge_owners=(("b", 1),) * n)
    t0 = time.perf_counter()
    crossing_scene(snap, (0, 0, 1))
    assert time.perf_counter() - t0 < 0.3


def test_crossing_scene_is_fast_for_a_round_face_on_a_city():
    rng = np.random.default_rng(2)
    n = 40_000
    a = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    ring = np.column_stack([6 * np.cos(a), 6 * np.sin(a), np.full(256, 8.0)])  # a round roof's 256 corners
    snap = SceneSnap3D(endpoints=rng.random((n, 3)) * 1000, midpoints=rng.random((n, 3)) * 1000,
                       edges_a=rng.random((n, 3)) * 1000, edges_b=rng.random((n, 3)) * 1000,
                       endpoint_owners=(("b", 1),) * n, midpoint_owners=(("b", 1),) * n,
                       edge_owners=(("b", 1),) * n)
    t0 = time.perf_counter()
    crossing_scene(snap, (0, 0, 1), drop_points=ring, drop_face=ring)
    assert time.perf_counter() - t0 < 0.5


def test_crossing_scene_drops_the_middles_of_the_moved_points_sides():
    ring = [(0, 0, 6), (10, 0, 6), (10, 6, 6), (0, 6, 6)]
    snap = SceneSnap3D(midpoints=np.array([[5.0, 0, 6], [0.0, 3, 6], [5.0, 3, 6], [5.0, 9, 6]]),
                       midpoint_owners=(("b", 1),) * 4)
    out = crossing_scene(snap, (0, 0, 1), drop_points=ring)  # no face given: the sides' middles still go
    assert [tuple(p) for p in out.midpoints] == [(5.0, 3, 6), (5.0, 9, 6)]  # the sides' middles go, not a diagonal's
