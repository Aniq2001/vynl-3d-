"""Level snap (pure geometry): a drag along a line snaps to the level of a pointed-at point, a parallel face nearby
pulls the dragged face flush (magnet), and a building slid sideways goes flush with a neighbour's wall."""
import math

import numpy as np
import pytest

from postterra_sketchmapper.level_snap import (
    accept_face_hit,
    crossing_scene,
    edge_crosses,
    is_parallel,
    level_along,
    with_level_note,
)
from postterra_sketchmapper.pinpoint3d import SceneSnap3D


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
