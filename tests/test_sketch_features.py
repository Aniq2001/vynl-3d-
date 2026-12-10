"""SketchUp-style helpers: axis inference, circles, text labels and scenes in the project."""
import math

import pytest
from shapely.geometry import box

from postterra_sketchmapper import cad
from postterra_sketchmapper.modeling import regular_polygon
from postterra_sketchmapper.project import Project


@pytest.mark.parametrize("point, expected, axis", [
    ((10.0, 0.3), (10.0, 0.0), "x"),      # 1.7 degrees off the red axis: put on it
    ((-8.0, -0.2), (-8.0, 0.0), "x"),
    ((0.2, 6.0), (0.0, 6.0), "y"),        # green axis
    ((5.0, 5.0), (5.0, 5.0), None),       # 45 degrees: free
    ((10.0, 1.0), (10.0, 1.0), None),     # 5.7 degrees: too far off
])
def test_axis_lock(point, expected, axis):
    xy, hit = cad.axis_lock((0, 0), point)
    assert hit == axis and xy == pytest.approx(expected)


def test_axis_lock_from_a_base_point():
    xy, hit = cad.axis_lock((100, 50), (110, 50.2))
    assert hit == "x" and xy == pytest.approx((110, 50))


def test_new_commands():
    for word, name in [("c", "circle"), ("tx", "text"), ("sec", "section"), ("scn", "scene"), ("sty", "style")]:
        assert cad.resolve_command(word).name == name


def test_regular_polygon_is_a_circle_of_the_right_size():
    p = regular_polygon((5, 5), 10, sides=24)
    assert len(p.exterior.coords) == 25 and p.exterior.is_ccw
    assert p.area == pytest.approx(0.5 * 24 * 100 * math.sin(2 * math.pi / 24))  # just inside pi r^2
    assert p.centroid.x == pytest.approx(5) and p.centroid.y == pytest.approx(5)
    with pytest.raises(ValueError):
        regular_polygon((0, 0), 0)


def test_text_labels_are_undoable_and_saved(tmp_path):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 6), height=8)
    i = prj.add_annotation("Main entrance", (5, 0, 1.5))  # on the front wall: it goes with the building
    assert prj.annotations[i] == {"text": "Main entrance", "point": [5.0, 0.0, 1.5], "owner": ["b", b.id]}
    prj.undo()
    assert prj.annotations == []
    prj.redo()
    prj.save(tmp_path / "t.ptsm")
    assert Project.open(tmp_path / "t.ptsm").annotations == [{"text": "Main entrance", "point": [5.0, 0.0, 1.5],
                                                             "owner": ["b", b.id]}]
    prj.remove_annotation(0)
    assert prj.annotations == []
    with pytest.raises(ValueError):
        prj.add_annotation("  ", (0, 0, 0))


def test_scenes_are_saved_with_their_cameras(tmp_path):
    prj = Project()
    prj.new_scene()
    cam = {"position": (40.0, -60.0, 45.0), "focal_point": (0, 0, 0), "up": (0, 0, 1), "parallel": False,
           "parallel_scale": 25.0, "view_angle": 30.0}
    assert prj.add_scene(cam)["name"] == "Scene 1"
    assert prj.add_scene(cam, "Street view")["name"] == "Street view"
    assert prj.add_scene(cam)["name"] == "Scene 3"
    prj.save(tmp_path / "s.ptsm")
    again = Project.open(tmp_path / "s.ptsm")
    assert [s["name"] for s in again.scenes] == ["Scene 1", "Street view", "Scene 3"]
    assert again.scenes[0]["camera"]["position"] == [40.0, -60.0, 45.0]
    again.new_scene()
    assert again.scenes == [] and again.annotations == []
