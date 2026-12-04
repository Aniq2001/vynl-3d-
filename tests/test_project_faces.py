"""SketchUp-style face editing on the project's buildings: undo, save, move, mirror, exports."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import FaceError

UP = (0, 0, 1)


def _closed(s):
    return s.is_closed()


def _volume(s):
    return s.volume()


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    p.add_building(box(0, 0, 10, 6), 4.0, base_z=0.0)
    return p


def gable(prj):
    prj.split_face(1, (5, 3, 4), UP, (0, 3, 4), (10, 3, 4))
    return prj.move_edge(1, (0, 3, 4), (10, 3, 4), (0, 0, 2))


def test_pulling_a_roof_rectangle_up_makes_a_tower_and_undo_brings_the_block_back(prj):
    prj.draw_on_face(1, (5, 3, 4), UP, [(2, 2, 4), (5, 2, 4), (5, 4, 4), (2, 4, 4)])
    b = prj.push_pull_face(1, (3.5, 3, 4), UP, 3.0)
    assert b.solid is not None and _closed(b.solid) and (b.roof_z, b.top_z) == (4.0, 7.0)
    assert b.polygon.area == pytest.approx(60.0)
    assert prj.building_mesh.vertices[:, 2].max() == pytest.approx(7.0)
    prj.undo()
    prj.undo()
    assert prj.building(1).solid is None and prj.building(1).roof_z == 4.0


def test_a_gable_roof_is_saved_moved_turned_and_mirrored_with_its_faces(prj, tmp_path):
    b = gable(prj)
    assert (b.roof_z, b.top_z) == (4.0, 6.0) and _volume(b.solid) == pytest.approx(300.0)
    prj.save(tmp_path / "g.ptsm")
    back = Project.open(tmp_path / "g.ptsm").building(1)
    assert back.solid is not None and _volume(back.solid) == pytest.approx(300.0)
    prj.move_buildings([1], 5.0, 1.0)
    assert prj.building(1).solid.bounds[0] == pytest.approx([5.0, 1.0, 0.0])
    prj.rotate_buildings([1], 90.0, origin=(0.0, 0.0))
    s = prj.building(1).solid
    assert _closed(s) and _volume(s) == pytest.approx(300.0) and prj.building(1).polygon.area == pytest.approx(60)
    new_b, _ = prj.mirror_items([1], [], (0, -100), (0, 100))
    m = prj.building(new_b[0]).solid
    assert _closed(m) and _volume(m) == pytest.approx(300.0)


def test_height_stretches_a_shaped_roof_and_walls_still_push_out(prj):
    gable(prj)
    prj.set_building_height(1, 8.0)
    b = prj.building(1)
    assert (b.roof_z, b.top_z) == pytest.approx((8.0, 12.0))
    prj.push_pull_wall(1, 0, 0, 2.0)  # the first footprint edge
    b = prj.building(1)
    assert _closed(b.solid) and b.polygon.area == pytest.approx(80.0)


def test_shaped_buildings_export_and_draw_their_real_outlines(prj, tmp_path):
    from postterra_sketchmapper.export import outline_3d_lines

    gable(prj)
    lines = outline_3d_lines(prj.building(1))
    assert max(p[2] for ring in lines["roof"] for p in ring) == pytest.approx(6.0)
    assert len(lines["roof"]) == 2 and len(lines["base"]) == 1
    prj.export_3d(tmp_path / "g.obj")
    prj.export_outlines(tmp_path / "g.dxf", three_d=True)
    assert (tmp_path / "g.obj").stat().st_size > 0 and (tmp_path / "g.dxf").stat().st_size > 0


def test_impossible_face_edits_change_nothing(prj):
    with pytest.raises(FaceError):
        prj.push_pull_face(1, (5, 3, 4), UP, -9.0)
    with pytest.raises(FaceError):
        prj.split_face(1, (5, 3, 4), UP, (3, 3, 4), (6, 3, 4))
    assert prj.building(1).solid is None and not prj.can_redo
    gable(prj)
    with pytest.raises(ValueError, match="Offset tool"):
        prj.offset_buildings([1], 1.0)
    prj.make_block(1)
    assert prj.building(1).solid is None and prj.building(1).polygon.area == pytest.approx(60.0)
