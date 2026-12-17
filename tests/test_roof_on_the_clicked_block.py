"""The Roof tool puts the roof on the block clicked, not on the building's main block (video of 17 December)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import gui, roof_blocks
from postterra_sketchmapper.project import Project, _solid_of, _with_solid
from postterra_sketchmapper.roofs import RoofSpec

UP, EAST = (0, 0, 1), (1, 0, 0)


def many_blocks(prj):
    """A main block 13.4 x 19.7, a lower wing pulled out of its east wall, and a tower pulled up from the wing."""
    b = prj.add_building(box(0, 0, 13.4, 19.7), 3.83)
    prj.push_pull_face(b.id, (13.4, 10, 2), EAST, 6.0)  # the wing is the whole wall pulled out ...
    ring = [(13.4, 0, 3.83), (19.4, 0, 3.83), (19.4, 19.7, 3.83), (13.4, 19.7, 3.83)]
    prj.cut_shape(b.id, (16, 10, 3.83), UP, ring, -1.5)  # ... and lowered
    ring = [(15, 2, 2.33), (18, 2, 2.33), (18, 17, 2.33), (15, 17, 2.33)]
    prj.cut_shape(b.id, (16, 10, 2.33), UP, ring, 3.0)  # the tower, its top at 5.33
    return prj.building(b.id)


def volume(prj):
    return sum(_solid_of(b).volume() for b in prj.buildings)


@pytest.fixture
def prj():
    return Project()


def test_the_blocks_are_found(prj):
    b = many_blocks(prj)
    assert sorted(round(t.z, 2) for t in roof_blocks.tops(b.solid)) == [2.33, 3.83, 5.33]
    assert roof_blocks.top_at(b.solid, (16, 10, 5.33), UP).z == pytest.approx(5.33)
    assert roof_blocks.top_at(b.solid, (18, 10, 4), EAST).z == pytest.approx(5.33)  # the tower's wall
    assert roof_blocks.top_at(b.solid, (0, 10, 1), (-1, 0, 0)).z == pytest.approx(3.83)


def test_the_first_roof_goes_on_the_block_clicked(prj):
    b = many_blocks(prj)
    nb = prj.put_roof_at(b.id, RoofSpec("gable"), (5, 5, 3.83), UP)  # (the tower is higher)
    assert nb.id == b.id and len(prj.buildings) == 1 and nb.roof.eave == pytest.approx(3.83)
    assert nb.roof.outline.bounds == pytest.approx((0, 0, 13.4, 19.7))


@pytest.mark.parametrize("spot", [((16, 10, 5.33), UP), ((18, 10, 4), EAST)])
def test_a_second_block_gets_its_own_roof(prj, spot):
    b = many_blocks(prj)
    prj.put_roof_at(b.id, RoofSpec("shed"), (5, 5, 3.83), UP)
    was, vol, steps = prj.building(b.id), volume(prj), len(prj._undo)
    nb = prj.put_roof_at(b.id, RoofSpec("pyramid"), *spot)
    main = prj.building(b.id)
    assert nb.id != b.id and len(prj.buildings) == 2 and len(prj._undo) == steps + 1
    assert main.roof.spec == was.roof.spec and np.allclose(main.roof.solid.vertices, was.roof.solid.vertices)
    assert nb.roof.spec.kind == "pyramid" and nb.roof.eave == pytest.approx(5.33)
    assert nb.polygon.bounds == pytest.approx((15, 2, 18, 17)) and nb.base_z == pytest.approx(2.33)
    assert volume(prj) == pytest.approx(vol, abs=1e-6)  # nothing lost, nothing twice
    assert all(_solid_of(x).is_closed() for x in prj.buildings)
    prj.set_roof(nb.id, RoofSpec("hip"))
    assert prj.building(b.id).roof.spec.kind == "shed"
    prj.undo(), prj.undo()
    assert len(prj.buildings) == 1 and prj.building(b.id).roof.spec.kind == "shed"


def test_the_low_block_under_a_tower_with_a_roof(prj):
    b = prj.add_building(box(0, 0, 20, 15), 4.0)
    prj.cut_shape(b.id, (10, 7, 4), UP, [(8, 5, 4), (12, 5, 4), (12, 10, 4), (8, 10, 4)], 5.0)
    prj.put_roof_at(b.id, RoofSpec("pyramid"), (10, 7, 9), UP)
    main = prj.put_roof_at(b.id, RoofSpec("hip"), (2, 2, 4), UP)
    tower = next(x for x in prj.buildings if x.id != b.id)
    assert main.id == b.id and main.roof.spec.kind == "hip" and main.roof.eave == pytest.approx(4)
    assert main.roof.outline.area == pytest.approx(300) and tower.roof.spec.kind == "pyramid"
    assert tower.polygon.bounds == pytest.approx((8, 5, 12, 10))


def test_a_locked_roof_stays_on_its_block_when_a_tower_goes_up_beside_it(prj):
    b = many_blocks(prj)
    prj.put_roof_at(b.id, RoofSpec("gable"), (5, 5, 3.83), UP)
    prj.set_roof_locked(b.id, True)
    prj.push_pull_face(b.id, (16, 10, 5.33), UP, 1.0)
    assert prj.building(b.id).roof.eave == pytest.approx(3.83)


def test_the_same_block_changes_its_type_as_before(prj):
    b = many_blocks(prj)
    prj.put_roof_at(b.id, RoofSpec("gable"), (5, 5, 3.83), UP)
    nb = prj.put_roof_at(b.id, RoofSpec("hip"), (0, 10, 1), (-1, 0, 0))
    assert nb.id == b.id and len(prj.buildings) == 1 and nb.roof.spec.kind == "hip"


def test_the_new_block_stays_in_the_group_and_saves(prj, tmp_path):
    b = many_blocks(prj)
    other = prj.add_building(box(40, 0, 45, 5), 3)
    g = prj.make_group([b.id, other.id], [])
    prj.put_roof_at(b.id, RoofSpec("shed"), (5, 5, 3.83), UP)
    nb = prj.put_roof_at(b.id, RoofSpec("hip"), (16, 10, 5.33), UP)
    gid = getattr(g, "id", g)
    assert nb.id in prj.group_items(gid)[0]
    prj.save(tmp_path / "a.ptsketch")
    again = Project.open(tmp_path / "a.ptsketch")
    assert {x.roof.spec.kind for x in again.buildings if x.roof} == {"shed", "hip"}


def test_clicks_with_the_roof_tool(qapp):
    w = gui.MainWindow()
    w._may_close = lambda *a: True
    w.synchronous = True
    b = many_blocks(w.project)
    w._after_model_change(select=[])
    w.set_mode("roof")
    spot = {"bid": b.id, "mid": None, "pos": np.array([5.0, 5.0, 3.83]), "normal": np.array(UP, float), "roof": False}
    w._model_hit = lambda x, y: dict(spot)
    w.choose_roof_kind("shed")
    assert w._roof_click(1, 1) and w.roof_editing == b.id
    w.choose_roof_kind("pyramid")
    spot["pos"] = np.array([16.0, 10.0, 5.33])
    assert w._roof_click(1, 1)
    new = w.roof_editing
    assert new != b.id and w._selected_building_ids() == [new]
    assert w.project.building(b.id).roof.spec.kind == "shed" and w.project.building(new).roof.spec.kind == "pyramid"
    assert "this block" in w.statusBar().currentMessage()
    w.close()


@pytest.mark.parametrize("angle", [0.0, 21.37, 63.0])
def test_windows_stay_on_both_blocks_of_a_turned_building(prj, angle):
    a = np.radians(angle)
    R = np.array([[np.cos(a), -np.sin(a), 0, 412.37], [np.sin(a), np.cos(a), 0, -87.11], [0, 0, 1, 0.4], [0, 0, 0, 1]])
    b = many_blocks(prj)
    prj.cut_shape(b.id, (5, 0, 2), (0, -1, 0), [(3, 0, 1), (7, 0, 1), (7, 0, 3), (3, 0, 3)], -0.3)  # main block
    prj.cut_shape(b.id, (18, 9, 4), EAST, [(18, 8, 3), (18, 10, 3), (18, 10, 4.5), (18, 8, 4.5)], -0.3)  # tower
    prj.buildings = [_with_solid(prj.building(b.id), _solid_of(prj.building(b.id)).transformed(R))]
    prj._rebuild()

    def at(p, n):
        return R[:3, :3] @ np.array(p, float) + R[:3, 3], R[:3, :3] @ np.array(n, float)

    prj.put_roof_at(b.id, RoofSpec("shed"), *at((5, 5, 3.83), UP))
    vol = volume(prj)
    nb = prj.put_roof_at(b.id, RoofSpec("hip"), *at((18, 5, 4), EAST))
    assert len(prj.buildings) == 2 and volume(prj) == pytest.approx(vol, abs=1e-5)
    assert all(_solid_of(x).is_closed() for x in prj.buildings)
    def windows(x):
        return [z for z in x.solid.zones or () if abs(z.normal[2]) < 0.5]

    assert len(windows(nb)) == 1 and len(windows(prj.building(b.id))) == 1  # each block has its own window
    assert nb.polygon.area == pytest.approx(45, abs=1e-4)
    back = prj.put_roof_at(b.id, RoofSpec("hip"), *at((19, 1, 2.33), UP))  # the wing under the tower
    assert back.roof.eave == pytest.approx(2.73) and len(prj.buildings) == 3
    assert volume(prj) == pytest.approx(vol, abs=1e-5)
