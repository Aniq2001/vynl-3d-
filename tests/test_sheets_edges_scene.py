"""Feature edges and scene gathering for drawing sheets."""
import numpy as np
from shapely.geometry import box

from postterra_sketchmapper.sheets import scene as scn
from postterra_sketchmapper.sheets.edges import DETAIL, OUTLINE, edge_classes, feature_edges
from postterra_sketchmapper.sheets.scene import default_cut_height, gather, register_geometry_source
from postterra_sketchmapper.project import Project
from sheets_fixtures import (add_model, box_mesh, design_box, design_courtyard, design_gable, design_l_shape,
                             design_two_buildings, design_wall_with_windows, design_with_door)


def _prism(n=24, r=1.0, h=2.0):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.vstack([np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros(n)]),
                   np.column_stack([r * np.cos(ang), r * np.sin(ang), np.full(n, h)]), [[0, 0, 0], [0, 0, h]]])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return V, np.array(F)


def _gable_prism():
    V = np.array([[0, 0, 0], [10, 0, 0], [10, 6, 0], [0, 6, 0], [0, 3, 2], [10, 3, 2]], float)
    F = np.array([[0, 3, 2], [0, 2, 1], [0, 1, 5], [0, 5, 4], [2, 3, 4], [2, 4, 5], [0, 4, 3], [1, 2, 5]])
    return V, F


def test_box_has_twelve_feature_edges():
    es = feature_edges(*box_mesh(0, 0, 0, 10, 6, 6))
    assert len(es) == 12 and not es.hard.any()


def test_coplanar_diagonals_are_soft():
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    es = feature_edges(V, np.array([[0, 1, 2], [0, 2, 3]]))
    assert len(es) == 4 and es.hard.all()


def test_duplicated_corners_are_welded():
    V, F = box_mesh(0, 0, 0, 10, 6, 6)
    V2, F2 = V[F].reshape(-1, 3), np.arange(36).reshape(12, 3)
    assert len(feature_edges(V2, F2)) == 12


def test_inconsistent_winding_still_finds_silhouettes():
    V, F = box_mesh(0, 0, 0, 10, 6, 6)
    F[::2] = F[::2, ::-1]
    es = feature_edges(V, F)
    assert len(es) == 12
    assert (edge_classes(es, (0.0, 1.0, 0.0)) == OUTLINE).all()


def test_ridge_is_detail_from_above_and_outline_from_the_side():
    for flip in (False, True):
        V, F = _gable_prism()
        if flip:
            F[1::2] = F[1::2, ::-1]
        es = feature_edges(V, F)
        top = edge_classes(es, (0.0, 0.0, -1.0))
        ridge = (np.abs(es.a[:, 2] - 2) < 1e-9) & (np.abs(es.b[:, 2] - 2) < 1e-9)
        assert ridge.sum() == 1 and top[ridge][0] == DETAIL
        assert (top[~ridge] == OUTLINE).all()
        assert edge_classes(es, (0.0, 1.0, 0.0))[ridge][0] == OUTLINE


def test_prism_facets_are_soft():
    assert len(feature_edges(*_prism())) == 48


def test_bad_triangles_are_dropped():
    V, F = box_mesh(0, 0, 0, 10, 6, 6)
    V = np.vstack([V, [[np.nan, 0, 0], [20, 0, 0], [21, 0, 0]]])
    F = np.vstack([F, [[8, 0, 1], [0, 0, 1], [0, 1, 9], [0, 9, 10]]])  # NaN, repeated corner, two zero-area
    assert len(feature_edges(V, F)) == 12


def test_whole_design_without_selection():
    prj = design_two_buildings()
    sc = gather(prj)
    assert len(sc.items) == 2 and {i.key[0] for i in sc.items} == {"b"}
    assert sc.tris().shape[1:] == (3, 3) and len(sc.edges()) > 0 and sc.bounds() is not None
    assert sc.items[0].footprint is not None


def test_selection_limits_items_and_ignores_deleted_ids():
    prj = design_two_buildings()
    bid = prj.buildings[1].id
    sc = gather(prj, {"buildings": [bid, 9999], "models": [77]})
    assert [i.key for i in sc.items] == [("b", bid)]


def test_map_photo_photo_ground_and_terrain_are_not_geometry():
    prj = design_box()
    V, F = box_mesh(0, 0, 0, 1, 1, 1)
    add_model(prj, "Map", V, F, source="map-photo:satellite")
    g = add_model(prj, "Ground", V, F)
    g.parts[0].name = "photo"
    t = add_model(prj, "Terrain", V, F, source="auto:terrain")
    s = add_model(prj, "Sandbox", V, F, source="sandbox:x")
    sc = gather(prj)
    assert [i.key[0] for i in sc.items] == ["b"]
    assert {i.key for i in sc.ground} == {("m", t.id), ("m", s.id)}


def test_hidden_layer_is_left_out():
    prj = design_box()
    V, F = box_mesh(0, 0, 0, 1, 1, 1)
    prj.add_layer("Hide")
    add_model(prj, "H", V, F, layer="Hide")
    assert len(gather(prj).items) == 2
    prj.set_layer_visible("Hide", False)
    assert len(gather(prj).items) == 1


def test_lowest_base_and_default_cut():
    """Decision 5: 1.2 m above the lowest floor of the included buildings and rooms; without any, of the models."""
    prj = design_box()
    prj.add_building(box(30, 0, 34, 4), 3.0, base_z=2.0)
    V, F = box_mesh(50, 0, 0.5, 51, 1, 2)
    add_model(prj, "M", V, F)
    sc = gather(prj, {"buildings": [prj.buildings[1].id], "models": [prj.models[0].id]})
    assert sc.lowest_base == 2.0 and abs(default_cut_height(sc) - 3.2) < 1e-9  # the building's floor, not the model
    sc = gather(prj, {"buildings": [], "models": [prj.models[0].id]})
    assert sc.lowest_base == 0.5 and abs(default_cut_height(sc) - 1.7) < 1e-9
    assert gather(design_box()).lowest_base == 0.0


def test_rooms_set_the_floor_and_trees_never_do():
    V, F = box_mesh(0, 0, 0.0, 4, 4, 3.0)  # a room level: slab bottom 0.0, its floor (base_z) the slab top 0.15

    def rooms(prj, items):
        return [scn.GeomItem(("x", "rooms:1,2"), "Rooms", V[F].copy(), feature_edges(V, F), 0.15)]

    off = register_geometry_source(rooms)
    try:
        prj = Project()
        add_model(prj, "Low model", *box_mesh(10, 0, -1.0, 11, 1, 1))
        assert gather(prj).lowest_base == 0.15
    finally:
        off()
    prj = design_box()
    t = add_model(prj, "Trees", *box_mesh(20, 0, -2.0, 21, 1, 5), source="auto:trees")
    sc = gather(prj)
    assert sc.lowest_base == 0.0 and [i.source for i in sc.items] == ["", "auto:trees"]
    assert scn.is_tree(sc.items[1]) and not scn.is_tree(sc.items[0])
    prj = Project()
    add_model(prj, "Shed", *box_mesh(0, 0, 0.3, 2, 2, 2))
    add_model(prj, "Trees", *box_mesh(20, 0, -2.0, 21, 1, 5), source="auto:trees")
    assert gather(prj).lowest_base == 0.3  # models without buildings: still not the trees
    prj = Project()
    add_model(prj, "Trees", *box_mesh(20, 0, -2.0, 21, 1, 5), source="auto:trees")
    assert gather(prj).lowest_base == -2.0 and t is not None  # trees alone: theirs


def test_a_broken_geometry_source_leaves_a_note_on_stderr(capsys):
    def bad(prj, items):
        raise RuntimeError("no rooms today")

    off = register_geometry_source(bad)
    try:
        assert len(gather(design_box()).items) == 1
    finally:
        off()
    err = capsys.readouterr().err
    assert "PostTerra sheets: " in err and "no rooms today" in err and len(err.strip().splitlines()) == 1


def test_buildings_draw_even_before_build_3d():
    prj = design_l_shape()
    prj.building_mesh = None
    assert len(gather(prj).tris()) > 0


def test_door_models_are_marked():
    sc = gather(design_with_door())
    doors = [i for i in sc.items if i.door]
    assert len(doors) == 1 and doors[0].door == {"design": "door_panel"}
    assert len(sc.tris(exclude_doors=True)) < len(sc.tris())


def test_registered_geometry_source_adds_items():
    prj = design_box()
    V, F = box_mesh(0, 0, 0, 1, 1, 1)

    def src(p, items):
        return [scn.GeomItem(("x", "thing"), "Thing", V[F], feature_edges(V, F), 0.0)]

    off = register_geometry_source(src)
    assert ("x", "thing") in [i.key for i in gather(prj).items]
    off()
    assert ("x", "thing") not in [i.key for i in gather(prj).items]


def test_typed_designs_build():
    assert len(gather(design_courtyard()).items) == 1
    assert len(gather(design_gable()).tris()) > 12
    sc = gather(design_wall_with_windows())
    assert len(sc.items) == 1 and len(sc.edges()) > 12


def test_cache_hit_returns_the_same_scene():
    prj = design_box()
    assert gather(prj) is gather(prj)


def test_model_appended_without_checkpoint_gives_a_new_scene():
    prj = design_box()
    first = gather(prj)
    rev = prj._rev
    add_model(prj, "M", *box_mesh(20, 0, 0, 21, 1, 1))
    assert prj._rev == rev
    second = gather(prj)
    assert second is not first and len(second.items) == len(first.items) + 1


def test_fresh_projects_with_equal_rev_never_share_a_scene():
    a = design_box()
    sa = gather(a)
    b = design_box()
    b.buildings.clear()
    b.building_mesh = None
    b._rev = a._rev
    assert gather(b) is not sa and len(gather(b).items) == 0
    assert gather(a) is sa


def test_scene_arrays_are_read_only():
    sc = gather(design_with_door())
    for it in sc.items:
        for arr in (it.tris, it.edges.a, it.edges.b, it.edges.c1, it.edges.c2, it.edges.hard):
            assert not arr.flags.writeable


def test_selection_keeps_terrain_in_ground():
    prj = design_two_buildings()
    t = add_model(prj, "Terrain", *box_mesh(-5, -5, -1, 40, 20, 0), source="auto:terrain")
    sc = gather(prj, {"buildings": [prj.buildings[0].id]})
    assert [i.key for i in sc.items] == [("b", prj.buildings[0].id)]
    assert [i.key for i in sc.ground] == [("m", t.id)]
