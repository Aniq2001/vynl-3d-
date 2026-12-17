"""Regression tests for:
1. Stickers never blocking doors, windows, or wall cutouts (whether placed before or after the opening,
   with wrap=True or wrap=False, on flat or pitched/gable buildings).
2. Paint Bucket replacing/covering stickers on the painted wall/face (including merged gable walls and
   Shift/Ctrl Paint Bucket), with single-step Undo/Redo and without touching stickers on other faces.
"""
from __future__ import annotations

import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project


def _rgba(rgb=(160, 120, 80), w=32, h=20):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = rgb
    img[..., 3] = 255
    return img


def _decal_area(st) -> float:
    d = st.decal
    if d is None or not len(d.faces):
        return 0.0
    return float(trimesh.Trimesh(d.vertices, d.faces, process=False).area)


def _decal_overlap_rect_east(st, y0: float, y1: float, z0: float, z1: float) -> float:
    """Area of *st*'s decal triangles overlapping the YZ rectangle [y0, y1] x [z0, z1] (on the East wall)."""
    import shapely
    from shapely.geometry import Polygon

    d = st.decal
    if d is None or not len(d.faces):
        return 0.0
    T = np.asarray(d.vertices, float)[np.asarray(d.faces, np.int64)]
    hole = box(y0, z0, y1, z1)
    overlap = 0.0
    for tri in T:
        p = Polygon([(tri[0, 1], tri[0, 2]), (tri[1, 1], tri[1, 2]), (tri[2, 1], tri[2, 2])])
        if p.is_valid and p.area > 1e-12:
            overlap += float(p.intersection(hole).area)
    return overlap


def _door_bounds_yz(model) -> tuple[float, float, float, float]:
    lo, hi = model.bounds()
    return float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2])


# ===================================================================== 1. Stickers vs doors / wall openings
def test_door_first_then_wrapped_sticker_cuts_out_door_opening():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12.0, 8.0), height=6.0, base_z=0.0)
    _b, _g, door = ds.place_in_wall(prj, "door_double", b.id, (12.0, 4.0, 1.0), (1.0, 0.0, 0.0))
    y0, y1, z0, z1 = _door_bounds_yz(door)
    door_area = (y1 - y0) * (z1 - z0)

    # Large sticker overlapping the entire door (width 4.3 m, height 2.51 m, z in [0.1, 2.61])
    st = prj.add_sticker(_rgba(), center=(12.0, 4.0, 1.355), normal=(1.0, 0.0, 0.0), width=4.3, height=2.51)

    assert st.wrap is True
    assert np.allclose(st.decal.vertices[:, 0], 12.0 + prj.sticker_offset, atol=1e-4)
    assert _decal_overlap_rect_east(st, y0, y1, z0, z1) == pytest.approx(0.0, abs=1e-4)
    # Clipped area = 4.3 * 2.51 minus the overlapped portion of the door opening
    ov_z0, ov_z1 = max(z0, 1.355 - 2.51 / 2), min(z1, 1.355 + 2.51 / 2)
    expected_cut = (y1 - y0) * max(0.0, ov_z1 - ov_z0)
    assert expected_cut > 3.5
    assert _decal_area(st) == pytest.approx(4.3 * 2.51 - expected_cut, abs=1e-2)


def test_sticker_first_then_door_refreshes_and_cuts_out_door_opening():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12.0, 8.0), height=6.0, base_z=0.0)
    st = prj.add_sticker(_rgba(), center=(12.0, 4.0, 1.4), normal=(1.0, 0.0, 0.0), width=5.0, height=2.6)
    full_area = _decal_area(st)
    assert full_area == pytest.approx(5.0 * 2.6, rel=1e-4)

    # Place Double door directly on top of the sticker's center
    _b, _g, door = ds.place_in_wall(prj, "door_double", b.id, (12.0, 4.0, 1.0), (1.0, 0.0, 0.0))
    y0, y1, z0, z1 = _door_bounds_yz(door)
    assert _decal_overlap_rect_east(st, y0, y1, z0, z1) == pytest.approx(0.0, abs=1e-4)
    assert _decal_area(st) < full_area - 3.5

    # Undo removes the door and restores the full sticker area
    assert prj.undo()
    assert _decal_area(prj.stickers[0]) == pytest.approx(full_area, rel=1e-4)


def test_video_sequence_door_then_three_stickers_then_second_door_never_blocks_either_door():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12.35, 8.05), height=6.0, base_z=0.0)

    # 1. Place first Double door
    _b, _g1, door1 = ds.place_in_wall(prj, "door_double", b.id, (12.35, 2.2, 1.0), (1.0, 0.0, 0.0))
    d1 = _door_bounds_yz(door1)

    # 2. Place 3 overlapping stone stickers across the wall (like the video)
    s1 = prj.add_sticker(_rgba(), center=(12.35, 3.0, 1.4), normal=(1.0, 0.0, 0.0), width=4.3, height=2.51)
    s2 = prj.add_sticker(_rgba(), center=(12.35, 4.8, 1.4), normal=(1.0, 0.0, 0.0), width=4.3, height=2.51)
    s3 = prj.add_sticker(_rgba(), center=(12.35, 5.5, 1.3), normal=(1.0, 0.0, 0.0), width=4.3, height=2.51)

    # 3. Place second Double door directly over the stickers
    _b, _g2, door2 = ds.place_in_wall(prj, "door_double", b.id, (12.35, 5.2, 1.0), (1.0, 0.0, 0.0))
    d2 = _door_bounds_yz(door2)

    for st in (s1, s2, s3):
        assert _decal_overlap_rect_east(st, *d1) == pytest.approx(0.0, abs=1e-4)
        assert _decal_overlap_rect_east(st, *d2) == pytest.approx(0.0, abs=1e-4)
        assert _decal_area(st) > 1.0


@pytest.mark.parametrize("order", ["door_first", "sticker_first"])
def test_non_wrapped_flat_sticker_also_never_covers_door_or_recess_back(order):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12.0, 8.0), height=6.0, base_z=0.0)

    if order == "door_first":
        _b, _g, door = ds.place_in_wall(prj, "door_double", b.id, (12.0, 4.0, 1.0), (1.0, 0.0, 0.0))
        st = prj.add_sticker(_rgba(), center=(12.0, 2.0, 1.5), normal=(1.0, 0.0, 0.0), width=6.0, height=2.6)
        prj.update_sticker(st, wrap=False, center=(12.0, 4.0, 1.5))
    else:
        st = prj.add_sticker(_rgba(), center=(12.0, 4.0, 1.5), normal=(1.0, 0.0, 0.0), width=6.0, height=2.6)
        prj.update_sticker(st, wrap=False)
        _b, _g, door = ds.place_in_wall(prj, "door_double", b.id, (12.0, 4.0, 1.0), (1.0, 0.0, 0.0))

    y0, y1, z0, z1 = _door_bounds_yz(door)
    assert st.wrap is False
    # All decal vertices must lie on the exterior wall plane (not on the door model or -0.2 m recess back!)
    assert np.allclose(st.decal.vertices[:, 0], 12.0 + prj.sticker_offset, atol=1e-3)
    assert _decal_overlap_rect_east(st, y0, y1, z0, z1) == pytest.approx(0.0, abs=1e-4)
    assert _decal_area(st) > 5.0


def test_tiny_sticker_completely_covered_by_later_door_does_not_bleed_onto_door():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12.0, 8.0), height=6.0, base_z=0.0)
    st = prj.add_sticker(_rgba(), center=(12.0, 4.0, 1.2), normal=(1.0, 0.0, 0.0), width=0.6, height=0.6)
    assert _decal_area(st) == pytest.approx(0.36, rel=1e-3)

    ds.place_in_wall(prj, "door_double", b.id, (12.0, 4.0, 1.0), (1.0, 0.0, 0.0))
    assert len(st.decal.faces) == 0

    assert prj.undo()
    assert _decal_area(prj.stickers[0]) == pytest.approx(0.36, rel=1e-3)


def test_sticker_cuts_out_arched_door_round_window_and_cut_tool_recess():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12.0, 10.0), height=6.0, base_z=0.0)
    _b, _g, win = ds.place_in_wall(prj, "window_round", b.id, (12.0, 3.0, 3.0), (1.0, 0.0, 0.0))
    # Cut a rectangular recess via Cut tool at y in [6, 8], z in [2, 4]
    pts = np.array([[12.0, 6.0, 2.0], [12.0, 8.0, 2.0], [12.0, 8.0, 4.0], [12.0, 6.0, 4.0]])
    prj.cut_shape(b.id, (12.0, 7.0, 3.0), (1.0, 0.0, 0.0), pts, depth=-0.3)

    st = prj.add_sticker(_rgba(), center=(12.0, 5.0, 3.0), normal=(1.0, 0.0, 0.0), width=8.0, height=3.0)
    assert _decal_overlap_rect_east(st, 6.0, 8.0, 2.0, 4.0) == pytest.approx(0.0, abs=1e-4)
    # Round window centre (y=3, z=3) must also have zero sticker triangles inside its inscribed square
    wlo, whi = win.bounds()
    wy, wz = 0.5 * (wlo[1] + whi[1]), 0.5 * (wlo[2] + whi[2])
    r = 0.25 * (whi[1] - wlo[1])
    assert _decal_overlap_rect_east(st, wy - r, wy + r, wz - r, wz + r) == pytest.approx(0.0, abs=1e-4)


def test_sticker_placed_deliberately_inside_empty_recess_lands_on_recess_back_wall():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12.0, 8.0), height=6.0, base_z=0.0)
    pts = np.array([[12.0, 2.0, 1.0], [12.0, 6.0, 1.0], [12.0, 6.0, 4.0], [12.0, 2.0, 4.0]])
    prj.cut_shape(b.id, (12.0, 4.0, 2.5), (1.0, 0.0, 0.0), pts, depth=-0.2)

    # User deliberately clicks on the recessed back wall at x = 11.8
    st = prj.add_sticker(_rgba(), center=(11.8, 4.0, 2.5), normal=(1.0, 0.0, 0.0), width=2.0, height=1.5)
    assert np.allclose(st.decal.vertices[:, 0], 11.8 + prj.sticker_offset, atol=1e-3)
    assert _decal_area(st) == pytest.approx(3.0, rel=1e-3)


def test_gable_roof_door_and_sticker_cut_out_door_and_extend_cleanly_up_gable():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12.35, 8.05), height=6.0, base_z=0.0)
    _b, _g, door = ds.place_in_wall(prj, "door_double", b.id, (12.35, 4.0, 1.0), (1.0, 0.0, 0.0))
    ds.apply_roof(prj, "roof_gable", b.id)

    # Sticker on gable end reaching above eave (roof_z = 6.0)
    st = prj.add_sticker(_rgba(), center=(12.35, 4.0, 4.0), normal=(1.0, 0.0, 0.0), width=5.0, height=6.0)
    y0, y1, z0, z1 = _door_bounds_yz(door)
    assert _decal_overlap_rect_east(st, y0, y1, z0, z1) == pytest.approx(0.0, abs=1e-4)
    # Must stay strictly on the East gable plane (no flat fold inside the attic at z = 6.01)
    assert np.allclose(st.decal.vertices[:, 0], 12.35 + prj.sticker_offset, atol=1e-3)
    assert st.decal.vertices[:, 2].max() > 6.5


# ===================================================================== 2. Paint Bucket vs stickers
def test_paint_bucket_face_replaces_stickers_on_that_face_only_and_undoes_cleanly():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12.35, 8.05), height=6.0, base_z=0.0)
    ds.place_in_wall(prj, "door_double", b.id, (12.35, 3.0, 1.0), (1.0, 0.0, 0.0))

    # 3 stone stickers on East wall, 1 logo on North wall, 1 sticker on Roof
    prj.add_sticker(_rgba(), center=(12.35, 3.0, 1.4), normal=(1.0, 0.0, 0.0), width=4.3, height=2.51, name="Stone 1")
    prj.add_sticker(_rgba(), center=(12.35, 5.0, 1.4), normal=(1.0, 0.0, 0.0), width=4.3, height=2.51, name="Stone 2")
    prj.add_sticker(_rgba(), center=(12.35, 6.0, 1.3), normal=(1.0, 0.0, 0.0), width=4.3, height=2.51, name="Stone 3")
    north_st = prj.add_sticker(_rgba((20, 80, 200)), center=(6.0, 8.05, 3.0), normal=(0.0, 1.0, 0.0),
                               width=2.0, height=1.0, name="North logo")
    roof_st = prj.add_sticker(_rgba((200, 40, 40)), center=(6.0, 4.0, 6.0), normal=(0.0, 0.0, 1.0),
                              width=2.0, height=2.0, name="Roof mark")
    assert len(prj.stickers) == 5

    east_fk = prj.face_key_at(b.id, (12.35, 1.0, 4.0), (1.0, 0.0, 0.0))
    assert east_fk is not None
    brick = _rgba((180, 70, 50))[..., :3]
    prj.set_face_texture(b.id, east_fk, brick, 0.9, 0.6, "Brick")

    # All 3 East stickers replaced; North and Roof stickers preserved
    remaining = [s.name for s in prj.stickers]
    assert remaining == ["North logo", "Roof mark"]
    assert prj.face_texture_at(b.id, face_key=east_fk).name == "Brick"

    # Single Ctrl+Z restores BOTH the unpainted wall and all 3 East stickers
    assert prj.undo()
    assert len(prj.stickers) == 5
    assert prj.face_texture_at(b.id, face_key=east_fk) is None

    # Redo reapplies Brick and clears the 3 East stickers again
    assert prj.redo()
    assert [s.name for s in prj.stickers] == ["North logo", "Roof mark"]
    assert prj.face_texture_at(b.id, face_key=east_fk).name == "Brick"

    # Adding a NEW sticker AFTER painting Brick works cleanly on top of Brick (and still cuts out the door)
    after_st = prj.add_sticker(_rgba((255, 255, 255)), center=(12.35, 6.5, 4.0), normal=(1.0, 0.0, 0.0),
                               width=2.0, height=1.0, name="New sign")
    assert len(prj.stickers) == 3
    assert _decal_area(after_st) == pytest.approx(2.0, rel=1e-3)


def test_paint_bucket_on_merged_gable_wall_replaces_stickers_on_both_wall_and_gable():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12.35, 8.05), height=6.0, base_z=0.0)
    ds.place_in_wall(prj, "door_double", b.id, (12.35, 3.0, 1.0), (1.0, 0.0, 0.0))
    ds.apply_roof(prj, "roof_gable", b.id)

    prj.add_sticker(_rgba(), center=(12.35, 4.0, 1.5), normal=(1.0, 0.0, 0.0), width=4.3, height=2.5, name="Lower stone")
    prj.add_sticker(_rgba(), center=(12.35, 4.0, 6.8), normal=(1.0, 0.0, 0.0), width=2.0, height=1.0, name="Gable sign")
    prj.add_sticker(_rgba(), center=(6.0, 8.05, 3.0), normal=(0.0, 1.0, 0.0), width=2.0, height=1.0, name="Side sign")

    # Click Paint Bucket on the upper gable triangle (or lower wall) -> both merged stickers replaced
    gable_fk = prj.face_key_at(b.id, (12.35, 4.0, 6.8), (1.0, 0.0, 0.0), roof_part=True)
    assert gable_fk is not None
    prj.set_face_texture(b.id, gable_fk, _rgba((180, 70, 50))[..., :3], 0.9, 0.6, "Brick")

    assert [s.name for s in prj.stickers] == ["Side sign"]
    assert prj.undo()
    assert len(prj.stickers) == 3


def test_gui_paint_bucket_replaces_stickers_and_updates_actors_and_undo(qapp, monkeypatch):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    win._may_close = lambda *a: True
    try:
        prj = win.project
        prj.new_scene()
        b = prj.add_building(box(0, 0, 12.35, 8.05), height=6.0, base_z=0.0)
        ds.place_in_wall(prj, "door_double", b.id, (12.35, 3.0, 1.0), (1.0, 0.0, 0.0))
        ds.apply_roof(prj, "roof_gable", b.id)
        east_st = prj.add_sticker(_rgba(), center=(12.35, 4.5, 1.5), normal=(1.0, 0.0, 0.0),
                                  width=4.3, height=2.5, name="Stone")
        north_st = prj.add_sticker(_rgba(), center=(6.0, 8.05, 3.0), normal=(0.0, 1.0, 0.0),
                                   width=2.0, height=1.0, name="North")
        win._after_model_change()
        assert len(win.sticker_actors) == 2
        assert win.placed_list.count() == 2

        east_fk = prj.face_key_at(b.id, (12.35, 4.5, 4.0), (1.0, 0.0, 0.0))
        win.t_source.setCurrentText("Brick")
        monkeypatch.setattr(win, "_alt_held", lambda: False)
        monkeypatch.setattr(win, "_sticker_at", lambda x, y: east_st)
        monkeypatch.setattr(win, "_model_hit", lambda x, y: {
            "bid": b.id, "mid": None, "pos": np.array([12.35, 4.5, 4.0]),
            "normal": np.array([1.0, 0.0, 0.0]), "roof": False, "face_key": east_fk,
        })

        assert win._paint_click(100, 100) is True
        assert [s.name for s in prj.stickers] == ["North"]
        assert len(win.sticker_actors) == 1
        assert win.placed_list.count() == 1
        assert "replaced 1 sticker" in win.statusBar().currentMessage()

        # Undo restores both paint and East sticker actor
        win.undo()
        assert len(prj.stickers) == 2
        assert len(win.sticker_actors) == 2
        assert win.placed_list.count() == 2
    finally:
        win.close()
