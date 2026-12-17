"""Merged flush wall + roof-wall paint/texture sync (Part A) and automatic sitting-flush roof follow on
merged-wall Push/Pull (Part B)."""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec


def _img(rgb, size=16):
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[:, :] = rgb
    return arr


def _house(kind="gable", **spec_kw):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0)
    if kind is not None:
        prj.set_roof(b.id, RoofSpec(kind=kind, **spec_kw))
    return prj, prj.building(b.id)


def _wall_key_on(prj: Project, bid: int, pos, normal, roof_part: bool = False) -> str:
    fk = prj.face_key_at(bid, pos, normal, roof_part=roof_part)
    assert fk is not None
    return fk


def _north_slope_hit(b):
    rs = b.roof.solid
    norms = rs.normals()
    fi = next(i for i in range(len(rs.faces)) if norms[i][1] > 0.2 and norms[i][2] > 0.5)
    pts = rs.vertices[rs.faces[fi][0]]
    return pts.mean(axis=0), norms[fi], f"roof_solid:{fi}"


def _move_roof_alone(prj: Project, bid: int, dx: float, dy: float, dz: float):
    prj.move_items([bid], [], dx, dy, dz, base=prj.roof_pose(bid))


# =========================================================================== Part A: Merged Paint & Texture Sync
def test_paint_lower_wall_paints_flush_gable_triangle_with_same_texture_in_one_undo_step():
    prj, b = _house("gable")
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    gable_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 6.8), (1, 0, 0), roof_part=True)
    other_fk = _wall_key_on(prj, b.id, (0.0, 3.0, 3.0), (-1, 0, 0), roof_part=False)
    _sp, _sn, slope_fk = _north_slope_hit(b)

    assert set(prj.merged_face_keys(b.id, low_fk)) == {low_fk, gable_fk}
    steps = len(prj._undo)
    brick = _img((190, 80, 60))
    tex = prj.set_face_texture(b.id, low_fk, brick, 2.0, 2.0, "Brick")
    assert len(prj._undo) == steps + 1

    # Exact same SurfaceTexture instance on both halves, so _mesh_objects batches them seamlessly
    t_low = prj.face_texture_at(b.id, face_key=low_fk)
    t_gable = prj.face_texture_at(b.id, face_key=gable_fk)
    assert t_low is tex and t_gable is tex
    assert prj.face_texture_at(b.id, face_key=other_fk) is None
    assert prj.face_texture_at(b.id, face_key=slope_fk) is None

    # One seamless batch in model_objects() containing both face keys
    objs = prj.model_objects()
    brick_objs = [o for o in objs if o.name == "walls_Brick"]
    assert len(brick_objs) == 1
    assert {low_fk, gable_fk}.issubset(set(brick_objs[0].face_keys))

    # Single Undo removes both halves cleanly
    prj.undo()
    assert prj.face_texture_at(b.id, face_key=low_fk) is None
    assert prj.face_texture_at(b.id, face_key=gable_fk) is None
    prj.redo()
    assert prj.face_texture_at(b.id, face_key=low_fk).name == "Brick"
    assert prj.face_texture_at(b.id, face_key=gable_fk).name == "Brick"


def test_paint_upper_gable_triangle_paints_lower_wall_with_same_texture():
    prj, b = _house("gable")
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    gable_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 6.8), (1, 0, 0), roof_part=True)

    stone = _img((140, 145, 150))
    tex = prj.set_face_texture(b.id, gable_fk, stone, 1.5, 1.5, "Stone")
    assert prj.face_texture_at(b.id, face_key=low_fk) is tex
    assert prj.face_texture_at(b.id, face_key=gable_fk) is tex

    # Clearing either half clears both in 1 undo step
    steps = len(prj._undo)
    prj.clear_face_texture(b.id, face_key=low_fk)
    assert len(prj._undo) == steps + 1
    assert prj.face_texture_at(b.id, face_key=low_fk) is None
    assert prj.face_texture_at(b.id, face_key=gable_fk) is None


def test_include_merged_false_paints_and_clears_only_one_half():
    prj, b = _house("gable")
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    gable_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 6.8), (1, 0, 0), roof_part=True)

    prj.set_face_texture(b.id, low_fk, _img((200, 100, 50)), 1.0, 1.0, "Brick", include_merged=False)
    assert prj.face_texture_at(b.id, face_key=low_fk).name == "Brick"
    assert prj.face_texture_at(b.id, face_key=gable_fk) is None


@pytest.mark.parametrize("kind,spec_kw,expected_pairs", [
    ("gable", {}, 2),
    ("shed", {}, 3),
    ("gambrel", {}, 2),
    ("sawtooth", {}, 3),
    ("flat", {"overhang": 0.0, "parapet": 0.8}, 4),
    ("hip", {}, 0),
    ("dutch_gable", {}, 0),
    ("flat", {"overhang": 0.4}, 0),
])
def test_merged_seam_pairs_across_roof_types(kind, spec_kw, expected_pairs):
    prj, b = _house(kind, **spec_kw)
    pairs = prj._merged_seam_pairs(b)
    assert len(pairs) == expected_pairs
    for w_fk, r_fk in pairs:
        assert prj.merged_face_keys(b.id, w_fk) == [w_fk, r_fk]
        assert prj.merged_face_keys(b.id, r_fk) == [r_fk, w_fk]


def test_paint_before_set_roof_and_change_roof_inherits_flush_wall_texture():
    prj, b = _house(kind=None)
    east_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0))
    north_fk = _wall_key_on(prj, b.id, (5.0, 6.0, 3.0), (0, 1, 0))
    prj.set_face_texture(b.id, east_fk, _img((180, 70, 50)), 2.0, 2.0, "Brick")
    prj.set_face_texture(b.id, north_fk, _img((70, 110, 180)), 2.0, 2.0, "Plaster")

    # Add gable roof: east flush gable inherits Brick
    prj.set_roof(b.id, RoofSpec(kind="gable"))
    gable_e = _wall_key_on(prj, b.id, (10.0, 3.0, 6.8), (1, 0, 0), roof_part=True)
    assert prj.face_texture_at(b.id, face_key=gable_e) is prj.face_texture_at(b.id, face_key=east_fk)
    assert prj.face_texture_at(b.id, face_key=gable_e).name == "Brick"

    # Switch to shed roof: both east and north flush roof walls inherit their lower wall's texture
    prj.set_roof(b.id, RoofSpec(kind="shed"))
    b_shed = prj.building(b.id)
    pairs = dict(prj._merged_seam_pairs(b_shed))
    assert prj.face_texture_at(b.id, face_key=pairs[east_fk]).name == "Brick"
    assert prj.face_texture_at(b.id, face_key=pairs[north_fk]).name == "Plaster"


def test_vertical_split_line_on_wall_or_gable_prevents_merging():
    # Split lower wall vertically up to eaves: 2 wall faces meet 1 gable face -> NOT merged
    prj, b = _house("gable")
    prj.split_face(b.id, (10.0, 3.0, 3.0), (1, 0, 0), (10.0, 3.0, 0.0), (10.0, 3.0, 6.0))
    low_a = _wall_key_on(prj, b.id, (10.0, 1.5, 3.0), (1, 0, 0), roof_part=False)
    low_b = _wall_key_on(prj, b.id, (10.0, 4.5, 3.0), (1, 0, 0), roof_part=False)
    gable_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 6.8), (1, 0, 0), roof_part=True)
    assert low_a != low_b
    assert prj.merged_face_keys(b.id, low_a) == [low_a]
    assert prj.merged_face_keys(b.id, low_b) == [low_b]
    assert prj.merged_face_keys(b.id, gable_fk) == [gable_fk]
    prj.set_face_texture(b.id, low_a, _img((210, 60, 60)), 1.0, 1.0, "Red")
    assert prj.face_texture_at(b.id, face_key=gable_fk) is None
    assert prj.face_texture_at(b.id, face_key=low_b) is None

    # Split gable triangle vertically down to eaves: 1 wall face meets 2 gable faces -> NOT merged
    prj2, b2 = _house("gable")
    apex_z = float(b2.roof.solid.vertices[:, 2].max())
    # Pick exact gable peak at x=10, y=3
    v = b2.roof.solid.vertices
    peak = v[(np.abs(v[:, 0] - 10.0) < 1e-3) & (np.abs(v[:, 1] - 3.0) < 1e-3) & (v[:, 2] > 6.5)][0]
    prj2.split_face(b2.id, (10.0, 3.0, 6.8), (1, 0, 0), tuple(peak), (10.0, 3.0, 6.0))
    low2 = _wall_key_on(prj2, b2.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    g_a = _wall_key_on(prj2, b2.id, (10.0, 2.0, 6.4), (1, 0, 0), roof_part=True)
    g_b = _wall_key_on(prj2, b2.id, (10.0, 4.0, 6.4), (1, 0, 0), roof_part=True)
    assert g_a != g_b
    assert prj2.merged_face_keys(b2.id, low2) == [low2]
    assert prj2.merged_face_keys(b2.id, g_a) == [g_a]
    assert prj2.merged_face_keys(b2.id, g_b) == [g_b]


def test_interior_window_recess_keeps_wall_and_gable_merged():
    prj, b = _house("gable")
    # Draw and push an interior window recess (not touching z=6 eave)
    win_outline = [(10.0, 2.0, 2.0), (10.0, 4.0, 2.0), (10.0, 4.0, 4.0), (10.0, 2.0, 4.0)]
    prj.cut_shape(b.id, (10.0, 3.0, 3.0), (1, 0, 0), win_outline, -0.3)
    low_fk = _wall_key_on(prj, b.id, (10.0, 1.0, 3.0), (1, 0, 0), roof_part=False)
    gable_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 6.8), (1, 0, 0), roof_part=True)
    assert set(prj.merged_face_keys(b.id, low_fk)) == {low_fk, gable_fk}
    tex = prj.set_face_texture(b.id, low_fk, _img((180, 90, 70)), 1.0, 1.0, "Brick")
    assert prj.face_texture_at(b.id, face_key=gable_fk) is tex


@pytest.mark.parametrize("delta", [(2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.5)])
def test_detached_free_roof_is_not_merged(delta):
    prj, b = _house("gable")
    _move_roof_alone(prj, b.id, *delta)
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    gable_pos = (10.0 + delta[0], 3.0 + delta[1], 6.8 + delta[2])
    gable_fk = _wall_key_on(prj, b.id, gable_pos, (1, 0, 0), roof_part=True)
    assert prj.merged_face_keys(b.id, low_fk) == [low_fk]
    assert prj.merged_face_keys(b.id, gable_fk) == [gable_fk]


def test_texture_position_4pin_stays_in_sync_across_merged_wall_and_gable():
    from postterra_sketchmapper.ui.texture_position import TexturePositionTools

    class DummyWin(TexturePositionTools):
        def __init__(self, project):
            self.project = project
            self._init_texture_position()

    prj, b = _house("gable")
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    gable_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 6.8), (1, 0, 0), roof_part=True)
    orig_tex = prj.set_face_texture(b.id, low_fk, _img((190, 90, 60)), 2.0, 2.0, "Brick")

    win = DummyWin(prj)
    hit = {"bid": b.id, "surface": "walls", "pos": np.array([10.0, 3.0, 3.0]),
           "normal": np.array([1.0, 0.0, 0.0]), "face_key": low_fk}
    assert win.begin_texture_position(hit)
    p0 = win._texpos_state["pin_state"].pins_2d[0]
    assert win.drag_texture_pin(0, (p0[0] + 0.5, p0[1] + 0.25))

    # Live preview updates both merged keys to the same new SurfaceTexture
    prev_low = prj.face_texture_at(b.id, face_key=low_fk)
    prev_gable = prj.face_texture_at(b.id, face_key=gable_fk)
    assert prev_low is prev_gable and prev_low is not orig_tex

    # Cancel restores both cleanly without adding an undo step
    steps = len(prj._undo)
    assert win.cancel_texture_position()
    assert len(prj._undo) == steps
    assert prj.face_texture_at(b.id, face_key=low_fk) is orig_tex
    assert prj.face_texture_at(b.id, face_key=gable_fk) is orig_tex

    # Commit applies to both in 1 single undo step
    assert win.begin_texture_position(hit)
    p0 = win._texpos_state["pin_state"].pins_2d[0]
    assert win.drag_texture_pin(0, (p0[0] + 0.5, p0[1] + 0.25))
    assert win.finish_texture_position()
    assert len(prj._undo) == steps + 1
    fin_low = prj.face_texture_at(b.id, face_key=low_fk)
    fin_gable = prj.face_texture_at(b.id, face_key=gable_fk)
    assert fin_low is fin_gable and fin_low is not orig_tex

    prj.undo()
    assert prj.face_texture_at(b.id, face_key=low_fk) is orig_tex
    assert prj.face_texture_at(b.id, face_key=gable_fk) is orig_tex


def test_texture_position_4pin_from_upper_flush_gable_hit_uses_vertical_wall_plane():
    from postterra_sketchmapper.ui.texture_position import TexturePositionTools

    class DummyWin(TexturePositionTools):
        def __init__(self, project):
            self.project = project
            self._init_texture_position()

    prj, b = _house("gable")
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    gable_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 6.8), (1, 0, 0), roof_part=True)
    orig_tex = prj.set_face_texture(b.id, gable_fk, _img((190, 90, 60)), 2.0, 2.0, "Brick")

    win = DummyWin(prj)
    # Right-click hit directly on the upper flush gable triangle (roof=True, no explicit surface)
    hit = {"bid": b.id, "pos": np.array([10.0, 3.0, 6.8]), "normal": np.array([1.0, 0.0, 0.0]),
           "roof": True, "face_key": gable_fk}
    assert win.begin_texture_position(hit)
    st = win._texpos_state
    assert st["surface"] == "walls"
    assert st["plane_mode"] == "ortho"
    assert abs(float(st["normal"][2])) < 1e-6
    assert abs(float(st["normal"][0])) > 0.99
    assert set(st["merged_keys"]) == {gable_fk, low_fk}

    p0 = st["pin_state"].pins_2d[0]
    assert win.drag_texture_pin(0, (p0[0] + 0.4, p0[1] + 0.2))
    assert win.finish_texture_position()
    fin_low = prj.face_texture_at(b.id, face_key=low_fk)
    fin_gable = prj.face_texture_at(b.id, face_key=gable_fk)
    assert fin_low is fin_gable and fin_low is not orig_tex


def test_shrinking_gable_past_square_does_not_bleed_wall_texture_onto_roof_fascia():
    prj, b = _house("gable")
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    prj.set_face_texture(b.id, low_fk, _img((190, 80, 60)), 2.0, 2.0, "Brick")

    # Shrink X span from 10 m to 4 m (< Y span 6 m), flipping the gable ridge 90 degrees
    prj.push_pull_face(b.id, (10.0, 3.0, 3.0), (1, 0, 0), -6.0)
    nb = prj.building(b.id)
    for fk, kind in prj.building_face_keys(nb.id):
        if kind == "roof":
            assert prj.face_texture_at(nb.id, face_key=fk) is None


# =========================================================================== Part B: Auto Roof Follow on Push/Pull
def test_push_pull_lower_gable_wall_follows_roof_and_preserves_face_textures():
    prj, b = _house("gable", locked=True)
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    _sp, _sn, slope_fk = _north_slope_hit(b)
    prj.set_face_texture(b.id, low_fk, _img((190, 80, 60)), 2.0, 2.0, "Brick")
    prj.set_face_texture(b.id, slope_fk, _img((60, 70, 90)), 2.0, 2.0, "Slate")

    steps = len(prj._undo)
    prj.push_pull_face(b.id, (10.0, 3.0, 3.0), (1, 0, 0), 2.0)
    assert len(prj._undo) == steps + 1
    nb = prj.building(b.id)
    assert nb.polygon.bounds[2] == pytest.approx(12.0, abs=1e-6)
    assert float(nb.roof.solid.vertices[:, 0].max()) == pytest.approx(12.4, abs=1e-6)
    assert nb.roof.spec.locked is True

    # Textures on lower wall, flush gable triangle, AND roof slope all survived!
    new_low = _wall_key_on(prj, b.id, (12.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    new_gable = _wall_key_on(prj, b.id, (12.0, 3.0, 6.8), (1, 0, 0), roof_part=True)
    _sp2, _sn2, new_slope = _north_slope_hit(nb)
    assert prj.face_texture_at(b.id, face_key=new_low).name == "Brick"
    assert prj.face_texture_at(b.id, face_key=new_gable).name == "Brick"
    assert prj.face_texture_at(b.id, face_key=new_slope).name == "Slate"


def test_push_pull_upper_flush_gable_triangle_moves_wall_and_roof_together():
    prj, b = _house("gable", locked=True)
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    prj.set_face_texture(b.id, low_fk, _img((190, 80, 60)), 2.0, 2.0, "Brick")

    prj.push_pull_face(b.id, (10.0, 3.0, 6.8), (1, 0, 0), 2.0)
    nb = prj.building(b.id)
    assert nb.polygon.bounds[2] == pytest.approx(12.0, abs=1e-6)
    assert float(nb.roof.solid.vertices[:, 0].max()) == pytest.approx(12.4, abs=1e-6)
    assert nb.roof.spec.locked is True

    new_low = _wall_key_on(prj, b.id, (12.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    new_gable = _wall_key_on(prj, b.id, (12.0, 3.0, 6.8), (1, 0, 0), roof_part=True)
    assert prj.face_texture_at(b.id, face_key=new_low).name == "Brick"
    assert prj.face_texture_at(b.id, face_key=new_gable).name == "Brick"


def test_push_pull_lower_side_wall_widens_sitting_flush_roof_and_keeps_textures():
    prj, b = _house("gable", locked=True)
    east_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    _sp, _sn, slope_fk = _north_slope_hit(b)
    prj.set_face_texture(b.id, east_fk, _img((190, 80, 60)), 2.0, 2.0, "Brick")
    prj.set_face_texture(b.id, slope_fk, _img((60, 70, 90)), 2.0, 2.0, "Slate")

    prj.push_pull_face(b.id, (5.0, 6.0, 3.0), (0, 1, 0), 2.0)
    nb = prj.building(b.id)
    assert nb.polygon.bounds[3] == pytest.approx(8.0, abs=1e-6)
    assert float(nb.roof.solid.vertices[:, 1].max()) == pytest.approx(8.4, abs=1e-6)
    assert nb.roof.spec.locked is True

    new_east = _wall_key_on(prj, b.id, (10.0, 4.0, 3.0), (1, 0, 0), roof_part=False)
    new_gable = _wall_key_on(prj, b.id, (10.0, 4.0, 6.8), (1, 0, 0), roof_part=True)
    assert prj.face_texture_at(b.id, face_key=new_east).name == "Brick"
    assert prj.face_texture_at(b.id, face_key=new_gable).name == "Brick"
    _sp2, _sn2, new_slope = _north_slope_hit(nb)
    assert prj.face_texture_at(b.id, face_key=new_slope).name == "Slate"


def test_roof_slope_and_barge_board_remain_free_without_moving_walls():
    prj, b = _house("gable")
    walls_before = b.polygon.bounds
    rise_before = b.roof.spec.rise

    # Slope raises ridge alone
    sp, sn, _sfk = _north_slope_hit(b)
    prj.push_pull_face(b.id, sp, sn, 1.0)
    nb = prj.building(b.id)
    assert nb.polygon.bounds == pytest.approx(walls_before)
    assert nb.roof.spec.rise == pytest.approx(rise_before + 1.0, abs=1e-6)

    # Barge board (x=10.4 overhang) lengthens roof alone
    rs = nb.roof.solid
    rnorms = rs.normals()
    barge_f = max(
        (i for i in range(len(rs.faces)) if rnorms[i][0] > 0.99),
        key=lambda i: float(rs.vertices[rs.faces[i][0], 0].mean()),
    )
    poly, o, u, v = rs.polygon2d(barge_f)
    q = poly.representative_point()
    barge_pt = o + q.x * u + q.y * v
    prj.push_pull_face(b.id, barge_pt, (1, 0, 0), 1.5)
    nb2 = prj.building(b.id)
    assert nb2.polygon.bounds == pytest.approx(walls_before)
    assert float(nb2.roof.solid.vertices[:, 0].max()) == pytest.approx(11.9, abs=1e-6)


def test_detached_free_roof_stays_put_on_lower_wall_push_pull():
    prj, b = _house("gable")
    _move_roof_alone(prj, b.id, 0.0, 0.0, 1.0)
    roof_before = prj.building(b.id).roof.solid.vertices.copy()

    prj.push_pull_face(b.id, (10.0, 3.0, 3.0), (1, 0, 0), 2.0)
    nb = prj.building(b.id)
    assert nb.polygon.bounds[2] == pytest.approx(12.0, abs=1e-6)
    assert np.allclose(nb.roof.solid.vertices, roof_before)


def test_handmade_sitting_flush_roof_pushes_flush_gable_with_wall():
    prj, b = _house("gable")
    # Convert roof to hand-made (not parametric) while keeping it sitting flush on walls
    b_cur = prj.building(b.id)
    hm_roof = b_cur.roof.with_solid(b_cur.roof.solid)
    assert hm_roof.parametric is False and hm_roof.spec.locked is False
    prj.buildings = [prj.building(b.id).__class__(**{**b_cur.__dict__, "roof": hm_roof})]
    prj._rebuild()

    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    prj.set_face_texture(b.id, low_fk, _img((190, 80, 60)), 2.0, 2.0, "Brick")

    # Push lower wall -> both wall and flush hand-made gable face move to x=12
    prj.push_pull_face(b.id, (10.0, 3.0, 3.0), (1, 0, 0), 2.0)
    nb = prj.building(b.id)
    assert nb.polygon.bounds[2] == pytest.approx(12.0, abs=1e-6)
    assert float(nb.roof.solid.vertices[:, 0].max()) >= 12.0 - 1e-6
    assert nb.roof.spec.locked is False
    assert prj.face_texture_at(b.id, face_key=_wall_key_on(prj, b.id, (12.0, 3.0, 3.0), (1, 0, 0))).name == "Brick"
    assert prj.face_texture_at(b.id, face_key=_wall_key_on(prj, b.id, (12.0, 3.0, 6.8), (1, 0, 0), roof_part=True)).name == "Brick"


def test_live_drag_preview_matches_commit_and_keeps_textures():
    prj, b = _house("gable")
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    prj.set_face_texture(b.id, low_fk, _img((190, 80, 60)), 2.0, 2.0, "Brick")
    base = prj.building_pose([b.id])

    # 1. Gable wall live preview matches commit bounds AND preserves Brick texture in preview_objects
    v, f, k, s = prj.face_push_preview(b.id, (10.0, 3.0, 3.0), (1, 0, 0), 2.0, base=base)
    pobjs = prj.preview_objects(b.id, v, f, k)
    assert any(o.name == "walls_Brick" for o in pobjs)
    prj.push_pull_face(b.id, (10.0, 3.0, 3.0), (1, 0, 0), 2.0, base=base)
    bm = prj.building_mesh
    assert np.allclose(v.min(0), bm.vertices.min(0), atol=1e-6)
    assert np.allclose(v.max(0), bm.vertices.max(0), atol=1e-6)

    # 2. Side wall live preview matches commit bounds (roof widens live!)
    base2 = prj.building_pose([b.id])
    v2, f2, k2, _s2 = prj.face_push_preview(b.id, (6.0, 6.0, 3.0), (0, 1, 0), 1.5, base=base2)
    prj.push_pull_face(b.id, (6.0, 6.0, 3.0), (0, 1, 0), 1.5, base=base2)
    bm2 = prj.building_mesh
    assert np.allclose(v2.min(0), bm2.vertices.min(0), atol=1e-6)
    assert np.allclose(v2.max(0), bm2.vertices.max(0), atol=1e-6)

    # 3. Detached free roof live preview leaves detached roof stationary (no snap-back!)
    _move_roof_alone(prj, b.id, 3.0, 0.0, 0.0)
    base3 = prj.building_pose([b.id])
    v3, f3, k3, _s3 = prj.face_push_preview(b.id, (12.0, 3.0, 3.0), (1, 0, 0), 1.0, base=base3)
    prj.push_pull_face(b.id, (12.0, 3.0, 3.0), (1, 0, 0), 1.0, base=base3)
    bm3 = prj.building_mesh
    assert np.allclose(v3.min(0), bm3.vertices.min(0), atol=1e-6)
    assert np.allclose(v3.max(0), bm3.vertices.max(0), atol=1e-6)


def test_paint_with_keys_expands_merged_flush_gable_pair():
    from types import SimpleNamespace
    from postterra_sketchmapper.ui.sketchup_extras import SketchUpExtras

    prj, b = _house("gable")
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    gable_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 6.8), (1, 0, 0), roof_part=True)
    # Artificially paint only the lower wall (include_merged=False), then Ctrl+Shift click it
    prj.set_face_texture(b.id, low_fk, _img((200, 60, 60)), 1.0, 1.0, "OldRed", include_merged=False)

    class DummyWin(SketchUpExtras):
        def __init__(self, project):
            self.project = project
            self.t_w = SimpleNamespace(value=lambda: 2.0)
            self.t_h = SimpleNamespace(value=lambda: 2.0)
            self.plotter = SimpleNamespace(
                iren=SimpleNamespace(interactor=SimpleNamespace(GetControlKey=lambda: 1, GetShiftKey=lambda: 1))
            )
            self._msg = ""

        def _current_material(self):
            return ("NewStone", _img((120, 125, 130)))

        def render_model(self):
            pass

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda m: setattr(self, "_msg", m))

    w = DummyWin(prj)
    hit = {"bid": b.id, "mid": None, "pos": np.array([10.0, 3.0, 3.0]),
           "normal": np.array([1.0, 0.0, 0.0]), "roof": False, "face_key": low_fk}
    assert w._paint_with_keys(hit)
    assert prj.face_texture_at(b.id, face_key=low_fk).name == "NewStone"
    assert prj.face_texture_at(b.id, face_key=gable_fk).name == "NewStone"


def test_ptsm_save_open_and_obj_export_preserve_merged_wall_gable_texture(tmp_path):
    prj, b = _house("gable")
    low_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 3.0), (1, 0, 0), roof_part=False)
    gable_fk = _wall_key_on(prj, b.id, (10.0, 3.0, 6.8), (1, 0, 0), roof_part=True)
    prj.set_face_texture(b.id, low_fk, _img((190, 80, 60)), 2.0, 2.0, "Brick")

    # Save & reopen .ptsm
    ptsm = tmp_path / "merged_house.ptsm"
    prj.save(ptsm)
    loaded = Project.open(ptsm)
    assert loaded.face_texture_at(b.id, face_key=low_fk).name == "Brick"
    assert loaded.face_texture_at(b.id, face_key=gable_fk).name == "Brick"

    # Export .obj
    obj_path = tmp_path / "merged_house.obj"
    loaded.export_3d(obj_path)
    assert obj_path.is_file() and obj_path.stat().st_size > 0
    mtl_path = obj_path.with_suffix(".mtl")
    assert mtl_path.is_file() and "walls_Brick" in mtl_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("kind,expected_whole_faces", [("shed", 11), ("gable", 13)])
def test_rotated_multi_inward_pushpull_keeps_flush_roof_walls_aligned_and_seam_merged(kind, expected_whole_faces):
    """Regression: pushing multiple walls inward on a rotated Shed/Gable building must keep every flush roof
    wall aligned to 0.0 m with the lower wall and keep roofs.whole() merged without a floating-point sliver cap."""
    from shapely import affinity
    from shapely.geometry import Point
    from shapely.geometry.polygon import orient
    from postterra_sketchmapper import roofs

    prj = Project()
    poly = affinity.rotate(box(0, 0, 13.90, 7.04), 27.0, origin="center")
    b = prj.add_building(poly, 10.0)
    prj.set_roof(b.id, RoofSpec(kind, locked=True))

    for edge_idx, dist in [(0, -0.87), (1, -0.58), (2, -0.98), (3, -0.50)]:
        b0 = prj.building(b.id)
        coords = np.asarray(orient(b0.polygon, 1.0).exterior.coords)
        p, q = coords[edge_idx], coords[edge_idx + 1]
        mid = (p + q) / 2.0
        dvec = q - p
        n = np.array([dvec[1], -dvec[0], 0.0]) / np.hypot(*dvec)
        nb = prj.push_pull_face(b.id, np.array([mid[0], mid[1], 5.0]), n, dist)
        F1, eave1 = roofs.walls_top(nb.solid, nb.polygon, nb.roof_z)
        assert nb.roof.fits(F1, eave1)
        rs = nb.roof.solid
        for fi in range(len(rs.faces)):
            if prj._flush(nb.roof, fi):
                V = rs.vertices[rs.faces[fi][0]]
                low = float(V[:, 2].min())
                for pt in V[np.abs(V[:, 2] - low) < 1e-4]:
                    assert float(F1.boundary.distance(Point(pt[0], pt[1]))) < 1e-4
        w = roofs.whole(nb)
        assert w.is_closed()
        assert len(w.faces) == expected_whole_faces

