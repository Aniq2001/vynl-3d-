"""Annotations of drawing sheets in the owner's floor-plan style: arrowed chains with totals, red labels, level marks,
the model's own dimensions and door swings (sheets/annotate.py)."""
import math
import re

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from postterra_sketchmapper import design_buildings
from postterra_sketchmapper.dimensions import make_dimension
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.sheets import annotate, scene, section
from postterra_sketchmapper.sheets.annotate import (ARROW_HALF, ARROW_LEN, CHAIN_GAP, DIM_TEXT, EXT_GAP, EXT_OVER,
                                                    MAX_STOPS, MIN_STOP_GAP, TOTAL_GAP, arrow_dimension,
                                                    building_labels, door_swing, door_swings, fmt_m, level_marks,
                                                    model_dimensions, plan_chains, room_label)
from postterra_sketchmapper.sheets.drawing import INK, RED, Drawing, Fill, Line, Text
from postterra_sketchmapper.sheets.edges import EdgeSet
from postterra_sketchmapper.sheets.kinds import ViewContext, register_chain_points
from postterra_sketchmapper.sheets.linework import Projection
from postterra_sketchmapper.sheets.model import ViewSpec
from postterra_sketchmapper.sheets.scene import GeomItem, SceneGeometry
from sheets_fixtures import design_box, design_gable, design_l_shape, design_with_door


# ---- helpers ------------------------------------------------------------------------------------------------------

def _texts(res, cls="dim"):
    d = res.drawing if hasattr(res, "drawing") else res
    return [t for t in d.prims if isinstance(t, Text) and t.cls == cls]


def _dim_texts(res):
    return sorted(t.text for t in _texts(res))


def _middle(sc):
    b = sc.bounds()
    if b is None:
        return np.zeros(3)
    lo, hi = b
    return (lo + hi) / 2


def _plan_ctx(prj, scale=100, items=None):
    """A plan context as the built-in plan makes it (cut 1.2 m above the lowest base, doors out of the cut)."""
    sc = scene.gather(prj, items)
    z = sc.lowest_base + 1.2
    m = _middle(sc)
    proj = Projection.plan((m[0], m[1], z), scale)
    clip = (np.array([0.0, 0.0, z]), np.array([0.0, 0.0, -1.0]))
    cut = section.cut([i for i in sc.items if not i.door], clip[0], clip[1], proj)
    return ViewContext(project=prj, spec=ViewSpec("plan", scale, items=items), scene=sc, proj=proj, clip=clip,
                       cut=cut, drawing=Drawing(), scale=scale)


def _side_ctx(prj, look=(0.0, 1.0), kind="elevation", scale=100, origin=None):
    """An elevation (no clip) or a section through *origin* keeping the side *look* points to."""
    sc = scene.gather(prj)
    m = _middle(sc)
    anchor = (m[0], m[1], sc.lowest_base) if origin is None else tuple(origin)
    proj = Projection.side(anchor, look, scale)
    clip = cut = None
    if kind == "section":
        clip = (np.asarray(anchor, float), np.array([look[0], look[1], 0.0]))
        cut = section.cut([i for i in sc.items if not i.door], clip[0], clip[1], proj)
    return ViewContext(project=prj, spec=ViewSpec(kind, scale), scene=sc, proj=proj, clip=clip, cut=cut,
                       drawing=Drawing(), scale=scale)


def _outline_box(ctx, prj):
    """(x0, y0, x1, y1) of every building footprint in view mm."""
    pts = np.concatenate([ctx.to_view(np.asarray(b.polygon.exterior.coords)[:, :2]) for b in prj.buildings])
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def _by_side(ctx, prj):
    x0, y0, x1, y1 = _outline_box(ctx, prj)
    out = {"top": [], "bottom": [], "right": [], "left": []}
    for t in _texts(ctx):
        x, y = t.pos
        if y > y1 and x0 - 1 <= x <= x1 + 1:
            out["top"].append(t)
        elif y < y0 and x0 - 1 <= x <= x1 + 1:
            out["bottom"].append(t)
        elif x > x1:
            out["right"].append(t)
        elif x < x0:
            out["left"].append(t)
    return out


def _segments(lines):
    for p in lines:
        for a, b in zip(p[:-1], p[1:]):
            yield np.asarray(a), np.asarray(b)


# ---- arrowed dimensions -------------------------------------------------------------------------------------------

def test_sizes_and_number_format():
    assert (ARROW_LEN, ARROW_HALF, DIM_TEXT, CHAIN_GAP, TOTAL_GAP) == (2.5, 0.6, 2.5, 8.0, 6.0)
    assert (EXT_GAP, EXT_OVER, MIN_STOP_GAP, MAX_STOPS) == (1.5, 1.5, 3.0, 40)
    assert fmt_m(5) == "5.00" and fmt_m(12.3456) == "12.35" and fmt_m(0.9) == "0.90"


def test_arrowheads_not_ticks():
    d = arrow_dimension((0.0, 0.0), (20.0, 0.0), (0.0, 1.0), "2.00")
    fills = [p for p in d.prims if isinstance(p, Fill)]
    assert len(fills) == 2 and all(f.cls == "dim" and len(f.rings) == 1 and len(f.rings[0]) == 3 for f in fills)
    for f, end in zip(sorted(fills, key=lambda f: f.rings[0][:, 0].min()), ((0.0, 0.0), (20.0, 0.0))):
        r = f.rings[0]
        assert any(np.allclose(p, end) for p in r)  # the arrowhead's tip touches the end
        assert math.isclose(np.ptp(r[:, 0]), ARROW_LEN) and math.isclose(np.ptp(r[:, 1]), 2 * ARROW_HALF)
    lines = [p for p in d.prims if isinstance(p, Line)]
    assert len(lines) == 1 and lines[0].cls == "dim"
    assert all(abs(b[1] - a[1]) < 1e-9 for a, b in _segments([lines[0].pts]))  # no 45° ticks
    (t,) = [p for p in d.prims if isinstance(p, Text)]
    assert t.cls == "dim" and t.height == DIM_TEXT and t.text == "2.00" and t.angle == 0.0
    assert t.pos[1] > 0 and t.valign == "bottom" and math.isclose(t.pos[0], 10.0)  # on the out side, in the middle
    # on a whole plan: two filled arrowheads per span, every dim line along a side or square to it
    ctx = _plan_ctx(design_box())
    plan_chains(ctx)
    n_spans = len(_texts(ctx))
    assert n_spans == 4  # one span a side, and no total of a single span
    assert sum(1 for p in ctx.drawing.prims if isinstance(p, Fill) and p.cls == "dim") == 2 * n_spans
    for a, b in _segments(ctx.drawing.lines("dim")):
        assert abs(b[0] - a[0]) < 1e-6 or abs(b[1] - a[1]) < 1e-6


def test_text_reads_from_the_bottom_or_the_right_and_sits_on_the_out_side():
    t = [p for p in arrow_dimension((0, 30), (0, 0), (1, 0), "3.00").prims if isinstance(p, Text)][0]
    assert t.angle == 90.0 and t.pos[0] > 0  # reads upwards, to the right of the line (the out side)
    t = [p for p in arrow_dimension((0, 0), (30, 0), (0, -1), "3.00").prims if isinstance(p, Text)][0]
    assert t.angle == 0.0 and t.pos[1] < 0 and t.valign == "top"


def test_short_span_text_moves_outside():
    d = arrow_dimension((0.0, 0.0), (4.0, 0.0), (0.0, 1.0), "0.40")
    (t,) = [p for p in d.prims if isinstance(p, Text)]
    assert t.pos[0] > 4.0 and t.align == "left"  # just past the far end, running away from the span
    assert t.corners()[:, 0].min() > 4.0
    assert len([p for p in d.prims if isinstance(p, Fill)]) == 2  # the arrowheads stay
    d = arrow_dimension((10.0, 0.0), (6.0, 0.0), (0.0, 1.0), "0.40")  # drawn right to left: still past b
    (t,) = [p for p in d.prims if isinstance(p, Text)]
    assert t.corners()[:, 0].max() < 6.0 and t.align == "right"


def test_degenerate_dimension_draws_nothing():
    assert arrow_dimension((1, 1), (1, 1), (0, 1), "0.00").prims == []
    assert arrow_dimension((0, 0), (np.nan, 1), (0, 1), "x").prims == []


# ---- chains around plans ------------------------------------------------------------------------------------------

def test_l_shape_chains_and_totals():
    prj = design_l_shape()
    ctx = _plan_ctx(prj)
    plan_chains(ctx)
    # top side stops 0, 5, 12 -> "5.00", "7.00" and total "12.00"; right side 0, 5, 10 -> "5.00", "5.00", total "10.00"
    # bottom and left a single span each, with no separate total
    assert _dim_texts(ctx) == sorted(["5.00", "7.00", "12.00", "5.00", "5.00", "10.00", "12.00", "10.00"])
    side = {k: sorted(t.text for t in v) for k, v in _by_side(ctx, prj).items()}
    assert side == {"top": ["12.00", "5.00", "7.00"], "right": ["10.00", "5.00", "5.00"],
                    "bottom": ["12.00"], "left": ["10.00"]}
    assert all(t.rgb == INK for t in _texts(ctx))


def test_totals_lie_outside_the_chains():
    prj = design_l_shape()
    ctx = _plan_ctx(prj)
    plan_chains(ctx)
    x0, y0, x1, y1 = _outline_box(ctx, prj)
    side = _by_side(ctx, prj)
    top_total = [t for t in side["top"] if t.text == "12.00"]
    top_chain = [t for t in side["top"] if t.text != "12.00"]
    assert top_total and top_chain and min(t.pos[1] for t in top_total) > max(t.pos[1] for t in top_chain)
    right_total = [t for t in side["right"] if t.text == "10.00"]
    right_chain = [t for t in side["right"] if t.text == "5.00"]
    assert min(t.pos[0] for t in right_total) > max(t.pos[0] for t in right_chain)
    # the chain lines sit CHAIN_GAP beyond the outline, the totals TOTAL_GAP further
    flat = {round(float(a[1]), 6) for a, b in _segments(ctx.drawing.lines("dim"))
            if abs(b[1] - a[1]) < 1e-9 and a[1] > y1 + 1e-6}
    assert flat == {round(y1 + CHAIN_GAP, 6), round(y1 + CHAIN_GAP + TOTAL_GAP, 6)}
    # extension lines start EXT_GAP off the outline and run EXT_OVER past their chain
    ups = [(a, b) for a, b in _segments(ctx.drawing.lines("dim"))
           if abs(b[0] - a[0]) < 1e-9 and x0 - 1e-6 <= a[0] <= x1 + 1e-6 and max(a[1], b[1]) > y1 + 1e-6]
    tops = sorted({round(float(max(a[1], b[1])), 6) for a, b in ups})
    assert tops == [round(y1 + CHAIN_GAP + EXT_OVER, 6), round(y1 + CHAIN_GAP + TOTAL_GAP + EXT_OVER, 6)]
    starts = {round(float(min(a[1], b[1])), 6) for a, b in ups}
    assert round(y1 + EXT_GAP, 6) in starts and round(y0 + 50 + EXT_GAP, 6) in starts  # (12, 5) is 50 mm up at 1:100


def test_turned_building_chains_follow_its_sides():
    prj = Project()
    prj.add_building(affinity.rotate(box(0, 0, 10, 6), 30, origin=(0, 0)), 6.0, base_z=0.0)
    ctx = _plan_ctx(prj)
    plan_chains(ctx)
    assert _dim_texts(ctx) == ["10.00"] * 2 + ["6.00"] * 2
    for a, b in _segments(ctx.drawing.lines("dim")):  # along its sides or square to them, nothing else
        assert abs(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 90 - 30) < 1e-6
    assert {round(t.angle % 180, 6) for t in _texts(ctx)} == {30.0, 120.0}


def test_registered_chain_points_add_stops():
    prj = design_box()
    unregister = register_chain_points(lambda ctx: np.array([[4.0, 0.0]]))
    try:
        ctx = _plan_ctx(prj)
        plan_chains(ctx)
    finally:
        unregister()
    side = {k: sorted(t.text for t in v) for k, v in _by_side(ctx, prj).items()}
    assert side["top"] == ["10.00", "4.00", "6.00"] and side["bottom"] == ["10.00", "4.00", "6.00"]
    assert side["left"] == ["6.00"] and side["right"] == ["6.00"]  # y = 0 is a corner already


def test_stops_closer_than_the_gap_merge_and_ends_stay():
    prj = design_box()
    unregister = register_chain_points(lambda ctx: np.array([[0.2, 3.0], [9.9, 3.0]]))  # 2 mm and 1 mm from corners
    try:
        ctx = _plan_ctx(prj)
        plan_chains(ctx)
    finally:
        unregister()
    side = {k: sorted(t.text for t in v) for k, v in _by_side(ctx, prj).items()}
    assert side["top"] == ["10.00"]  # merged into the corners (they are 3 m off the top: no chain points of its own)
    assert side["left"] == ["3.00", "3.00", "6.00"]


def _text_boxes(res):
    return [(t, Polygon(t.corners())) for t in _texts(res)]


def _clear_texts(drawing, line_classes=("dim", "cut", "outline")):
    """No two dim texts overlap, and no line of those classes crosses one."""
    boxes = _text_boxes(drawing)
    for i, (t, b) in enumerate(boxes):
        for u, c in boxes[i + 1:]:
            assert b.intersection(c).area < 1e-6, (t.text, u.text)
    lines = unary_union([LineString(p.pts) for p in drawing.prims
                         if isinstance(p, Line) and p.cls in line_classes and len(p.pts) >= 2])
    for t, b in boxes:
        assert not lines.intersects(b), t.text


def test_crowded_chain_texts_never_overlap_and_no_line_crosses_them():
    prj = design_box()
    pts = np.array([[0.5, 3.0], [1.0, 3.0], [1.4, 3.0], [1.75, 3.0], [9.0, 3.0]])  # 5, 4, 3.5 mm spans at 1:100
    unregister = register_chain_points(lambda ctx: pts)
    try:
        ctx = _plan_ctx(prj)
        plan_chains(ctx)
    finally:
        unregister()
    y1 = _outline_box(ctx, prj)[3]
    top = [t for t in _texts(ctx) if t.pos[1] > y1]
    assert sorted(t.text for t in top) == sorted(["0.50", "0.50", "0.40", "0.35", "7.25", "1.00", "10.00"])
    _clear_texts(ctx.drawing)
    # each text still sits by its own span: within one text width and a row of it
    x0 = ctx.to_view(np.array([[0.0, 0.0]]))[0][0]
    for t in top:
        if t.text in ("0.50", "0.40", "0.35"):
            assert x0 - 10 < t.pos[0] < x0 + 30 and y1 < t.pos[1] < y1 + CHAIN_GAP + TOTAL_GAP + 2 * DIM_TEXT + 3


def test_text_stays_centred_while_it_fits():
    (t,) = [p for p in arrow_dimension((0.0, 0.0), (10.0, 0.0), (0.0, 1.0), "2.00").prims if isinstance(p, Text)]
    assert t.align == "center" and math.isclose(t.pos[0], 5.0)  # 8 mm of text and 1 mm fit a 10 mm span
    (t,) = [p for p in arrow_dimension((0.0, 0.0), (8.5, 0.0), (0.0, 1.0), "2.00").prims if isinstance(p, Text)]
    assert t.corners()[:, 0].min() > 8.5  # 9 mm don't fit 8.5: past the far end
    # chains too: a 1.00 m span at 1:100 (10 mm) carries its text centred
    unregister = register_chain_points(lambda ctx: np.array([[4.0, 3.0], [5.0, 3.0]]))
    try:
        ctx = _plan_ctx(design_box())
        plan_chains(ctx)
    finally:
        unregister()
    (t,) = [t for t in _by_side(ctx, design_box())["top"] if t.text == "1.00"]
    assert math.isclose(t.pos[0], ctx.to_view(np.array([[4.5, 0.0]]))[0][0], abs_tol=1e-6)


def test_short_spans_have_their_arrowheads_outside_pointing_in():
    d = arrow_dimension((0.0, 0.0), (5.0, 0.0), (0.0, 1.0), "0.50")  # shorter than 2 * ARROW_LEN + 1
    left, right = sorted((f.rings[0] for f in d.prims if isinstance(f, Fill)), key=lambda r: r[:, 0].min())
    assert any(np.allclose(p, (0.0, 0.0)) for p in left) and (left[:, 0] <= 1e-9).all()  # tip on a, body outside
    assert any(np.allclose(p, (5.0, 0.0)) for p in right) and (right[:, 0] >= 5.0 - 1e-9).all()
    (line,) = [p.pts for p in d.prims if isinstance(p, Line)]
    assert math.isclose(line[:, 0].min(), -ARROW_LEN) and math.isclose(line[:, 0].max(), 5.0 + ARROW_LEN)
    d = arrow_dimension((0.0, 0.0), (6.5, 0.0), (0.0, 1.0), "0.65")  # long enough: inside
    left, right = sorted((f.rings[0] for f in d.prims if isinstance(f, Fill)), key=lambda r: r[:, 0].min())
    assert (left[:, 0] >= -1e-9).all() and (right[:, 0] <= 6.5 + 1e-9).all()


def _geometry_bounds(drawing):
    pts = np.concatenate([p.pts for p in drawing.prims if isinstance(p, Line) and p.cls in ("cut", "outline")])
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def _sides_of(drawing, bounds):
    x0, y0, x1, y1 = bounds
    out = {"top": [], "bottom": [], "right": [], "left": []}
    for t in _texts(drawing):
        x, y = t.pos
        if y > y1 and x0 - 1 <= x <= x1 + 1:
            out["top"].append(t.text)
        elif y < y0 and x0 - 1 <= x <= x1 + 1:
            out["bottom"].append(t.text)
        elif x > x1:
            out["right"].append(t.text)
        elif x < x0:
            out["left"].append(t.text)
    return {k: sorted(v) for k, v in out.items()}


def test_chains_lie_beyond_everything_drawn_and_stop_at_corners_seen():
    """A low slab, drawn but not cut, sticks out east of the building: the chains go round it, its corners are stops
    and nothing of a chain crosses what is drawn."""
    from sheets_fixtures import add_model, box_mesh
    from postterra_sketchmapper.sheets.kinds import run_view
    prj = design_box()
    add_model(prj, "Slab", *box_mesh(10, 1, 0, 13, 5, 0.3))
    res, ctx = run_view(prj, ViewSpec("plan", 100))
    x0, y0, x1, y1 = bounds = _geometry_bounds(res.drawing)
    assert math.isclose(x1 - x0, 130.0, abs_tol=1e-6)  # the slab is drawn
    sides = _sides_of(res.drawing, bounds)
    assert sides["right"] == sorted(["1.00", "4.00", "1.00", "6.00"])
    assert sides["top"] == sorted(["10.00", "3.00", "13.00"])
    vertical = [p for p in res.drawing.lines("dim") if len(p) == 2 and abs(p[0][0] - p[1][0]) < 1e-9
                and min(p[0][1], p[1][1]) >= y0 - 1e-6 and max(p[0][1], p[1][1]) <= y1 + 1e-6 and p[0][0] > x1]
    assert vertical and min(p[0][0] for p in vertical) >= x1 + CHAIN_GAP - 1e-6
    drawn = unary_union([LineString(p.pts) for p in res.drawing.prims
                         if isinstance(p, Line) and p.cls in ("cut", "outline") and len(p.pts) >= 2])
    for p in res.drawing.prims:
        if isinstance(p, Line) and p.cls == "dim":
            assert not drawn.intersects(LineString(p.pts))
    _clear_texts(res.drawing)


def test_chains_reach_past_labels_and_contributions_drawn_before_them():
    prj = design_box()
    ctx = _plan_ctx(prj)
    far = ctx.to_view(np.array([[12.0, 3.0]]))[0]
    ctx.drawing.text("text", far, "NOTE", DIM_TEXT)  # something already drawn east of the building
    plan_chains(ctx)
    right = [p for p in ctx.drawing.lines("dim") if len(p) == 2 and abs(p[0][0] - p[1][0]) < 1e-9
             and p[0][0] > far[0]]
    note_right = max(t.corners()[:, 0].max() for t in ctx.drawing.prims if isinstance(t, Text) and t.text == "NOTE")
    assert right and min(p[0][0] for p in right) >= note_right + CHAIN_GAP - 1e-6


def test_room_centre_points_win_over_the_wall_faces_next_to_them():
    """Rooms register wall centre-line corners: two rooms (0,0)-(4,3) and (4,0)-(7,3) with 0.15 m walls read
    4.00 | 3.00 and 7.00 centre to centre, not 4.08 | 3.08 to the outer faces."""
    from sheets_fixtures import add_model, box_mesh
    from postterra_sketchmapper.sheets.kinds import run_view
    h = 0.075
    prj = Project()
    for x0, y0, x1, y1 in ((-h, -h, 7 + h, h), (-h, 3 - h, 7 + h, 3 + h), (-h, -h, h, 3 + h), (4 - h, -h, 4 + h, 3 + h),
                           (7 - h, -h, 7 + h, 3 + h)):
        add_model(prj, "Wall", *box_mesh(x0, y0, 0.0, x1, y1, 3.0))
    centres = np.array([[0, 0], [4, 0], [7, 0], [0, 3], [4, 3], [7, 3]], float)
    unregister = register_chain_points(lambda ctx: centres)
    try:
        for scale in (100, 50):
            scene._CACHE.clear()
            res, _ctx = run_view(prj, ViewSpec("plan", scale))
            sides = _sides_of(res.drawing, _geometry_bounds(res.drawing))
            assert sides["top"] == sorted(["4.00", "3.00", "7.00"]), scale
            assert sides["bottom"] == sorted(["4.00", "3.00", "7.00"]), scale
            assert sides["left"] == ["3.00"] and sides["right"] == ["3.00"], scale
    finally:
        unregister()
        scene._CACHE.clear()


def _chain_numbers(prj, scale):
    """The chain and total figures of a built plan (black dim texts that are plain numbers), as a sorted list."""
    from postterra_sketchmapper.sheets.kinds import run_view
    scene._CACHE.clear()
    res, _ctx = run_view(prj, ViewSpec("plan", scale))
    return sorted(t.text for t in _texts(res.drawing) if t.rgb == INK and re.fullmatch(r"\d+\.\d\d", t.text))


def test_chains_list_the_same_numbers_at_every_scale():
    """Which corners are stops is decided in metres, so a plan lists the same figures at 1:50 and 1:100."""
    prj = design_l_shape()
    assert _chain_numbers(prj, 50) == _chain_numbers(prj, 100) == sorted(
        ["5.00", "7.00", "12.00", "5.00", "5.00", "10.00", "12.00", "10.00"])


def test_st_peter_chains_list_the_same_numbers_at_1_100_and_1_200(monkeypatch):
    """The stops are chosen in metres. Only the brief's merge of stops closer than MIN_STOP_GAP on paper differs by
    scale, so 1:100 is also drawn with 1:200's merge distance in metres; the drawn lines themselves (sheets/views)
    end up to 3 mm apart between scales, so the figures agree to the centimetre."""
    from sheets_fixtures import stpeter_or_skip
    prj = stpeter_or_skip()
    at_200 = _chain_numbers(prj, 200)
    assert len(at_200) > 40 and at_200.count("1.00") >= 8  # the window bays
    assert _chain_numbers(prj, 100).count("1.00") >= 8  # they don't vanish at 1:100
    monkeypatch.setattr(annotate, "MIN_STOP_GAP", 2 * annotate.MIN_STOP_GAP)
    at_100 = _chain_numbers(prj, 100)
    assert len(at_100) == len(at_200)
    assert np.abs(np.array(at_100, float) - np.array(at_200, float)).max() <= 0.0101


def test_st_peter_plan_chains_are_readable():
    """St Peter at 1:200: no chain text overlaps another or the drawing, no chain line crosses what is drawn, and the
    extension lines are under 60 mm (12 m) but for the ends of the overall length and width (one side of each)."""
    from sheets_fixtures import stpeter_or_skip
    from postterra_sketchmapper.sheets.kinds import run_view
    prj = stpeter_or_skip()
    res, _ctx = run_view(prj, ViewSpec("plan", 200))
    _clear_texts(res.drawing)
    drawn = unary_union([LineString(p.pts) for p in res.drawing.prims
                         if isinstance(p, Line) and p.cls in ("cut", "outline") and len(p.pts) >= 2])
    dims = [p.pts for p in res.drawing.prims if isinstance(p, Line) and p.cls == "dim"]
    assert dims and not any(drawn.intersects(LineString(p)) for p in dims)
    x0, y0, x1, y1 = _geometry_bounds(res.drawing)
    ext = []  # extension lines: square to their side, within the drawing's extent along it
    for a, b in (p for p in dims if len(p) == 2):
        if abs(a[0] - b[0]) < 1e-6 and x0 - 1e-3 <= a[0] <= x1 + 1e-3:
            ext.append((abs(a[1] - b[1]), a[0], "x"))
        elif abs(a[1] - b[1]) < 1e-6 and y0 - 1e-3 <= a[1] <= y1 + 1e-3:
            ext.append((abs(a[0] - b[0]), a[1], "y"))
    assert len(ext) > 20
    # the overall ends are the outermost extension lines (the structure's extremes: a plinth or a frame sticking out
    # a few centimetres further is drawn, but measured by none)
    ends = {axis: (min(at for _l, at, ax in ext if ax == axis), max(at for _l, at, ax in ext if ax == axis))
            for axis in ("x", "y")}
    long = [e for e in ext if e[0] >= 60.0]
    assert all(min(abs(at - ends[ax][0]), abs(at - ends[ax][1])) < 1e-3 and length < 120.0 for length, at, ax in long)
    assert len(long) <= 4  # the two ends of the overall length and of the overall width at most


def test_many_corners_keep_at_most_max_stops():
    teeth = [box(i, 5, i + 0.5, 7) for i in range(100)]  # 200 corners 5 mm apart along the top at 1:100
    prj = Project()
    prj.add_building(unary_union([box(0, 0, 100, 5), *teeth]), 3.0, base_z=0.0)
    ctx = _plan_ctx(prj)
    plan_chains(ctx)
    side = _by_side(ctx, prj)
    assert 2 <= len(side["top"]) <= MAX_STOPS  # at most MAX_STOPS stops: MAX_STOPS - 1 spans and the total
    assert "100.00" in [t.text for t in side["top"]]
    xs = sorted({round(float(a[0]), 6) for a, b in _segments(ctx.drawing.lines("dim"))
                 if abs(b[0] - a[0]) < 1e-9 and max(a[1], b[1]) > _outline_box(ctx, prj)[3] + CHAIN_GAP})
    assert len(xs) <= MAX_STOPS and min(np.diff(xs)) >= MIN_STOP_GAP - 1e-9


def test_wall_cut_corners_are_not_stops():
    """A cut loop has a corner wherever a triangle's edge crosses the plane, mid-wall too: those are no stops."""
    prj = design_box()
    ctx = _plan_ctx(prj)
    assert ctx.cut.regions  # the plan cut is part of the outline
    plan_chains(ctx)
    assert _dim_texts(ctx) == ["10.00"] * 2 + ["6.00"] * 2


# ---- what the chains measure: the structure, never what sticks out of it ------------------------------------------

_SIDE = {(1.0, 0.0, 0.0, 1.0): "top", (1.0, 0.0, 0.0, -1.0): "bottom", (0.0, 1.0, 1.0, 0.0): "right",
         (0.0, 1.0, -1.0, 0.0): "left"}
LIBRARY_HOUSES = tuple(sorted(design_buildings.RECIPES))  # house_gable, terrace, villa, bungalow and the rest


def _drawn_chains(prj, scale):
    """(drawing, [(side, stops in m along it in the plan's own frame, span figures in cm, total in cm or None)]) of
    a built plan: every chain plan_chains drew, each drawn once more on its own to read its figures (its total is
    the largest)."""
    from dataclasses import replace
    from postterra_sketchmapper.sheets.kinds import run_view
    real, got = annotate._draw_chains, []

    def spy(drawing, chains, fr, k):
        for c in chains:
            alone = Drawing()
            real(alone, [replace(c)], fr, k)
            cents = sorted(round(float(t.text) * 100) for t in alone.prims if isinstance(t, Text))
            total = cents.pop() if c.has_total else None
            got.append((_SIDE[tuple(float(v) for v in (*c.A, *c.O))], [float(s) / k for s in c.ks], cents, total))
        return real(drawing, chains, fr, k)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(annotate, "_draw_chains", spy)
        scene._CACHE.clear()
        res, _ctx = run_view(prj, ViewSpec("plan", scale))
    scene._CACHE.clear()
    return res.drawing, got


def _overall(chains) -> dict:
    """Each side's overall figure in cm: its total, else its one span."""
    out = {}
    for side, _stops, spans, total in chains:
        assert total is not None or len(spans) == 1, (side, spans)
        out[side] = total if total is not None else spans[0]
    return out


def _library_house(key):
    """A ready building of the library placed at the origin: (project, its length along x, its width along y)."""
    prj = Project()
    b, _groups, _skipped = design_buildings.place_building(prj, key, (0, 0, 0), textured=False)
    x0, y0, x1, y1 = b.polygon.bounds
    return prj, x1 - x0, y1 - y0


def _red_size(drawing) -> list:
    return [t.text for t in drawing.prims if isinstance(t, Text) and t.rgb == RED and "×" in t.text]


@pytest.mark.parametrize("key", LIBRARY_HOUSES)
def test_library_buildings_read_their_true_overall_size(key):
    """Window frames stick out of the walls and planters stand in front of them: the chains measure the building
    itself (its footprint's corners and the jambs of its openings), so each overall figure is the footprint's and
    agrees with the red label."""
    prj, length, width = _library_house(key)
    drawing, chains = _drawn_chains(prj, 100)
    L, W = round(length * 100), round(width * 100)
    assert _overall(chains) == {"top": L, "bottom": L, "right": W, "left": W}, key
    assert _red_size(drawing) == [f"{max(length, width):.2f} × {min(length, width):.2f}"]


def test_a_sliding_door_sticking_out_does_not_change_the_size():
    """A sliding door is drawn as it is, 5 cm proud of the wall: no stop of its own, so 6.00 reads 6.00."""
    prj = design_with_door()
    prj.models[0].source = "design:door_sliding"
    drawing, chains = _drawn_chains(prj, 100)
    assert _overall(chains) == {"top": 1000, "bottom": 1000, "right": 600, "left": 600}
    assert _red_size(drawing) == ["10.00 × 6.00"]


def test_a_window_reads_its_opening_not_its_frame():
    """house_gable's back wall has four 1.20 m casement windows whose frames stick out 6 cm each side: each reads
    1.20 (jamb to jamb), not 1.32 (frame to frame)."""
    prj, _length, _width = _library_house("house_gable")
    _drawing, chains = _drawn_chains(prj, 100)
    (top,) = [spans for side, _stops, spans, _total in chains if side == "top"]
    assert top.count(120) == 4 and 132 not in top
    assert sorted(top) == sorted([110, 120, 100, 120, 100, 120, 100, 120, 110])


def test_every_chain_adds_up_to_its_total():
    """The stops are rounded to the centimetre before the spans are taken, so the printed spans add up to the printed
    total on every side."""
    from sheets_fixtures import design_courtyard, design_two_buildings, design_wall_with_windows
    turned = Project()
    turned.add_building(affinity.rotate(box(0, 0, 10, 6), 30, origin=(0, 0)), 6.0, base_z=0.0)
    sliding = design_with_door()
    sliding.models[0].source = "design:door_sliding"
    cases = [(design_box(), 100), (design_l_shape(), 100), (design_l_shape(), 50), (design_courtyard(), 100),
             (design_two_buildings(), 100), (turned, 100), (design_with_door(), 100), (sliding, 100),
             (design_wall_with_windows(), 50)] + [(_library_house(key)[0], 100) for key in LIBRARY_HOUSES]
    for i, (prj, scale) in enumerate(cases):
        _drawing, chains = _drawn_chains(prj, scale)
        assert chains, i
        for side, stops, spans, total in chains:
            assert len(spans) == len(stops) - 1, (i, side)
            assert total is None or sum(spans) == total, (i, side, spans, total)


def test_st_peter_stops_only_at_corners_of_its_structure():
    """St Peter: a hidden line's loose end or a break along a straight wall is no stop (none at x = -23.05 or 16.35 m
    on the north side, nor at 21.81 or 26.33 m on the south side, in the plan's own frame); the south transept
    window's two jambs (about x = 20.4-20.6 and 23.0-23.3 m) are both stops with none between them; every chain adds
    up to its total. At 1:200 and 1:100."""
    from sheets_fixtures import stpeter_or_skip
    prj = stpeter_or_skip()
    for scale in (200, 100):
        _drawing, chains = _drawn_chains(prj, scale)
        stops = {side: np.array(s) for side, s, _spans, _total in chains}
        for side, x in (("top", -23.05), ("top", 16.35), ("bottom", 21.81), ("bottom", 26.33)):
            assert np.abs(stops[side] - x).min() > 0.1, (scale, side, x)
        south = stops["bottom"]
        assert ((south > 20.3) & (south < 20.75)).any() and ((south > 22.95) & (south < 23.35)).any(), scale
        assert not ((south > 20.75) & (south < 22.95)).any(), scale
        for side, _stops, spans, total in chains:
            assert total is None or sum(spans) == total, (scale, side, spans, total)


def test_chains_go_round_the_models_own_dimensions():
    """The model's own dimensions are drawn first, so a plan's chains lie beyond them and no figures overlap."""
    from postterra_sketchmapper.sheets.kinds import run_view
    prj = design_l_shape()
    prj.dimensions.append(make_dimension((0, 0, 0), (5, 0, 0), (0, -1.0, 0)))
    scene._CACHE.clear()
    res, ctx = run_view(prj, ViewSpec("plan", 100))
    scene._CACHE.clear()
    (own,) = [t for t in _texts(res.drawing) if t.text == "5.00 m"]
    lowest = float(own.corners()[:, 1].min())
    below = [p for p in res.drawing.lines("dim") if len(p) == 2 and abs(p[0][1] - p[1][1]) < 1e-9
             and max(p[0][1], p[1][1]) < lowest]
    assert below and max(p[0][1] for p in below) <= lowest - CHAIN_GAP + 1e-6  # the bottom chain, CHAIN_GAP beyond
    _clear_texts(res.drawing)


# ---- labels -------------------------------------------------------------------------------------------------------

def test_building_label_is_red_with_area_and_size():
    prj = design_box()
    ctx = _plan_ctx(prj)
    building_labels(ctx)
    texts = {t.text: t for t in ctx.drawing.prims if isinstance(t, Text)}
    assert {"Building 1", "60.00 m²", "10.00 × 6.00"} <= set(texts)
    assert all(t.rgb == RED for t in texts.values())
    inside = Polygon(_outline_corners(ctx, prj))
    assert all(inside.contains(Point(t.pos)) for t in texts.values())
    assert texts["Building 1"].pos[1] > texts["60.00 m²"].pos[1] > texts["10.00 × 6.00"].pos[1]


def _outline_corners(ctx, prj):
    return ctx.to_view(np.asarray(prj.buildings[0].polygon.exterior.coords)[:, :2])


def test_l_shape_label_has_no_size_and_site_labels_have_none():
    ctx = _plan_ctx(design_l_shape())
    building_labels(ctx)
    texts = ctx.drawing.texts()
    assert "85.00 m²" in texts and not any("×" in t for t in texts)
    ctx = _plan_ctx(design_box())
    building_labels(ctx, sizes=False)
    assert "60.00 m²" in ctx.drawing.texts() and not any("×" in t for t in ctx.drawing.texts())


def test_room_label_is_public_and_red():
    d = Drawing()
    room_label(d, (10.0, 20.0), "Kitchen", 12.5, (5.0, 2.5))
    assert d.texts() == ["Kitchen", "12.50 m²", "5.00 × 2.50"]
    assert all(t.rgb == RED for t in d.prims)
    d = Drawing()
    room_label(d, (0.0, 0.0), "Store", 3.0, None)
    assert d.texts() == ["Store", "3.00 m²"]


# ---- levels -------------------------------------------------------------------------------------------------------

def test_level_marks_on_an_elevation():
    prj = design_gable()
    ctx = _side_ctx(prj)
    level_marks(ctx)
    texts = _dim_texts(ctx)
    assert texts == sorted(["±0.00 Ground", "+4.00 Eaves", "+6.76 Ridge"])  # the top of the drawn roof
    marks = {t.text: t for t in _texts(ctx)}
    # each mark at its height, right of the drawing, with a filled triangle pointing down onto its line
    k = ctx.proj.k
    xmax = ctx.proj.to_view(ctx.scene.tris().reshape(-1, 3))[:, 0].max()
    tris = [p for p in ctx.drawing.prims if isinstance(p, Fill) and p.cls == "dim"]
    assert len(tris) == 3
    for z, name in ((0.0, "±0.00 Ground"), (4.0, "+4.00 Eaves"), (prj.buildings[0].top_z, "+6.76 Ridge")):
        y = ctx.to_view(np.array([ctx.proj.anchor[0], ctx.proj.anchor[1], z]))[0, 1]
        assert math.isclose(y, z * k, abs_tol=1e-9)
        assert marks[name].pos[0] > xmax
        (tri,) = [f for f in tris if abs(f.rings[0][:, 1].min() - y) < 1e-9]
        r = tri.rings[0]
        tip = r[np.argmin(r[:, 1])]
        assert np.sum(np.abs(r[:, 1] - y) < 1e-9) == 1 and tip[0] > xmax  # one corner down on the line
        assert any(abs(a[1] - y) < 1e-9 and abs(b[1] - y) < 1e-9 for a, b in _segments(ctx.drawing.lines("dim")))


def test_level_marks_on_a_section_and_a_building_with_no_roof():
    prj = design_box()
    ctx = _side_ctx(prj, kind="section", origin=(5.0, 3.0, 0.0))
    level_marks(ctx)
    assert _dim_texts(ctx) == ["+6.00 Eaves", "±0.00 Ground"]


def test_model_levels_and_merging():
    from sheets_fixtures import add_model, box_mesh
    prj = design_box()
    add_model(prj, "Shed", *box_mesh(20, 0, 0.03, 24, 3, 2.5))  # its bottom merges with the ground (within 0.05 m)
    ctx = _side_ctx(prj)
    level_marks(ctx)
    assert _dim_texts(ctx) == ["+2.50 Top", "+6.00 Eaves", "±0.00 Ground"]


def test_no_level_marks_on_plans():
    ctx = _plan_ctx(design_gable())
    level_marks(ctx)
    assert ctx.drawing.prims == []


def test_close_levels_are_staggered_on_paper():
    """A flat roof's top 0.2 m over its eaves and a shed's top between them: 1-2 mm apart at 1:100. No label meets
    another or another level's line, and every line is long enough for its label."""
    from sheets_fixtures import add_model, box_mesh
    from postterra_sketchmapper.roofs import RoofSpec
    prj = design_box()
    prj.set_roof(prj.buildings[0].id, RoofSpec("flat"))
    add_model(prj, "Shed", *box_mesh(20, 0, 0.0, 24, 3, 6.1))
    ctx = _side_ctx(prj)
    level_marks(ctx)
    texts = _texts(ctx)
    names = {t.text.split(" ")[1] for t in texts}
    assert {"Ground", "Eaves", "Top"} <= names and len(texts) >= 3
    zs = sorted(float(t.text.split(" ")[0].replace("±", "+")) for t in texts)
    assert min(np.diff(zs)) < 0.25  # they are close in the world
    boxes = [(t, Polygon(t.corners())) for t in texts]
    for i, (t, b) in enumerate(boxes):
        for u, c in boxes[i + 1:]:
            assert b.distance(c) >= 0.5, (t.text, u.text)
    lines = [p for p in ctx.drawing.prims if isinstance(p, Line) and p.cls == "dim"]
    for t, b in boxes:
        own = [l for l in lines if abs(l.pts[0][1] - (t.pos[1] - 0.6)) < 1e-9
               and l.pts[:, 0].min() < t.pos[0] < l.pts[:, 0].max()]
        assert len(own) == 1 and own[0].pts[:, 0].max() >= t.corners()[:, 0].max(), t.text  # long enough
        assert not any(LineString(l.pts).intersects(b) for l in lines), t.text


def test_ridge_is_the_top_of_the_drawn_roof():
    prj = design_gable()
    b = prj.buildings[0]
    assert annotate._ridge(b) == (pytest.approx(b.top_z), "Ridge") and b.top_z > b.roof_z + 2.5
    prj = design_box()
    prj.set_roof(prj.buildings[0].id, RoofSpec("flat"))
    z, name = annotate._ridge(prj.buildings[0])
    assert name == "Top" and z == pytest.approx(prj.buildings[0].top_z)


# ---- the model's own dimensions -----------------------------------------------------------------------------------

def test_model_dimension_in_plan():
    prj = design_box()
    prj.dimensions.append(make_dimension((0, 0, 0), (10, 0, 0), (0, -2, 0)))
    prj.dimensions.append(make_dimension((0, 0, 0), (0, 0, 3), (-1, 0, 0)))  # vertical: not in a plan
    ctx = _plan_ctx(prj)
    model_dimensions(ctx)
    assert _dim_texts(ctx) == ["10.00 m"]
    a, b = ctx.to_view(np.array([[0.0, -2.0], [10.0, -2.0]]))
    (line,) = [p for p in ctx.drawing.lines("dim") if len(p) == 2 and abs(p[0][1] - p[1][1]) < 1e-9]
    assert np.allclose(sorted(map(tuple, line)), sorted([tuple(a), tuple(b)]))
    (t,) = _texts(ctx)
    assert t.pos[1] < a[1]  # on the offset side
    assert sum(1 for p in ctx.drawing.prims if isinstance(p, Fill)) == 2
    # extension lines from EXT_GAP off the measured points to EXT_OVER past the dimension line
    p0 = ctx.to_view(np.array([[0.0, 0.0]]))[0]
    ext = [p for p in ctx.drawing.lines("dim") if abs(p[0][0] - p[1][0]) < 1e-9 and abs(p[0][0] - p0[0]) < 1e-9]
    assert len(ext) == 1 and math.isclose(ext[0][:, 1].max(), p0[1] - EXT_GAP)
    assert math.isclose(ext[0][:, 1].min(), a[1] - EXT_OVER)


def test_model_dimensions_in_elevations_and_sections():
    prj = design_box()
    prj.dimensions.append(make_dimension((0, 0, 0), (0, 0, 6), (-1, 0, 0)))  # in the plane y = 0, vertical
    prj.dimensions.append(make_dimension((0, 6, 0), (10, 6, 0), (0, 0, 1)))  # level, in the plane y = 6
    prj.dimensions.append(make_dimension((0, 0, 0), (0, 6, 0), (0, 0, 1)))  # along y: not seen from the south
    ctx = _side_ctx(prj)  # south elevation, looking north
    model_dimensions(ctx)
    assert _dim_texts(ctx) == ["10.00 m", "6.00 m"]
    ctx = _side_ctx(prj, kind="section", origin=(5.0, 3.0, 0.0))  # keeps y >= 3
    model_dimensions(ctx)
    assert _dim_texts(ctx) == ["10.00 m"]


def test_model_dimensions_of_a_selection_are_its_own():
    prj = design_box()
    prj.dimensions.append(make_dimension((0, 0, 0), (10, 0, 0), (0, -2, 0), owner=["b", 1]))
    prj.dimensions.append(make_dimension((0, 0, 0), (5, 0, 0), (0, -4, 0)))
    assert _dim_texts(_run(model_dimensions, _plan_ctx(prj))) == ["10.00 m", "5.00 m"]
    assert _dim_texts(_run(model_dimensions, _plan_ctx(prj, items={"buildings": [1]}))) == ["10.00 m"]
    assert _run(model_dimensions, _plan_ctx(prj, items={"buildings": [999]})).drawing.prims == []


def test_plans_show_only_model_dimensions_at_or_below_the_cut():
    prj = design_box()
    prj.dimensions.append(make_dimension((0, 0, 0), (10, 0, 0), (0, -2, 0)))
    prj.dimensions.append(make_dimension((0, 6, 3), (10, 6, 3), (0, 2, 0)))  # level, but 3 m up: above the cut
    prj.dimensions.append(make_dimension((0, 0, 1.0), (5, 0, 1.0), (0, -4, 0)))  # 1 m up: below the 1.2 m cut
    ctx = _plan_ctx(prj)
    model_dimensions(ctx)
    assert _dim_texts(ctx) == ["10.00 m", "5.00 m"]


def test_a_malformed_owner_skips_only_that_dimension():
    prj = design_box()
    bad = make_dimension((0, 0, 0), (4, 0, 0), (0, -3, 0), owner=["b", 1])
    bad["owner"] = ["b", "one"]
    prj.dimensions.append(bad)
    prj.dimensions.append(make_dimension((0, 0, 0), (10, 0, 0), (0, -2, 0), owner=["b", 1]))
    odd = make_dimension((0, 0, 0), (6, 0, 0), (0, -5, 0), owner=["b", 1])
    odd["owner"] = 7
    prj.dimensions.append(odd)
    ctx = _plan_ctx(prj, items={"buildings": [1]})
    model_dimensions(ctx)
    assert _dim_texts(ctx) == ["10.00 m"]


def test_an_annotation_that_fails_leaves_a_note_on_stderr(capsys):
    def broken(ctx):
        raise ValueError("odd input")

    ctx = _plan_ctx(design_box())
    annotate._each(ctx, broken, building_labels)
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "broken" in err[0] and "odd input" in err[0]
    assert "60.00 m²" in ctx.drawing.texts()  # the rest still drew


def _run(fn, ctx, **kw):
    fn(ctx, **kw)
    return ctx


# ---- doors --------------------------------------------------------------------------------------------------------

def test_door_swing_symbol():
    d = Drawing()
    door_swing(d, (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), 9.0)
    (leaf,) = d.lines("outline")
    assert np.allclose(leaf, [[0, 0], [0, 9]])
    (arc,) = d.lines("detail")
    assert np.allclose(arc[0], [0, 9]) and np.allclose(arc[-1], [9, 0])
    assert np.allclose(np.hypot(arc[:, 0], arc[:, 1]), 9.0) and len(arc) > 8
    assert (arc >= -1e-9).all()  # a quarter, between the two directions


def test_door_swing_opens_inside_with_its_width():
    prj = design_with_door()
    ctx = _plan_ctx(prj)
    door_swings(ctx)
    foot = Polygon(_outline_corners(ctx, prj))
    (arc,) = ctx.drawing.lines("detail")
    assert all(foot.buffer(1e-6).contains(Point(p)) for p in arc)
    (leaf,) = ctx.drawing.lines("outline")
    hinge = ctx.to_view(np.array([[4.0, 0.05]]))[0]  # the jamb with the smaller x, on the door's inner face
    assert np.allclose(leaf[0], hinge) and math.isclose(np.linalg.norm(leaf[1] - leaf[0]), 9.0)
    assert leaf[1][1] > leaf[0][1]  # opens into the building
    (t,) = [p for p in ctx.drawing.prims if isinstance(p, Text)]
    assert t.text == "0.90" and t.rgb == RED and foot.contains(Point(t.pos))
    assert np.hypot(*(t.pos - hinge)) < 9.0  # inside the swing


def test_double_doors_get_two_leaves_and_sliding_ones_none():
    prj = design_with_door()
    prj.models[0].source = "design:door_double"
    scene._CACHE.clear()
    ctx = _plan_ctx(prj)
    door_swings(ctx)
    leaves = ctx.drawing.lines("outline")
    assert len(leaves) == 2 and all(math.isclose(np.linalg.norm(l[1] - l[0]), 4.5) for l in leaves)
    assert len(ctx.drawing.lines("detail")) == 2 and "0.90" in ctx.drawing.texts()
    for kind in ("door_sliding", "door_shutter", "door_garage"):
        prj.models[0].source = "design:" + kind
        scene._CACHE.clear()
        ctx = _plan_ctx(prj)
        door_swings(ctx)
        assert ctx.drawing.prims == [], kind


def test_door_width_only_when_it_fits_the_opening():
    ctx = _plan_ctx(design_with_door(), scale=200)  # 0.90 m is 4.5 mm: "0.90" does not fit
    door_swings(ctx)
    assert ctx.drawing.lines("detail") and "0.90" not in ctx.drawing.texts()
    ctx = _plan_ctx(design_with_door(), scale=100)
    door_swings(ctx)
    assert "0.90" in ctx.drawing.texts()


def _drawn_lines(prj, scale=100):
    from postterra_sketchmapper.sheets.kinds import run_view
    scene._CACHE.clear()
    res, _ctx = run_view(prj, ViewSpec("plan", scale))
    return sum(1 for p in res.drawing.prims if isinstance(p, Line) and p.cls in ("cut", "outline", "hidden", "detail"))


def test_plans_draw_sliding_doors_shutters_and_garage_doors_as_they_are():
    plain = _drawn_lines(design_box())
    prj = design_with_door()
    assert _drawn_lines(prj) == plain + 2  # a swing door: only its leaf and its swing
    for kind in ("door_sliding", "door_shutter", "door_garage"):
        prj.models[0].source = "design:" + kind
        assert _drawn_lines(prj) > plain, kind  # its own geometry, no swing
    scene._CACHE.clear()
    assert annotate.swings(scene.gather(design_with_door()).items[-1])


# ---- odd input ----------------------------------------------------------------------------------------------------

def _all(ctx):
    plan_chains(ctx)
    building_labels(ctx)
    door_swings(ctx)
    model_dimensions(ctx)
    level_marks(ctx)
    return ctx


def test_odd_input_draws_nothing_and_never_raises():
    assert _all(_plan_ctx(Project())).drawing.prims == []
    assert _all(_side_ctx(Project())).drawing.prims == []
    assert _all(_plan_ctx(design_box(), items={"buildings": [999]})).drawing.prims == []
    flat = GeomItem(("b", 7), "Flat", np.zeros((0, 3, 3)), EdgeSet.empty(), 0.0,
                    footprint=Polygon([(0, 0), (1, 0), (2, 0)]))
    bow = GeomItem(("b", 8), "Bow", np.zeros((0, 3, 3)), EdgeSet.empty(), 0.0,
                   footprint=Polygon([(0, 0), (2, 2), (2, 0), (0, 2)]))  # self-crossing
    nan_door = GeomItem(("m", 9), "Door", np.full((1, 3, 3), np.nan), EdgeSet.empty(), 0.0,
                        door={"design": "door_panel"})
    tiny_door = GeomItem(("m", 10), "Door", np.ones((2, 3, 3)), EdgeSet.empty(), 0.0, door={"design": "door_panel"})
    sc = SceneGeometry(items=[flat, bow, nan_door, tiny_door])
    for kind in ("plan", "elevation"):
        proj = Projection.plan((0, 0, 1.2), 100) if kind == "plan" else Projection.side((0, 0, 0), (0, 1), 100)
        clip = (np.array([0, 0, 1.2]), np.array([0, 0, -1.0])) if kind == "plan" else None
        ctx = ViewContext(project=Project(), spec=ViewSpec(kind, 100), scene=sc, proj=proj, clip=clip, cut=None,
                          drawing=Drawing(), scale=100)
        _all(ctx)  # does not raise
        assert all(np.isfinite(p.pts).all() for p in ctx.drawing.prims if isinstance(p, Line))


# ---- the built-in views carry them --------------------------------------------------------------------------------

def test_built_in_views_carry_the_annotations():
    from postterra_sketchmapper.sheets.kinds import build_view
    prj = design_l_shape()
    prj.dimensions.append(make_dimension((0, 0, 0), (12, 0, 0), (0, -3, 0)))
    texts = build_view(prj, ViewSpec("plan", 100)).drawing.texts()
    for t in ("5.00", "7.00", "12.00", "10.00", "85.00 m²", "12.00 m"):
        assert t in texts, t
    texts = build_view(design_gable(), ViewSpec("elevation", 100, options={"side": "S"})).drawing.texts()
    assert {"±0.00 Ground", "+4.00 Eaves", "+6.76 Ridge"} <= set(texts)
    texts = build_view(design_gable(), ViewSpec("section", 100)).drawing.texts()
    assert {"±0.00 Ground", "+4.00 Eaves", "+6.76 Ridge"} <= set(texts)
    texts = build_view(design_box(), ViewSpec("site", 100)).drawing.texts()
    assert "60.00 m²" in texts and not any("×" in t for t in texts)
    res = build_view(design_with_door(), ViewSpec("plan", 100))
    assert "0.90" in res.drawing.texts() and "10.00 × 6.00" in res.drawing.texts()
    res = build_view(design_box(), ViewSpec("plan", 100, items={"buildings": [999]}))
    assert res.drawing.prims == [] and res.note == "Nothing to draw in this view."


# ---- final review fixes -------------------------------------------------------------------------------------------

def _tree(prj, x, y, z0):
    """Trees as Auto 3D model makes them: one model (source "auto:trees"), here a 0.6 m trunk from z0 and a crown."""
    from sheets_fixtures import add_model, box_mesh
    trunk = box_mesh(x - 0.3, y - 0.3, z0, x + 0.3, y + 0.3, z0 + 4.0)
    crown = box_mesh(x - 1.5, y - 1.5, z0 + 4.0, x + 1.5, y + 1.5, z0 + 7.0)
    V = np.vstack([trunk[0], crown[0]])
    F = np.vstack([trunk[1], crown[1] + len(trunk[0])])
    return add_model(prj, "Trees", V, F, source="auto:trees")


def test_trees_from_auto_model_never_set_the_plan_cut_the_chains_or_the_levels():
    from postterra_sketchmapper.sheets.kinds import run_view
    prj = design_box()
    _tree(prj, 14.0, 3.0, -2.0)  # standing 2 m lower than the building
    res, ctx = run_view(prj, ViewSpec("plan", 100))
    assert ctx.clip[0][2] == pytest.approx(1.2)  # 1.2 m above the building's floor, not the tree's foot
    assert _chain_numbers(prj, 100) == _chain_numbers(design_box(), 100)
    assert "10.00" in _chain_numbers(prj, 100) and "6.00" in _chain_numbers(prj, 100)
    assert "0.60" not in res.drawing.texts()
    trunk = ctx.to_view(np.array([[13.7, 2.7, 0.0], [14.3, 3.3, 0.0]]))
    assert any(np.all((c[:, 0] > trunk[0, 0] - 0.1) & (c[:, 0] < trunk[1, 0] + 0.1)) for c in res.drawing.lines("cut"))
    for kind in ("elevation", "section"):
        res = run_view(prj, ViewSpec(kind, 100))[0]
        levels = sorted(t.text for t in _texts(res) if t.text.endswith(("Ground", "Eaves", "Top", "Ridge")))
        assert levels == ["+6.00 Eaves", "±0.00 Ground"], kind
        assert res.drawing.count("outline") + res.drawing.count("detail") > 0
    elev = visible_segments_of(prj, ViewSpec("elevation", 100))
    assert any(min(a[0], b[0]) > 12.0 for _c, a, b in elev)  # the tree is still drawn


def visible_segments_of(prj, spec):
    from postterra_sketchmapper.sheets.kinds import visible_segments
    return visible_segments(prj, spec)


def test_structure_reuses_the_views_cut():
    """The chains' structure takes each item's regions from the cut the view already made (no second cut)."""
    import shapely
    from postterra_sketchmapper.sheets import annotate as an
    prj = design_l_shape()
    ctx = _plan_ctx(prj)
    calls = []
    real = section.cut

    def counting(items, *a, **k):
        calls.append([it.key for it in items])
        return real(items, *a, **k)

    ref = _plan_ctx(prj)
    ref.cut = None  # no cut to take from: each item is cut on its own, as before
    want = an._structure(ref)
    try:
        section.cut = counting
        got = an._structure(ctx)
    finally:
        section.cut = real
    assert calls == []
    for g, w in zip(got, want):
        assert len(g) == len(w)
    assert all(np.allclose(a, b) for a, b in zip(got[1], want[1]))
    assert shapely.union_all(got[0]).symmetric_difference(shapely.union_all(want[0])).area < 1e-6


def test_section_levels_come_only_from_what_it_keeps():
    """A section shows the levels of what lies on its kept side; the building it cuts away adds none (elevations show
    every item's)."""
    from postterra_sketchmapper.sheets.kinds import run_view
    from sheets_fixtures import design_two_buildings

    def marks(spec):
        res = run_view(design_two_buildings(), spec)[0]
        return sorted(t.text for t in _texts(res) if t.text.endswith(("Ground", "Eaves", "Top", "Ridge")))

    # building 1 is x 0..10 (6 m), building 2 x 20..32 (9 m)
    keep_2 = ViewSpec("section", 100, options={"origin": [15, 3, 0], "normal": [1, 0, 0]})
    keep_1 = ViewSpec("section", 100, options={"origin": [15, 3, 0], "normal": [-1, 0, 0]})
    both = ViewSpec("section", 100, options={"origin": [5, 3, 0], "normal": [1, 0, 0]})  # cuts 1, keeps 2 too
    assert marks(keep_2) == ["+9.00 Eaves", "±0.00 Ground"]
    assert marks(keep_1) == ["+6.00 Eaves", "±0.00 Ground"]
    assert marks(both) == ["+6.00 Eaves", "+9.00 Eaves", "±0.00 Ground"]
    assert marks(ViewSpec("section", 100, options={"side": "E", "offset": -5})) == ["+9.00 Eaves", "±0.00 Ground"]
    assert marks(ViewSpec("elevation", 100, options={"side": "S"})) == ["+6.00 Eaves", "+9.00 Eaves", "±0.00 Ground"]
