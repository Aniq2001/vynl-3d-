"""Drawing primitives, the view-kind registry and the built-in views of drawing sheets."""
import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString, Point
from shapely.geometry import box as shp_box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.sheets import kinds
from postterra_sketchmapper.sheets.drawing import (CLASSES, DASH, INK, LAYERS, POCHE, RED, WEIGHTS, Drawing, Fill,
                                                   Line, Logo, Text)
from postterra_sketchmapper.sheets.kinds import (VIEW_KINDS, ViewContext, ViewKind, ViewResult, build_view,
                                                 chain_points, register_chain_points, register_contributor,
                                                 register_view_kind, run_view, visible_segments)
from postterra_sketchmapper.sheets.model import ViewSpec
from postterra_sketchmapper.sheets.scene import SceneGeometry
from sheets_fixtures import (add_model, design_box, design_courtyard, design_gable, design_l_shape,
                             design_two_buildings, design_wall_with_windows, design_with_door)


# ---- helpers ------------------------------------------------------------------------------------------------------

class _Proj:
    """Stand-in projection: looks down, 10 view mm per metre (1:100)."""
    k = 10.0
    look = np.array([0.0, 0.0, -1.0])

    def to_view(self, pts):
        p = np.asarray(pts, float).reshape(-1, 3)
        return p[:, :2] * self.k


def _fake_kind(name="profile", label="Long profile", title="LONG PROFILE", log=None):
    """A kind with no clip that draws each item's XY bounding box as a closed outline."""

    def setup(prj, spec, scene):
        if log is not None:
            log.append(("setup", name))
        return _Proj(), None

    def build(ctx):
        if log is not None:
            log.append(("build", name, ctx.cut, len(ctx.drawing.prims)))
        for it in ctx.scene.items:
            p = it.tris.reshape(-1, 3)
            lo, hi = p.min(0), p.max(0)
            ring = np.array([[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0]])
            ctx.drawing.line("outline", ctx.to_view(ring), closed=True)
            ctx.segments.append(("outline", ring[0], ring[1]))

    return ViewKind(name, label, setup, build, lambda ctx: title)


def _ctx():
    return ViewContext(project=None, spec=ViewSpec("site"), scene=SceneGeometry(), proj=_Proj(), clip=None,
                       cut=None, drawing=Drawing(), scale=100)


@pytest.fixture
def reg():
    """Collects unregister functions and calls them after the test, last first."""
    undo = []

    def add(unregister):
        undo.append(unregister)
        return unregister

    yield add
    for u in reversed(undo):
        u()


# ---- drawing.py -----------------------------------------------------------------------------------------------------

def test_constants_are_the_agreed_values():
    assert CLASSES == ("cut", "outline", "detail", "hidden", "dim", "text", "hatch", "sheet")
    assert WEIGHTS == {"cut": 0.50, "outline": 0.25, "detail": 0.13, "hidden": 0.13, "dim": 0.13, "text": 0.18,
                       "hatch": 0.09, "sheet": 0.35}
    assert LAYERS == {"cut": "PT-CUT", "outline": "PT-OUTLINE", "detail": "PT-DETAIL", "hidden": "PT-HIDDEN",
                      "dim": "PT-DIM", "text": "PT-TEXT", "hatch": "PT-HATCH", "sheet": "PT-SHEET"}
    assert DASH == (1.6, 1.0)
    assert INK == (0, 0, 0) and RED == (200, 0, 0) and POCHE == (64, 64, 64)


def test_drawing_records_lines_fills_and_texts():
    d = Drawing()
    ln = d.line("cut", [[0, 0], [10, 0], [10, 5]])
    d.line("outline", np.array([[0, 0], [1, 1]]), closed=True, rgb=RED)
    fl = d.fill("hatch", [[[0, 0], [4, 0], [4, 4], [0, 4]], [[1, 1], [2, 1], [2, 2]]], POCHE)
    tx = d.text("text", (5, 5), "GROUND FLOOR PLAN", 5.0, angle=90.0, align="left", valign="top", rgb=RED, bold=True)
    assert isinstance(ln, Line) and ln.pts.shape == (3, 2) and ln.pts.dtype == float and not ln.closed
    assert ln.rgb == INK
    assert isinstance(fl, Fill) and len(fl.rings) == 2 and fl.rings[0].shape == (4, 2) and fl.rgb == POCHE
    assert isinstance(tx, Text) and tuple(tx.pos) == (5.0, 5.0) and tx.height == 5.0 and tx.angle == 90.0
    assert (tx.align, tx.valign, tx.rgb, tx.bold) == ("left", "top", RED, True)
    plain = d.text("dim", (0, 0), "5.00", 2.5)
    assert (plain.angle, plain.align, plain.valign, plain.rgb, plain.bold) == (0.0, "center", "middle", INK, False)
    assert d.prims == [ln, d.prims[1], fl, tx, plain]
    assert d.count("cut") == 1 and d.count("outline") == 1 and d.count("hatch") == 1 and d.count("detail") == 0
    assert d.count("text") == 1 and d.count("dim") == 1
    assert d.texts() == ["GROUND FLOOR PLAN", "5.00"]
    assert len(d.lines("cut")) == 1 and np.allclose(d.lines("cut")[0], [[0, 0], [10, 0], [10, 5]])
    assert d.lines("hidden") == []
    assert d.prims[1].closed and d.prims[1].rgb == RED


def test_unknown_class_and_bad_alignment_are_refused():
    d = Drawing()
    with pytest.raises(ValueError):
        d.line("thick", [[0, 0], [1, 0]])
    with pytest.raises(ValueError):
        d.fill("wall", [[[0, 0], [1, 0], [1, 1]]], POCHE)
    with pytest.raises(ValueError):
        d.text("text", (0, 0), "x", 2.0, align="middle")
    with pytest.raises(ValueError):
        d.text("text", (0, 0), "x", 2.0, valign="center")
    assert d.prims == []


def test_lines_and_rings_with_too_few_or_bad_points_are_dropped():
    d = Drawing()
    assert d.line("detail", [[0, 0]]) is None
    assert d.line("detail", np.zeros((0, 2))) is None
    assert d.line("detail", [[0, 0], [np.nan, 1]]) is None
    assert d.fill("hatch", [[[0, 0], [1, 0]]], POCHE) is None
    assert d.fill("hatch", [], POCHE) is None
    f = d.fill("hatch", [[[0, 0], [1, 0], [1, 1]], [[0, 0], [np.inf, 0], [1, 1]], [[5, 5]]], POCHE)
    assert f is not None and len(f.rings) == 1
    assert d.text("text", (np.nan, 0), "x", 2.0) is None
    assert len(d.prims) == 1


def test_add_and_extend_keep_order():
    a, b = Drawing(), Drawing()
    first = a.line("cut", [[0, 0], [1, 0]])
    logo = a.add(Logo((0, 0, 20, 10)))
    assert logo.cls == "sheet" and a.count("sheet") == 1
    b.line("detail", [[0, 0], [0, 1]])
    b.text("text", (1, 1), "A", 2.0)
    assert a.extend(b) is a
    assert [p.cls for p in a.prims] == ["cut", "sheet", "detail", "text"] and a.prims[0] is first
    assert len(b.prims) == 2  # the other drawing is left as it was
    a.extend([Line("hidden", [[0, 0], [2, 2]])])
    assert a.count("hidden") == 1 and a.prims[-1].pts.shape == (2, 2)


def test_moved_is_a_shifted_copy():
    d = Drawing()
    d.line("outline", [[0, 0], [10, 0]])
    d.fill("hatch", [[[0, 0], [1, 0], [1, 1]]], POCHE)
    d.text("text", (5, 5), "T", 2.0, angle=30.0, align="right")
    d.add(Logo((0, 0, 20, 10)))
    m = d.moved(100, 50)
    assert m is not d and len(m.prims) == 4
    assert np.allclose(m.prims[0].pts, [[100, 50], [110, 50]]) and np.allclose(d.prims[0].pts, [[0, 0], [10, 0]])
    assert np.allclose(m.prims[1].rings[0], [[100, 50], [101, 50], [101, 51]])
    assert np.allclose(m.prims[2].pos, [105, 55]) and m.prims[2].text == "T"
    assert m.prims[2].angle == 30.0 and m.prims[2].align == "right" and np.allclose(d.prims[2].pos, [5, 5])
    assert tuple(m.prims[3].rect) == (100, 50, 120, 60) and tuple(d.prims[3].rect) == (0, 0, 20, 10)
    assert m.bbox()[0] == pytest.approx(d.bbox()[0] + 100) and m.bbox()[3] == pytest.approx(d.bbox()[3] + 50)


def test_bbox_covers_lines_fills_logo_and_text():
    d = Drawing()
    d.line("cut", [[0, 0], [10, 5]])
    assert d.bbox() == pytest.approx((0, 0, 10, 5))
    d.fill("hatch", [[[-3, 1], [2, 1], [2, 2]]], POCHE)
    assert d.bbox() == pytest.approx((-3, 0, 10, 5))
    d.add(Logo((20, 20, 30, 25)))
    assert d.bbox() == pytest.approx((-3, 0, 30, 25))
    t = Drawing()
    t.text("text", (0, 0), "ABCD", 2.0)  # centred both ways: some width, about the cap height tall
    x0, y0, x1, y1 = t.bbox()
    assert x0 < -2 and x1 > 2 and x0 == pytest.approx(-x1)
    assert y0 == pytest.approx(-y1) and 0.9 <= y1 - y0 <= 3.0
    r = Drawing()
    r.text("text", (0, 0), "ABCD", 2.0, align="left", valign="bottom", angle=90.0)  # turned to run upwards
    x0, y0, x1, y1 = r.bbox()
    assert y0 == pytest.approx(0, abs=1e-9) and y1 > 4 and x1 == pytest.approx(0, abs=1e-9) and x0 < -1


def test_bbox_of_an_empty_drawing_is_none():
    assert Drawing().bbox() is None
    assert Drawing().moved(5, 5).bbox() is None


# ---- kinds.py: the registry -----------------------------------------------------------------------------------------

def test_unknown_kind_is_drawn_as_a_note(reg, monkeypatch):
    monkeypatch.delitem(VIEW_KINDS, "profile", raising=False)
    seen = []
    reg(register_contributor("*", lambda ctx: seen.append(ctx.spec.kind)))
    res = build_view(design_box(), ViewSpec("profile", 200))
    assert isinstance(res, ViewResult)
    assert res.drawing.prims == [] and res.scale == 200
    assert res.note == "This view (profile) needs a newer SketchMapper."
    assert seen == []  # contributors run only for kinds this copy knows


def test_registered_view_kind_builds(reg):
    kind = _fake_kind()
    assert kind.available(design_box()) is True
    with pytest.raises(Exception):
        kind.name = "other"  # frozen
    reg(register_view_kind(kind))
    assert VIEW_KINDS["profile"] is kind
    res = build_view(design_box(), ViewSpec("profile", 100))
    assert res.note == "" and res.title == "LONG PROFILE" and res.label == "Long profile" and res.scale == 100
    assert res.drawing.count("outline") == 1
    assert res.drawing.bbox() == pytest.approx((0, 0, 100, 60))
    assert build_view(design_two_buildings(), ViewSpec("profile", 100)).drawing.count("outline") == 2


def test_spec_title_overrides_the_kind_title(reg):
    reg(register_view_kind(_fake_kind()))
    assert build_view(design_box(), ViewSpec("profile", 100, title="Profile A")).title == "Profile A"


def test_no_clip_means_no_cut(reg):
    log = []
    reg(register_view_kind(_fake_kind(log=log)))
    build_view(design_box(), ViewSpec("profile", 100))
    assert log == [("setup", "profile"), ("build", "profile", None, 0)]


def test_contributors_run_after_build_in_registration_order_for_their_kinds(reg):
    reg(register_view_kind(_fake_kind("profile")))
    reg(register_view_kind(_fake_kind("strip", label="Strip", title="STRIP")))
    calls = []

    def contributor(tag):
        return lambda ctx: calls.append((tag, ctx.spec.kind, ctx.drawing.count("outline")))

    reg(register_contributor(("profile",), contributor("c1")))
    reg(register_contributor("*", contributor("c2")))
    reg(register_contributor("strip", contributor("c3")))
    reg(register_contributor(("strip", "profile"), contributor("c4")))
    build_view(design_box(), ViewSpec("profile", 100))
    assert calls == [("c1", "profile", 1), ("c2", "profile", 1), ("c4", "profile", 1)]
    calls.clear()
    build_view(design_box(), ViewSpec("strip", 100))
    assert calls == [("c2", "strip", 1), ("c3", "strip", 1), ("c4", "strip", 1)]


def test_contributor_draws_into_the_view(reg):
    reg(register_view_kind(_fake_kind()))

    def survey_points(ctx):
        xy = ctx.to_view(np.array([[2.0, 3.0, 0.0]]))[0]
        ctx.drawing.line("detail", [xy - (0.5, 0), xy + (0.5, 0)])
        ctx.drawing.text("text", xy + (1, 1), "P1 12.30", 1.8, align="left")

    reg(register_contributor(("profile",), survey_points))
    res = build_view(design_box(), ViewSpec("profile", 100))
    assert res.drawing.count("detail") == 1 and res.drawing.texts() == ["P1 12.30"]
    assert [p.cls for p in res.drawing.prims] == ["outline", "detail", "text"]  # after the kind's own drawing


def test_broken_contributor_does_not_stop_the_view(reg):
    reg(register_view_kind(_fake_kind()))
    reg(register_contributor("*", lambda ctx: 1 / 0))
    reg(register_contributor("*", lambda ctx: ctx.drawing.text("text", (0, 0), "after", 2.0)))
    res = build_view(design_box(), ViewSpec("profile", 100))
    assert res.drawing.count("outline") == 1 and res.drawing.texts() == ["after"] and res.note == ""


def test_unregister_really_unregisters(reg, monkeypatch):
    monkeypatch.delitem(VIEW_KINDS, "profile", raising=False)
    first, second = _fake_kind(title="FIRST"), _fake_kind(title="SECOND")
    un_first = register_view_kind(first)
    reg(un_first)
    un_second = register_view_kind(second)
    assert VIEW_KINDS["profile"] is second
    un_second()
    assert VIEW_KINDS["profile"] is first  # the kind it stood in for comes back
    un_second()  # a second call does nothing
    assert VIEW_KINDS["profile"] is first
    un_first()
    assert "profile" not in VIEW_KINDS
    assert build_view(design_box(), ViewSpec("profile", 100)).note.startswith("This view (profile)")

    reg(register_view_kind(_fake_kind()))
    calls = []
    fn = lambda ctx: calls.append(1)  # noqa: E731
    un_a = register_contributor("*", fn)
    un_b = register_contributor("*", fn)  # the same function twice: each registration has its own unregister
    build_view(design_box(), ViewSpec("profile", 100))
    assert len(calls) == 2
    un_a()
    un_a()
    build_view(design_box(), ViewSpec("profile", 100))
    assert len(calls) == 3
    un_b()
    build_view(design_box(), ViewSpec("profile", 100))
    assert len(calls) == 3

    un_c = register_chain_points(lambda ctx: [[1.0, 2.0]])
    assert chain_points(_ctx()).shape == (1, 2)
    un_c()
    un_c()
    assert chain_points(_ctx()).shape == (0, 2)


def test_chain_points_stack_every_source(reg):
    ctx = _ctx()
    pts = chain_points(ctx)
    assert pts.shape == (0, 2) and pts.dtype == float
    reg(register_chain_points(lambda ctx: np.array([[1.0, 2.0], [3.0, 4.0]])))
    reg(register_chain_points(lambda ctx: np.zeros((0, 2))))
    reg(register_chain_points(lambda ctx: 1 / 0))  # a broken source adds nothing
    reg(register_chain_points(lambda ctx: [(5.0, 6.0, 7.0), (np.nan, 1.0, 0.0)]))  # world XYZ: Z dropped, NaN rows too
    reg(register_chain_points(lambda ctx: None))
    pts = chain_points(ctx)
    assert pts.shape == (3, 2) and np.allclose(pts, [[1, 2], [3, 4], [5, 6]])


def test_view_context_to_view():
    ctx = _ctx()
    assert np.allclose(ctx.to_view([1.0, 2.0, 3.0]), [[10, 20]])
    assert np.allclose(ctx.to_view(np.array([[1.0, 2.0, 3.0], [0, 0, 0]])), [[10, 20], [0, 0]])
    assert np.allclose(ctx.to_view(np.array([[1.0, 2.0]])), [[10, 20]])  # world XY taken at z = 0
    assert ctx.segments == [] and ctx.scale == 100


def test_view_of_deleted_items_is_empty_with_a_note(reg):
    log = []
    reg(register_view_kind(_fake_kind(log=log)))
    seen = []
    reg(register_contributor("*", lambda ctx: seen.append(len(ctx.scene.items))))
    res = build_view(design_box(), ViewSpec("profile", 100, items={"buildings": [999]}))
    assert res.drawing.prims == [] and res.note == "Nothing to draw in this view."
    assert res.title == "LONG PROFILE" and res.scale == 100
    assert seen == [0]  # contributors still run
    ok = build_view(design_box(), ViewSpec("profile", 100, items={"buildings": [1]}))
    assert ok.note == "" and ok.drawing.count("outline") == 1


def test_contributor_drawing_on_an_empty_view_is_kept(reg):
    reg(register_view_kind(_fake_kind()))
    reg(register_contributor("*", lambda ctx: ctx.drawing.line("detail", [[0, 0], [1, 1]])))
    res = build_view(design_box(), ViewSpec("profile", 100, items={"buildings": []}))
    assert res.drawing.count("detail") == 1 and res.note == ""  # survey points on a site with no buildings


def test_visible_segments_returns_the_recorded_spans(reg, monkeypatch):
    reg(register_view_kind(_fake_kind()))
    segs = visible_segments(design_box(), ViewSpec("profile", 100))
    assert len(segs) == 1
    cls, a, b = segs[0]
    assert cls == "outline" and np.allclose(a, [0, 0, 0]) and np.allclose(b, [10, 0, 0])
    monkeypatch.delitem(VIEW_KINDS, "profile")
    assert visible_segments(design_box(), ViewSpec("profile", 100)) == []
    assert kinds.visible_segments is visible_segments
