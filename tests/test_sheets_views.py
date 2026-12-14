"""Drawing primitives, the view-kind registry and the built-in views of drawing sheets."""
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiLineString
from shapely.geometry import box as shp_box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.sheets import kinds
from postterra_sketchmapper.sheets.edges import feature_edges
from postterra_sketchmapper.sheets.scene import GeomItem, register_geometry_source
from postterra_sketchmapper.sheets.drawing import (CLASSES, DASH, INK, LAYERS, POCHE, RED, WEIGHTS, Drawing, Fill,
                                                   Line, Logo, Text)
from postterra_sketchmapper.sheets.kinds import (VIEW_KINDS, ViewContext, ViewKind, ViewResult, build_view,
                                                 chain_points, register_chain_points, register_contributor,
                                                 register_view_kind, run_view, visible_segments)
from postterra_sketchmapper.sheets.model import ViewSpec
from postterra_sketchmapper.sheets.scene import SceneGeometry
from sheets_fixtures import (add_model, box_mesh, design_box, design_courtyard, design_gable, design_l_shape,
                             design_two_buildings, design_wall_with_windows, design_with_door)


# ---- helpers ------------------------------------------------------------------------------------------------------

class _Proj:
    """Stand-in projection: looks down, 10 view mm per metre (1:100)."""
    k = 10.0
    look = np.array([0.0, 0.0, -1.0])

    def to_view(self, pts):
        p = np.asarray(pts, float).reshape(-1, 3)
        return p[:, :2] * self.k


def _fake_kind(name="testkind", label="Test kind", title="TEST KIND", log=None):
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


def _registries():
    return (dict(kinds.VIEW_KINDS), {k: list(v) for k, v in kinds._KIND_STACK.items()}, list(kinds._CONTRIBUTORS),
            list(kinds._CHAIN_SOURCES))


@pytest.fixture(autouse=True, scope="module")
def _registries_restored_after_the_file():
    """After the whole file (every function fixture undone, monkeypatch too) the registries are as they were."""
    before = _registries()
    yield
    assert _registries() == before


@pytest.fixture(autouse=True)
def _registries_restored():
    """Each test leaves the view kinds, contributors and chain-point sources as it found them."""
    before = _registries()
    yield
    assert _registries() == before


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


def test_points_that_are_not_2d_are_refused():
    d = Drawing()
    with pytest.raises(ValueError):
        d.line("cut", np.zeros((4, 3)))  # world points must go through ctx.to_view first
    with pytest.raises(ValueError):
        d.fill("hatch", [np.zeros((4, 3))], POCHE)
    with pytest.raises(ValueError):
        Line("cut", [0, 0, 1, 1])
    assert d.line("cut", [[0, 0], [1, 1]]) is not None and d.line("cut", [0, 0]) is None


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

def test_unknown_kind_is_drawn_as_a_note(reg):
    assert "testkind" not in VIEW_KINDS
    seen = []
    reg(register_contributor("*", lambda ctx: seen.append(ctx.spec.kind)))
    res = build_view(design_box(), ViewSpec("testkind", 200))
    assert isinstance(res, ViewResult)
    assert res.drawing.prims == [] and res.scale == 200
    assert res.note == "This view (testkind) needs a newer SketchMapper."
    assert seen == []  # contributors run only for kinds this copy knows


def test_registered_view_kind_builds(reg):
    kind = _fake_kind()
    assert kind.available(design_box()) is True
    with pytest.raises(Exception):
        kind.name = "other"  # frozen
    reg(register_view_kind(kind))
    assert VIEW_KINDS["testkind"] is kind
    res = build_view(design_box(), ViewSpec("testkind", 100))
    assert res.note == "" and res.title == "TEST KIND" and res.label == "Test kind" and res.scale == 100
    assert res.drawing.count("outline") == 1
    assert res.drawing.bbox() == pytest.approx((0, 0, 100, 60))
    assert build_view(design_two_buildings(), ViewSpec("testkind", 100)).drawing.count("outline") == 2


def test_spec_title_overrides_the_kind_title(reg):
    reg(register_view_kind(_fake_kind()))
    assert build_view(design_box(), ViewSpec("testkind", 100, title="Test A")).title == "Test A"


def test_no_clip_means_no_cut(reg):
    log = []
    reg(register_view_kind(_fake_kind(log=log)))
    build_view(design_box(), ViewSpec("testkind", 100))
    assert log == [("setup", "testkind"), ("build", "testkind", None, 0)]


def test_contributors_run_after_build_in_registration_order_for_their_kinds(reg):
    reg(register_view_kind(_fake_kind("testkind")))
    reg(register_view_kind(_fake_kind("strip", label="Strip", title="STRIP")))
    calls = []

    def contributor(tag):
        return lambda ctx: calls.append((tag, ctx.spec.kind, ctx.drawing.count("outline")))

    reg(register_contributor(("testkind",), contributor("c1")))
    reg(register_contributor("*", contributor("c2")))
    reg(register_contributor("strip", contributor("c3")))
    reg(register_contributor(("strip", "testkind"), contributor("c4")))
    build_view(design_box(), ViewSpec("testkind", 100))
    assert calls == [("c1", "testkind", 1), ("c2", "testkind", 1), ("c4", "testkind", 1)]
    calls.clear()
    build_view(design_box(), ViewSpec("strip", 100))
    assert calls == [("c2", "strip", 1), ("c3", "strip", 1), ("c4", "strip", 1)]


def test_contributor_draws_into_the_view(reg):
    reg(register_view_kind(_fake_kind()))

    def survey_points(ctx):
        xy = ctx.to_view(np.array([[2.0, 3.0, 0.0]]))[0]
        ctx.drawing.line("detail", [xy - (0.5, 0), xy + (0.5, 0)])
        ctx.drawing.text("text", xy + (1, 1), "P1 12.30", 1.8, align="left")

    reg(register_contributor(("testkind",), survey_points))
    res = build_view(design_box(), ViewSpec("testkind", 100))
    assert res.drawing.count("detail") == 1 and res.drawing.texts() == ["P1 12.30"]
    assert [p.cls for p in res.drawing.prims] == ["outline", "detail", "text"]  # after the kind's own drawing


def test_broken_contributor_does_not_stop_the_view(reg):
    reg(register_view_kind(_fake_kind()))
    reg(register_contributor("*", lambda ctx: 1 / 0))
    reg(register_contributor("*", lambda ctx: ctx.drawing.text("text", (0, 0), "after", 2.0)))
    res = build_view(design_box(), ViewSpec("testkind", 100))
    assert res.drawing.count("outline") == 1 and res.drawing.texts() == ["after"] and res.note == ""


def test_unregister_really_unregisters(reg):
    assert "testkind" not in VIEW_KINDS
    first, second = _fake_kind(title="FIRST"), _fake_kind(title="SECOND")
    un_first = reg(register_view_kind(first))
    un_second = reg(register_view_kind(second))  # also undone after the test should an assertion stop it
    assert VIEW_KINDS["testkind"] is second
    un_second()
    assert VIEW_KINDS["testkind"] is first  # the kind it stood in for comes back
    un_second()  # a second call does nothing
    assert VIEW_KINDS["testkind"] is first
    un_first()
    assert "testkind" not in VIEW_KINDS
    assert build_view(design_box(), ViewSpec("testkind", 100)).note.startswith("This view (testkind)")

    reg(register_view_kind(_fake_kind()))
    calls = []
    fn = lambda ctx: calls.append(1)  # noqa: E731
    un_a = reg(register_contributor("*", fn))
    un_b = reg(register_contributor("*", fn))  # the same function twice: each registration has its own unregister
    build_view(design_box(), ViewSpec("testkind", 100))
    assert len(calls) == 2
    un_a()
    un_a()
    build_view(design_box(), ViewSpec("testkind", 100))
    assert len(calls) == 3
    un_b()
    build_view(design_box(), ViewSpec("testkind", 100))
    assert len(calls) == 3

    un_c = reg(register_chain_points(lambda ctx: [[1.0, 2.0]]))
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
    res = build_view(design_box(), ViewSpec("testkind", 100, items={"buildings": [999]}))
    assert res.drawing.prims == [] and res.note == "Nothing to draw in this view."
    assert res.title == "TEST KIND" and res.scale == 100
    assert seen == [0]  # contributors still run
    ok = build_view(design_box(), ViewSpec("testkind", 100, items={"buildings": [1]}))
    assert ok.note == "" and ok.drawing.count("outline") == 1


def test_contributor_drawing_on_an_empty_view_is_kept(reg):
    reg(register_view_kind(_fake_kind()))
    reg(register_contributor("*", lambda ctx: ctx.drawing.line("detail", [[0, 0], [1, 1]])))
    res = build_view(design_box(), ViewSpec("testkind", 100, items={"buildings": []}))
    assert res.drawing.count("detail") == 1 and res.note == ""  # survey points on a site with no buildings


def test_visible_segments_returns_the_recorded_spans(reg):
    off = reg(register_view_kind(_fake_kind()))
    segs = visible_segments(design_box(), ViewSpec("testkind", 100))
    assert len(segs) == 1
    cls, a, b = segs[0]
    assert cls == "outline" and np.allclose(a, [0, 0, 0]) and np.allclose(b, [10, 0, 0])
    off()  # unregistered, not deleted behind the registry's back (a restored entry outlived the registration)
    assert visible_segments(design_box(), ViewSpec("testkind", 100)) == []
    assert kinds.visible_segments is visible_segments


# ---- views.py: the four built-in views ------------------------------------------------------------------------------

DESIGNS = [design_box, design_l_shape, design_courtyard, design_gable, design_wall_with_windows, design_two_buildings]
SPECS = [ViewSpec("plan", 100), ViewSpec("site", 100), ViewSpec("section", 100),
         *[ViewSpec("elevation", 100, options={"side": s}) for s in "NESW"]]


def _spec_id(spec):
    return spec.kind + spec.options.get("side", "")


def _oracle_hidden(points, tris, look, clip=None, tmin=1e-3):
    """Brute force of the hidden-line rule 4 over every triangle (no grid): is anything between each point and the
    viewer? With *clip* (origin, normal) a hit counts only on the kept side of the plane."""
    p = np.asarray(points, float).reshape(-1, 3)
    T = np.asarray(tris, float).reshape(-1, 3, 3)
    out = np.zeros(len(p), bool)
    if len(T) == 0 or len(p) == 0:
        return out
    d = -np.asarray(look, float)
    a, e1, e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) >= 1e-12
    a, e1, e2, pv, det = a[ok], e1[ok], e2[ok], pv[ok], det[ok]
    for i in range(0, len(p), 100):
        pp = p[i:i + 100, None, :]
        s = pp - a
        u = np.einsum("ntk,tk->nt", s, pv) / det
        q = np.cross(s, e1)
        v = q @ d / det
        t = np.einsum("ntk,tk->nt", q, e2) / det
        hit = (u >= -1e-5) & (u <= 1 + 1e-5) & (v >= -1e-5) & (u + v <= 1 + 1e-5) & (t > tmin)
        if clip is not None:
            o, n = (np.asarray(c, float) for c in clip)
            hit &= (pp + t[..., None] * d - o) @ n >= 0
        out[i:i + 100] = hit.any(axis=1)
    return out


def _occluders(ctx):
    return ctx.scene.tris(exclude_doors=ctx.spec.kind == "plan")


def _midpoints(ctx, segs, min_mm=0.2):
    keep = [(a, b) for _cls, a, b in segs
            if np.linalg.norm(ctx.to_view(np.asarray(b)) - ctx.to_view(np.asarray(a))) > min_mm]
    return np.array([(np.asarray(a) + np.asarray(b)) / 2 for a, b in keep]).reshape(-1, 3)


def _terrain(prj, z=-0.5, x0=-50.0, y0=-50.0, x1=60.0, y1=60.0):
    V = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
    return add_model(prj, "Terrain", V, np.array([[0, 1, 2], [0, 2, 3]]), source="auto:terrain")


def test_built_in_kinds_are_registered_when_sheets_is_imported():
    import postterra_sketchmapper.sheets  # noqa: F401
    for name, label in (("plan", "Plan"), ("section", "Section"), ("elevation", "Elevation"), ("site", "Site plan")):
        assert VIEW_KINDS[name].name == name and VIEW_KINDS[name].label == label
        assert VIEW_KINDS[name].available(design_box())


def test_titles_of_the_built_in_views():
    prj = design_box()
    assert build_view(prj, ViewSpec("plan", 100)).title == "GROUND FLOOR PLAN"
    assert build_view(prj, ViewSpec("plan", 100, options={"cut_above": 2.5})).title == "PLAN AT +2.50"
    assert build_view(prj, ViewSpec("section", 100)).title == "SECTION A-A"
    assert build_view(prj, ViewSpec("elevation", 100)).title == "SOUTH ELEVATION"
    assert build_view(prj, ViewSpec("elevation", 100, options={"side": "N"})).title == "NORTH ELEVATION"
    assert build_view(prj, ViewSpec("site", 100)).title == "SITE PLAN"
    assert build_view(prj, ViewSpec("site", 100)).label == "Site plan"


@pytest.mark.parametrize("make", [design_box, design_l_shape, design_courtyard, design_gable, design_two_buildings])
def test_plan_cut_matches_the_outlines_within_half_a_millimetre(make):
    prj = make()
    res, ctx = run_view(prj, ViewSpec("plan", 100))
    assert res.note == "" and res.title == "GROUND FLOOR PLAN"
    rings = []
    for b in prj.buildings:
        for ring in [b.polygon.exterior, *b.polygon.interiors]:
            xy = np.asarray(ring.coords, float)
            rings.append(ctx.to_view(np.column_stack([xy, np.zeros(len(xy))])))
    outline = MultiLineString([r.tolist() for r in rings])
    cuts = res.drawing.lines("cut")
    assert cuts
    cut_lines = MultiLineString([c.tolist() for c in cuts])
    # directed Hausdorff distance both ways, both sides densified to 0.1 mm so whole edges count, not just corners
    for a, b in ((cut_lines, outline), (outline, cut_lines)):
        pts = shapely.get_coordinates(shapely.segmentize(a, 0.1))
        assert shapely.distance(shapely.points(pts), b).max() <= 0.5


def test_wall_with_windows_plan_shows_three_piers():
    res = build_view(design_wall_with_windows(), ViewSpec("plan", 100))
    piers = [p for p in res.drawing.prims if isinstance(p, Fill) and p.cls != "dim"]  # not the chains' arrowheads
    assert len(piers) == 3 and all(p.cls == "hatch" and p.rgb == POCHE for p in piers)
    assert res.drawing.count("cut") >= 3


def _model_box():
    """A 10 x 6 x 6 m box as an imported model (models keep their poché and hatching; typed buildings do not)."""
    prj = Project()
    add_model(prj, "Block", *box_mesh(0, 0, 0, 10, 6, 6))
    return prj


def test_mass_regions_are_hatched_at_45_degrees():
    res = build_view(_model_box(), ViewSpec("plan", 100))
    hatch = res.drawing.lines("hatch")
    assert len(hatch) > 10 and not any(isinstance(p, Fill) and p.cls != "dim" for p in res.drawing.prims)
    for h in hatch:
        d = h[-1] - h[0]
        assert abs(abs(d[0]) - abs(d[1])) < 1e-6 and d[0] * d[1] > 0  # x - y = c lines
    gaps = np.sort(np.unique(np.round([h[0][0] - h[0][1] for h in hatch], 6)))
    assert np.allclose(np.diff(gaps) / np.sqrt(2), 1.5)


@pytest.mark.parametrize("make", DESIGNS)
@pytest.mark.parametrize("spec", SPECS, ids=_spec_id)
def test_no_hidden_edge_is_drawn_visible(make, spec):
    prj = make()
    segs = visible_segments(prj, spec)
    ctx = run_view(prj, spec)[1]
    assert segs and all(cls in ("outline", "detail") for cls, _a, _b in segs)
    mids = _midpoints(ctx, segs)
    assert len(mids)
    hidden = _oracle_hidden(mids, _occluders(ctx), ctx.proj.look, ctx.clip)
    assert not hidden.any(), mids[hidden][:5]


def _front_and_back():
    prj = Project()
    prj.add_building(shp_box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.add_building(shp_box(5, 10, 15, 16), 9.0, base_z=0.0)
    return prj


def test_hidden_option_draws_dashed_hidden_lines():
    prj = _front_and_back()
    plain = build_view(prj, ViewSpec("elevation", 100, options={"side": "S"}))
    assert plain.drawing.count("hidden") == 0
    spec = ViewSpec("elevation", 100, options={"side": "S", "hidden": True})
    res, ctx = run_view(prj, spec)
    assert res.drawing.count("hidden") > 0
    assert res.drawing.count("outline") == plain.drawing.count("outline")
    hid = [s for s in ctx.segments if s[0] == "hidden"]
    mids = _midpoints(ctx, hid)
    assert len(mids) and _oracle_hidden(mids, _occluders(ctx), ctx.proj.look).all()
    # the back box's bottom edge (y = 10, z = 0) is hidden behind the front box for x < 10
    bottom = [(a, b) for cls, a, b in hid if abs(a[1] - 10) < 1e-6 and abs(b[1] - 10) < 1e-6
              and abs(a[2]) < 1e-6 and abs(b[2]) < 1e-6]
    assert bottom and all(min(a[0], b[0]) >= 5 - 1e-3 and max(a[0], b[0]) <= 10 + 0.01 for a, b in bottom)


def test_elevation_sides_follow_north():
    prj = design_box()  # 10 m along x, 6 m along y
    prj.location.north = 90.0  # the drawing's +Y points east, so true north is the drawing's -X
    looks = {s: run_view(prj, ViewSpec("elevation", 100, options={"side": s}))[1].proj.look for s in "NESW"}
    assert np.allclose(looks["N"], [1, 0, 0])  # the north face: the viewer stands north and looks south
    assert np.allclose(looks["S"], [-1, 0, 0])
    assert np.allclose(looks["E"], [0, -1, 0])
    assert np.allclose(looks["W"], [0, 1, 0])
    width = {}
    for s in "NESW":
        d = build_view(prj, ViewSpec("elevation", 100, options={"side": s})).drawing
        x0, _y0, x1, _y1 = Drawing([p for p in d.prims if p.cls == "outline"]).bbox()
        width[s] = x1 - x0
    assert width["N"] == pytest.approx(60) and width["S"] == pytest.approx(60)
    assert width["E"] == pytest.approx(100) and width["W"] == pytest.approx(100)
    prj.location.north = 0.0
    assert np.allclose(run_view(prj, ViewSpec("elevation", 100, options={"side": "N"}))[1].proj.look, [0, -1, 0])


def test_section_from_the_section_tool_plane():
    for normal in ([1, 0, 0], [2, 0, 1]):  # the tool's normal is made horizontal
        res, ctx = run_view(design_box(), ViewSpec("section", 100, options={"origin": [5, 3, 0], "normal": normal}))
        assert np.allclose(ctx.proj.look, [1, 0, 0]) and np.allclose(ctx.clip[1], [1, 0, 0])
        assert len(ctx.cut.regions) == 1
        r = ctx.cut.regions[0]
        x0, y0, x1, y1 = r.polygon.bounds
        assert (x1 - x0, y1 - y0) == (pytest.approx(60), pytest.approx(60)) and r.polygon.area == pytest.approx(3600)
        assert not r.thin and res.drawing.count("hatch") == 0  # a typed building: its cut outline only
        # the kept side is where the normal points: nothing of the box's x < 5 half is drawn
        assert all(a[0] >= 5 - 1e-6 and b[0] >= 5 - 1e-6 for _c, a, b in ctx.segments)


def test_section_looks_the_way_its_side_says_and_moves_by_its_offset():
    prj = design_box()
    ctx = run_view(prj, ViewSpec("section", 100))[1]
    assert np.allclose(ctx.proj.look, [0, 1, 0]) and np.allclose(ctx.clip[0][:2], [5, 3])
    ctx = run_view(prj, ViewSpec("section", 100, options={"side": "E", "offset": 2.0}))[1]
    assert np.allclose(ctx.proj.look, [1, 0, 0]) and np.allclose(ctx.clip[0][:2], [7, 3])


def _ground(res):
    return [c for c in res.drawing.lines("cut") if np.ptp(c[:, 1]) < 1e-6 and np.ptp(c[:, 0]) > 120]


@pytest.mark.parametrize("spec", [ViewSpec("elevation", 100), ViewSpec("section", 100)], ids=_spec_id)
def test_ground_line_on_elevations_and_sections(spec):
    prj = design_box()  # 10 m wide seen from the south: -50..50 mm, the ground line 2 m past both ends
    g = _ground(build_view(prj, spec))
    assert len(g) == 1 and g[0][:, 1] == pytest.approx([0, 0])
    assert g[0][:, 0].min() == pytest.approx(-70) and g[0][:, 0].max() == pytest.approx(70)
    _terrain(prj, z=-0.5)  # a terrain larger than the view: its cut, kept to the same width
    g = _ground(build_view(prj, spec))
    assert len(g) == 1 and np.allclose(g[0][:, 1], -5)
    assert g[0][:, 0].min() == pytest.approx(-70) and g[0][:, 0].max() == pytest.approx(70)


def test_plans_do_not_draw_the_ground_and_site_plans_draw_its_outline():
    prj = design_box()
    _terrain(prj, z=-0.5)
    assert build_view(prj, ViewSpec("plan", 100)).drawing.count("cut") == build_view(
        design_box(), ViewSpec("plan", 100)).drawing.count("cut")
    segs = visible_segments(prj, ViewSpec("site", 100))
    terrain = [(a, b) for cls, a, b in segs if cls == "detail" and abs(a[2] + 0.5) < 1e-9 and abs(b[2] + 0.5) < 1e-9]
    assert len(terrain) >= 4
    assert {round(float(a[0])) for a, b in terrain} | {round(float(b[0])) for a, b in terrain} >= {-50, 60}


@pytest.mark.parametrize("kind", ["plan", "section", "elevation", "site"])
def test_built_in_view_of_deleted_items_or_an_empty_design_is_empty_with_a_note(kind):
    for prj, items in ((design_box(), {"buildings": [999]}), (Project(), None)):
        res = build_view(prj, ViewSpec(kind, 100, items=items))
        assert res.drawing.prims == [] and res.note == "Nothing to draw in this view."


def test_contributor_draws_on_site_plans_only(reg):
    def survey(ctx):
        for pid, (x, y, z) in (("P1", (2.0, 3.0, 12.3)), ("P2", (8.0, 1.0, 12.9))):
            c = ctx.to_view([x, y, z])[0]
            ctx.drawing.line("detail", [c - (0.6, 0.6), c + (0.6, 0.6)])
            ctx.drawing.line("detail", [c - (0.6, -0.6), c + (0.6, -0.6)])
            ctx.drawing.text("text", c + (1.0, 0.8), f"{pid} {z:.2f}", 1.8, align="left", valign="bottom")
        ring = ctx.to_view(np.array([[-2, -2], [12, -2], [12, 8], [-2, 8], [-2, -2]], float))
        ctx.drawing.line("detail", ring * 1.05)
        ctx.drawing.line("outline", ring)
        ctx.drawing.text("text", ring[0], "13.00", 1.8)

    reg(register_contributor(("site",), survey))
    site = build_view(design_box(), ViewSpec("site", 100))
    assert {"P1 12.30", "P2 12.90", "13.00"} <= set(site.drawing.texts())
    assert site.drawing.prims[-1].text == "13.00"  # after the site plan's own drawing
    plan = build_view(design_box(), ViewSpec("plan", 100))
    assert not any(t.startswith("P1") for t in plan.drawing.texts())


def test_door_model_is_left_out_of_plan_geometry():
    prj = design_with_door()  # a 0.9 m door panel standing in the front wall (y = -0.05 .. 0.05)
    door = next(m for m in prj.models if m.name == "Door")
    res, ctx = run_view(prj, ViewSpec("plan", 100))
    assert ctx.cut.regions and all(r.key != ("m", door.id) for r in ctx.cut.regions)
    assert len(ctx.cut.regions) == 1
    assert not any(min(a[1], b[1]) < -0.01 for _c, a, b in ctx.segments)  # nothing of the door's front face
    ys = np.concatenate([c[:, 1] for c in res.drawing.lines("cut")])
    assert ys.min() >= ctx.to_view([0, 0, 0])[0][1] - 1e-6
    elev = visible_segments(prj, ViewSpec("elevation", 100, options={"side": "S"}))
    assert any(abs(a[1] + 0.05) < 1e-6 and abs(b[1] + 0.05) < 1e-6 for _c, a, b in elev)  # elevations show it


def test_section_cut_leaves_doors_out():
    prj = design_with_door()
    door = next(m for m in prj.models if m.name == "Door")
    ctx = run_view(prj, ViewSpec("section", 100, options={"origin": [4.45, 3, 0], "normal": [1, 0, 0]}))[1]
    assert ctx.cut.regions and all(r.key != ("m", door.id) for r in ctx.cut.regions)


def test_draw_order_inside_a_view():
    prj = design_two_buildings()
    add_model(prj, "Block", *box_mesh(2, 1, 0, 8, 5, 3))  # a model: hatched where the section cuts it
    res = build_view(prj, ViewSpec("section", 100, options={"hidden": True}))
    rank = {("Fill", "hatch"): 0, ("Line", "hatch"): 1, ("Line", "detail"): 2, ("Line", "outline"): 3,
            ("Line", "hidden"): 4, ("Line", "cut"): 5,
            ("Line", "dim"): 6, ("Fill", "dim"): 6, ("Text", "dim"): 6, ("Text", "text"): 6}  # annotations last
    ranks = [rank[(type(p).__name__, p.cls)] for p in res.drawing.prims]
    assert ranks == sorted(ranks) and {1, 3, 5, 6} <= set(ranks)


def test_run_view_gives_the_result_and_its_context():
    res, ctx = run_view(design_box(), ViewSpec("plan", 100))
    assert isinstance(res, ViewResult) and isinstance(ctx, ViewContext) and ctx.drawing is res.drawing
    assert ctx.clip is not None and ctx.cut is not None and ctx.scale == 100
    assert run_view(design_box(), ViewSpec("nothing-like-it", 100))[1] is None


PLAN_AND_SECTIONS = [ViewSpec("plan", 100), ViewSpec("section", 100), ViewSpec("section", 100, options={"side": "E"}),
                     ViewSpec("section", 100, options={"hidden": True})]


def _inside_cut(ctx, tol=0.1):
    """(cls, mm) of every outline/detail span lying more than tol mm inside the view's cut regions."""
    if ctx.cut is None or not ctx.cut.regions:
        return []
    inner = shapely.union_all([r.polygon for r in ctx.cut.regions]).buffer(-tol)
    out = []
    for cls, a, b in ctx.segments:
        if cls in ("outline", "detail"):
            n = LineString(ctx.to_view(np.array([a, b]))).intersection(inner).length
            if n > 1e-3:
                out.append((cls, n, a, b))
    return out


@pytest.mark.parametrize("make", DESIGNS)
@pytest.mark.parametrize("spec", PLAN_AND_SECTIONS, ids=lambda s: _spec_id(s) + ("-hidden" if s.options.get("hidden") else ""))
def test_no_edge_is_drawn_over_the_cut_material(make, spec):
    res, ctx = run_view(make(), spec)
    assert ctx.cut is not None  # (a section between the two buildings cuts nothing)
    assert _inside_cut(ctx) == []
    drawn = sum(len(c) for c in res.drawing.lines("outline")) + sum(len(c) for c in res.drawing.lines("detail"))
    assert drawn == 2 * sum(1 for c, _a, _b in ctx.segments if c in ("outline", "detail"))


@pytest.mark.parametrize("x", [0.3, 1.0, 1.5, 3.0, 4.5])
def test_wall_sections_across_the_windows_draw_nothing_over_the_piers(x):
    spec = ViewSpec("section", 100, options={"origin": [x, 0.1, 0], "normal": [1, 0, 0]})
    assert _inside_cut(run_view(design_wall_with_windows(), spec)[1]) == []


def test_the_far_eaves_behind_a_gable_section_cut_are_hidden():
    # the gable section (looking north through y = 3) cuts the whole body: the far eaves (y = 6, z = 4) are behind it
    spec = ViewSpec("section", 100)
    segs = visible_segments(design_gable(), spec)
    eaves = [(c, a, b) for c, a, b in segs if abs(a[1] - 6) < 1e-6 and abs(b[1] - 6) < 1e-6
             and abs(a[2] - 4) < 1e-6 and abs(b[2] - 4) < 1e-6]
    assert not [e for e in eaves if e[0] != "hidden"]
    spec = ViewSpec("section", 100, options={"hidden": True})
    segs = visible_segments(design_gable(), spec)
    hid = [(a, b) for c, a, b in segs if c == "hidden" and abs(a[1] - 6) < 1e-6 and abs(b[1] - 6) < 1e-6
           and abs(a[2] - 4) < 1e-6 and abs(b[2] - 4) < 1e-6]
    assert sum(np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b in hid) > 9.0  # nearly all of its 10 m


def test_a_section_with_nothing_on_its_kept_side_is_empty_with_a_note():
    spec = ViewSpec("section", 100, options={"origin": [20, 3, 0], "normal": [1, 0, 0]})  # the box is all at x < 20
    res = build_view(design_box(), spec)
    assert res.drawing.prims == [] and res.note == "Nothing to draw in this view."


def test_a_geometry_source_with_nan_corners_does_not_stop_the_views(reg):
    V, F = box_mesh(20, 0, 0, 22, 2, 3)
    tris = np.concatenate([V[F], [[[np.nan, 0, 0], [21, 1, 1], [21, 1, 2]], [[np.nan] * 3] * 3]])

    def source(prj, items):
        return [GeomItem(("x", "bad"), "Bad", tris, feature_edges(V, F), 0.0)]

    reg(register_geometry_source(source))
    for spec in SPECS:
        res = build_view(design_box(), spec)
        assert res.drawing.prims and np.isfinite(res.drawing.bbox()).all(), spec


# ---- final review fixes -------------------------------------------------------------------------------------------

def test_typed_buildings_are_cut_as_an_outline_and_models_keep_their_poche():
    prj = design_box()
    wall = add_model(prj, "Garden wall", *box_mesh(0, -3, 0, 10, -2.8, 2))  # thin: poché
    block = add_model(prj, "Store", *box_mesh(14, 0, 0, 18, 4, 3))  # thick: hatched
    for spec in (ViewSpec("plan", 100), ViewSpec("section", 100, options={"origin": [5, 0, 0], "normal": [1, 0, 0]})):
        res, ctx = run_view(prj, spec)
        bkey = ("b", prj.buildings[0].id)
        assert any(r.key == bkey for r in ctx.cut.regions)
        building = shapely.union_all([r.polygon for r in ctx.cut.regions if r.key == bkey]).buffer(-0.2)
        others = [r for r in ctx.cut.regions if r.key != bkey]
        fills = [p for p in res.drawing.prims if isinstance(p, Fill) and p.cls == "hatch"]
        hatch = res.drawing.lines("hatch")
        assert not any(shapely.intersects(building, shapely.polygons(f.rings[0])) for f in fills), spec.kind
        assert not any(shapely.intersects(building, LineString(h)) for h in hatch), spec.kind
        if spec.kind == "plan":
            assert {r.key for r in others} == {("m", wall.id), ("m", block.id)}
            assert fills and hatch  # the wall's poché, the store's hatching
        cut = shapely.union_all([LineString(c) for c in res.drawing.lines("cut")])
        assert cut.length > 0 and shapely.distance(cut, building.exterior) < 0.5  # its cut outline is drawn
    plan = build_view(prj, ViewSpec("plan", 100))
    assert any(t.startswith("Building") for t in plan.drawing.texts())  # the label is unchanged


def test_view_kind_hooks_are_optional():
    k = _fake_kind()
    assert k.new_options is None and k.extent is None
    assert kinds.view_extent(design_box(), ViewSpec("testkind", 100)) is None  # not registered
    assert kinds.view_extent(design_box(), ViewSpec("plan", 100)) is None  # the window measures the scene


def test_view_extent_asks_the_kind(reg):
    reg(register_view_kind(ViewKind("testkind", "T", lambda *a: (_Proj(), None), lambda ctx: None, lambda ctx: "T",
                                    extent=lambda prj, spec: (120.0, spec.scale / 10))))
    assert kinds.view_extent(design_box(), ViewSpec("testkind", 200)) == (120.0, 20.0)
    reg(register_view_kind(ViewKind("testkind", "T", lambda *a: (_Proj(), None), lambda ctx: None, lambda ctx: "T",
                                    extent=lambda prj, spec: (float("nan"), 1.0))))
    assert kinds.view_extent(design_box(), ViewSpec("testkind", 200)) is None


def test_site_extent_covers_the_ground_and_contributors(reg):
    assert kinds.view_extent(Project(), ViewSpec("site", 100)) is None  # nothing to cover
    prj = design_box()
    assert kinds.view_extent(prj, ViewSpec("site", 100)) == pytest.approx((10.0, 6.0))
    _terrain(prj, z=-0.5)  # -50 .. 60
    assert kinds.view_extent(prj, ViewSpec("site", 100)) == pytest.approx((110.0, 110.0))
    reg(register_contributor(("site",), lambda ctx: None, extent=lambda prj, spec: (-50.0, -50.0, 200.0, 0.0)))
    reg(register_contributor(("plan",), lambda ctx: None, extent=lambda prj, spec: (-900.0, 0.0, 0.0, 0.0)))
    assert kinds.view_extent(prj, ViewSpec("site", 100)) == pytest.approx((250.0, 110.0))
    assert kinds.view_extent(Project(), ViewSpec("site", 100)) == pytest.approx((250.0, 50.0))  # what it draws


def test_broken_extensions_leave_a_note_on_stderr(reg, capsys):
    def bad(*a):
        raise ValueError("broken  on\npurpose")

    reg(register_contributor("*", bad))
    reg(register_chain_points(bad))
    reg(register_geometry_source(bad))
    res, ctx = run_view(design_box(), ViewSpec("plan", 100))
    assert res.drawing.prims  # the view still draws
    err = [ln for ln in capsys.readouterr().err.splitlines() if "broken on purpose" in ln]
    assert len(err) == 3 and all(ln.startswith("PostTerra sheets: ") for ln in err), err
    assert any("contributor" in ln for ln in err) and any("chain point" in ln for ln in err)
    assert any("geometry source" in ln for ln in err)
