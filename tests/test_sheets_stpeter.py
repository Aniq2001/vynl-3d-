"""Drawing sheets on the owner's real project, St Peter Church Kuching (opened read-only, never saved; skipped when it
is not on this PC): speed, the plan's cut against an independent section (trimesh), no hidden edge drawn as visible
(a brute-force oracle, itself checked on the hidden spans), no edge drawn inside cut material, and the sheet note.
The hidden-line checks run with the NumPy engine and, when this copy's _core has it, with the Rust one."""
import time

import numpy as np
import pytest
import shapely
import trimesh

import postterra_sketchmapper.sheets  # noqa: F401  (registers the built-in views)
from postterra_sketchmapper.sheets import layout, linework, paint
from postterra_sketchmapper.sheets.kinds import run_view, visible_segments
from postterra_sketchmapper.sheets.model import Sheet, ViewSpec
from sheets_fixtures import design_room_cross_wall_pilaster, stpeter_or_skip

MAX_MIDPOINTS = 400
MIN_SPAN_MM = 0.2  # spans shorter than this on paper are left out of the oracle check (the T7 ruling)
TOL_MM = 0.5
STEP_MM = 0.5  # lines are compared at points this far apart along them, not only at their corners
INSIDE_CUT_MM = 0.1  # how far inside a cut region a drawn edge may reach (view mm)
MISSING_MM2 = 0.5  # cut material (view mm^2) the drawing may leave unfilled against the per-body oracle
SECTION_N = ViewSpec("section", 100, options={"side": "N", "offset": 0})


@pytest.fixture(params=["numpy", "rust"])
def engine(request, monkeypatch):
    """The hidden-line engine the views use: NumPy (POSTTERRA_NO_RUST) or Rust (skipped when _core lacks it)."""
    if request.param == "numpy":
        monkeypatch.setenv("POSTTERRA_NO_RUST", "1")
    else:
        monkeypatch.delenv("POSTTERRA_NO_RUST", raising=False)
        if linework._rust_fn() is None:
            pytest.skip("this copy's _core has no hidden_spans")
    return request.param


# ---- helpers ------------------------------------------------------------------------------------------------------

def _oracle_hidden(points, tris, look, clip=None, tmin=1e-3, chunk=25):
    """Brute force of the hidden-line rule over every triangle (no grid, no BVH): is anything between each point and
    the viewer? With *clip* (origin, normal) a hit counts only on the kept side of the plane. (The idea of
    tests/test_sheets_views.py's oracle, in smaller chunks for 36 thousand triangles.)"""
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
    for i in range(0, len(p), chunk):
        pp = p[i:i + chunk, None, :]
        s = pp - a
        u = np.einsum("ntk,tk->nt", s, pv) / det
        q = np.cross(s, e1)
        v = q @ d / det
        t = np.einsum("ntk,tk->nt", q, e2) / det
        hit = (u >= -1e-5) & (u <= 1 + 1e-5) & (v >= -1e-5) & (u + v <= 1 + 1e-5) & (t > tmin)
        if clip is not None:
            o, n = (np.asarray(c, float) for c in clip)
            hit &= (pp + t[..., None] * d - o) @ n >= 0
        out[i:i + chunk] = hit.any(axis=1)
    return out


def _midpoints(ctx, segs, n_max=MAX_MIDPOINTS, min_mm=MIN_SPAN_MM):
    """Midpoints (world) of up to n_max drawn spans longer than min_mm on paper, picked the same way every run."""
    A = np.array([a for _c, a, _b in segs], float).reshape(-1, 3)
    B = np.array([b for _c, _a, b in segs], float).reshape(-1, 3)
    long = np.linalg.norm(ctx.to_view(B) - ctx.to_view(A), axis=1) > min_mm
    A, B = A[long], B[long]
    if len(A) > n_max:
        pick = np.sort(np.random.default_rng(11).choice(len(A), n_max, replace=False))
        A, B = A[pick], B[pick]
    return (A + B) / 2


def _points_along(lines, step=STEP_MM):
    """Points every `step` mm along view-mm polylines (their corners included)."""
    geoms = shapely.segmentize(np.array([shapely.LineString(np.asarray(c, float)) for c in lines]), step)
    return np.concatenate([shapely.get_coordinates(g) for g in geoms])


def _farthest(points, lines):
    """The largest distance (mm) from any of the points to the nearest of the polylines, and that point."""
    segs = []
    for c in lines:
        c = np.asarray(c, float)
        segs += [shapely.linestrings(np.stack([c[:-1], c[1:]], axis=1))]
    tree = shapely.STRtree(np.concatenate(segs))
    pts = shapely.points(points)
    (src, _dst), dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
    best = np.full(len(points), np.inf)
    np.minimum.at(best, src, dist)
    i = int(np.argmax(best))
    return float(best[i]), points[i]


def _trimesh_cut(prj, ctx):
    """The plan's cut, made independently: trimesh sections each drawn model at the cut height (world triangles
    straight from the model, not from the sheets code), mapped to the plan's view mm."""
    z = float(ctx.clip[0][2])
    a, k = ctx.proj.anchor, ctx.proj.k
    meshes = []
    by_id = {m.id: m for m in prj.models}
    for it in ctx.scene.items:
        if it.door:
            continue  # the plan's cut leaves doors out (they get swing symbols)
        if it.key[0] == "m":
            V, F = by_id[it.key[1]].world_mesh()
        else:  # a building (or another source): its own world triangles
            V, F = it.tris.reshape(-1, 3), np.arange(3 * len(it.tris)).reshape(-1, 3)
        meshes.append(trimesh.Trimesh(vertices=V, faces=F, process=True))
    lines = []
    for mesh in meshes:
        path = mesh.section(plane_origin=(0.0, 0.0, z), plane_normal=(0.0, 0.0, 1.0))
        if path is None:
            continue
        # every entity, open chains included (Path3D.discrete holds the closed loops only)
        for ent in path.entities:
            p = np.asarray(ent.discrete(path.vertices), float)
            assert np.allclose(p[:, 2], z, atol=1e-6)
            lines.append(np.column_stack([(p[:, 0] - a[0]) * k, (p[:, 1] - a[1]) * k]))
    return lines


def _material_oracle(prj, ctx):
    """Cut material made independently (view mm): trimesh splits each drawn model into its connected bodies and
    sections each body with the view's plane; a body's closed loops are filled even-odd (a loop inside an odd number
    of the body's other loops is a hole), and the bodies are joined.

    A face lying in the plane (St Peter's annex window sills sit exactly at the plan's cut height) is cut as the
    drawing cuts it, a hair into the side the view removes: trimesh keeps a triangle's in-plane edge when its third
    corner is on the plane's positive side, so the oracle's plane faces the removed side."""
    origin, normal = (np.asarray(v, float) for v in ctx.clip)
    normal = -normal
    by_id = {m.id: m for m in prj.models}
    filled = []
    for it in ctx.scene.items:
        if it.door:
            continue
        if it.key[0] == "m":
            V, F = by_id[it.key[1]].world_mesh()
        else:
            V, F = it.tris.reshape(-1, 3), np.arange(3 * len(it.tris)).reshape(-1, 3)
        # repair=False: by default trimesh fills a body's small holes, which would close St Peter's bottomless caps
        for body in trimesh.Trimesh(vertices=V, faces=F, process=True).split(only_watertight=False, repair=False):
            path = body.section(plane_origin=origin, plane_normal=normal)
            if path is None:
                continue
            acc = shapely.Polygon()
            for loop in path.discrete:  # the closed paths
                poly = shapely.Polygon(ctx.to_view(np.asarray(loop, float)))
                acc = acc.symmetric_difference(poly if poly.is_valid else poly.buffer(0))
            if not acc.is_empty:
                filled.append(acc)
    return shapely.union_all(filled) if filled else shapely.Polygon()


# ---- the checks ---------------------------------------------------------------------------------------------------

def test_stpeter_plan_sheet_in_under_20_s(qapp, tmp_path, engine):
    prj = stpeter_or_skip()
    t = time.perf_counter()
    sheet = Sheet(paper="A0", views=[ViewSpec("plan", 100)])
    out = paint.export_pdf(prj, [sheet], tmp_path / "p.pdf")
    took = time.perf_counter() - t
    assert took < 20.0, f"St Peter A0 plan at 1:100 took {took:.1f} s ({engine})"
    from PySide6 import QtPdf

    doc = QtPdf.QPdfDocument(None)
    doc.load(str(out))
    assert doc.status() == QtPdf.QPdfDocument.Status.Ready and doc.pageCount() == 1
    assert b"/Subtype /Image" not in out.read_bytes()


def test_stpeter_plan_cut_matches_an_independent_section():
    prj = stpeter_or_skip()
    res, ctx = run_view(prj, ViewSpec("plan", 100))
    assert ctx.proj.k == pytest.approx(10.0)  # 1:100
    assert ctx.clip[0][2] == pytest.approx(ctx.scene.lowest_base + 1.2)
    ours = res.drawing.lines("cut")
    theirs = _trimesh_cut(prj, ctx)
    assert len(ours) > 20 and len(theirs) > 20
    far, at = _farthest(_points_along(ours), theirs)
    assert far <= TOL_MM, f"a plan cut line is {far:.3f} mm from trimesh's section at view mm {at}"
    far, at = _farthest(_points_along(theirs), ours)
    assert far <= TOL_MM, f"trimesh's section is {far:.3f} mm from the plan's cut lines at view mm {at}"


@pytest.mark.parametrize("spec", [ViewSpec("plan", 100), ViewSpec("elevation", 100, options={"side": "S"}), SECTION_N],
                         ids=["plan", "south-elevation", "section-N"])
def test_stpeter_no_hidden_edge_drawn_visible(spec, engine):
    prj = stpeter_or_skip()
    ctx = run_view(prj, spec)[1]
    segs = visible_segments(prj, spec)
    assert segs and all(cls in ("outline", "detail") for cls, _a, _b in segs)
    assert len(segs) == len(ctx.segments)  # the same view both times
    mids = _midpoints(ctx, segs)
    assert 100 <= len(mids) <= MAX_MIDPOINTS
    occluders = ctx.scene.tris(exclude_doors=spec.kind == "plan")
    hidden = _oracle_hidden(mids, occluders, ctx.proj.look, ctx.clip)
    assert not hidden.any(), f"{int(hidden.sum())} of {len(mids)} drawn spans are hidden, e.g. {mids[hidden][:5]}"


@pytest.mark.parametrize("kind", ["plan", "elevation"])
def test_stpeter_oracle_finds_the_hidden_spans_hidden(kind, engine):
    """The oracle is not blind on this model: the spans drawn as hidden (options["hidden"]) are hidden to it, or lie
    under the cut material (inside a cut region, which the see-through rays of an opened solid miss)."""
    prj = stpeter_or_skip()
    spec = ViewSpec(kind, 100, options={"side": "S", "hidden": True} if kind == "elevation" else {"hidden": True})
    ctx = run_view(prj, spec)[1]
    hid = [s for s in ctx.segments if s[0] == "hidden"]
    mids = _midpoints(ctx, hid)
    assert len(mids) >= 100
    hidden = _oracle_hidden(mids, ctx.scene.tris(exclude_doors=kind == "plan"), ctx.proj.look, ctx.clip)
    if ctx.cut is not None and ctx.cut.regions:
        under = shapely.union_all([r.polygon for r in ctx.cut.regions])
        hidden |= shapely.contains_xy(under, *ctx.to_view(mids).T)
    assert hidden.all(), f"{int((~hidden).sum())} of {len(mids)} hidden spans look visible, e.g. {mids[~hidden][:5]}"


def test_stpeter_ground_level_note_has_no_minus_zero():
    """St Peter's lowest point is -3.6e-15 m: the sheet note must read +0.00, not -0.00."""
    prj = stpeter_or_skip()
    texts = layout.compose(prj, Sheet(paper="A1", views=[ViewSpec("plan", 200)])).drawing.texts()
    assert "Ground floor level ±0.00 = +0.00 m." in texts
    assert not any("-0.00" in t for t in texts)


@pytest.mark.parametrize("spec", [ViewSpec("plan", 100), SECTION_N], ids=["plan", "section-N"])
def test_stpeter_no_edge_drawn_inside_the_cut(spec, engine):
    """The cut leaves the solids open, so a ray from inside a wall can see out of it: no outline or detail span may
    lie more than 0.1 mm inside the view's cut regions (they are filled or hatched; edges there are inside material)."""
    prj = stpeter_or_skip()
    ctx = run_view(prj, spec)[1]
    assert ctx.cut is not None and ctx.cut.regions
    inner = shapely.union_all([r.polygon for r in ctx.cut.regions]).buffer(-INSIDE_CUT_MM)
    assert not inner.is_empty
    segs = [(a, b) for cls, a, b in visible_segments(prj, spec) if cls in ("outline", "detail")]
    assert segs
    va = ctx.to_view(np.array([a for a, _b in segs]))
    vb = ctx.to_view(np.array([b for _a, b in segs]))
    lines = shapely.linestrings(np.stack([va, vb], axis=1))
    shapely.prepare(inner)
    inside = shapely.length(shapely.intersection(lines, inner))
    bad = np.flatnonzero(inside > 1e-6)
    assert len(bad) == 0, (f"{len(bad)} of {len(segs)} drawn spans run inside the cut, up to {inside.max():.2f} mm, "
                           f"e.g. view mm {[np.round([va[i], vb[i]], 2).tolist() for i in bad[:3]]}")


@pytest.mark.parametrize("case", ["stpeter-plan", "stpeter-section-N", "room-cross-wall-plan"])
def test_cut_material_is_all_filled(case):
    """No cut material of the per-body oracle is left out of the drawn cut regions (one way: the oracle may miss
    material where trimesh does not close a body's loops, e.g. St Peter's porch walls). The typed room with a cross
    wall and a pilaster runs without St Peter."""
    prj = design_room_cross_wall_pilaster() if case.startswith("room") else stpeter_or_skip()
    ctx = run_view(prj, SECTION_N if case.endswith("section-N") else ViewSpec("plan", 100))[1]
    want = _material_oracle(prj, ctx)
    assert want.area > 100
    drawn = shapely.union_all([r.polygon for r in ctx.cut.regions])
    missing = want.difference(drawn)
    parts = sorted([g for g in shapely.get_parts(missing) if not g.is_empty], key=lambda g: -g.area)
    at = [np.round(g.representative_point().coords[0], 1).tolist() for g in parts[:3]]
    assert missing.area <= MISSING_MM2, f"{missing.area:.1f} of {want.area:.0f} mm2 of cut material unfilled at {at}"


def test_stpeter_annex_walls_with_their_sills_at_the_cut_are_filled():
    """The annex (model 7) has window sills exactly at the plan's cut height and wall skins open at the windows: its
    north, south and east walls are filled (section.py cuts a hair below the sills where the cut above does not
    close)."""
    prj = stpeter_or_skip()
    ctx = run_view(prj, ViewSpec("plan", 100))[1]
    annex = shapely.union_all([r.polygon for r in ctx.cut.regions if r.key == ("m", 7)])
    for x, y in ((436.4, -33.3), (437.5, 30.7), (471.5, -20.0)):  # view mm at 1:100: south, north and east wall
        assert annex.contains(shapely.Point(x, y)), (x, y)
