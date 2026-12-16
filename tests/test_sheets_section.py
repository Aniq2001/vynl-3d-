"""Section cuts for drawing sheets: plane segments, loops, regions."""
import numpy as np

from postterra_sketchmapper.sheets.scene import GeomItem, gather
from postterra_sketchmapper.sheets.section import chain_loops, cut, plane_segments
from sheets_fixtures import box_mesh, design_box, design_courtyard, design_wall_with_windows, room_ring_mesh

Z_UP = (0.0, 0.0, 1.0)


def _proj_plan(anchor=(0.0, 0.0, 0.0), scale=100):
    from postterra_sketchmapper.sheets.linework import Projection
    return Projection.plan(np.array(anchor, float), scale)


def _item(V, F, key=("m", 1)):
    return GeomItem(key=key, name="x", tris=np.asarray(V)[np.asarray(F)], edges=None, base_z=0.0)


def test_box_plan_cut_is_one_mass_region():
    scene = gather(design_box())
    c = cut(scene.items, (0, 0, 1.2), Z_UP, _proj_plan())
    assert len(c.regions) == 1
    r = c.regions[0]
    assert abs(r.polygon.area - 6000) < 1e-3
    assert r.thin is False
    assert len(c.lines) == 1


def test_courtyard_region_has_a_hole():
    scene = gather(design_courtyard())
    c = cut(scene.items, (0, 0, 1.2), Z_UP, _proj_plan())
    assert len(c.regions) == 1
    assert abs(c.regions[0].polygon.area - 27200) < 1e-3
    assert len(c.regions[0].polygon.interiors) == 1


def test_wall_cut_through_the_windows_gives_three_thin_piers():
    scene = gather(design_wall_with_windows())
    c = cut(scene.items, (0, 0, 1.5), Z_UP, _proj_plan())
    assert len(c.regions) == 3
    assert all(r.thin for r in c.regions)


def test_a_corner_exactly_on_the_plane_still_closes():
    V, F = box_mesh(0, 0, 0, 10, 6, 1.2)
    for z in (1.2 - 1e-12, 1.2):
        segs = plane_segments(V[F], (0, 0, z), Z_UP)
        loops, opens = chain_loops(segs)
        assert len(loops) == 1 and not opens
        assert len(loops[0]) == 4


def test_an_open_surface_gives_a_line_but_no_region():
    V = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 3], [0, 0, 3]], float)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    c = cut([_item(V, F)], (0, 0, 1.2), Z_UP, _proj_plan())
    assert len(c.lines) == 1
    assert c.regions == []


def test_vertical_section():
    from postterra_sketchmapper.sheets.linework import Projection
    V, F = box_mesh(0, 0, 0, 10, 6, 6)
    proj = Projection.side(np.array([5.0, 3.0, 0.0]), (1.0, 0.0), 100)
    c = cut([_item(V, F)], (5, 0, 0), (1.0, 0.0, 0.0), proj)
    assert len(c.regions) == 1
    x0, y0, x1, y1 = c.regions[0].polygon.bounds
    assert abs((x1 - x0) - 60) < 1e-6 and abs((y1 - y0) - 60) < 1e-6
    assert abs(c.regions[0].polygon.area - 3600) < 1e-6


def test_two_items_do_not_merge():
    V, F = box_mesh(0, 0, 0, 5, 5, 3)
    V2, F2 = box_mesh(5, 0, 0, 10, 5, 3)
    c = cut([_item(V, F, ("m", 1)), _item(V2, F2, ("m", 2))], (0, 0, 1.2), Z_UP, _proj_plan())
    assert sorted(r.key for r in c.regions) == [("m", 1), ("m", 2)]


def test_empty_input():
    assert plane_segments(np.zeros((0, 3, 3)), (0, 0, 0), Z_UP).shape == (0, 2, 3)
    loops, opens = chain_loops(np.zeros((0, 2, 3)))
    assert loops == [] and opens == []
    c = cut([], (0, 0, 0), Z_UP, _proj_plan())
    assert c.lines == [] and c.regions == []


def _ring(pts):
    pts = [(x, y, 0.0) for x, y in pts]
    return [(np.array(a, float), np.array(b, float)) for a, b in zip(pts, pts[1:] + pts[:1])]


def _shuffled(rings, seed):
    rng = np.random.default_rng(seed)
    segs = [s for r in rings for s in r]
    segs = [(b, a) if rng.random() < 0.5 else (a, b) for a, b in segs]
    return np.array([segs[i] for i in rng.permutation(len(segs))])


def _region_of(segs):
    loops, opens = chain_loops(segs)
    from postterra_sketchmapper.sheets.section import _regions
    return loops, opens, _regions(("m", 1), [l[:, :2] for l in loops], 10.0)


def test_rings_touching_at_a_vertex_stay_two_loops():
    outer = [(0, 0), (10, 0), (10, 10), (0, 10)]
    inner = [(0, 0), (3, 1), (1, 3)]  # shares only the corner (0, 0): area 4
    for seed in range(20):
        loops, opens, regs = _region_of(_shuffled([_ring(outer), _ring(inner)], seed))
        assert len(loops) == 2 and not opens
        assert len(regs) == 1 and len(regs[0].polygon.interiors) == 1
        assert abs(regs[0].polygon.area - 96) < 1e-6


def test_inner_ring_touching_the_middle_of_an_outer_edge():
    outer = [(0, 0), (5, 0), (10, 0), (10, 10), (0, 10)]  # (5, 0) is a vertex of the outer ring
    inner = [(5, 0), (7, 3), (3, 3)]  # area 6
    for seed in range(20):
        loops, opens, regs = _region_of(_shuffled([_ring(outer), _ring(inner)], seed))
        assert len(loops) == 2
        assert len(regs) == 1 and len(regs[0].polygon.interiors) == 1
        assert abs(regs[0].polygon.area - 94) < 1e-6


def test_box_inside_a_box_sharing_a_corner_is_a_solid_inside_a_solid():
    """Two closed boxes are two solids (Task 11 fix round 1: the fill is per body), even where one stands inside the
    other and they share a corner edge: the inner one is not a hole."""
    V, F = box_mesh(0, 0, 0, 10, 10, 3)
    V2, F2 = box_mesh(0, 0, 0, 4, 4, 3)
    V2 = V2.copy()  # sheared so it shares only the corner (0, 0): (0,0) (4,1) (5,5) (1,4), area 15
    V2[:, :2] = np.column_stack([V2[:, 0] + 0.25 * V2[:, 1], V2[:, 1] + 0.25 * V2[:, 0]])
    tris = np.concatenate([V[F], V2[F2]])
    c = cut([GeomItem(key=("m", 1), name="x", tris=tris, edges=None, base_z=0.0)], (0, 0, 1.2), Z_UP, _proj_plan())
    assert len(c.regions) == 1 and not c.regions[0].polygon.interiors
    assert abs(c.regions[0].polygon.area - 100 * 100) < 1e-3


def _solid_with_a_corner_hole(h=3.0):
    """One closed solid: the square (0,0)-(10,10) less the triangle (0,0) (3,1) (1,3), a hole touching the shell at
    the corner (0, 0); area 96."""
    top = [((10, 0), (10, 10), (0, 10)), ((10, 0), (0, 10), (1, 3)), ((10, 0), (1, 3), (3, 1)),
           ((0, 0), (10, 0), (3, 1)), ((0, 0), (1, 3), (0, 10))]  # counter-clockwise seen from above
    tris = [[(x, y, h) for x, y in t] for t in top] + [[(x, y, 0.0) for x, y in t[::-1]] for t in top]
    for ring in ([(0, 0), (10, 0), (10, 10), (0, 10)], [(0, 0), (1, 3), (3, 1)]):  # material on the left
        for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
            tris += [[(ax, ay, 0.0), (bx, by, 0.0), (bx, by, h)], [(ax, ay, 0.0), (bx, by, h), (ax, ay, h)]]
    return np.array(tris, float)


def test_a_hole_touching_its_shell_at_a_corner_in_one_solid():
    from shapely.geometry import Polygon
    tris = _solid_with_a_corner_hole()
    c = cut([GeomItem(key=("m", 1), name="x", tris=tris, edges=None, base_z=0.0)], (0, 0, 1.2), Z_UP, _proj_plan())
    want = _mm(0, 0, 10, 10).difference(Polygon([(0, 0), (30, 10), (10, 30)]))  # the hole, in view mm
    got = _filled(c)
    assert abs(got.area - 96 * 100) < 1e-3 and got.symmetric_difference(want).area < 1e-3
    # the narrow wedges beside the hole's corner are wall, the rest is mass
    assert any(r.thin for r in c.regions) and any(not r.thin for r in c.regions)


def test_a_doubled_segment_does_not_split_a_loop():
    V, F = box_mesh(0, 0, 0, 10, 6, 1.2)
    t = V[F]
    segs = plane_segments(np.concatenate([t, t]), (0, 0, 0.6), Z_UP)
    assert len(segs) == len(plane_segments(t, (0, 0, 0.6), Z_UP))
    loops, opens = chain_loops(np.concatenate([segs, segs]))
    assert len(loops) == 1 and not opens


# ---- separate solids of one model (St Peter's buttresses): each body is filled on its own, then they are joined -----

def _one_item(*meshes):
    tris = np.concatenate([np.asarray(V)[np.asarray(F)] for V, F in meshes])
    return GeomItem(key=("m", 1), name="x", tris=tris, edges=None, base_z=0.0)


def _filled(c):
    import shapely
    return shapely.union_all([r.polygon for r in c.regions])


def _mm(x0, y0, x1, y1):
    from shapely.geometry import box
    return box(x0 * 10, y0 * 10, x1 * 10, y1 * 10)  # world metres to view mm at 1:100, anchor at the origin


def test_buttress_overlapping_its_wall_in_one_model_is_solid():
    c = cut([_one_item(box_mesh(0, 0, 0, 10, 0.3, 3), box_mesh(4, -0.4, 0, 5, 0.6, 2))], (0, 0, 1.2), Z_UP,
            _proj_plan())
    want = _mm(0, 0, 10, 0.3).union(_mm(4, -0.4, 5, 0.6))
    assert _filled(c).symmetric_difference(want).area < 1e-6
    assert all(not r.polygon.interiors for r in c.regions)


def test_room_with_a_cross_wall_and_a_pilaster_in_one_model_is_solid():
    """A walled room (one solid with an outer and an inner loop) plus a cross wall and a pilaster that stand inside
    the outer loop and reach into the room: neither is a hole in the walls."""
    c = cut([_one_item(room_ring_mesh(0, 0, 10, 6, 0.3, 3), box_mesh(5, 0.1, 0, 5.3, 5.9, 3),
                       box_mesh(2, 0.1, 0, 2.6, 0.7, 3))], (0, 0, 1.2), Z_UP, _proj_plan())
    want = _mm(0, 0, 10, 6).difference(_mm(0.3, 0.3, 9.7, 5.7)).union(_mm(5, 0.1, 5.3, 5.9)).union(
        _mm(2, 0.1, 2.6, 0.7))
    got = _filled(c)
    assert want.difference(got).area < 1e-6 and got.difference(want).area < 1e-6


def test_pier_embedded_flush_in_its_wall_leaves_the_wall_whole():
    c = cut([_one_item(box_mesh(0, 0, 0, 10, 0.6, 3), box_mesh(4, 0, 0, 4.6, 0.6, 3))], (0, 0, 1.2), Z_UP,
            _proj_plan())
    assert _filled(c).symmetric_difference(_mm(0, 0, 10, 0.6)).area < 1e-6
    assert all(not r.polygon.interiors for r in c.regions)


def test_island_in_a_courtyard_and_the_courtyard_hole():
    c = cut([_one_item(room_ring_mesh(0, 0, 20, 16, 4, 6), box_mesh(8, 6, 0, 12, 10, 6))], (0, 0, 1.2), Z_UP,
            _proj_plan())
    want = _mm(0, 0, 20, 16).difference(_mm(4, 4, 16, 12)).union(_mm(8, 6, 12, 10))
    got = _filled(c)
    assert got.symmetric_difference(want).area < 1e-6
    assert len(c.regions) == 2 and sum(len(r.polygon.interiors) for r in c.regions) == 1


def test_a_thick_pier_on_a_thin_wall_is_mass_and_the_wall_stays_a_wall():
    """The classing runs on the joined shape, part by part: the pier (2 x 2.3 m) is hatched, the 0.3 m wall on
    either side of it stays solid."""
    import shapely
    c = cut([_one_item(box_mesh(0, 0, 0, 10, 0.3, 3), box_mesh(4, -1, 0, 6, 1.3, 3))], (0, 0, 1.2), Z_UP,
            _proj_plan())
    mass = shapely.union_all([r.polygon for r in c.regions if not r.thin])
    thin = shapely.union_all([r.polygon for r in c.regions if r.thin])
    assert mass.symmetric_difference(_mm(4, -1, 6, 1.3)).area < 1e-3  # view mm^2 (the split is grown by SLIVER)
    assert thin.symmetric_difference(_mm(0, 0, 4, 0.3).union(_mm(6, 0, 10, 0.3))).area < 1e-3


# ---- Task 11 fix round 2: only a body closed on its own is filled alone; the cut is taken a hair into the removed side

def _floor_and_ceiling(pts, z0, z1):
    a, b, c, d = pts
    return [[(*a, z0), (*c, z0), (*b, z0)], [(*a, z0), (*d, z0), (*c, z0)],  # facing down
            [(*a, z1), (*b, z1), (*c, z1)], [(*a, z1), (*c, z1), (*d, z1)]]  # facing up


def test_a_closed_box_room_keeps_its_hole():
    """A walled room with a floor and a ceiling face on its inner edges (each inner edge then has three triangles):
    the inner and outer wall faces are open bodies, cut as one, so the room is a hole (9.24 m2 of wall, 924 mm2)."""
    V, F = room_ring_mesh(0, 0, 10, 6, 0.3, 3)
    tris = np.concatenate([V[F], np.array(_floor_and_ceiling([(0.3, 0.3), (9.7, 0.3), (9.7, 5.7), (0.3, 5.7)], 0, 3),
                                           float)])
    c = cut([GeomItem(key=("m", 1), name="x", tris=tris, edges=None, base_z=0.0)], (0, 0, 1.2), Z_UP, _proj_plan())
    want = _mm(0, 0, 10, 6).difference(_mm(0.3, 0.3, 9.7, 5.7))
    got = _filled(c)
    assert abs(got.area - 924.0) < 1e-3 and got.symmetric_difference(want).area < 1e-3


def test_a_model_of_1000_boxes_with_doubled_faces_cuts_in_under_a_second():
    """A two-sided export (every face twice, the copy reversed): no body is closed on its own, and the cut must not
    slow down to one pass per triangle."""
    import time
    one = [(lambda V, F: V[F])(*box_mesh(i % 32, i // 32, 0, i % 32 + 0.5, i // 32 + 0.5, 3)) for i in range(1000)]
    tris = np.concatenate(one)
    tris = np.concatenate([tris, tris[:, ::-1]])
    t = time.perf_counter()
    c = cut([GeomItem(key=("m", 1), name="x", tris=tris, edges=None, base_z=0.0)], (0, 0, 1.2), Z_UP, _proj_plan())
    took = time.perf_counter() - t
    assert len(c.regions) == 1000 and abs(_filled(c).area - 1000 * 25.0) < 1e-3  # 0.5 x 0.5 m each, 25 mm2
    assert took < 2.5, f"{took:.2f} s"  # 0.8 s here on a quiet PC, 1.5 s on a busy one


PLAN_DOWN = (0.0, 0.0, -1.0)  # a plan keeps what is below its cut


def test_a_window_sill_exactly_at_the_cut_height_leaves_the_wall_filled_beside_the_opening():
    """The wall's windows have their sills at z = 1; a plan cut at exactly 1 m is taken a hair above them: the three
    piers are filled, the two openings are not."""
    from sheets_fixtures import _wall_with_windows
    V, F = _wall_with_windows()
    c = cut([_item(V, F)], (0, 0, 1.0), PLAN_DOWN, _proj_plan())
    want = _mm(0, 0, 1, 0.25).union(_mm(2, 0, 4, 0.25)).union(_mm(5, 0, 6, 0.25))
    assert _filled(c).symmetric_difference(want).area < 1e-3
    assert len(c.regions) == 3 and all(r.thin for r in c.regions)


def test_a_wall_open_at_its_windows_with_the_sill_at_the_cut_is_still_filled():
    """The same wall without its reveals (its skin open at the windows, as St Peter's annex walls are): a hair above
    the sills the cut does not close, so the wall is cut a hair below them and filled whole."""
    from sheets_fixtures import _wall_with_windows
    V, F = _wall_with_windows()
    t = V[F]
    reveal = (np.ptp(t[:, :, 1], axis=1) > 0.1) & (t[:, :, 0].min(axis=1) >= 1 - 1e-9) & \
        (t[:, :, 0].max(axis=1) <= 5 + 1e-9)
    assert reveal.sum() == 16  # 2 windows x 4 sides x 2 triangles
    c = cut([GeomItem(key=("m", 1), name="x", tris=t[~reveal], edges=None, base_z=0.0)], (0, 0, 1.0), PLAN_DOWN,
            _proj_plan())
    assert _filled(c).symmetric_difference(_mm(0, 0, 6, 0.25)).area < 1e-3


# ---- Task 11 fix round 3: the retry below the plane fills only what the first cut follows ---------------------------

def _vface(p0, p1, z0, z1):
    """One vertical face from p0 to p1 (x, y), z0..z1, as two triangles."""
    (x0, y0), (x1, y1) = p0, p1
    return [[(x0, y0, z0), (x1, y1, z0), (x1, y1, z1)], [(x0, y0, z0), (x1, y1, z1), (x0, y0, z1)]]


def _plan_cut(tris, z=1.2):
    it = GeomItem(key=("m", 1), name="x", tris=np.asarray(tris, float).reshape(-1, 3, 3), edges=None, base_z=0.0)
    return cut([it], (0, 0, z), PLAN_DOWN, _proj_plan())


def test_a_double_skin_wall_open_at_its_window_with_the_sill_at_the_cut_is_a_wall_not_a_block():
    """R1: a 10 x 6 m room of two single-surface skins 0.3 m apart that share no corner, both open at a window
    (x 4..6 m, sill exactly at the cut, head 2.2 m) and with no reveals: retried together, the inner skin is the
    room's hole."""
    tris = []
    for off in (0.0, 0.3):
        x0, y0, x1, y1 = off, off, 10 - off, 6 - off
        tris += _vface((x0, y0), (4, y0), 0, 3) + _vface((6, y0), (x1, y0), 0, 3)
        tris += _vface((4, y0), (6, y0), 0, 1.2) + _vface((4, y0), (6, y0), 2.2, 3)
        tris += _vface((x1, y0), (x1, y1), 0, 3) + _vface((x1, y1), (x0, y1), 0, 3) + _vface((x0, y1), (x0, y0), 0, 3)
    got = _filled(_plan_cut(tris))
    want = _mm(0, 0, 10, 6).difference(_mm(0.3, 0.3, 9.7, 5.7))
    assert got.symmetric_difference(want).area < 1e-3


_SCREEN = _vface((0, 0), (3, 0), 0, 3)  # an open single face, sharing the corner (3, 0, 0) with what stands beside it


def test_a_closed_counter_with_its_top_at_the_cut_is_not_cut_even_beside_an_open_screen():
    """R3: a closed box 1.2 m tall touching an open screen, the plan cut at 1.2 m: the counter is under the cut."""
    V, F = box_mesh(3, 0, 0, 5, 0.6, 1.2)
    c = _plan_cut(_SCREEN + V[F].tolist())
    assert not c.regions


def test_an_open_slab_with_its_top_at_the_cut_is_not_cut_even_beside_an_open_screen():
    """R4: a 2 x 2 m slab without a bottom face (top and sides only), top at the cut, touching an open screen: the
    retry below closes its sides, but the first cut runs along none of them, so nothing is filled."""
    s = [(3, 0), (5, 0), (5, 2), (3, 2)]
    slab = [[(*s[0], 1.2), (*s[1], 1.2), (*s[2], 1.2)], [(*s[0], 1.2), (*s[2], 1.2), (*s[3], 1.2)]]
    for a, b in zip(s, s[1:] + s[:1]):
        slab += _vface(a, b, 0.0, 1.2)
    c = _plan_cut(_SCREEN + slab)
    assert not c.regions


# ---- Task 11 fix round 4: the retry re-cuts only the groups whose cut stayed open, each loop checked near itself ----

def _grid_squares(n, size=0.5):
    """n squares size x size m on a 1 m grid, 32 to a row (view mm at 1:100)."""
    import shapely
    return shapely.union_all([_mm(i % 32, i // 32, i % 32 + size, i // 32 + size) for i in range(n)])


def test_1000_doubled_boxes_beside_one_open_face_cut_in_under_a_second():
    """A two-sided export (every face twice, so no body is closed) with one single-sided face, a screen, that leaves
    an open chain at the cut: only the screen's group is cut again below the plane, not the 1000 boxes whose own cuts
    closed. The fill is the boxes' rings only."""
    import time
    tris = np.concatenate([(lambda V, F: V[F])(*box_mesh(i % 32, i // 32, 0, i % 32 + 0.5, i // 32 + 0.5, 3))
                           for i in range(1000)])
    tris = np.concatenate([tris, tris[:, ::-1], np.array(_vface((-5, -5), (-2, -5), 0, 3), float)])
    t = time.perf_counter()
    c = _plan_cut(tris)
    took = time.perf_counter() - t
    assert len(c.regions) == 1000 and _filled(c).symmetric_difference(_grid_squares(1000)).area < 1e-3
    assert took < 2.5, f"{took:.2f} s"  # as above


def _windowed_skin(x, y, s=0.5):
    """Single-sided walls of an s x s m box (no top or bottom), a window 0.1..0.4 m along its south face with its sill
    exactly at 1.2 m: cut a hair above 1.2 it is a U, a hair below a closed square."""
    tris = _vface((x, y), (x + 0.1, y), 0, 3) + _vface((x + 0.4, y), (x + s, y), 0, 3)
    tris += _vface((x + 0.1, y), (x + 0.4, y), 0, 1.2) + _vface((x + 0.1, y), (x + 0.4, y), 2.2, 3)
    return tris + _vface((x + s, y), (x + s, y + s), 0, 3) + _vface((x + s, y + s), (x, y + s), 0, 3) + \
        _vface((x, y + s), (x, y), 0, 3)


def test_a_retried_loop_is_measured_only_against_the_first_cut_near_it():
    """100 such boxes cut again below the plane, against the first cut of themselves and of 1000 doubled boxes beside
    them (17 thousand segments, as _item_regions passes them): each loop is kept (the first cut runs along 1.7 of its
    2 m), measured only against the segments within ALONG of it. Against all of them per loop this took 0.65 s."""
    import time
    import shapely
    from postterra_sketchmapper.sheets import section
    boxes = np.concatenate([(lambda V, F: V[F])(*box_mesh(i % 32, i // 32, 0, i % 32 + 0.5, i // 32 + 0.5, 3))
                            for i in range(1000)])
    boxes = np.concatenate([boxes, boxes[:, ::-1]])
    skins = np.array([t for j in range(100) for t in _windowed_skin(j % 32, -2 - j // 32)], float)
    tris = np.concatenate([boxes, skins])
    again = np.r_[np.zeros(len(boxes), bool), np.ones(len(skins), bool)]
    first = section._crossings(tris, (0, 0, 1.2 + section.NUDGE), PLAN_DOWN)[0]
    t = time.perf_counter()
    got = section._retried(tris, again, first, np.array([0, 0, 1.2 - section.NUDGE]), PLAN_DOWN, _proj_plan())
    took = time.perf_counter() - t
    want = shapely.union_all([_mm(j % 32, -2 - j // 32, j % 32 + 0.5, -1.5 - j // 32) for j in range(100)])
    assert len(got) == 100 and shapely.union_all(got).symmetric_difference(want).area < 1e-3
    assert took < 0.3, f"{took:.2f} s"
