"""The Church kind of the design library (design_church.py), copied from the user's drawing sheet: a budded cross,
a cross finial, a crocketed pinnacle, a fleur-de-lis cresting, a wheel rose window, a trefoil window and a double
flying buttress; the kind also shows the Gothic pieces, and its windows are round openings in the wall."""
import math

import numpy as np
import pytest
import shapely
import shiboken6
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon, box

from postterra_sketchmapper import design_church as dc
from postterra_sketchmapper import design_gothic as dg
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import _polygons

CHURCH = ("cross_budded", "cross_finial", "pinnacle_crocketed", "cresting_fleur", "window_rose_foiled",
          "window_trefoil", "flying_buttress_double")


def _block(w=12.0, d=8.0, h=9.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), h)
    return prj, b.id


def _all(parts):
    return np.vstack([p.vertices for p in parts])


def _pieces(part) -> int:
    """How many separate closed pieces a part is made of."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[0]


# ------------------------------------------------------------------ the kind
def test_the_church_kind_has_the_sheet_then_the_gothic_pieces():
    assert ds.CATEGORIES[11] == "Church"  # the Sarawak kinds come after it
    own = [d.key for d in ds.DESIGNS if d.category == "Church"]
    assert tuple(own[:len(CHURCH)]) == CHURCH  # original sheet pieces come first, followed by Sarawak church pieces
    gothic = tuple(d.key for d in dg.DESIGNS)
    assert tuple(d.key for d in ds.in_category("Church")) == tuple(own) + gothic
    assert ds.design("window_lancet").category == "Windows"  # the Gothic pieces stay in their own kinds too
    assert "window_lancet" in [d.key for d in ds.in_category("Windows")]
    assert {"window_rose_foiled", "window_trefoil"} <= ds.ROUND
    for key in ("window_rose_foiled", "window_trefoil"):
        ring = ds.opening_outline(key, 2.0, 2.0)
        assert len(ring) == 48 and Polygon(ring).area == pytest.approx(math.pi, rel=0.01)
        assert ring[0] == pytest.approx((0.0, 0.0))  # from the bottom, like every opening


def test_the_designs_panel_shows_the_church_kind(qapp):
    from postterra_sketchmapper.ui.designs_panel import ICON, DesignsPanel, _draw_design

    panel = DesignsPanel()
    assert "Church" in panel.kind_buttons
    panel.kind_buttons["Church"].click()
    assert panel.kind == "Church" and panel.key == "cross_budded"
    assert panel.shown() == [d.key for d in ds.in_category("Church")]
    panel.pick("window_lancet")  # a Gothic tile in the Church kind: the kind stays
    assert panel.kind == "Church" and panel.key == "window_lancet" and panel.shown()[0] == "cross_budded"
    panel.pick("pinnacle_crocketed")
    assert set(panel.boxes) == {"width", "height"} and panel.turn is not None
    assert set(CHURCH) <= {d.key for d in panel.find("church")}
    assert {"cross_budded", "cross_finial"} <= {d.key for d in panel.find("cross")}
    assert {"window_rose", "window_rose_foiled"} <= {d.key for d in panel.find("rose window")}
    for key in CHURCH:
        img = _draw_design(key, ICON, 2.0)
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.04, key  # something is drawn
    panel.deleteLater()


def test_long_names_wrap_so_no_kind_widens_the_panel(qapp):
    """'Double flying buttress' on one line made the Church kind 384 px wide in a panel with 347 px of room."""
    from postterra_sketchmapper.ui.designs_panel import DesignsPanel, tile_text

    assert tile_text("Double flying buttress") == "Double flying\nbuttress"
    assert tile_text("Fleur-de-lis cresting") == "Fleur-de-lis\ncresting"
    assert tile_text("Budded cross") == "Budded cross" and tile_text("Two-storey house") == "Two-storey house"
    assert all(max(len(s) for s in tile_text(d.name).split("\n")) <= 16 for d in ds.DESIGNS if " " in d.name)
    # measured in the app's own font and style: with no look on yet (this test run alone) a hidden run has no fonts
    # and every letter is a box of one width, so a name too wide in the real app went unseen
    from postterra_sketchmapper.sketchup_shapes import ensure_font
    from postterra_sketchmapper.ui import theme
    from postterra_sketchmapper.ui.appearance import preset

    ensure_font("Segoe UI")
    before = qapp.styleSheet()
    qapp.setStyleSheet(theme.stylesheet(preset("light")))
    panel = DesignsPanel()
    widths = {}
    try:
        for kind in ds.CATEGORIES:
            panel.show_kind(kind, clear_search=True)
            panel.grid.invalidate()
            panel.grid.activate()
            widths[kind] = panel.grid.minimumSize().width()
            assert all(panel.tiles[k].name == ds.BY_KEY[k].name for k in panel.shown())
    finally:
        # gone before the look is cleared: a panel still waiting to be deleted then is read again, after it was freed,
        # at a later change of look, which crashed the whole run (the app itself never clears its look)
        shiboken6.delete(panel)
        qapp.setStyleSheet(before)
    assert max(widths.values()) <= 1.1 * widths["Buildings"], widths


# ------------------------------------------------------------------ the pieces
def test_the_budded_cross_stands_on_its_plinth_or_up_on_a_shaft():
    v = ds.design("cross_budded").values({"height": 2.0, "thick": 0.2})
    parts = ds.build("cross_budded", v)
    names = [p.name for p in parts]
    assert names == ["Budded cross plinth", "Budded cross cross", "Budded cross buds", "Budded cross ring",
                     "Budded cross ribs"]
    V = _all(parts)
    assert V[:, 2].min() == pytest.approx(0.0) and V[:, 2].max() == pytest.approx(0.34 * 2 + 2.0 - 0.04)
    cross = _all([p for p in parts if p.name != "Budded cross plinth"])
    assert np.ptp(cross[:, 0]) == pytest.approx(0.8 * 2.0, rel=0.01)  # the buds reach 0.4 x its height each side
    buds = next(p for p in parts if p.name.endswith("buds"))
    assert _pieces(buds) == 6  # three clusters: each a bud plate and the raised rims on it
    up = _all(ds.build("cross_budded", dict(v, shaft=3.0)))
    assert up[:, 2].max() == pytest.approx(V[:, 2].max() + 3.0)
    assert {"Budded cross shaft", "Budded cross collars"} <= {p.name for p in ds.build("cross_budded", dict(v, shaft=3))}


def test_the_cross_finial_has_two_crosses_crossing():
    parts = ds.build("cross_finial", {"height": 1.6, "thick": 0.1})
    names = {p.name for p in parts}
    assert {"Cross finial cross", "Cross finial cross across", "Cross finial leaves", "Cross finial shaft"} <= names
    V = _all(parts)
    assert V[:, 2].max() == pytest.approx(1.6) and V[:, 2].min() == pytest.approx(0.0)
    a = _all([p for p in parts if p.name == "Cross finial cross"])
    b = _all([p for p in parts if p.name == "Cross finial cross across"])
    assert np.ptp(a[:, 0]) > 3 * np.ptp(a[:, 1]) and np.ptp(b[:, 1]) > 3 * np.ptp(b[:, 0])  # one each way
    leaves = next(p for p in parts if p.name == "Cross finial leaves")
    assert _pieces(leaves) == 4


def test_a_cross_clicked_on_a_pitched_roof_goes_on_the_ridge():
    prj = Project()
    g = prj.add_building(box(0, 0, 10, 20), 9.0, base_z=0.0)
    ds.apply_roof(prj, "roof_gable", g.id, {"pitch": 50})
    h = prj.add_building(box(20, 0, 30, 20), 9.0, base_z=0.0)
    ds.apply_roof(prj, "roof_hip", h.id, {"pitch": 30})
    flat = prj.add_building(box(40, 0, 44, 4), 16.0, base_z=0.0)
    ridge = prj.building(g.id).top_z
    a = math.radians(50)
    n = np.array([-math.sin(a), 0.0, math.cos(a)])  # the slope facing -x

    def hit(bid, pos, normal):
        return {"bid": bid, "pos": np.array(pos, float), "normal": np.array(normal, float)}

    on = dc.snap_to_ridge(prj, "cross_finial", hit(g.id, (2, 0.8, 9 + 2 * math.tan(a)), n))
    assert np.allclose(on, (5.0, 0.0, ridge))  # near the gable end: on its apex
    on = dc.snap_to_ridge(prj, "cross_budded", hit(g.id, (2, 9.0, 9 + 2 * math.tan(a)), n))
    assert np.allclose(on, (5.0, 9.0, ridge))  # up the slope, onto the ridge
    on = dc.snap_to_ridge(prj, "cross_budded", hit(g.id, (8, 19.0, 9 + 2 * math.tan(a)), n * (-1, 1, 1)))
    assert np.allclose(on, (5.0, 20.0, ridge))  # the other slope, the other gable
    b = math.radians(30)
    on = dc.snap_to_ridge(prj, "cross_finial", hit(h.id, (22, 10, 9 + 2 * math.tan(b)), (-math.sin(b), 0, math.cos(b))))
    assert on[0] == pytest.approx(25.0) and on[1] == pytest.approx(10.0) and on[2] == pytest.approx(
        prj.building(h.id).top_z)
    assert dc.snap_to_ridge(prj, "pinnacle_crocketed", hit(g.id, (2, 9.0, 12.0), n)) is None  # not a cross
    assert dc.snap_to_ridge(prj, "cross_finial", hit(g.id, (5, 0, 12), (0, -1, 0))) is None  # a wall
    assert dc.snap_to_ridge(prj, "cross_finial", hit(flat.id, (42, 2, 16), (0, 0, 1))) is None  # a flat top
    assert dc.snap_to_ridge(prj, "cross_finial", {**hit(g.id, (2, 9, 12), n), "bid": None}) is None


def test_the_crocketed_pinnacle_has_crockets_up_its_edges():
    parts = ds.build("pinnacle_crocketed", {"width": 1.0, "height": 3.2})
    by = {p.name.split("pinnacle ")[1]: p for p in parts}
    assert {"drum", "needle", "crockets", "knot", "cross"} <= set(by)
    V = _all(parts)
    assert V[:, 2].max() == pytest.approx(3.2) and V[:, 2].min() == pytest.approx(0.0)
    n = _pieces(by["crockets"])
    assert n % 4 == 0 and n >= 4 * 8  # the same on all four edges
    C = by["crockets"].vertices
    assert np.abs(C[:, :2]).max() < 0.5 * 1.0  # inside the drum's width
    tall = _pieces(ds.build("pinnacle_crocketed", {"width": 0.3, "height": 15.0})[2])
    assert tall == 4 * 40  # never more than 40 up an edge


def test_the_cresting_runs_along_the_wall():
    shape = dc.cresting_shape(3.0, 0.5)
    assert len(_polygons(shape)) == 1  # one piece of stone
    x0, z0, x1, z1 = shape.bounds
    assert (x0, x1, z0) == pytest.approx((-1.5, 1.5, 0.0)) and z1 == pytest.approx(0.5, abs=0.02)
    tips = [p for p in shapely.get_coordinates(shape) if p[1] > 0.49]
    assert len({round(float(x), 1) for x, _z in tips}) == round(3.0 / (0.75 * 0.5))  # a fleur every ~0.38 m
    V = _all(ds.build("cresting_fleur", {"width": 3.0, "height": 0.5}))
    assert V[:, 1].max() <= 1e-9 and V[:, 1].min() == pytest.approx(-0.05)  # in front of the wall
    prj, bid = _block()
    g, _m = ds.place_on_wall(prj, "cresting_fleur", bid, (6.0, 0.0, 9.0), (0.0, -1.0, 0.0))
    assert g.matrix[:3, 3] == pytest.approx((6.0, 0.0, 9.0))  # at the top of the wall, and above it


def test_the_wheel_rose_window():
    R, b = 1.0, 0.03
    tr = dc.wheel_rose_tracery(R, 8, b)
    disc = ds.circle(0.0, 0.0, R, 96)
    glass = disc.difference(tr)
    assert 0.2 < tr.area / disc.area < 0.6
    assert len(_polygons(glass)) > 8 * 4  # interlaced lobes, the middle quartered
    more = disc.difference(dc.wheel_rose_tracery(R, 12, b))
    assert len(_polygons(more)) > len(_polygons(glass))
    turned = shapely.affinity.rotate(tr, 90.0, origin=(0, 0))  # the lobes repeat every eighth of a turn, the cross
    assert turned.symmetric_difference(tr).area < 0.02 * tr.area  # every quarter


def test_the_trefoil_window():
    hole = dc.trefoil_shape(1.0)
    assert 0.6 < hole.area / math.pi < 0.8
    turned = shapely.affinity.rotate(hole, 120.0, origin=(0, 0))
    assert turned.symmetric_difference(hole).area < 0.01 * hole.area  # three lobes alike
    assert hole.bounds[3] == pytest.approx(0.96, abs=0.01)  # a lobe up
    assert not hole.intersects(shapely.Point(0.0, -0.7)) and hole.intersects(shapely.Point(0.0, -0.55))  # a cusp up
    assert hole.intersects(shapely.Point(0.45, -0.6)) and hole.intersects(shapely.Point(-0.45, -0.6))  # two lobes down
    parts = ds.build("window_trefoil", {"width": 1.2, "height": 1.2, "depth": 0.25})
    teeth = next(p for p in parts if p.name == "Trefoil window dentils")
    assert 60 <= _pieces(teeth) <= 90


def test_the_double_flying_buttress_has_two_arms():
    v = ds.design("flying_buttress_double").values()
    parts = ds.build("flying_buttress_double", v)
    arms = next(p for p in parts if p.name == "Double flying buttress arms")
    assert _pieces(arms) == 2
    A = arms.vertices
    wall = A[A[:, 1] > A[:, 1].max() - 1e-6]  # the arms' ends on the wall
    assert wall[:, 2].max() == pytest.approx(v["height"]) and wall[:, 2].min() < dc.LOWER * v["height"]
    assert "Double flying buttress crockets" in {p.name for p in parts}  # its pinnacle is the crocketed one


# ------------------------------------------------------------------ placing and saving
def test_church_windows_push_into_the_wall_and_survive_a_new_roof(tmp_path):
    prj, bid = _block(12.0, 8.0, 9.0)
    ds.place_in_wall(prj, "window_rose_foiled", bid, (4.0, 0.0, 5.5), (0.0, -1.0, 0.0))
    ds.place_in_wall(prj, "window_trefoil", bid, (9.0, 0.0, 5.5), (0.0, -1.0, 0.0))
    assert len(ds.openings_on(prj, bid)) == 2 and prj.building(bid).solid.is_closed()
    ds.apply_roof(prj, "roof_gable", bid)
    assert len(ds.openings_on(prj, bid)) == 2 and prj.building(bid).solid.is_closed()
    ds.place_model(prj, "pinnacle_crocketed", (20.0, 2.0, 0.0))
    ds.place_model(prj, "cross_budded", (24.0, 2.0, 0.0), {"shaft": 2.0})
    prj.save(tmp_path / "church.ptsm")
    back = Project.open(tmp_path / "church.ptsm")
    assert sorted(m.name for m in back.models) == sorted(m.name for m in prj.models)
    assert sorted(p.name for m in back.models for p in m.parts) == sorted(p.name for m in prj.models for p in m.parts)
    assert len(ds.openings_on(back, bid)) == 2
