"""The Gothic pieces of the design library (design_gothic.py) and the fixes they need: a door or window too big for
its wall is refused at once (no slow search), pointed arches keep the asked size, stained glass is one part, the
spire snaps to a tower's middle, a flying buttress arm is never paper-thin, and a spire roof keeps its tower's eaves."""
import time
from types import SimpleNamespace

import numpy as np
import pytest
import shapely.affinity
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon, box

from postterra_sketchmapper import design_gothic as dg
from postterra_sketchmapper import design_materials as dm
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import roofs
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import Solid


def _block(w=12.0, d=8.0, h=9.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), h)
    return prj, b.id


# ------------------------------------------------------------------ too big for the wall
def test_a_window_too_big_for_its_wall_is_refused_at_once():
    prj, bid = _block(w=30.0, d=8.0, h=2.5)
    ds.opening_place(prj, "window_round", bid, (5.0, 0.0, 1.25), (0.0, -1.0, 0.0), {"width": 1.0, "height": 1.0})
    t = time.perf_counter()  # (after one that fits: the first solid built imports scipy.spatial, ~0.3 s)
    with pytest.raises(ValueError, match="no room"):
        ds.opening_place(prj, "window_round", bid, (15.0, 0.0, 1.25), (0.0, -1.0, 0.0), {"width": 2.5, "height": 2.5})
    assert time.perf_counter() - t < 0.1


def test_the_slide_search_has_a_budget(monkeypatch):
    prj, bid = _block()
    ds.place_in_wall(prj, "window_casement", bid, (6.0, 0.0, 4.5), (0.0, -1.0, 0.0))
    monkeypatch.setattr(ds, "SLIDE_BUDGET", 10, raising=False)
    with pytest.raises(ValueError, match="no room"):  # this one slides clear of the first when the budget is normal
        ds.place_in_wall(prj, "window_casement", bid, (6.7, 0.0, 4.5), (0.0, -1.0, 0.0))


@pytest.mark.parametrize("key,size,click", [("window_casement", (12.0, 8.0, 9.0), (0.2, 0.0, 4.5)),
                                            ("window_casement", (30.0, 8.0, 9.0), (29.7, 0.0, 8.9)),
                                            ("window_lancet", (6.0, 6.0, 20.0), (5.9, 0.0, 10.0))])
def test_a_window_clicked_near_the_corner_of_a_tall_wall_slides_in(key, size, click):
    prj, bid = _block(*size)
    _b, g, _m = ds.place_in_wall(prj, key, bid, click, (0.0, -1.0, 0.0))
    w, x = ds.design(key).values(None)["width"], g.matrix[0, 3]
    assert ds.MARGIN - 1e-6 <= x - w / 2 and x + w / 2 <= size[0] - ds.MARGIN + 1e-6
    assert abs(x - click[0]) < 1.0  # the nearest place, not across the wall


def test_a_big_rose_slides_along_to_where_it_fits():
    prj, bid = _block()
    _b, g, _m = ds.place_in_wall(prj, "window_rose", bid, (1.0, 0.0, 4.5), (0.0, -1.0, 0.0),
                                 {"width": 7.0, "height": 7.0})
    assert g.matrix[0, 3] == pytest.approx(3.6, abs=0.03)


def test_a_window_clicked_over_another_goes_to_the_nearest_free_place():
    prj, bid = _block()
    ds.place_in_wall(prj, "window_casement", bid, (6.0, 0.0, 4.5), (0.0, -1.0, 0.0))
    _b, g, _m = ds.place_in_wall(prj, "window_casement", bid, (6.7, 0.0, 4.5), (0.0, -1.0, 0.0))
    o = g.matrix[:3, 3]  # beside the first (0.6 m away), not above it (1.5 m away)
    assert o[0] == pytest.approx(7.3, abs=0.06) and o[2] + 0.7 == pytest.approx(4.5, abs=0.06)


# ------------------------------------------------------------------ the pointed arch, stained glass, the lancet
@pytest.mark.parametrize("w,h,k", [(0.7, 2.8, 1.5), (1.4, 2.9, 1.0), (1.2, 2.8, 1.0), (0.3, 8.0, 1.5),
                                   (2.0, 0.8, 1.5), (4.0, 1.6, 1.0), (3.0, 2.0, 1.0)])
def test_a_pointed_arch_has_the_asked_size_and_one_point(w, h, k):
    ring, spring, rise = ds._pointed_ring(w, h, k)
    assert ring[:, 0].min() == pytest.approx(-w / 2) and ring[:, 0].max() == pytest.approx(w / 2)
    assert ring[:, 1].min() == pytest.approx(0.0) and ring[:, 1].max() == pytest.approx(h)
    top = np.flatnonzero(np.isclose(ring[:, 1], h))
    assert len(top) == 1 and ring[top[0], 0] == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(np.sort(ring[:, 0]), np.sort(-ring[:, 0]))  # symmetric
    assert Polygon(ring).is_valid and Polygon(ring).exterior.is_ccw and spring >= 0.05 - 1e-9
    assert spring + rise == pytest.approx(h)


def test_a_lancet_has_stained_glass_lead_bars_and_a_stone_surround():
    parts = ds.build("window_lancet")
    words = {ds.part_word("Lancet window", p): tuple(p.color) for p in parts}
    assert words["glass"] == ds.STAINED_GLASS and words["lead"] == ds.LEAD
    assert words["frame"] == ds.STONE and words["sill"] == ds.STONE
    assert ds.opening_outline("window_lancet", 0.7, 2.8)[:, 1].max() == pytest.approx(2.8)


def test_stained_glass_is_mostly_blue_pieces_between_lead_lines():
    img, name, _tile = dm.material("stained", ds.STAINED_GLASS)
    px = img.reshape(-1, 3).astype(float)
    assert name == "Stained glass" and img.shape[2] == 3
    assert abs(px.mean() - np.mean(ds.STAINED_GLASS)) < 25
    assert px[:, 2].mean() > px[:, 0].mean() and px[:, 2].mean() > px[:, 1].mean()  # mostly blue
    assert ((px[:, 0] > 120) & (px[:, 2] < 90)).mean() > 0.04  # ruby and gold pieces
    assert (px.max(axis=1) < 50).mean() > 0.05  # lead lines

def test_a_lancet_has_two_lead_bars():
    parts = {ds.part_word("Lancet window", p): p for p in ds.build("window_lancet")}
    assert _pieces(parts["lead"]) == 2


# ------------------------------------------------------------------ twin lancets, the rose window
def _pieces(part):
    V, F = np.asarray(part.vertices, float), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(uniq),) * 2))[0]


@pytest.mark.parametrize("vals,lights", [(None, 3), ({"width": 4.0, "height": 1.6}, 2)])
def test_twin_lancets_have_two_lights_and_an_eye_when_there_is_room(vals, lights):
    parts = {ds.part_word("Twin lancets", p): p for p in ds.build("window_twin_lancet", vals)}
    assert _pieces(parts["glass"]) == lights and tuple(parts["tracery"].color) == ds.STONE
    v = ds.design("window_twin_lancet").values(vals)
    assert ds.opening_outline("window_twin_lancet", v["width"], v["height"])[:, 1].max() == pytest.approx(v["height"])


def test_a_rose_window_has_its_lights_and_roundels():
    roundels, lights = dg.rose_layout(2.4, 2.4, 12)
    assert (len(roundels), len(lights)) == (24, 12)
    small = dg.rose_layout(1.0, 1.0, 24)[1]
    assert 6 <= len(small) < 24  # too thin to read: fewer lights
    oval = ds.opening_outline("window_rose", 3.0, 2.0)
    assert len(oval) == 48 and np.ptp(oval[:, 0]) == pytest.approx(3.0) and np.ptp(oval[:, 1]) == pytest.approx(2.0)


# ------------------------------------------------------------------ the pointed door
def test_a_pointed_door_stands_on_the_floor_when_clicked_high():
    prj, bid = _block()
    _b, g, _m = ds.place_in_wall(prj, "door_pointed", bid, (6.0, 0.0, 6.0), (0.0, -1.0, 0.0))
    assert g.matrix[2, 3] == pytest.approx(ds.THRESHOLD)
    assert ds.design("door_pointed").category == "Doors"


def test_a_pointed_door_has_stone_orders_when_asked():
    words = lambda vals: [ds.part_word("Pointed door", p) for p in ds.build("door_pointed", vals)]
    assert "orders" in words({"orders": 3}) and "orders" not in words({"orders": 0})
    assert {"frame", "timber"} <= set(words(None))


def test_a_narrow_pointed_door_keeps_a_doorway_inside_its_orders():
    parts = {ds.part_word("Pointed door", p): p for p in ds.build("door_pointed", {"width": 0.8, "orders": 3})}
    leaf = parts["timber"].vertices
    assert np.ptp(leaf[:, 0]) >= 0.5 - 1e-6  # orders that would leave less than 0.5 m are left out
    orders = parts["orders"].vertices
    assert orders[:, 2].min() == pytest.approx(0.0)  # no stone sill across the doorway: the rings stand on the floor
    sill = orders[np.isclose(orders[:, 2], 0.0)]
    assert sill[:, 0].min() < -0.25 and sill[:, 0].max() > 0.25 and not (np.abs(sill[:, 0]) < 0.2).any()


# ------------------------------------------------------------------ pinnacle and spire
def _top(key, vals=None):
    return max(p.vertices[:, 2].max() for p in ds.build(key, vals))


def test_a_pinnacle_and_a_spire_reach_their_height():
    assert _top("pinnacle", {"height": 4.0}) == pytest.approx(4.0)
    assert _top("spire_octagon", {"height": 12.0}) == pytest.approx(12.0)
    words = {ds.part_word("Spire", p): tuple(p.color) for p in ds.build("spire_octagon")}
    assert words["spire"] == ds.LEAD and {"base", "lucarnes", "cross"} <= set(words)


@pytest.mark.parametrize("p,h", [(1.5, 1.0), (0.3, 10.0), (1.5, 10.0), (0.3, 1.0)])
def test_a_pinnacle_of_any_size_tops_out_at_its_height(p, h):
    assert _top("pinnacle", {"width": p, "height": h}) == pytest.approx(h)


def test_a_pyramid_has_one_apex_and_no_flat_triangles():
    V, F = dg._pyramid(1.0, 0.0, 2.0, 8, 0.3)
    t = V[F]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    assert len(V) == 10 and (area > 1e-6).all() and np.isclose(V[:, 2], 2.0).sum() == 1


def test_the_spire_snaps_to_the_middle_of_a_tower_top():
    prj = Project(); prj.new_scene()
    b = prj.add_building(box(10, 20, 16, 26), 20.0)
    hit = {"bid": b.id, "mid": None, "pos": np.array([11.0, 21.5, 20.0]), "normal": np.array([0.0, 0.0, 1.0])}
    assert np.allclose(dg.snap_to_tower(prj, "spire_octagon", hit), (13.0, 23.0, 20.0))
    assert dg.snap_to_tower(prj, "pinnacle", hit) is None
    assert dg.snap_to_tower(prj, "spire_octagon", {**hit, "bid": None}) is None
    from postterra_sketchmapper.ui.designtools import DesignTools
    host = SimpleNamespace(project=prj, _design_key="spire_octagon", _model_hit=lambda x, y: hit,
                           _in_plan=lambda x, y: False)
    assert np.allclose(DesignTools._design_ground_point(host, 0, 0), (13.0, 23.0, 20.0))


# ------------------------------------------------------------------ the flying buttress
EXTREMES = [dict(reach=r, height=h, width=w, pier=p) for r in (2.0, 6.0) for h in (4.0, 25.0)
            for w in (0.3, 1.0) for p in (0.6, 1.4)]


@pytest.mark.parametrize("vals", [None] + EXTREMES)
def test_a_flying_buttress_arm_is_never_paper_thin(vals):
    v = ds.design("flying_buttress").values(vals)
    coping, under = dg.arm_lines(v)
    assert coping.distance(under) >= max(0.35, v["reach"] / 8) - 1e-6
    assert Polygon(list(coping.coords) + list(under.coords)[::-1]).is_valid
    assert coping.coords[0] == pytest.approx((1.5 * v["pier"] + v["reach"], v["height"]))  # the head, at the wall
    ymax = max(p.vertices[:, 1].max() for p in ds.build("flying_buttress", vals))
    assert ymax == pytest.approx(1.5 * v["pier"] + v["reach"])


# ------------------------------------------------------------------ the spire roof
def _steep(s, eave):
    return [f for f in range(len(s.faces)) if s.vertices[s.faces[f][0], 2].max() > eave + 0.5]


def test_a_spire_roof_on_a_square_tower():
    prj, bid = _block(6.0, 6.0, 20.0)
    b = ds.apply_roof(prj, "roof_spire", bid, {"height": 10.0})
    s = roofs.whole(b)  # the walls and the spire, a roof piece of its own on them
    assert s.is_closed() and b.roof_z == pytest.approx(20.0) and b.top_z == pytest.approx(30.0)
    assert len(_steep(s, 20.0)) == 8 and all(s.roof_faces()[f] for f in _steep(s, 20.0))
    ledges = [f for f in range(len(s.faces)) if s.normal(f)[2] > 0.99 and s.vertices[s.faces[f][0], 2].max() < 20.11]
    assert len(ledges) == 4  # the corners stay flat for pinnacles (the roof piece sits 0.1 m on the walls there)
    four = roofs.whole(ds.apply_roof(prj, "roof_spire", bid, {"height": 10.0, "sides": 4}))
    assert len(_steep(four, 20.0)) == 4


def test_a_spire_roof_on_a_turned_tower_follows_its_edges():
    prj = Project(); prj.new_scene()
    sq = shapely.affinity.rotate(box(0, 0, 6, 6), 30, origin="centroid")
    b = ds.apply_roof(prj, "roof_spire", prj.add_building(sq, 20.0).id)
    s = roofs.whole(b)
    assert s.is_closed() and len(_steep(s, 20.0)) == 8 and b.roof_z == pytest.approx(20.0)


def test_another_roof_after_a_spire_starts_at_the_old_eaves():
    prj, bid = _block(6.0, 6.0, 20.0)
    ds.apply_roof(prj, "roof_spire", bid, {"sides": 4})  # no flat ledges: only the rule keeps the eaves
    b = ds.apply_roof(prj, "roof_pyramid", bid, {"pitch": 30})
    slab = roofs.THICKNESS / np.cos(np.radians(30))  # the roof piece's own thickness
    assert b.roof_z == pytest.approx(20.0) and b.top_z == pytest.approx(20.0 + 3.0 * np.tan(np.radians(30)) + slab)


def _ngon(m, r, cx, cy, turn):
    a = turn + 2 * np.pi * np.arange(m) / m
    return Polygon(np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]))


@pytest.mark.parametrize("poly,sides", [(box(3.4, 9.2, 9.4, 15.2), 8), (_ngon(6, 3.0, 50.0, 50.0, 0.0), 4)])
def test_a_spire_roof_the_review_found_open_is_whole(poly, sides):
    prj = Project(); prj.new_scene()
    b = prj.add_building(poly, 20.0)
    s = roofs.whole(ds.apply_roof(prj, "roof_spire", b.id, {"sides": sides}))
    assert s.is_closed() and s.volume() > poly.area * 20.0


def test_a_spire_roof_is_whole_wherever_the_tower_stands_and_turns():
    rng = np.random.default_rng(5)
    bad = []
    for _trial in range(6):
        cx, cy = rng.uniform(-200, 200, 2)
        turn = float(rng.uniform(0, np.pi))
        towers = [shapely.affinity.rotate(box(cx - 3, cy - 3, cx + 3, cy + 3), turn, (cx, cy), use_radians=True),
                  shapely.affinity.rotate(box(cx - 5, cy - 3.5, cx + 5, cy + 3.5), turn, (cx, cy), use_radians=True)]
        towers += [_ngon(m, 3.5, cx, cy, turn) for m in (5, 6, 8, 12)]
        for poly in towers:
            for n in (4, 6, 8, 12):
                s = Solid.from_roof(poly, 0.0, dg.spire_roof_facets(poly, {"height": 10.0, "sides": n}, 20.0))
                if not (s.is_closed() and s.volume() > poly.area * 20.0):
                    bad.append((round(cx, 2), round(cy, 2), len(poly.exterior.coords) - 1, n))
    assert not bad


@pytest.mark.parametrize("poly", [box(0, 0, 30, 4), Polygon([(0, 0), (8, 0), (2, 5)])])
def test_a_spire_roof_on_a_long_or_odd_tower_has_all_its_spire(poly):
    facets = dg.spire_roof_facets(poly, {"height": 10.0, "sides": 8}, 20.0)
    s = Solid.from_roof(poly, 0.0, facets)
    spire = sum(g.area for g, abc in facets if abs(abc[0]) + abs(abc[1]) > 1e-9)
    assert s.is_closed() and s.volume() == pytest.approx(poly.area * 20.0 + spire * 10.0 / 3.0)


def test_a_spire_roof_that_comes_out_broken_is_refused(monkeypatch):
    prj, bid = _block(6.0, 6.0, 20.0)
    before = prj.building(bid).solid
    real = Solid.from_facets  # what the spire roof piece is made with (roofs.py): one face lost
    monkeypatch.setattr(Solid, "from_facets",
                        classmethod(lambda cls, *a, **k: (lambda s: Solid(s.vertices, s.faces[:-1]))(real(*a, **k))))
    with pytest.raises(ValueError, match="didn't come out whole"):
        ds.apply_roof(prj, "roof_spire", bid)
    assert prj.building(bid).solid is before and prj.building(bid).roof is None


def test_a_spire_roof_needs_no_inward_corners():
    prj = Project(); prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (8, 0), (8, 3), (3, 3), (3, 8), (0, 8)]), 10.0)
    with pytest.raises(ValueError, match="no inward corners"):
        ds.apply_roof(prj, "roof_spire", b.id)


def test_the_roof_hint_shows_the_spire_height():
    from postterra_sketchmapper.ui.designtools import DesignTools
    said = []
    host = SimpleNamespace(_design=lambda: ds.design("roof_spire"), _design_values=lambda: {"height": 10.0, "sides": 8.0},
                           _design_name=lambda d, lower=False: d.name.lower() if lower else d.name, _hint=said.append)
    DesignTools._design_hint(host)
    assert said[0].startswith("Click a building to give it a spire roof (10 m)")


# ------------------------------------------------------------------ the catalogue and saving
GOTHIC = ("window_lancet", "window_twin_lancet", "window_rose", "door_pointed", "pinnacle", "spire_octagon",
          "flying_buttress", "roof_spire")


def test_the_gothic_pieces_come_after_the_others_in_their_kinds(qapp):
    from postterra_sketchmapper.ui.designs_panel import DesignsPanel
    keys = [d.key for d in ds.DESIGNS]
    first = keys.index(GOTHIC[0])
    assert tuple(keys[first:first + 8]) == GOTHIC  # (the Church kind's own pieces come after them)
    kinds = {k: ds.design(k).category for k in GOTHIC}
    assert kinds == {"window_lancet": "Windows", "window_twin_lancet": "Windows", "window_rose": "Windows",
                     "door_pointed": "Doors", "pinnacle": "Pillars", "spire_octagon": "Pillars",
                     "flying_buttress": "Pillars", "roof_spire": "Roofs"}
    assert all(ds.design(k).tip.startswith("Gothic") for k in GOTHIC)
    panel = DesignsPanel()
    assert {d.key for d in panel.find("gothic")} == set(GOTHIC)
    panel.deleteLater()


def test_gothic_pieces_and_a_spire_roof_save_and_open(tmp_path):
    prj, bid = _block(12.0, 8.0, 9.0)
    tower = prj.add_building(box(20, 0, 26, 6), 20.0)
    ds.place_in_wall(prj, "window_rose", bid, (6.0, 0.0, 4.5), (0.0, -1.0, 0.0))
    ds.place_in_wall(prj, "door_pointed", bid, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    ds.apply_roof(prj, "roof_spire", tower.id)
    ds.place_model(prj, "pinnacle", (20.4, 0.4, 20.0))
    prj.save(tmp_path / "g.ptsm")
    back = Project.open(tmp_path / "g.ptsm")
    t = back.building(tower.id)
    assert (t.roof_z, t.top_z) == pytest.approx((20.0, 30.0))
    assert sorted(m.name for m in back.models) == sorted(m.name for m in prj.models)
    assert sorted(p.name for m in back.models for p in m.parts) == sorted(p.name for m in prj.models for p in m.parts)
