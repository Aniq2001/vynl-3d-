"""The design library (designs.py, design_buildings.py) and its panel: every design is closed and faces outwards,
models are one undo step and save, the same sizes share one component, doors and windows are pushed into the wall
(one by one or all in one pass), balconies hang on it, roofs keep the walls' openings and colours, wall designs
change one building only, every ready building is whole and one undo step, and the Designs panel's tiles, kinds,
search and sizes."""
from collections import Counter

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon, box

from postterra_sketchmapper import design_buildings as db
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import roofs
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import Solid

MODELS = [d.key for d in ds.DESIGNS if d.key in ds.BUILDERS]
WALLS = [d.key for d in ds.DESIGNS if d.place == "wall"]
ROOFS = [d.key for d in ds.DESIGNS if d.place == "roof"]
FACADE = [d.key for d in ds.DESIGNS if d.place == "facade"]
BUILDINGS = [d.key for d in ds.DESIGNS if d.place == "site"]


def _block(w=12.0, d=8.0, h=9.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), h)
    return prj, b.id


def _weld(V, F):
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    return uniq, F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]


def test_the_library_has_every_kind():
    assert ds.CATEGORIES[:12] == ("Buildings", "Stairs", "Escalators", "Lifts", "Pillars", "Doors", "Windows",
                                  "Balconies", "Roofs", "Walls", "Outdoor", "Church")  # then the Sarawak kinds
    for kind in ds.CATEGORIES:
        assert len(ds.in_category(kind)) >= 2, kind
    assert len(ds.DESIGNS) >= 80 and len(ds.in_category("Buildings")) >= 10
    assert len({d.key for d in ds.DESIGNS}) == len(ds.DESIGNS)
    for d in ds.DESIGNS:
        assert d.place in ds.PLACES and d.tip and d.name and d.category in ds.CATEGORIES
        assert (d.key in ds.BUILDERS) == (d.place in ("ground", "wall", "facade")), d.key
        assert (d.key in db.RECIPES) == (d.place == "site"), d.key
        for p in d.params:
            assert p.lo <= p.default <= p.hi
    v = ds.design("door_panel").values({"width": 99, "height": 2.5})
    assert v == {"width": 2.0, "height": 2.5, "depth": 0.2}  # clamped to its range; the rest default
    assert ds.values_from(ds.values_text(v)) == v
    with pytest.raises(ValueError):
        ds.design("no such design")


@pytest.mark.parametrize("key", MODELS)
def test_every_model_is_closed_and_faces_outwards(key):
    parts = ds.build(key)
    assert parts
    for p in parts:
        V, F = _weld(np.asarray(p.vertices, float), np.asarray(p.faces))
        edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
        assert all(edges[(b, a)] == k for (a, b), k in edges.items()), f"{key} {p.color}: open or turned edges"
        n = len(V)
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
        k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        t = V[F]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6
        assert (np.bincount(lab[F[:, 0]], weights=vol, minlength=k) > 0).all(), f"{key}: a piece faces inwards"
    lo = np.min([p.vertices.min(axis=0) for p in parts], axis=0)
    hi = np.max([p.vertices.max(axis=0) for p in parts], axis=0)
    if ds.design(key).place == "facade":
        assert hi[1] <= 1e-6  # it hangs in front of the wall (y < 0), none of it inside
    else:
        assert lo[2] >= -0.06  # on the ground (a window's sill hangs 5 cm under its opening)
    for vals in ({p.key: p.lo for p in ds.design(key).params}, {p.key: p.hi for p in ds.design(key).params}):
        V = np.vstack([p.vertices for p in ds.build(key, vals)])
        assert np.isfinite(V).all() and len(V)


def test_sizes_change_the_model():
    lo, hi = (np.vstack([p.vertices for p in ds.build("stairs_straight", {"width": 2.0, "height": 4.2})])[:, i]
              for i in (0, 2))
    assert np.isclose(lo.max() - lo.min(), 2.0) and np.isclose(hi.max(), 4.2 + 0.95, atol=0.01)  # rails 0.9 + 0.05
    V = np.vstack([p.vertices for p in ds.build("colonnade", {"count": 6, "spacing": 2.0})])
    assert np.isclose(V[:, 0].max() - V[:, 0].min(), 5 * 2.0 + 0.8)
    with pytest.raises(ValueError):
        ds.build("roof_gable")  # a roof goes on a building


def test_a_model_is_one_undo_step_and_saves(tmp_path):
    prj, _bid = _block()
    n = len(prj._undo)
    g, m = ds.place_model(prj, "stairs_spiral", (20.0, 5.0, 0.0), {"radius": 1.4}, turn_deg=90)
    assert len(prj._undo) == n + 1 and m.source == "design:stairs_spiral" and m.name == "Spiral stairs"
    assert np.allclose(g.matrix[:3, 3], (20, 5, 0)) and np.allclose(g.matrix[:3, 0], (0, 1, 0), atol=1e-9)
    cd = prj.definition(g.definition)
    assert cd.attributes["type"] == ds.KIND and cd.attributes["design"] == "stairs_spiral"
    assert ds.values_from(cd.attributes["values"])["radius"] == 1.4 and "1.4m" in cd.attributes["size"]
    g2, _m2 = ds.place_model(prj, "stairs_spiral", (30.0, 5.0, 0.0))
    assert g2.definition != g.definition  # each placement is its own component (its own sizes)
    path = tmp_path / "designs.ptsm"
    prj.save(str(path))
    back = Project.open(str(path))
    assert sorted(x.source for x in back.models) == ["design:stairs_spiral"] * 2
    assert {d.attributes.get("design") for d in back.definitions} == {"stairs_spiral"}
    assert prj.undo() and prj.undo() and not prj.models and not prj.definitions
    with pytest.raises(ValueError):
        ds.place_model(prj, "door_panel", (0, 0, 0))  # a door goes in a wall


@pytest.mark.parametrize("key", WALLS)
def test_doors_and_windows_are_pushed_into_the_wall(key):
    prj, bid = _block()
    before = prj.building(bid)
    textures = dict(prj.building_textures)
    n = len(prj._undo)
    b, g, m = ds.place_in_wall(prj, key, bid, (6.0, 0.0, 1.6), (0.0, -1.0, 0.0))
    v = ds.design(key).values()
    s = b.solid
    hole = Polygon(ds.opening_outline(key, v["width"], v["height"])).area
    assert s.is_closed() and s.volume() == pytest.approx(12 * 8 * 9 - hole * v["depth"], abs=1e-3)
    assert len(prj._undo) == n + 1 and m.source == f"design:{key}"
    assert b.polygon.area == pytest.approx(before.polygon.area)  # the floor stays whole (a door has a threshold)
    assert (b.base_z, b.roof_z, b.top_z) == (before.base_z, before.roof_z, 9.0)  # a sill is no eave
    assert prj.building_textures == textures
    axes = g.matrix
    assert np.allclose(axes[:3, 1], (0, 1, 0)) and np.allclose(axes[:3, 0], (1, 0, 0))  # its y goes into the wall
    o = axes[:3, 3]
    assert abs(o[1]) < 1e-9 and abs(o[0] - 6.0) < 0.03
    if ds.stands_on_floor(ds.design(key)):  # a door, or a piece that stands on the floor like one
        assert o[2] == pytest.approx(ds.THRESHOLD)
    elif key != "window_shop":
        assert o[2] + v["height"] / 2 == pytest.approx(1.6, abs=0.03)  # centred on the click
    assert prj.undo() and prj.building(bid).solid is None and not prj.models and not prj.definitions


def test_an_opening_slides_to_fit_or_says_why_not():
    prj, bid = _block(w=4.0, d=4.0, h=3.0)
    _b, g, _m = ds.place_in_wall(prj, "window_casement", bid, (3.9, 0.0, 2.8), (0.0, -1.0, 0.0))
    o = g.matrix[:3, 3]
    assert o[0] + 0.6 <= 4.0 - ds.MARGIN + 1e-6 and o[2] + 1.4 <= 3.0 - ds.MARGIN + 1e-6  # slid in from the corner
    with pytest.raises(ValueError, match="no room"):
        ds.place_in_wall(prj, "door_shutter", bid, (2.0, 4.0, 1.0), (0.0, 1.0, 0.0), {"width": 6.0})
    with pytest.raises(ValueError):
        ds.place_in_wall(prj, "window_casement", bid, (2.0, 2.0, 3.0), (0.0, 0.0, 1.0))  # the roof is no wall
    assert len(prj.models) == 1  # the refused ones left nothing behind


def test_an_eave_is_not_a_window_sill():
    s = Solid.from_prism(box(0, 0, 10, 6), 0.0, 8.0)
    f = s.face_at((5.0, 0.0, 4.0), (0, -1, 0))
    s = s.draw_on_face(f, [(4, 0, 3), (6, 0, 3), (6, 0, 5), (4, 0, 5)])
    s = s.push_pull(s.face_at((5.0, 0.0, 4.0), (0, -1, 0), tol=0.01), -0.3)
    assert s.is_closed() and s.heights() == (0.0, 8.0, 8.0)


@pytest.mark.parametrize("key", ROOFS)
def test_roofs_keep_the_walls_and_their_openings(key):
    prj, bid = _block()
    prj.set_surface_texture("walls", np.full((8, 8, 3), 200, np.uint8), 1.0, building_ids=[bid])
    ds.place_in_wall(prj, "door_panel", bid, (4.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    ds.place_in_wall(prj, "window_arched", bid, (12.0, 4.0, 5.0), (1.0, 0.0, 0.0))
    textures = dict(prj.building_textures)
    n = len(prj._undo)
    b = ds.apply_roof(prj, key, bid)
    s = b.solid
    assert len(prj._undo) == n + 1 and s.is_closed() and s.volume() > 0
    assert b.roof_z == pytest.approx(9.0) and b.polygon.area == pytest.approx(96.0)
    assert prj.building_textures == textures and prj.building_textures[bid]["walls"].name == ""
    v = ds.design(key).values()
    t, t2 = (np.tan(np.radians(v.get(k, 0))) for k in ("pitch", "top"))
    d = min(1.2, 0.35 * 4)  # the steep part of a mansard or gambrel roof
    top = {"roof_gable": 9 + 4 * t, "roof_hip": 9 + 4 * t, "roof_shed": 9 + 8 * t, "roof_pyramid": 9 + 4 * t,
           "roof_parapet": 9 + 1.0, "roof_mansard": 9 + t * d + t2 * (4 - d), "roof_gambrel": 9 + t * d + t2 * (4 - d),
           "roof_butterfly": 9 + 4 * t, "roof_sawtooth": 9 + 4 * t,  # two 4 m bays of saw-tooth
           "roof_spire": 9 + v.get("height", 0)}[key]
    # the roof is a piece of its own on the walls (roofs.py), a slab roofs.THICKNESS thick across its slope
    slope = {"roof_mansard": t2, "roof_gambrel": t2}.get(key, t)
    slab = 0.0 if key == "roof_spire" else roofs.THICKNESS * (1.0 if key == "roof_parapet" else np.hypot(1, slope))
    assert b.roof is not None and b.roof.solid.is_closed() and b.solid.volume() == pytest.approx(12 * 8 * 9, rel=0.02)
    assert b.top_z == pytest.approx(top + slab, abs=1e-6)
    recesses = [f for f in range(len(s.faces)) if abs(s.normal(f)[2]) < 0.1
                and min(abs(s.vertices[s.faces[f][0], 1]).max(), abs(s.vertices[s.faces[f][0], 0] - 12).max()) > 0.1
                and 0 < s.vertices[s.faces[f][0], 2].min() < 9]
    assert recesses  # the door and window recesses were cut again
    assert len(ds.openings_on(prj, bid)) == 2
    assert prj.undo() and prj.building(bid).top_z == 9.0


def test_a_wall_design_covers_one_buildings_walls():
    prj, bid = _block()
    other = prj.add_building(box(20, 0, 26, 6), 4.0)
    n = len(prj._undo)
    ds.apply_wall_design(prj, "wall_stone", bid)
    assert len(prj._undo) == n + 1
    tex = prj.building_textures[bid]["walls"]
    assert tex.name == "Stone" and "roof" not in prj.building_textures[bid]
    assert other.id not in prj.building_textures and "walls" not in prj.textures
    for d in ds.in_category("Walls"):
        img, tw, th = ds.wall_material(d.key)
        assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3 and tw > 0 and th > 0
        assert img.std() > 2  # a pattern, not a flat colour
    with pytest.raises(ValueError):
        ds.apply_wall_design(prj, "roof_hip", bid)
    assert prj.undo() and bid not in prj.building_textures


# tall poles and long boats fill little of their square tile
THIN = {"street_lamp", "iban_kenyalang_pole", "kenyah_belawing_pole", "dayak_motif_lamp_post", "melanau_tall_ladder",
        "river_longboat", "aframe_truss", "ladder", "flying_buttress", "melanau_jerunei", "bidayuh_hanging_bridge"}

def test_the_designs_panel(qapp):
    from postterra_sketchmapper.ui.designs_panel import COMMUNITY, ICON, DesignsPanel, design_pixmap

    panel = DesignsPanel()
    assert set(panel.kind_buttons) == set(ds.CATEGORIES) | {COMMUNITY} and len(panel.tiles) == len(ds.DESIGNS)
    assert panel.kind == "Buildings" and panel.key == "house_gable" and panel.turn is not None  # a building turns
    assert panel.tiles["car"].icon().isNull()  # drawn when its kind is first shown
    panel.show_kind("Outdoor")
    assert not panel.tiles["car"].icon().isNull()
    picked = []
    panel.chosen.connect(picked.append)
    panel.show_kind("Doors")
    shown = [k for k, t in panel.tiles.items() if not t.isHidden()]
    assert shown == [d.key for d in ds.in_category("Doors")] and panel.key == "door_panel"
    assert set(panel.boxes) == {"width", "height", "depth"} and panel.turn is None
    panel.pick("door_glass")
    assert picked == ["door_glass"] and panel.tiles["door_glass"].isChecked()
    panel.boxes["width"].setValue(1.6)
    assert panel.values() == {"width": 1.6, "height": 2.3, "depth": 0.15}
    panel.pick("stairs_l")  # another kind: its sizes and a Turn box
    assert panel.kind == "Stairs" and panel.turn is not None
    assert set(panel.boxes) == {"width", "height", "steps", "riser", "going", "rail_h", "rail"}
    panel.turn.setValue(45)
    assert panel.turn_deg() == 45
    panel.select("door_glass")
    assert panel.values()["width"] == 1.6  # sizes are kept for each design
    panel.select("roof_gable")
    assert panel.values() == {"pitch": 30.0}
    panel.search.setText("balcony")  # search every kind
    assert panel.shown()[:2] == ["balcony_glass", "balcony_rail"] and panel.key == "balcony_glass"
    assert not any(b.isChecked() for b in panel.kind_buttons.values()) and not panel.found.isHidden()
    panel.search.setText("glass door")
    assert panel.shown()[0] == "door_glass" and "door_sliding" in panel.shown()
    panel.pick("door_sliding")  # picking a found design keeps the search
    assert panel.search.text() == "glass door" and panel.key == "door_sliding"
    assert {"house_gable", "house_two", "terrace"} <= {d.key for d in panel.find("houses")}
    panel.search.setText("zzz no such thing")
    assert panel.shown() == [] and "Nothing found" in panel.found.text()
    panel.search.clear()  # back to the kind it was on
    assert panel.shown() == [d.key for d in ds.in_category(panel.kind)]
    panel.kind_buttons["Roofs"].click()
    assert panel.kind == "Roofs" and panel.key == "roof_gable"
    for d in ds.DESIGNS:
        pm = design_pixmap(d.key)
        img = pm.toImage()
        assert pm.width() == ICON * 2 and not img.isNull()
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > (0.012 if d.key in THIN else 0.08), d.key  # something is drawn
    panel.deleteLater()


@pytest.mark.parametrize("key", FACADE)
def test_balconies_hang_on_the_wall(key):
    prj, bid = _block()
    n = len(prj._undo)
    g, m = ds.place_on_wall(prj, key, bid, (6.0, 0.0, 4.0), (0.0, -1.0, 0.0))
    assert len(prj._undo) == n + 1 and m.source == f"design:{key}" and prj.building(bid).solid is None  # wall whole
    a = g.matrix
    assert np.allclose(a[:3, 3], (6.0, 0.0, 4.0)) and np.allclose(a[:3, 1], (0, 1, 0)) and np.allclose(a[:3, 0], (1, 0, 0))
    V = np.vstack([p.vertices for p in m.parts]) @ m.matrix[:3, :3].T + m.matrix[:3, 3]
    assert V[:, 1].max() <= 1e-6  # all of it out in front of the wall
    assert prj.definition(g.definition).glue == "vertical" and tuple(g.glue_axis) == (0.0, -1.0, 0.0)
    w = ds.design(key).values()["width"]
    g2, _m2 = ds.place_on_wall(prj, key, bid, (11.95, 0.0, 4.0), (0.0, -1.0, 0.0))  # slid along to fit
    assert g2.matrix[0, 3] + w / 2 <= 12.0 + 1e-6 and g2.definition == g.definition  # same sizes, same component
    narrow = prj.add_building(box(30, 0, 30.5, 3), 6.0)  # a wall narrower than any of them
    with pytest.raises(ValueError, match="no room"):
        ds.place_on_wall(prj, key, narrow.id, (30.25, 0.0, 4.0), (0.0, -1.0, 0.0))
    with pytest.raises(ValueError):
        ds.place_on_wall(prj, key, bid, (6.0, 4.0, 9.0), (0.0, 0.0, 1.0))  # the roof is no wall
    assert prj.undo() and prj.undo() and prj.undo() and not prj.models and not prj.definitions


def test_the_same_sizes_share_one_component():
    prj, bid = _block()
    g1, _ = ds.place_model(prj, "tree_round", (20.0, 0.0, 0.0))
    g2, m2 = ds.place_model(prj, "tree_round", (25.0, 0.0, 0.0), turn_deg=40)
    g3, _ = ds.place_model(prj, "tree_round", (30.0, 0.0, 0.0), {"height": 9.0})
    assert g1.definition == g2.definition != g3.definition and len(prj.definitions) == 2
    assert np.allclose(m2.matrix[:3, 3], (25, 0, 0)) and m2.source == "design:tree_round"
    assert len(prj.instances(g1.definition)) == 2
    _b, d1, _ = ds.place_in_wall(prj, "window_round", bid, (3.0, 0.0, 4.0), (0.0, -1.0, 0.0))
    _b, d2, _ = ds.place_in_wall(prj, "window_round", bid, (9.0, 0.0, 4.0), (0.0, -1.0, 0.0))
    assert d1.definition == d2.definition and len(ds.openings_on(prj, bid)) == 2
    assert prj.undo() and len(prj.instances(d1.definition)) == 1


def test_openings_cut_in_one_pass_match_one_by_one():
    s = Solid.from_prism(box(-12, 0, 12, 12), 0.0, 15.0)
    items = []
    for fl in range(3):
        for i in range(5):
            a = np.eye(4)
            a[:3, 3] = (-8 + i * 4, 0, fl * 3 + 0.9)
            items.append(("window_sliding", a, ds.design("window_sliding").values()))
    a = np.eye(4)
    a[:3, :3] = [[0, 0, 0], [1, 0, 0], [0, 0, 1]]  # the right wall: x along +y, y into the wall (-x)
    a[:3, 0], a[:3, 1], a[:3, 3] = (0, 1, 0), (-1, 0, 0), (12, 6, 0.02)
    items.append(("door_arched", a, ds.design("door_arched").values()))
    clash = ("window_round", items[0][1].copy(), ds.design("window_round").values())  # on top of the first window
    batch, skipped = ds.cut_openings(s, items + [clash])
    assert skipped == [clash] and skipped[0] is clash
    one = s
    for k, a, v in items:
        one = ds.cut_opening(one, k, a, v)
    assert batch.is_closed() and len(batch.faces) == len(one.faces)
    assert batch.volume() == pytest.approx(one.volume(), abs=1e-6) and batch.heights() == one.heights() == (0, 15, 15)
    f = batch.face_at((0.0, 12.0, 5.0), (0, 1, 0))
    assert batch.push_pull(f, 1.0).is_closed()  # and it can still be changed like any other


@pytest.mark.parametrize("key", BUILDINGS)
@pytest.mark.parametrize("sizes", ["default", "small", "big"])
def test_a_ready_building_is_whole_and_one_undo_step(key, sizes):
    d = ds.design(key)
    vals = {"default": None, "small": {p.key: p.lo for p in d.params}, "big": {p.key: p.hi for p in d.params}}[sizes]
    prj = Project()
    prj.new_scene()
    n = len(prj._undo)
    plan = db.plan(key, vals)
    b, groups, skipped = db.place_building(prj, key, (5.0, 3.0, 1.0), vals, turn_deg=30)
    assert len(prj._undo) == n + 1 and not skipped and b.name == d.name and prj.buildings == [b]
    s = b.solid
    assert s.is_closed() and s.volume() > 0 and b.base_z == pytest.approx(1.0)
    assert b.roof_z == pytest.approx(1.0 + plan.height)  # no window sill is taken for an eave
    assert b.polygon.area == pytest.approx(plan.footprint.area)  # the doors keep the floor whole
    assert len(groups) == len(plan.openings) + len(plan.extras) == len(prj.groups)
    assert len(ds.openings_on(prj, b.id)) == len(plan.openings)  # a new roof would cut them all again
    used = {(k, ds.values_text(v)) for k, v, _a in plan.openings + plan.extras}
    assert len(prj.definitions) == len(used)  # the same sizes share one component
    assert prj.building_textures[b.id]["walls"].name == ds.design(plan.walls).name
    door = next(g for g in groups if prj.definition(g.definition).attributes["design"].startswith("door"))
    assert np.allclose(door.matrix[:3, 2], (0, 0, 1)) and door.matrix[2, 3] >= 1.0  # upright, on the floor
    if sizes == "default":
        b2 = ds.apply_roof(prj, "roof_hip", b.id)
        assert b2.solid.is_closed() and len(ds.openings_on(prj, b.id)) == len(plan.openings)
        assert prj.undo()
    assert prj.undo() and not prj.buildings and not prj.models and not prj.groups and not prj.definitions
    assert b.id not in prj.building_textures


def test_ready_buildings_save_and_open(tmp_path):
    prj = Project()
    prj.new_scene()
    db.place_building(prj, "house_gable", (0.0, 0.0, 0.0))
    db.place_building(prj, "house_gable", (20.0, 0.0, 0.0), turn_deg=90)
    assert len(prj.buildings) == 2 and len(prj.definitions) == 3  # door, windows, sun shade: shared by both
    path = tmp_path / "houses.ptsm"
    prj.save(str(path))
    back = Project.open(str(path))
    assert len(back.buildings) == 2 and len(back.models) == len(prj.models) and len(back.groups) == len(prj.groups)
    assert all(x.solid is not None and x.solid.is_closed() for x in back.buildings)
    assert {t["walls"].name for t in back.building_textures.values()} == {"Brick"}
    with pytest.raises(ValueError):
        db.place_building(prj, "door_panel", (0.0, 0.0, 0.0))


# =========================================================================== roofs are pieces of their own (roofs.py)
@pytest.mark.parametrize("key", ROOFS)
def test_roof_designs_make_a_piece_and_leave_the_walls(key):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    walls = prj.buildings[0].solid
    nb = ds.apply_roof(prj, key, b.id)
    assert nb.roof is not None and nb.roof.spec.kind == ds.ROOF_KIND[key]
    assert nb.solid is walls and nb.roof_z == pytest.approx(6.0)
    assert nb.roof.solid.is_closed() and nb.roof.solid.volume() > 0
    assert nb.roof.spec.overhang == 0.0  # Designs roofs sit flush on the walls, as they always did


def test_roof_design_values_carry_over():
    m = ds.roof_spec("roof_mansard", {"pitch": 75, "top": 15})
    assert m.kind == "mansard" and m.pitch == 15 and m.extra["lower"] == 75
    p = ds.roof_spec("roof_parapet", {"parapet": 1.2, "thick": 0.3})
    assert p.kind == "flat" and p.parapet == pytest.approx(1.2) and p.extra["ring"] == pytest.approx(0.3)
    s = ds.roof_spec("roof_sawtooth", {"pitch": 20, "spacing": 4.0})
    assert s.pitch == 20 and s.spacing == pytest.approx(4.0)


def test_a_ready_house_has_a_gable_piece_and_its_windows_in_the_walls():
    prj = Project()
    b, groups, skipped = db.place_building(prj, "house_gable", (0.0, 0.0, 0.0))
    assert b.roof is not None and b.roof.spec.kind == "gable" and not skipped
    assert b.roof_z == pytest.approx(db.plan("house_gable").height)
    assert len(prj._undo) == 1
    prj.undo()
    assert not prj.buildings
