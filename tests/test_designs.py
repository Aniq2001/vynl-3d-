"""The design library (designs.py) and its panel: every design is closed and faces outwards, models are one undo
step and save, doors and windows are pushed into the wall, roofs keep the walls' openings and colours, wall designs
change one building only, and the Designs panel's tiles, kinds and sizes."""
from collections import Counter

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon, box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import Solid

MODELS = [d.key for d in ds.DESIGNS if d.key in ds.BUILDERS]
WALLS = [d.key for d in ds.DESIGNS if d.place == "wall"]
ROOFS = [d.key for d in ds.DESIGNS if d.place == "roof"]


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
    assert ds.CATEGORIES == ("Stairs", "Escalators", "Pillars", "Doors", "Windows", "Roofs", "Walls")
    for kind in ds.CATEGORIES:
        assert len(ds.in_category(kind)) >= 2, kind
    assert len({d.key for d in ds.DESIGNS}) == len(ds.DESIGNS)
    for d in ds.DESIGNS:
        assert d.place in ("ground", "wall", "roof", "material") and d.tip and d.name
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
    assert lo[2] >= -0.06  # on the ground (a window's sill hangs 5 cm under its opening)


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
    if ds.design(key).category == "Doors":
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
    t = np.tan(np.radians(ds.design(key).values().get("pitch", 0)))
    top = {"roof_gable": 9 + 4 * t, "roof_hip": 9 + 4 * t, "roof_shed": 9 + 8 * t, "roof_pyramid": 9 + 4 * t,
           "roof_parapet": 9 + 1.0}[key]
    assert b.top_z == pytest.approx(top, abs=1e-6)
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


def test_the_designs_panel(qapp):
    from postterra_sketchmapper.ui.designs_panel import ICON, DesignsPanel, design_pixmap

    panel = DesignsPanel()
    assert set(panel.kind_buttons) == set(ds.CATEGORIES) and len(panel.tiles) == len(ds.DESIGNS)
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
    assert panel.kind == "Stairs" and panel.turn is not None and set(panel.boxes) == {"width", "height", "going"}
    panel.turn.setValue(45)
    assert panel.turn_deg() == 45
    panel.select("door_glass")
    assert panel.values()["width"] == 1.6  # sizes are kept for each design
    panel.select("roof_gable")
    assert panel.values() == {"pitch": 30.0}
    for d in ds.DESIGNS:
        pm = design_pixmap(d.key)
        img = pm.toImage()
        assert pm.width() == ICON * 2 and not img.isNull()
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.08, d.key  # something is drawn
    panel.deleteLater()
