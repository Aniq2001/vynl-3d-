"""Making and placing community presets (preset_use.py): a painted design door shares as a small "design" preset
and is pushed into a wall again in one undo step without touching the user's own copies; a ready building shares
as an editable component (walls still push/pull, doors still openings, textures kept); the same preset placed
twice shares one component, a name clash gets a free name; far-away and too-big selections; a part name a newer
app gave is skipped with a note; materials and themes; Shift+click painting skips preset copies."""
import io
import zipfile
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Polygon, box

from postterra_sketchmapper import design_buildings as db
from postterra_sketchmapper import design_materials as dm
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import osm
from postterra_sketchmapper import preset_use as pu
from postterra_sketchmapper import roofs
from postterra_sketchmapper import presets as pr
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project, _solid_of


def _thumb() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (pr.THUMB, pr.THUMB), (200, 180, 150)).save(buf, format="PNG")
    return buf.getvalue()


def _info(name="Teak door", category="Doors"):
    return {"name": name, "category": category, "description": "For the tests.", "tags": ["test"], "author": "Ali"}


def _block(w=12.0, d=8.0, h=9.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), h)
    return prj, b.id


def _stripes():
    img = np.zeros((20, 10, 3), np.uint8)
    img[:] = (150, 100, 60)
    img[::3] = (90, 60, 30)
    return img


TIMBER = 1  # door_panel's parts: frame, timber, dark timber, brass


def _read(data):
    return pr.read_preset(data, pu.catalogue())[0]


def _door_preset():
    prj, bid = _block()
    _b, _g, m = ds.place_in_wall(prj, "door_panel", bid, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0),
                                 values={"width": 0.9, "height": 2.1})
    dm.paint_part(prj, m.id, TIMBER, _stripes(), (0.5, 1.0))
    assert pu.share_kind(prj, [], [m.id]) == "design"
    return _read(pu.make_preset(prj, [], [m.id], _info(), _thumb()))


def _owner_definition(prj, mid):
    return prj.group(prj.owner_of("model", mid)).definition


def test_design_door_round_trip():
    preset = _door_preset()
    assert preset.kind == "design" and list(preset.meta["design"]["parts"]) == ["Panel door timber"]
    key, values, textured, variant, notes = pu.design_variant(preset)
    assert (key, values["width"], values["height"], textured, notes) == ("door_panel", 0.9, 2.1, True, [])
    prj, bid = _block()
    before = _solid_of(prj.building(bid)).volume()
    n = len(prj._undo)
    _b, _g, m = ds.place_in_wall(prj, key, bid, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0), values=values,
                                 textured=textured, variant=variant)
    opening = Polygon(ds.opening_outline("door_panel", 0.9, 2.1)).area * values["depth"]
    assert before - _solid_of(prj.building(bid)).volume() == pytest.approx(opening, rel=1e-6)
    assert np.array_equal(np.asarray(m.parts[TIMBER].image)[..., :3], _stripes())
    assert dm.made_here(m.parts[0].image) is not None  # the frame keeps the app's own texture
    assert len(prj._undo) == n + 1
    assert prj.undo()
    assert _solid_of(prj.building(bid)).volume() == pytest.approx(before) and not prj.models


def test_design_preset_leaves_existing_copies_alone():
    preset = _door_preset()
    key, values, textured, variant, _notes = pu.design_variant(preset)
    prj, bid = _block()
    _b, _g, plain = ds.place_in_wall(prj, "door_panel", bid, (8.0, 0.0, 1.0), (0.0, -1.0, 0.0), values=values)
    parts = list(plain.parts)
    _b, _g, m = ds.place_in_wall(prj, key, bid, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0), values=values,
                                 textured=textured, variant=variant)
    assert all(a is b for a, b in zip(prj.model(plain.id).parts, parts))
    assert _owner_definition(prj, plain.id) != _owner_definition(prj, m.id)


def test_same_preset_twice_shares_one_definition():
    key, values, textured, variant, _notes = pu.design_variant(_door_preset())
    prj, bid = _block()
    _b, g1, _m = ds.place_in_wall(prj, key, bid, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0), values=values,
                                  textured=textured, variant=variant)
    _b, g2, _m = ds.place_in_wall(prj, key, bid, (8.0, 0.0, 1.0), (0.0, -1.0, 0.0), values=values,
                                  textured=textured, variant=variant)
    assert g1.definition == g2.definition
    kiosk = _kiosk_preset()
    target = Project()
    target.new_scene()
    name = pu.add_definitions(target, kiosk)
    count = len(target.definitions)
    assert pu.add_definitions(target, kiosk) == name and len(target.definitions) == count


def _kiosk_preset():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 4, 3), 3.0)
    prj.make_component([b.id], [], "Kiosk")
    g = prj.groups[0]
    assert pu.share_kind(prj, list(g.buildings), []) == "component"
    return _read(pu.make_preset(prj, list(g.buildings), [], _info("Kiosk", "Models"), _thumb()))


def test_name_clash_gets_unique_name():
    kiosk = _kiosk_preset()
    prj = Project()
    prj.new_scene()
    mine = prj.add_building(box(10, 10, 12, 12), 2.0)
    prj.make_component([mine.id], [], "Kiosk")
    own = prj.definition("Kiosk")
    content = own.content
    name = pu.add_definitions(prj, kiosk)
    assert name != "Kiosk" and name.startswith("Kiosk")
    assert prj.definition("Kiosk") is own and own.content is content  # the user's own Kiosk is untouched
    g = prj.place_component(name, np.eye(4))
    assert len(g.buildings) == 1


def test_ready_building_stays_editable():
    prj = Project()
    prj.new_scene()
    b, groups, _skipped = db.place_building(prj, "shophouse", (0.0, 0.0, 0.0))
    x0, y0, x1, y1 = prj.building(b.id).polygon.bounds
    prj.push_pull_face(b.id, (x1, (y0 + y1) / 2, b.base_z + 1.0), (1.0, 0.0, 0.0), 0.5)
    mids = [mid for g in groups for mid in prj.group_items(g.id)[1]]
    door = next(mid for mid in mids if prj.model(mid).source == "design:door_panel"
                or prj.model(mid).source.startswith("design:door"))
    dm.paint_part(prj, door, 0, _stripes(), (0.5, 1.0))
    assert pu.share_kind(prj, [b.id], mids) == "component"
    preset = _read(pu.make_preset(prj, [b.id], mids, _info("My shophouse", "Buildings"), _thumb()))
    assert preset.kind == "component"
    target = Project()
    target.new_scene()
    name = pu.add_definitions(target, preset)
    g = target.place_component(name, np.eye(4))
    assert len(g.buildings) == 1
    nb = target.building(g.buildings[0])
    whole = roofs.whole(prj.building(b.id))  # a preset carries the roof joined onto its walls (roofs.py)
    assert nb.roof is None and nb.solid.is_closed() and nb.solid.volume() == pytest.approx(whole.volume(), rel=1e-6)
    assert len(ds.openings_on(target, nb.id)) == len(ds.openings_on(prj, b.id)) > 0
    assert ({k: t.name for k, t in target.building_textures[nb.id].items()}
            == {k: t.name for k, t in prj.building_textures[b.id].items()})
    painted = [p for mm in target.models for p in mm.parts if p.image is not None
               and np.array_equal(np.asarray(p.image)[..., :3], _stripes())]
    assert painted  # the repainted door came along
    x0, y0, x1, y1 = nb.polygon.bounds
    v = nb.solid.volume()
    target.push_pull_face(nb.id, (x1, (y0 + y1) / 2, nb.base_z + 1.0), (1.0, 0.0, 0.0), 0.5)
    assert target.building(nb.id).solid.volume() > v + 1.0
    target.explode(g.id)
    assert target.owner_of("building", nb.id) is None


def test_far_away_building_packs_near_origin():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(500_000, 200_000, 500_010, 200_008), 6.0)
    content, axes = prj.pack_selection([b.id], [])
    assert axes[0, 3] == pytest.approx(500_000) and axes[1, 3] == pytest.approx(200_000)
    assert max(abs(c) for c in content["buildings"][0].polygon.bounds) < 100
    assert prj.groups == [] and prj.building(b.id).polygon.bounds[0] == pytest.approx(500_000)  # unchanged
    preset = _read(pu.make_preset(prj, [b.id], [], _info("Far shed", "Buildings"), _thumb()))
    target = Project()
    target.new_scene()
    g = target.place_component(pu.add_definitions(target, preset), np.eye(4))
    assert max(abs(c) for c in target.building(g.buildings[0]).polygon.bounds) < 100


def test_too_many_triangles_is_refused_by_name():
    prj = Project()
    prj.new_scene()
    faces = np.zeros((pr.MAX_TRIANGLES + 1, 3), np.int64) + [0, 1, 2]
    part = MeshPart(vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), faces=faces, name="scan")
    m = ModelObject(id=prj._next_model_id(), name="Scan", parts=[part], matrix=np.eye(4))
    prj.models.append(m)
    with pytest.raises(pr.PresetError, match=r"too big to share: 200,001 triangles \(limit 200,000\)"):
        pu.make_preset(prj, [], [m.id], _info("Scan", "Models"), _thumb())


def test_unknown_part_name_is_skipped_with_note():
    preset = _door_preset()
    parts = preset.meta["design"]["parts"]
    parts["Panel door spaceship"] = parts.pop("Panel door timber")
    _key, _values, _textured, variant, notes = pu.design_variant(preset)
    assert TIMBER not in variant.parts and any("Panel door spaceship" in n for n in notes)


def test_material_and_theme_round_trip():
    img = _stripes()
    preset = _read(pu.make_material_preset("Teak", img, (0.5, 1.0), _info("Teak", "Materials"), _thumb()))
    name, image, tile = pu.material_of(preset)
    assert name == "Teak" and tile == (0.5, 1.0) and np.array_equal(np.asarray(image)[..., :3], img)
    from dataclasses import replace

    from postterra_sketchmapper.ui import appearance

    theme = replace(appearance.preset("ocean"), name="Mint", builtin=False)
    preset = _read(pu.make_theme_preset(theme, _info("Mint", "Themes"), _thumb()))
    assert preset.kind == "theme" and pu.theme_of(preset) == theme


def test_shift_paint_plain_copy_skips_preset_copies():
    key, values, textured, variant, _notes = pu.design_variant(_door_preset())
    prj, bid = _block(w=20.0)
    _b, _g, a = ds.place_in_wall(prj, "door_panel", bid, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0), values=values)
    _b, _g, b = ds.place_in_wall(prj, "door_panel", bid, (7.0, 0.0, 1.0), (0.0, -1.0, 0.0), values=values)
    _b, _g, p = ds.place_in_wall(prj, key, bid, (11.0, 0.0, 1.0), (0.0, -1.0, 0.0), values=values,
                                 textured=textured, variant=variant)
    dm.paint_part(prj, b.id, 0, _stripes())  # a copy painted on its own is still a copy
    preset_parts = list(prj.model(p.id).parts)
    brick = np.zeros((8, 8, 3), np.uint8)
    brick[::2] = (170, 60, 50)
    assert dm.paint_part(prj, a.id, 0, brick, (0.9, 0.6), every_copy=True) == 2
    assert all(x is y for x, y in zip(prj.model(p.id).parts, preset_parts))


def test_meta_carries_app_version():
    meta = _door_preset().meta
    assert meta["app_version"] == osm.APP_VERSION and meta["licence"] == "CC0-1.0"
    assert meta["name"] == "Teak door" and meta["author"] == "Ali" and meta["format"] == pr.FORMAT


def test_catalogue_knows_every_design_and_theme_field():
    cat = pu.catalogue()
    assert set(cat["designs"]) == set(ds.BY_KEY)
    assert cat["designs"]["door_panel"]["params"]["width"] == [d.lo for d in ds.design("door_panel").params
                                                               if d.key == "width"] + [
        d.hi for d in ds.design("door_panel").params if d.key == "width"]
    assert "Panel door timber" in cat["designs"]["door_panel"]["parts"]
    assert "accent" in cat["theme_fields"] and cat["theme_fields"]["blobs"] == "colours:4"


def test_the_catalogue_builds_only_the_design_asked_for(monkeypatch):
    """Saving one model built all of the ~490 pieces for their part names: the window froze for 15 to 30 s."""
    built = []
    real = ds.build
    monkeypatch.setattr(pu.ds, "build", lambda key, *a, **k: built.append(key) or real(key, *a, **k))
    pu._catalogue_design.cache_clear()
    cat = pu.catalogue()
    assert len(cat["designs"]) == len(ds.DESIGNS) and "door_panel" in cat["designs"] and built == []
    assert cat["designs"].get("door_from_the_future") is None and built == []
    assert "Panel door timber" in cat["designs"]["door_panel"]["parts"] and built == ["door_panel"]
    cat["designs"]["door_panel"]["parts"].clear()  # a caller's change stays the caller's
    assert pu.catalogue()["designs"]["door_panel"]["parts"] and built == ["door_panel"]


def test_a_prepared_preset_is_the_selection_as_it_was_then():
    """Save to My warehouse packs on a background thread: what is edited meanwhile stays out of the file."""
    prj = Project()
    ds.place_model(prj, "bench", (0, 0, 0))
    part = MeshPart(vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float),
                    faces=np.array([[0, 1, 2]], np.int64), name="roof", color=(10, 20, 30))
    m = ModelObject(id=prj._next_model_id(), name="House", parts=[part], matrix=np.eye(4))
    prj.models.append(m)
    info = {"name": "Both", "category": "Models", "description": "", "tags": [], "author": "Ali"}
    mids = {x.id for x in prj.models}
    pack = pu.prepare_preset(prj, set(), mids, info)
    n = sum(len(p.faces) for x in prj.models for p in x.parts)
    m.parts[0] = replace(part, color=(200, 0, 0))
    m.parts.append(part)
    prj.models.clear()
    preset = pr.read_preset(pack(_thumb()), pu.catalogue())[0]
    assert preset.meta["component"]["counts"] == {"buildings": 0, "models": 2, "triangles": n}


def test_shared_preset_keeps_no_file_path_or_layer_names():
    """Sharing an imported model must not publish where it came from on the sharer's PC (user name, folders, client
    names) nor the sharer's layer names; a design copy's own "design:" source stays (painting copies needs it)."""
    prj = Project()
    prj.new_scene()
    part = MeshPart(vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float),
                    faces=np.array([[0, 1, 2]], np.int64), name="roof")
    m = ModelObject(id=prj._next_model_id(), name="House", parts=[part], matrix=np.eye(4),
                    layer="Client ACME", source="C:/Users/Ali Secret/Documents/Client ACME/house.glb")
    prj.models.append(m)
    b = prj.add_building(box(5, 0, 9, 4), 3.0)
    b.layer = "Ali private"
    data = pu.make_preset(prj, [b.id], [m.id], _info("House", "Models"), _thumb())
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        blobs = b"".join(z.read(n) for n in z.namelist())
    for secret in (b"Ali Secret", b"Client ACME", b"house.glb", b"Ali private", b"C:/Users"):
        assert secret not in blobs, secret
    m.source = "design:door_panel"
    preset = _read(pu.make_preset(prj, [], [m.id], _info("House", "Models"), _thumb()))
    assert b"design:door_panel" in b"".join(v for k, v in preset.files.items() if k.startswith("content/"))
