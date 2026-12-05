"""Real textures on the design library's models and the Paint Bucket on their parts (design_materials.py): every
design colour with a kind of surface gets its picture without changing the shape, the parts are named for what
they are, a part is painted on one copy or every copy in one undo step, a colour material stays a plain colour,
Sample Paint copies the real picture off a textured surface or a facade photo, the plain look is still there, a
ready building has a real roof, and a project saves each picture once."""
import zipfile

import numpy as np
import pytest
from shapely.geometry import Polygon

from postterra_sketchmapper import design_buildings as db
from postterra_sketchmapper import design_materials as dm
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project, Sticker
from postterra_sketchmapper.texturing import face_normals

MODELS = [d.key for d in ds.DESIGNS if d.key in ds.BUILDERS]


def _block(w=12.0, d=8.0, h=9.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), h)
    return prj, b.id


def _area(V, F):
    t = np.asarray(V, float)[np.asarray(F)]
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()


@pytest.mark.parametrize("key", MODELS)
def test_designs_get_real_textures_without_changing_shape(key):
    parts = ds.build(key)
    tex = dm.textured(parts)
    assert len(tex) == len(parts)
    for p, t in zip(parts, tex):
        assert t.name == p.name and t.color == p.color
        if dm.ROLE.get(tuple(p.color)) is None:
            assert t is p  # lights, a car's paint, awning stripes stay plain
            continue
        assert t.image is not None and t.uv is not None and len(t.uv) == len(t.vertices)
        assert np.isfinite(t.uv).all() and t.faces.max() < len(t.vertices)
        assert np.isclose(_area(t.vertices, t.faces), _area(p.vertices, p.faces))
        # same faces, same way out
        n0, n1 = face_normals(p.vertices, p.faces), face_normals(t.vertices, t.faces)
        assert np.allclose(n0, n1, atol=1e-9)
        assert abs(float(t.image.reshape(-1, 3).mean(axis=0).mean()) - float(np.mean(p.color))) < 25
    again = dm.textured(ds.build(key))
    assert all(a.image is b.image for a, b in zip(tex, again))  # pictures are shared


def test_parts_are_named_for_what_they_are():
    names = [p.name for p in ds.build("door_panel")]
    assert names == ["Panel door frame", "Panel door timber", "Panel door dark timber", "Panel door brass"]
    window = [ds.part_word("Casement window", p) for p in ds.build("window_casement")]
    assert "frame" in window and "glass" in window and "sill" in window
    for key in MODELS:
        got = [p.name for p in ds.build(key)]
        assert len(set(got)) == len(got)


def test_paint_a_part_on_one_copy_or_every_copy():
    prj, bid = _block()
    _b, g1, m1 = ds.place_in_wall(prj, "door_panel", bid, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    _b, g2, m2 = ds.place_in_wall(prj, "door_panel", bid, (8.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    frame = 0
    assert m1.parts[frame].name == "Panel door frame" and all(a is b for a, b in zip(m1.parts, m2.parts))
    brick = np.zeros((16, 32, 3), np.uint8)
    brick[:, :, 0] = 170
    brick[::4] = 60
    n = len(prj._undo)
    assert dm.paint_part(prj, m1.id, frame, brick, (0.9, 0.6)) == 1
    assert len(prj._undo) == n + 1
    m1, m2 = prj.model(m1.id), prj.model(m2.id)
    assert m1.parts[frame].image is not None and m1.parts[frame].image.shape == brick.shape
    assert dm.made_here(m2.parts[frame].image) == ("Timber", dm.TILE["timber"])  # the other copy kept timber
    assert all(a is b for a, b in zip(m1.parts[1:], m2.parts[1:]))  # the rest is still shared
    assert prj.undo() and dm.made_here(prj.model(m1.id).parts[frame].image) is not None
    assert dm.paint_part(prj, m1.id, frame, brick, (0.9, 0.6), every_copy=True) == 2
    m1, m2 = prj.model(m1.id), prj.model(m2.id)
    assert m1.parts[frame] is m2.parts[frame] and m1.parts[frame].image.shape == brick.shape
    _b, _g3, m3 = ds.place_in_wall(prj, "door_panel", bid, (10.5, 0.0, 1.0), (0.0, -1.0, 0.0))
    assert m3.parts[frame] is m1.parts[frame]  # the component itself was painted: later copies have it
    with pytest.raises(ValueError):
        dm.paint_part(prj, m1.id, 99, brick)


def test_every_copy_reaches_a_copy_painted_on_its_own_but_not_other_sizes():
    prj, bid = _block(w=18.0)
    out = (0.0, -1.0, 0.0)
    ms = [ds.place_in_wall(prj, "door_panel", bid, (x, 0.0, 1.0), out)[2] for x in (3.0, 6.0, 9.0)]
    wide = ds.place_in_wall(prj, "door_panel", bid, (13.0, 0.0, 1.0), out, {"width": 1.4})[2]
    frame, leaf = 0, 1
    assert ms[1].parts[leaf].name == "Panel door timber"
    grey = np.random.default_rng(3).integers(90, 140, (16, 16, 3), dtype=np.uint8)
    dm.paint_part(prj, ms[1].id, frame, grey, (1.0, 1.0))  # this copy's frame on its own
    alone = prj.model(ms[1].id).parts[frame]
    brick = np.random.default_rng(4).integers(120, 200, (16, 16, 3), dtype=np.uint8)
    n = len(prj._undo)
    assert dm.paint_part(prj, ms[0].id, leaf, brick, (0.5, 0.5), every_copy=True) == 3
    assert len(prj._undo) == n + 1
    now = [prj.model(m.id) for m in ms]
    assert now[0].parts[leaf] is now[1].parts[leaf] is now[2].parts[leaf]
    assert now[1].parts[frame] is alone  # its own frame stays
    assert all(a is b for a, b in zip(now[0].parts, now[2].parts))  # the others still share everything
    assert dm.made_here(prj.model(wide.id).parts[leaf].image)  # another size is another design
    later = ds.place_in_wall(prj, "door_panel", bid, (15.5, 0.0, 1.0), out)[2]
    assert later.parts[leaf] is now[0].parts[leaf]
    assert prj.undo() and prj.undo()
    assert prj.model(ms[1].id).parts[frame] is alone and dm.made_here(prj.model(ms[1].id).parts[leaf].image)


def test_a_colour_material_paints_a_plain_colour_and_keeps_the_models_colour():
    prj, _bid = _block()
    _g, m = ds.place_model(prj, "bench", (20.0, 0.0, 0.0))
    prj.set_model_color(m.id, (10, 200, 30))
    dm.paint_part(prj, m.id, 0, np.full((8, 8, 3), (90, 80, 70), np.uint8))
    m = prj.model(m.id)
    assert m.color is None and m.parts[0].color == (90, 80, 70) and m.parts[0].image is None
    assert all(p.color == (10, 200, 30) and p.image is None for p in m.parts[1:])


def test_paint_models_gives_every_part_the_picture():
    prj, _bid = _block()
    _g, m1 = ds.place_model(prj, "tree_round", (20.0, 0.0, 0.0))
    _g, m2 = ds.place_model(prj, "tree_round", (25.0, 0.0, 0.0))
    img = np.random.default_rng(1).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    n = len(prj._undo)
    assert dm.paint_models(prj, [m1.id, m2.id], img, (1.0, 1.0)) == 2 and len(prj._undo) == n + 1
    m1, m2 = prj.model(m1.id), prj.model(m2.id)
    assert all(p.image is img for p in m1.parts) and all(a is b for a, b in zip(m1.parts, m2.parts))


def _atlas_wall():
    """A 4 x 3 m wall of small quads whose picture is cut in two pieces: left of x = 2 m red, right blue."""
    img = np.zeros((64, 128, 3), np.uint8)
    img[:, :64] = (200, 50, 50)
    img[:, 64:] = (50, 50, 200)
    xs, zs = np.linspace(0, 4, 9), np.linspace(0, 3, 7)
    V, T, F = [], [], []
    for i in range(8):
        for j in range(6):
            k = len(V)
            V += [(xs[i], 0, zs[j]), (xs[i + 1], 0, zs[j]), (xs[i + 1], 0, zs[j + 1]), (xs[i], 0, zs[j + 1])]
            u0 = 0.0 if xs[i] < 2 else 0.5
            T += [(u0 + 0.1, 0.1), (u0 + 0.4, 0.1), (u0 + 0.4, 0.9), (u0 + 0.1, 0.9)]
            F += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    return np.array(V, float), np.array(F), np.array(T, float), img


def test_sample_paint_copies_the_real_picture_through_its_pieces():
    V, F, T, img = _atlas_wall()
    got = dm.copy_texture(V, F, T, img, 0, (2.0, 0.0, 1.5), (0.0, -1.0, 0.0), 1.0)
    assert got is not None
    piece, size = got
    assert size == 1.0 and piece.shape[0] == piece.shape[1] >= dm.COPY_PIXELS[0]
    mid = piece.shape[0] // 2
    assert tuple(piece[mid, 2]) == (200, 50, 50) and tuple(piece[mid, -3]) == (50, 50, 200)
    # off the wall's edge the nearest pixel seen fills in
    corner = dm.copy_texture(V, F, T, img, 0, (0.0, 0.0, 0.0), (0.0, -1.0, 0.0), 1.0)[0]
    assert tuple(corner[-1, 0]) == (200, 50, 50)
    assert dm.copy_texture(V, F, None, None, 0, (2.0, 0.0, 1.5), (0.0, -1.0, 0.0)) is None


def test_sample_paint_on_a_facade_photo():
    prj, bid = _block()
    photo = np.zeros((300, 1200, 3), np.uint8)
    photo[:, :600] = (180, 60, 40)
    photo[:, 600:] = (40, 60, 180)
    door = np.full((210, 100, 3), (120, 80, 40), np.uint8)
    prj.stickers.append(Sticker("wall photo", photo, np.array([6.0, 0.0, 4.5]), np.array([0.0, -1.0, 0.0]), 12.0,
                                9.0, building_id=bid, backdrop=True))
    prj.stickers.append(Sticker("door photo", door, np.array([3.0, 0.0, 1.05]), np.array([0.0, -1.0, 0.0]), 1.0,
                                2.1, building_id=bid))
    prj._refresh_stickers()
    st, a, b = dm.sticker_at(prj, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0), bid)
    assert st.name == "door photo"  # a detail photo before the wall photo
    img, tile, whole = dm.sticker_picture(st, a, b)
    assert whole and tile == (1.0, 2.1) and img.shape == door.shape
    st, a, b = dm.sticker_at(prj, (9.0, 0.0, 4.0), (0.0, -1.0, 0.0), bid)
    img, tile, whole = dm.sticker_picture(st, a, b)
    assert st.name == "wall photo" and not whole and np.allclose(tile, (dm.COPY_SIZE,) * 2, atol=0.02)
    assert tuple(img[img.shape[0] // 2, img.shape[1] // 2]) == (40, 60, 180)
    assert dm.sticker_at(prj, (6.0, 0.0, 4.5), (1.0, 0.0, 0.0), bid) is None  # another wall


def test_plain_look_and_textured_look_are_separate_components():
    prj, _bid = _block()
    g1, m1 = ds.place_model(prj, "stairs_straight", (20.0, 0.0, 0.0), textured=False)
    g2, m2 = ds.place_model(prj, "stairs_straight", (25.0, 0.0, 0.0))
    assert all(p.image is None for p in m1.parts) and any(p.image is not None for p in m2.parts)
    assert g1.definition != g2.definition
    assert prj.definition(g1.definition).attributes["look"] == "plain"
    assert prj.definition(g2.definition).attributes["look"] == "textured"


def test_a_ready_building_has_a_real_roof_and_textured_parts():
    prj = Project()
    prj.new_scene()
    b, groups, _skipped = db.place_building(prj, "house_gable", (0.0, 0.0, 0.0))
    assert prj.building_textures[b.id]["roof"].name == "Roof tiles"
    assert any(p.image is not None for g in groups for mid in g.models for p in prj.model(mid).parts)
    b2, _groups, _ = db.place_building(prj, "house_gable", (20.0, 0.0, 0.0))
    assert prj.building_textures[b2.id]["roof"] is prj.building_textures[b.id]["roof"]  # one picture
    b3, groups3, _ = db.place_building(prj, "office", (60.0, 0.0, 0.0), textured=False)
    assert "roof" not in prj.building_textures[b3.id]
    assert all(p.image is None for g in groups3 for mid in g.models for p in prj.model(mid).parts)


def test_textured_designs_save_each_picture_once(tmp_path):
    prj, bid = _block(w=30.0)
    for x in (3.0, 7.0, 11.0, 15.0):
        ds.place_in_wall(prj, "window_casement", bid, (x, 0.0, 5.0), (0.0, -1.0, 0.0))
    _g, m = ds.place_model(prj, "tree_palm", (40.0, 0.0, 0.0))
    dm.paint_part(prj, m.id, 0, np.full((8, 8, 3), (1, 2, 3), np.uint8))
    path = tmp_path / "textured.ptsm"
    prj.save(str(path))
    models = list(prj.models) + [mm for cd in prj.definitions for mm in cd.content.get("models", [])]
    pictures = {id(p.image) for mm in models for p in mm.parts if p.image is not None}
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
    pngs = [n for n in names if n.startswith("models/") and n.endswith(".png")]
    assert len(pngs) == len(pictures) and len(names) == len(set(names))  # each picture once, no name twice
    back = Project.open(str(path))
    for a, b in zip(prj.models, back.models):
        assert len(a.parts) == len(b.parts)
        for p, q in zip(a.parts, b.parts):
            assert (p.image is None) == (q.image is None) and p.color == q.color
            if p.image is not None:
                # (a saved picture comes back with an alpha channel)
                assert np.array_equal(np.asarray(p.image)[..., :3], np.asarray(q.image)[..., :3])
                assert np.allclose(p.uv, q.uv)


def test_the_designs_panel_has_real_textures_on(qapp):
    from postterra_sketchmapper.ui.designs_panel import DesignsPanel

    panel = DesignsPanel()
    assert panel.real_textures()
    panel.real.setChecked(False)
    assert not panel.real_textures()
    assert "Paint Bucket" in panel.paint_tip.text() and "Alt+click" in panel.paint_tip.text()
