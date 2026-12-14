"""Opening any .skp through OpenSKP (skp_open.py): the vendored OpenSKP parses the file, SketchMapper triangulates."""
import io
import time

import numpy as np
import pytest
from PIL import Image
from skp_helpers import CROSS_CHECK, DATA, IN2, model_area, model_box, reference, textured_part, triangle_normals

from postterra_sketchmapper import skp_native, skp_open
from postterra_sketchmapper.loaders import MeshModel
from postterra_sketchmapper.third_party.openskp import _core, create
from postterra_sketchmapper.third_party.openskp.model import (Definition, Edge, Face, Instance, SkpFile, SkpModel,
                                                               Vertex)

INCH = 0.0254
FIXTURES = sorted(f for f in DATA.glob("*.skp") if f.name not in CROSS_CHECK)
# a fixture OpenSKP reads only in part (SkpModel.unread_root_entities): what it read opens, with a warning
READ_IN_PART = {"classic_scenes_2018.skp": 65}


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_every_2013_to_2020_fixture_matches_openskps_own_reading(path):
    area, lo, hi = reference(path)
    if area == 0:
        with pytest.raises(ValueError, match="No faces found"):
            skp_open.load(path)
        return
    m = skp_open.load(path)
    assert model_area(m) == pytest.approx(area, rel=0.005)
    got_lo, got_hi = model_box(m)
    assert np.allclose(got_lo, lo, atol=0.001) and np.allclose(got_hi, hi, atol=0.001)


def test_a_file_openskp_reads_only_in_part_opens_what_was_read_with_a_warning(caplog):
    for name, unread in READ_IN_PART.items():
        assert SkpFile.open(DATA / name).parse().unread_root_entities == unread
        caplog.clear()
        with caplog.at_level("WARNING", logger=skp_open.__name__):
            m = skp_open.load(DATA / name)
        assert model_area(m) > 0
        said = [r.getMessage() for r in caplog.records if r.name == skp_open.__name__]
        assert said == [f"{name}: {unread} items of the file could not be read and were left out."]


def _placed(ref, x=0.0, y=0.0):
    return Instance(ref_idx=ref, matrix=[1, 0, 0, 0, 1, 0, 0, 0, 1, x, y, 0, 1])


def test_a_component_placed_inside_itself_is_left_out(tmp_path, monkeypatch):
    # only a damaged file has one: placed twice inside itself it would make 2 ** 64 copies, a hang
    loop = Definition(id=7, name="Loop", instances=[_placed(7, x=20), _placed(7, y=20)])
    for i, (x, y) in enumerate([(0, 0), (10, 0), (10, 10), (0, 10)], start=1):
        loop.vertices[i] = Vertex(i, x, y, 0.0)
        loop.edges[i] = Edge(i, i, i % 4 + 1)
    loop.faces[1] = Face(1, loops=[[(e, 1) for e in range(1, 5)]], normal=(0.0, 0.0, 1.0))
    model = SkpModel(definitions={7: loop}, root=Definition(name="ROOT", instances=[_placed(7), _placed(7, x=100)]))
    monkeypatch.setattr(SkpFile, "parse", lambda self: model)
    monkeypatch.setattr(skp_open, "MAX_DEPTH", 8)  # without the guard: 2 x 255 squares, quickly, not a hang
    path = tmp_path / "loop.skp"
    path.write_bytes(b"")
    m = skp_open.load(path)
    assert model_area(m) == pytest.approx(2 * 100 * IN2, rel=1e-9)  # once per placement in the model
    lo, hi = model_box(m)
    assert np.allclose(lo, 0.0) and np.allclose(hi, np.array([110.0, 10.0, 0.0]) * INCH)


def _square(did, name, instances=()):
    """A definition holding one 10 x 10 in square face, and *instances* of others."""
    d = Definition(id=did, name=name, instances=list(instances))
    for i, (x, y) in enumerate([(0, 0), (10, 0), (10, 10), (0, 10)], start=1):
        d.vertices[i] = Vertex(i, x, y, 0.0)
        d.edges[i] = Edge(i, i, i % 4 + 1)
    d.faces[1] = Face(1, loops=[[(e, 1) for e in range(1, 5)]], normal=(0.0, 0.0, 1.0))
    return d


def _opened(model, tmp_path, monkeypatch, name="x.skp"):
    monkeypatch.setattr(SkpFile, "parse", lambda self: model)
    path = tmp_path / name
    path.write_bytes(b"")
    return skp_open.load(path)


def test_a_file_read_in_part_says_how_many_items_are_missing(tmp_path, monkeypatch):
    for name, unread in READ_IN_PART.items():
        assert skp_open.load(DATA / name).note == f"{unread} items of the file could not be read"
    model = SkpModel(definitions={1: _square(1, "Sq")}, root=Definition(name="ROOT", instances=[_placed(1)]))
    model.unread_root_entities = 1
    assert _opened(model, tmp_path, monkeypatch).note == "1 item of the file could not be read"
    model.unread_root_entities = 0
    assert _opened(model, tmp_path, monkeypatch).note == ""  # the whole file was read: nothing to say


def _nested(levels):
    """Definitions 1 .. levels, each placing the next twice, the last a square: 2 ** (levels - 1) squares from a few
    records, as a crafted file can nest them."""
    defs = {k: Definition(id=k, name=f"L{k}", instances=[_placed(k + 1), _placed(k + 1, x=20)])
            for k in range(1, levels)}
    defs[levels] = _square(levels, f"L{levels}")
    return SkpModel(definitions=defs, root=Definition(name="ROOT", instances=[_placed(1)]))


def test_copies_nested_past_the_cap_are_an_error_not_a_hang(tmp_path, monkeypatch):
    assert skp_open.MAX_PLACEMENTS == _core.MAX_EXPANDED_INSTANCES  # OpenSKP's own cap
    monkeypatch.setattr(skp_open, "MAX_PLACEMENTS", 10_000)
    m = _opened(_nested(12), tmp_path, monkeypatch)  # 4,096 placements: under the cap, all of them come in
    assert model_area(m) == pytest.approx(2 ** 11 * 100 * IN2, rel=1e-9)
    monkeypatch.setattr(skp_open, "MAX_PLACEMENTS", 1_000)
    with pytest.raises(skp_open.SkpOpenError, match="more than 1,000 times"):
        _opened(_nested(12), tmp_path, monkeypatch)
    monkeypatch.undo()
    t0 = time.perf_counter()
    with pytest.raises(skp_open.SkpOpenError, match="more than 50,000,000 times"):
        _opened(_nested(60), tmp_path, monkeypatch)  # 2 ** 60 copies: counted, never placed
    assert time.perf_counter() - t0 < 2.0


def test_a_file_openskp_read_nothing_of_is_a_skp_open_error_not_no_faces(tmp_path, monkeypatch):
    # part of the file could not be read and what was read has no faces: not "no surfaces", the SDK may still try
    model = SkpModel(root=Definition(name="ROOT"))
    model.unread_root_entities = 167
    monkeypatch.setattr(SkpFile, "parse", lambda self: model)
    path = tmp_path / "damaged.skp"
    path.write_bytes(b"")
    with pytest.raises(skp_open.SkpOpenError, match="only part of the file could be read"):
        skp_open.load(path)
    model.unread_root_entities = 0  # nothing unread and nothing visible: the file really is empty
    with pytest.raises(ValueError, match="No faces found"):
        skp_open.load(path)


@pytest.mark.parametrize("damage", [None, "missing edge", "unknown corner", "two corners"])
def test_a_face_whose_hole_cant_be_followed_is_left_out_not_filled(tmp_path, monkeypatch, damage):
    # a 100 x 100 in square with a 20 x 20 in hole, and a 10 x 10 in square beside it
    root = Definition(name="ROOT")
    points = [(0, 0), (100, 0), (100, 100), (0, 100), (40, 40), (60, 40), (60, 60), (40, 60),
              (200, 0), (210, 0), (210, 10), (200, 10)]
    for i, (x, y) in enumerate(points, start=1):
        root.vertices[i] = Vertex(i, x, y, 0.0)
    for start in (1, 5, 9):  # each ring of four corners closed by its own four edges
        for k in range(4):
            root.edges[start + k] = Edge(start + k, start + k, start + (k + 1) % 4)
    hole = [(e, 1) for e in range(5, 9)]
    if damage == "missing edge":
        hole[-1] = (99, 1)
    elif damage == "unknown corner":
        root.edges[8] = Edge(8, 8, 77)
    elif damage == "two corners":
        hole = hole[:2]
    root.faces[1] = Face(1, loops=[[(e, 1) for e in range(1, 5)], hole], normal=(0.0, 0.0, 1.0))
    root.faces[2] = Face(2, loops=[[(e, 1) for e in range(9, 13)]], normal=(0.0, 0.0, 1.0))
    model = SkpModel(root=root)
    monkeypatch.setattr(SkpFile, "parse", lambda self: model)
    path = tmp_path / "holed.skp"
    path.write_bytes(b"")
    m = skp_open.load(path)
    squares = 100 * 100 - 20 * 20 + 10 * 10 if damage is None else 10 * 10  # never the square filled over its hole
    assert model_area(m) == pytest.approx(squares * IN2, rel=1e-9)
    area, lo, hi = reference(path)
    assert area == pytest.approx(squares * IN2, rel=1e-9)
    assert np.allclose(model_box(m), (lo, hi))
    if damage is not None:  # the other face still comes in
        assert np.allclose(lo, np.array([200.0, 0.0, 0.0]) * INCH) and np.allclose(hi, np.array([210, 10, 0]) * INCH)


def test_openskps_own_triangulation_is_never_used(monkeypatch):
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise AssertionError("OpenSKP's own triangulation was used")

    monkeypatch.setattr(_core, "triangulate_face_3d", fail)
    for path in FIXTURES:
        try:
            skp_open.load(path)
        except ValueError as e:
            assert "No faces found" in str(e)
    assert not calls


# ---------------------------------------------------------------- files written with the vendored writer
def _save(builder, tmp_path, name):
    path = tmp_path / name
    builder.save(str(path))
    return path


def _png(width, height):
    """A PNG whose top-left pixel is red and the rest green."""
    im = Image.new("RGBA", (width, height), (10, 200, 30, 255))
    im.putpixel((0, 0), (255, 0, 0, 255))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _textured_file(tmp_path):
    """A 40 x 10 inch face with a 4 x 2 pixel texture applied 20 x 10 inches (no pins), and a red face beside it."""
    b = create.create()
    grass = b.add_texture_material_bytes("Grass", _png(4, 2), applied_width=20, applied_height=10)
    red = b.add_material("Red", (255, 0, 0))
    b.add_face([(0, 0, 0), (40, 0, 0), (40, 10, 0), (0, 10, 0)], material=grass)
    b.add_face([(0, 20, 0), (40, 20, 0), (40, 30, 0), (0, 30, 0)], material=red)
    return _save(b, tmp_path, "textured.skp")


def test_a_face_with_a_hole_keeps_its_hole(tmp_path):
    b = create.create()
    b.add_face([(0, 0, 0), (200, 0, 0), (200, 0, 100), (0, 0, 100)],
               holes=[[(80, 0, 30), (120, 0, 30), (120, 0, 70), (80, 0, 70)]])
    path = _save(b, tmp_path, "hole.skp")
    assert model_area(skp_open.load(path)) == pytest.approx((200 * 100 - 40 * 40) * IN2, rel=1e-9)


L_SHAPE = [(10, 10, 0), (0, 10, 0), (0, 20, 0), (30, 20, 0), (30, 0, 0), (10, 0, 0)]  # (10, 10) is the reflex corner


@pytest.mark.parametrize("start", range(len(L_SHAPE)), ids=lambda s: "reflex corner first" if s == 0 else f"from {s}")
def test_a_concave_face_is_not_fanned(tmp_path, start):
    # a fan from the reflex corner happens to cover an L exactly, so the face is tried from every corner: a fan from
    # (0, 10), say, would cover 600 square inches
    b = create.create()
    b.add_face(L_SHAPE[start:] + L_SHAPE[:start])
    path = _save(b, tmp_path, "l_shape.skp")
    assert model_area(skp_open.load(path)) == pytest.approx((30 * 20 - 10 * 10) * IN2, rel=1e-9)


def test_matrix_matches_openskps_transform_point():
    m13 = [0, -1, 0, 1, 0, 0, 0, 0, 1, 10, 20, 30, 0.5]
    p = (1.0, 2.0, 3.0)
    assert np.allclose((skp_open._matrix(m13) @ [*p, 1])[:3], _core.transform_point(p, m13))
    assert np.allclose(skp_open._matrix([]), np.eye(4))  # no matrix: where it is, as transform_point


def test_mirrored_and_painted_copies_face_out_and_take_their_paint(tmp_path):
    b = create.create()
    red = b.add_material("Red", (255, 0, 0))
    blue = b.add_material("Blue", (0, 0, 255))
    with b.add_component_definition("Tile") as tile:
        tile.add_face([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)])  # unpainted, normal +Z
    b.add_instance(tile, translation=(100, 0, 0), material=red)
    b.add_instance(tile, translation=(200, 0, 0), material=blue, matrix3x3=(-1, 0, 0, 0, 1, 0, 0, 0, 1))
    path = _save(b, tmp_path, "copies.skp")
    m = skp_open.load(path)
    parts = {p.name: p for p in m.parts}
    assert set(parts) == {"Red", "Blue"}
    assert parts["Red"].color == (255, 0, 0) and parts["Blue"].color == (0, 0, 255)
    for p in parts.values():  # every triangle normal points +Z
        assert (triangle_normals(p)[:, 2] > 0.99).all()
    x = parts["Blue"].vertices[:, 0] + m.offset[0]
    assert np.allclose([x.min(), x.max()], [190 * INCH, 200 * INCH])  # the mirrored copy


def test_a_face_takes_its_front_material_then_the_copys_paint_then_its_back_material(tmp_path):
    b = create.create()
    front = b.add_material("Front", (255, 0, 0))
    paint = b.add_material("Paint", (0, 255, 0))
    back = b.add_material("Back", (0, 0, 255))
    with b.add_component_definition("Panel") as panel:
        panel.add_face([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)], material=front, back_material=back)
        panel.add_face([(20, 0, 0), (30, 0, 0), (30, 10, 0), (20, 10, 0)], back_material=back)
        panel.add_face([(40, 0, 0), (50, 0, 0), (50, 10, 0), (40, 10, 0)])
    b.add_instance(panel, translation=(0, 0, 0))
    b.add_instance(panel, translation=(0, 100, 0), material=paint)
    path = _save(b, tmp_path, "sides.skp")
    parts = {p.name: p for p in skp_open.load(path).parts}
    squares = {name: model_area(MeshModel(parts=[p])) / (100 * IN2) for name, p in parts.items()}
    # unpainted copy: front, back, default; painted copy: front, paint, paint
    assert squares == pytest.approx({"Front": 2, "Back": 1, "Default": 1, "Paint": 2})
    assert parts["Default"].color == skp_native.DEFAULT_COLOUR and parts["Paint"].color == (0, 255, 0)


def test_textures_come_in_as_images_at_their_tile_size(tmp_path):
    part = textured_part(skp_open.load(_textured_file(tmp_path)))
    assert part.name == "Grass"
    assert part.image.shape == (2, 4, 4) and part.image.dtype == np.uint8 and part.uv.shape == (len(part.vertices), 2)
    assert tuple(part.image[0, 0]) == (255, 0, 0, 255)  # as Pillow opens it: row 0 is the top
    assert np.ptp(part.uv[:, 0]) == pytest.approx(2.0) and np.ptp(part.uv[:, 1]) == pytest.approx(1.0)
    assert len(part.vertices) == 3 * len(part.faces)  # every triangle its own three corners


def test_the_2017_tiff_fixture_has_its_texture():
    assert any(p.image is not None for p in skp_open.load(DATA / "texture_tiff_2017.skp").parts)


def test_an_unreadable_texture_comes_in_as_its_colour(tmp_path, monkeypatch):
    assert skp_open._image(b"not an image") is None
    path = _textured_file(tmp_path)
    colour = next(tuple(m.color[:3]) for m in SkpFile.open(path).parse().materials if m.name == "Grass")
    monkeypatch.setattr(skp_open, "_image", lambda data: None)
    parts = {p.name: p for p in skp_open.load(path).parts}
    assert set(parts) == {"Grass", "Red"}  # the rest of the file still opens
    grass = parts["Grass"]
    assert grass.image is None and grass.uv is None and grass.color == colour
    assert model_area(MeshModel(parts=[grass])) == pytest.approx(40 * 10 * IN2, rel=1e-9)


# instance_scale_term_2021 keeps a copy's scale at index 12 (1 / w, 0.01 there): both readers multiply by it; see the
# next test for what SketchUp itself reports
@pytest.mark.parametrize("name", sorted(CROSS_CHECK))
def test_2021_files_read_the_same_as_skp_native(name):
    a, b = skp_native.load(DATA / name), skp_open.load(DATA / name)
    assert model_area(b) == pytest.approx(model_area(a), rel=0.005)
    assert np.allclose(model_box(a), model_box(b), atol=0.001)


def test_a_copy_scaled_through_the_scale_term_comes_in_as_sketchup_reports_it():
    # one 100 inch cube placed twice: scaled 0.01 through its 3x3, and with w = 100 moved 2000 inches (in the scaled
    # units); SketchUp reports both as 1 inch cubes, at x = 0 and x = 20 inches
    m = skp_open.load(DATA / "instance_scale_term_2021.skp")
    assert model_area(m) == pytest.approx(2 * 6 * IN2, rel=1e-9)
    lo, hi = model_box(m)
    assert np.allclose(lo, 0.0, atol=1e-9) and np.allclose(hi, np.array([21.0, 1.0, 1.0]) * INCH)


def test_a_file_openskp_cant_follow_is_a_skp_open_error(tmp_path):
    bad = tmp_path / "bad.skp"
    bad.write_bytes(b"\xff\xfe\xff\x0e" + bytes(300))
    with pytest.raises(skp_open.SkpOpenError) as e:
        skp_open.load(bad)
    assert e.value.__cause__ is not None and "\n" not in str(e.value) and str(e.value)


def test_running_out_of_memory_is_not_turned_into_a_skp_open_error(monkeypatch):
    def parse(self):
        raise MemoryError

    monkeypatch.setattr(SkpFile, "parse", parse)
    with pytest.raises(MemoryError):
        skp_open.load(DATA / "nesting_2017.skp")
