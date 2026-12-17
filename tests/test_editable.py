"""Models and free faces made into editable shapes, and back (editable.py)."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import editable as ed
from postterra_sketchmapper import face_make, solid
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project, _solid_of

RED, BLUE = (200, 30, 30), (20, 40, 210)


def prism_part(poly, z0, z1, color=RED, name="p"):
    v, f, _ = solid.Solid.from_prism(poly, z0, z1).triangles()
    return MeshPart(vertices=v, faces=f, color=color, name=name)


def model(prj, *parts, name="Thing"):
    return prj._add_geo_model(name, list(parts), "test.obj")


def exploded(p, flip=()):
    """Every triangle with corners of its own, some turned round (as poor files have them)."""
    F = np.asarray(p.faces).copy()
    F[list(flip)] = F[list(flip)][:, ::-1]
    return MeshPart(vertices=p.vertices[F.ravel()], faces=np.arange(F.size).reshape(-1, 3), color=p.color, name=p.name)


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    return p


def area(s):
    return sum(s.area(f) for f in range(len(s.faces)))


def test_a_box_of_triangles_has_six_faces_and_takes_every_face_edit(prj):
    m = model(prj, exploded(prism_part(box(0, 0, 4, 3), 0, 2)), name="Crate")
    m.matrix[:3, 3] += (10, 5, 1)
    steps = len(prj._undo)
    got = ed.make_editable(prj, [m.id])
    b = prj.building(got["ids"][m.id])
    assert prj.models == [] and b.name == "Crate" and len(b.solid.faces) == 6 and b.solid.is_closed()
    assert abs(b.solid.volume() - 24) < 1e-9 and (b.base_z, b.roof_z) == (1.0, 3.0) and not got["open"]
    assert b.polygon.equals_exact(box(10, 5, 14, 8), 1e-9) or b.polygon.equals(box(10, 5, 14, 8))
    assert len(prj._undo) == steps + 1
    top, up = (12, 6.5, 3), (0, 0, 1)
    prj.push_pull_face(b.id, top, up, 1.0)
    prj.draw_on_face(b.id, (12, 6.5, 4), up, [(11, 6, 4), (13, 6, 4), (13, 7, 4), (11, 7, 4)])
    prj.push_pull_face(b.id, (12, 6.5, 4), up, -1.0)
    prj.offset_face(b.id, (12, 5, 2), (0, -1, 0), 0.3)
    s = prj.building(b.id).solid
    assert s.is_closed() and abs(s.volume() - (36 - 2)) < 1e-6
    for _ in range(5):
        prj.undo()
    assert [x.name for x in prj.models] == ["Crate"] and not prj.buildings


def test_holes_colours_and_a_wrongly_turned_triangle(prj):
    ring = Polygon(box(0, 0, 4, 4).exterior.coords, [box(1, 1, 3, 3).exterior.coords])
    m = model(prj, exploded(prism_part(ring, 0, 1), flip=(0, 5, 9)), prism_part(box(1, 1, 3, 3), 0, 0.5, BLUE, "lid"))
    b = prj.building(ed.make_editable(prj, [m.id])["ids"][m.id])
    s = b.solid
    tops = [f for f in range(len(s.faces)) if s.normal(f)[2] > 0.99]
    assert sorted(round(s.area(f), 6) for f in tops) == [4.0, 12.0] and any(len(s.faces[f]) == 2 for f in tops)
    look = {f: prj.face_texture_at(b.id, face_key=f"solid:{f}").image[0, 0].tolist() for f in tops}
    assert {round(s.area(f)): c for f, c in look.items()} == {12: list(RED), 4: list(BLUE)}
    # new sides take the main colour
    f = next(f for f in tops if round(s.area(f)) == 4)
    prj.push_pull_face(b.id, s.centroid(f), (0, 0, 1), 2.0)
    s2 = prj.building(b.id).solid
    cols = {tuple(prj.face_texture_at(b.id, face_key=f"solid:{f}").image[0, 0].tolist()) for f in range(len(s2.faces))}
    assert cols == {RED, BLUE}


def test_an_open_shape_stays_open_and_can_be_pushed(prj):
    v, f, own = solid.Solid.from_prism(box(0, 0, 4, 3), 0, 2).triangles()
    m = model(prj, MeshPart(vertices=v, faces=f[own != 0], color=RED, name="no floor"))
    got = ed.make_editable(prj, [m.id])
    b = prj.building(got["ids"][m.id])
    assert got["open"] == [b.id] and len(b.solid.faces) == 5 and b.polygon.area == pytest.approx(12)
    assert b.solid.normal(next(f for f in range(5) if abs(b.solid.normal(f)[2]) > 0.9))[2] > 0  # out
    prj.push_pull_face(b.id, (2, 1.5, 2), (0, 0, 1), 1.0)
    prj.push_pull_face(b.id, (2, 0, 1), (0, -1, 0), 0.5)
    assert prj.building(b.id).solid.bounds[1][2] == 3 and prj.building(b.id).solid.bounds[0][1] == -0.5
    prj.draw_on_face(b.id, (0, 1, 1), (-1, 0, 0), [(0, 1, 1), (0, 2, 1), (0, 2, 2), (0, 1, 2)])
    prj.push_pull_face(b.id, (0, 1.5, 1.5), (-1, 0, 0), -0.4)
    assert prj.building(b.id).solid.bounds[0][0] == 0


@pytest.mark.parametrize("d", [0.5, -0.5])
@pytest.mark.parametrize("normal", [(0, 0, 1), (0, 1, 0), (1, 1, 1)])
def test_a_free_face_pushed_is_a_solid_of_that_height(prj, normal, d):
    plane = face_make.Plane.of((5, 5, 1), normal)
    poly = Polygon([(0, 0), (4, 0), (4, 2), (0, 2)], [[(1, 0.5), (2, 0.5), (2, 1), (1, 1)]])
    m = face_make.add_face(prj, plane, poly, color=BLUE)
    b = prj.building(ed.make_editable(prj, [m.id])["ids"][m.id])
    assert len(b.solid.faces) == 1 and b.solid.area(0) == pytest.approx(7.5)
    n = b.solid.normal(0)
    prj.push_pull_face(b.id, b.solid.centroid(0), n, d)
    s = _solid_of(prj.building(b.id))  # (a level face pulled up is a plain block)
    assert s.is_closed() and s.volume() == pytest.approx(3.75)
    reach = (s.vertices - plane.origin) @ n
    assert (reach.min(), reach.max()) == pytest.approx((min(d, 0), max(d, 0)), abs=1e-9)


def test_two_sided_sheets_become_one_side(prj):
    V = np.array([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)], float)
    F = [(0, 1, 2), (0, 2, 3), (1, 0, 3), (1, 3, 2)]  # the back cut the other way
    m = model(prj, MeshPart(vertices=V, faces=np.array(F), color=RED, name="sheet"))
    b = prj.building(ed.make_editable(prj, [m.id])["ids"][m.id])
    assert len(b.solid.faces) == 1


def test_names_tags_groups_types_and_stickers_go_along(prj):
    prj.add_layer("Seats")
    m = model(prj, prism_part(box(0, 0, 1, 1), 0, 1), name="Chair")
    other = model(prj, prism_part(box(3, 0, 4, 1), 0, 1), name="Table")
    m.layer = "Seats"
    prj.ifc_types["model", m.id] = "IfcFurniture"
    st = prj.add_sticker(np.zeros((4, 4, 4), np.uint8) + 255, (0.5, 0, 0.5), (0, -1, 0), 0.4)
    assert st.model_id == m.id
    g = prj.make_group([], [m.id, other.id])
    g = g if hasattr(g, "id") else prj.group(g)
    bid = ed.make_editable(prj, [m.id])["ids"][m.id]
    b = prj.building(bid)
    assert b.layer == "Seats" and prj.group(g.id).buildings == [bid] and prj.group(g.id).models == [other.id]
    assert prj.ifc_types == {("building", bid): "IfcFurniture"} and prj.stickers[0].building_id == bid
    mid = ed.to_model(prj, [bid])[0]
    back = prj.model(mid)
    assert back.name == "Chair" and back.layer == "Seats" and mid in prj.group(g.id).models and not prj.buildings
    assert prj.ifc_types == {("model", mid): "IfcFurniture"} and prj.stickers[0].model_id == mid
    assert [tuple(p.color) for p in back.parts] == [RED] and back.parts[0].image is None


def grid_picture():
    h, w = 64, 32
    y, x = np.mgrid[0:h, 0:w]
    return np.dstack([x * 8, y * 4, np.full((h, w), 90)]).astype(np.uint8)


@pytest.mark.parametrize("turn", [0, 30])
def test_a_picture_lies_where_it_lay(prj, turn):
    from postterra_sketchmapper.texturing import box_uv

    pic = grid_picture()
    # an upright wall 3 m x 2 m, the picture laid from its corner, shifted a little, 1.5 m x 1 m a tile
    V = np.array([(1, 2, 0.5), (4, 2, 0.5), (4, 2, 2.5), (1, 2, 2.5)], float)
    a = np.radians(turn)
    q = np.column_stack([V[:, 0] - 1, V[:, 2] - 0.5]) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    uv = q / (1.5, 1.0) + (0.25, 0.125)
    m = model(prj, MeshPart(vertices=V, faces=np.array([(0, 1, 2), (0, 2, 3)]), uv=uv, image=pic, color=None, name="w"),
              prism_part(box(1, 2.5, 4, 4), 0.0, 2.5))
    b = prj.building(ed.make_editable(prj, [m.id])["ids"][m.id])
    s = b.solid
    f = next(f for f in range(len(s.faces)) if np.allclose(s.loop_points(f)[:, 1], 2))
    tex = prj.face_texture_at(b.id, face_key=f"solid:{f}")
    rng = np.random.default_rng(1)
    st = rng.uniform((0.1, 0.1), (2.9, 1.9), (200, 2))
    P = np.column_stack([1 + st[:, 0], np.full(200, 2.0), 0.5 + st[:, 1]])
    n = s.normal(f)
    way = -1 if n[1] > 0 else 1
    d = 1e-3
    tri = np.stack([P, P + (way * d, 0, 0), P + (0, 0, d)], 1).reshape(-1, 3)
    _v, _f, now = box_uv(tri, np.arange(600).reshape(-1, 3), tex.tile_w, tex.tile_h, z_ref=b.base_z)
    want = (st @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])) / (1.5, 1.0) + (0.25, 0.125)

    def colours(img, at):
        h, w = img.shape[:2]
        return img[np.minimum(((1 - at[:, 1] % 1) * h).astype(int), h - 1), (at[:, 0] % 1 * w).astype(int)].astype(int)
    edge = np.min(np.abs((want % 1) - 0.5), axis=1) < 0.44  # (right on a seam a pixel may fall either side)
    diff = np.abs(colours(tex.image, now[::3]) - colours(pic, want)).max(axis=1)
    assert np.median(diff) <= 12 and np.quantile(diff[edge], 0.9) <= 20


def test_reasons_are_plain(prj):
    import trimesh

    ball = trimesh.creation.icosphere(subdivisions=5)
    m = model(prj, MeshPart(vertices=ball.vertices, faces=ball.faces, color=RED, name="ball"), name="Ball")
    with pytest.raises(ed.NotEditable, match="Simplify"):
        ed.make_editable(prj, [m.id])
    small = trimesh.creation.icosphere(subdivisions=2)
    k = model(prj, MeshPart(vertices=small.vertices, faces=small.faces, color=RED, name="ball"), name="Small")
    with pytest.raises(ed.NotEditable, match="320 faces"):
        ed.kept_shape(k, 300)
    got = ed.make_editable(prj, [m.id, k.id])
    assert list(got["ids"]) == [k.id] and len(got["left"]) == 1 and len(prj.models) == 1
    b = prj.building(got["ids"][k.id])
    assert b.solid.is_closed() and len(b.solid.faces) == 320
    rng = np.random.default_rng(0)
    soup = model(prj, MeshPart(vertices=rng.random((60, 3)), faces=rng.integers(0, 60, (3000, 3)), color=RED, name="x"))
    with pytest.raises(ed.NotEditable):
        ed.make_editable(prj, [soup.id])


def test_saved_and_opened_again(prj, tmp_path):
    v, f, own = solid.Solid.from_prism(box(0, 0, 4, 3), 0, 2).triangles()
    m = model(prj, MeshPart(vertices=v, faces=f[own != 1], color=BLUE, name="no lid"), name="Tub")
    up = face_make.add_face(prj, face_make.Plane.of((9, 9, 0), (0, 1, 0)), box(0, 0, 2, 2))
    ids = ed.make_editable(prj, [m.id, up.id])["ids"]
    prj.save(tmp_path / "t.ptsm")
    q = Project.open(tmp_path / "t.ptsm")
    b = q.building(ids[m.id])
    assert len(b.solid.faces) == 5 and b.name == "Tub" and tuple(q.face_texture_at(b.id, face_key="solid:0").image[0, 0, :3]) == BLUE
    assert len(q.building(ids[up.id]).solid.faces) == 1 and _solid_of(b).bounds[1][2] == 2
