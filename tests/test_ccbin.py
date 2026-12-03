"""CloudCompare / Cloud Mapper BIN files with saved building outlines."""
import io

import numpy as np
import pytest
import trimesh
from PIL import Image

from postterra_sketchmapper import demo_data
from postterra_sketchmapper.ccbin import CCMesh, is_cc_bin, polylines_of, read_cc_bin, write_cc_bin
from postterra_sketchmapper.loaders import MeshModel, OutlineFile, PointCloud, _cc_mesh_parts, load_file
from postterra_sketchmapper.outlines import outlines_from_polylines
from postterra_sketchmapper.project import Project

ORIGIN = np.array([428650.0, 171550.0, 30.0])


def square(x, y, size, z):
    return np.array([[x, y, z], [x + size, y, z], [x + size, y + size, z], [x, y + size, z]], float) + ORIGIN


def box_lines(x, y, size, z0, z1):
    return np.vstack([square(x, y, size, z0), square(x, y, size, z1)])


@pytest.fixture(scope="module")
def demo_bin(tmp_path_factory):
    return demo_data.write_demo_outline_bin(tmp_path_factory.mktemp("cc") / "outlines.bin")


def test_round_trip_keeps_points_names_colours_and_tree(tmp_path):
    pts = square(0, 0, 20, 8.0)
    path = tmp_path / "t.bin"
    write_cc_bin(path, ("group", ("site", {"note": "x"}, [
        ("group", ("block A", {"PT.OutlineBuilding": True}, [
            ("polyline", ("roof edge", {"Base Z": 30.0}, pts, True, (10, 20, 30),
                          [("polyline", ("child", {}, square(5, 5, 2, 8.0), True, (1, 2, 3)))])),
        ])),
    ])))
    assert is_cc_bin(path)
    lines = polylines_of(read_cc_bin(path))
    assert [ln.name for ln in lines] == ["roof edge", "child"]
    edge, child = lines
    assert np.allclose(edge.points, pts, atol=1e-3)
    assert edge.closed and edge.color == (10, 20, 30)
    assert edge.meta["Base Z"] == 30.0
    assert edge.group == ["site", "block A"]
    assert edge.group_meta[1]["PT.OutlineBuilding"]
    assert child.parent_key == edge.key


def test_cloud_mapper_outlines_open_as_blocks(demo_bin):
    data = load_file(demo_bin)
    assert isinstance(data, OutlineFile)
    assert data.layout == "Cloud Mapper"
    assert data.cloud is None and data.mesh is None
    names = [b.name for b in data.buildings]
    assert len(names) == 4 and "tower" in names[1]  # 3 buildings + the tower on building 1
    fps = demo_data.demo_footprints()
    main = [b for b in data.buildings if "tower" not in b.name]
    z0 = demo_data.DEMO_ORIGIN[2]  # only X/Y are recentred, heights stay real
    assert data.offset[2] == 0
    for b, (poly, h) in zip(main, fps):
        assert b.polygon.area == pytest.approx(poly.area, rel=1e-3)  # courtyard hole cut out
        assert b.base_z == pytest.approx(z0, abs=1e-3)
        assert b.roof_z == pytest.approx(z0 + h - 1.5, abs=1e-3)  # walls go up to the eaves
        assert b.top_z == pytest.approx(z0 + h, abs=1e-3)
    assert len(main[2].polygon.interiors) == 1
    tower = data.buildings[1]
    assert tower.roof_z - tower.base_z == pytest.approx(8.0, abs=1e-3)
    assert tower.polygon.area == pytest.approx(16.0, rel=1e-3)


def test_postterra_layout():
    from postterra_sketchmapper.ccbin import Polyline

    def pl(name, pts, closed=True):
        return Polyline(name=name, points=pts - ORIGIN, closed=closed, color=(255, 255, 255), meta={},
                        group=["site", "building 1"], group_meta=[{}, {"PT.OutlineBuilding": True}],
                        key=id(pts), parent_key=0)

    lines = [pl("outline at the ground (30.0)", square(0, 0, 20, 0.0)),
             pl("roof edge at 39.0 to 40.0", square(0, 0, 20, 9.0)),
             pl("upper part 1 at 45.5", square(5, 5, 8, 15.5)),
             pl("upper part 1 walls", box_lines(5, 5, 8, 9.0, 15.5), closed=False),
             pl("column 1", box_lines(25, 0, 1, 0.0, 4.0), closed=False)]
    blds, layout = outlines_from_polylines(lines, offset=ORIGIN)
    assert layout == "PostTerra"
    main, upper, column = blds
    assert (main.base_z, main.roof_z) == pytest.approx((0.0, 9.0))
    assert (upper.base_z, upper.roof_z) == pytest.approx((9.0, 45.5))  # level read from the name
    assert upper.polygon.area == pytest.approx(64.0)
    assert (column.base_z, column.roof_z) == pytest.approx((0.0, 4.0))


def test_plain_closed_polylines_get_a_default_height(tmp_path):
    path = tmp_path / "plain.bin"
    write_cc_bin(path, ("group", ("drawn", {}, [
        ("polyline", ("Polyline", {}, square(0, 0, 10, 2.0), True, (255, 0, 0))),
        ("polyline", ("Polyline.1", {}, square(30, 0, 6, 2.0), True, (255, 0, 0))),
        ("polyline", ("a wall", {}, box_lines(0, 50, 10, 0.0, 9.0), True, (255, 0, 0))),  # upright: skipped
    ])))
    data = load_file(path)
    assert data.layout == "Polylines"
    assert sorted(round(b.polygon.area) for b in data.buildings) == [36, 100]
    for b in data.buildings:
        assert b.roof_z - b.base_z == pytest.approx(10.0)


def test_project_builds_blocks_and_takes_stickers(demo_bin, tmp_path):
    prj = Project()
    prj.load(demo_bin)
    assert prj.is_outline_file and prj.building_mesh is not None  # ready for stickers straight away
    b = prj.buildings[0]
    ring = np.asarray(b.polygon.exterior.coords)
    a, c = ring[0], ring[1]
    d = (c - a) / np.linalg.norm(c - a)
    centre = np.array([*(a + c) / 2, (b.base_z + b.roof_z) / 2])
    img = np.full((20, 40, 4), 255, np.uint8)
    st = prj.add_sticker(img, centre, np.array([d[1], -d[0], 0.0]), width=3.0)
    decal = trimesh.Trimesh(st.decal.vertices, st.decal.faces, process=False)
    assert decal.area == pytest.approx(3.0 * 1.5, rel=0.05)  # 3 m wide, image is 2:1

    path = tmp_path / "p.ptsm"
    prj.save(path)
    again = Project.open(path)
    assert [x.name for x in again.buildings] == [x.name for x in prj.buildings]
    assert len(again.stickers) == 1 and len(again.stickers[0].decal.faces)
    assert prj.extract_outlines() and len(prj.buildings) == 4  # "Extract" restores the saved outlines


def test_raw_bin_scans_still_load(tmp_path):
    raw = tmp_path / "scan.bin"
    np.random.default_rng(0).random((100, 4), np.float32).tofile(raw)
    assert not is_cc_bin(raw)
    assert isinstance(load_file(raw), PointCloud)


def test_textured_mesh_parts_get_one_vertex_per_uv_corner():
    png = io.BytesIO()
    Image.new("RGB", (4, 4), (200, 10, 10)).save(png, format="PNG")
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    mesh = CCMesh(name="m", vertices=verts, triangles=np.array([[0, 1, 2], [0, 2, 3]]),
                  uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], np.float32),
                  tri_texcoords=np.array([[0, 1, 2], [4, 2, 3]]),  # vertex 0 has two different UVs
                  tri_materials=np.array([0, 0]),
                  materials=[{"name": "wall", "texture": "wall.png", "diffuse": (1, 1, 1, 1)}],
                  textures={"wall.png": png.getvalue()})
    (part,) = _cc_mesh_parts(mesh, np.zeros(3))
    assert part.image.shape == (4, 4, 4)
    assert len(part.vertices) == 5 and len(part.faces) == 2
    corners = part.vertices[part.faces].reshape(-1, 3)
    assert np.allclose(corners, verts[mesh.triangles].reshape(-1, 3))
    assert np.allclose(part.uv[part.faces].reshape(-1, 2), mesh.uv[mesh.tri_texcoords].reshape(-1, 2))


def test_mesh_only_file_is_a_mesh_model(monkeypatch, tmp_path):
    """A BIN with a mesh but no outlines opens like any other mesh."""
    import postterra_sketchmapper.ccbin as cc

    mesh = CCMesh(name="m", vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float) + ORIGIN,
                  triangles=np.array([[0, 1, 2]]), uv=None, tri_texcoords=None, tri_materials=None,
                  materials=[], textures={})
    monkeypatch.setattr(cc, "read_cc_bin", lambda path: cc.CCNode(class_id=cc.HIERARCHY_OBJECT, unique_id=0,
                                                                  name="root"))
    monkeypatch.setattr(cc, "polylines_of", lambda root: [])
    monkeypatch.setattr(cc, "scan_clouds", lambda root: [])
    monkeypatch.setattr(cc, "meshes_of", lambda root: [mesh])
    path = tmp_path / "m.bin"
    path.write_bytes(b"CCB2" + bytes(8))
    data = load_file(path)
    assert isinstance(data, MeshModel)
    assert np.allclose(data.parts[0].vertices + data.offset, mesh.vertices)
