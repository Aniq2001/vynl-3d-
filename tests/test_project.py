import numpy as np
import pytest
import trimesh

from postterra_sketchmapper import demo_data
from postterra_sketchmapper.outlines import WALL, ROOF
from postterra_sketchmapper.project import Project


@pytest.fixture(scope="module")
def demo_files(tmp_path_factory):
    return demo_data.write_demo_files(tmp_path_factory.mktemp("demo"))


def wall_spot(building):
    """Mid-height point on the first outer wall, and that wall's outward normal."""
    ring = np.asarray(building.polygon.exterior.coords)
    a, b = ring[0], ring[1]
    d = (b - a) / np.linalg.norm(b - a)
    centre = np.array([*(a + b) / 2, (building.base_z + building.roof_z) / 2])
    return centre, np.array([d[1], -d[0], 0.0])


def red_image(w=40, h=20):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0] = 255
    img[..., 3] = 255
    return img


def decal_area(st):
    return trimesh.Trimesh(st.decal.vertices, st.decal.faces, process=False).area


def test_point_cloud_to_decorated_3d_model(demo_files, tmp_path):
    prj = Project()
    prj.load(demo_files["las"])
    blds = prj.extract_outlines()
    assert len(blds) == 3
    assert prj.target_mesh() is None
    with pytest.raises(ValueError):
        prj.add_sticker(red_image(), [0, 0, 0], [0, -1, 0], 2.0)

    prj.build_3d()
    centre, normal = wall_spot(blds[0])
    st = prj.add_sticker(red_image(), centre, normal, width=3.0)  # height follows the image (2:1)

    assert st.height == pytest.approx(1.5)
    assert decal_area(st) == pytest.approx(4.5, rel=1e-3)

    prj.set_surface_texture("roof", red_image(8, 8), tile_w=2.0)
    objs = prj.scene_objects()
    names = [o.name for o in objs]
    assert "roof" in names and "walls" in names and any(n.startswith("sticker") for n in names)
    roof = next(o for o in objs if o.name == "roof")
    assert roof.uv is not None and roof.image is not None

    out = tmp_path / "model.glb"
    prj.export_3d(out)
    assert len(trimesh.load(out).geometry) == len(objs)


def test_wall_texture_starts_at_each_buildings_base(demo_files):
    prj = Project()
    prj.load(demo_files["las"])  # demo ground sits at about 120 m
    prj.extract_outlines()
    prj.build_3d()
    prj.set_surface_texture("walls", red_image(8, 8), tile_w=3.0, tile_h=3.0)

    walls = next(o for o in prj.model_objects() if o.name == "walls")

    assert walls.uv[:, 1].min() == pytest.approx(0.0, abs=1e-6)


def test_changing_sticker_size_recomputes_decal(demo_files):
    prj = Project()
    prj.load(demo_files["las"])
    blds = prj.extract_outlines()
    prj.build_3d()
    centre, normal = wall_spot(blds[0])
    st = prj.add_sticker(red_image(), centre, normal, width=2.0)

    prj.update_sticker(st, width=4.0, height=1.0)

    assert decal_area(st) == pytest.approx(4.0, rel=1e-3)


def test_removing_a_building_drops_it_from_the_model(demo_files):
    prj = Project()
    prj.load(demo_files["las"])
    blds = prj.extract_outlines()
    prj.build_3d()
    before = len(prj.building_mesh.faces)

    prj.remove_buildings([blds[0].id])

    assert len(prj.buildings) == 2
    assert len(prj.building_mesh.faces) < before


def test_mesh_file_gets_stickers_without_building_3d(demo_files):
    prj = Project()
    prj.load(demo_files["obj"], up_axis="y")
    blds = prj.extract_outlines()
    assert len(blds) == 3
    assert prj.target_mesh() is not None

    centre, normal = wall_spot(blds[0])
    st = prj.add_sticker(red_image(), centre, normal, width=2.0)

    assert decal_area(st) == pytest.approx(2.0, rel=1e-3)


def test_save_and_reopen_keeps_outlines_textures_and_stickers(demo_files, tmp_path):
    prj = Project()
    prj.load(demo_files["las"])
    blds = prj.extract_outlines()
    prj.build_3d()
    centre, normal = wall_spot(blds[1])
    prj.add_sticker(red_image(), centre, normal, width=2.0, rotation=10, opacity=0.5, name="logo", two_sided=True)
    prj.set_surface_texture("walls", red_image(16, 16), tile_w=3.0, tile_h=3.0)
    path = tmp_path / "job.vynl"

    prj.save(path)
    again = Project.open(path)

    assert len(again.buildings) == 3
    assert again.building_mesh is not None
    assert len(again.stickers) == 1
    st = again.stickers[0]
    assert (st.name, st.rotation, st.opacity, st.two_sided) == ("logo", 10, 0.5, True)
    assert decal_area(st) == pytest.approx(2.0, rel=1e-3)
    assert again.textures["walls"].tile_w == 3.0
    assert again.data is not None  # source cloud re-loaded from its path


def test_title_is_saved_and_old_files_still_open(demo_files, tmp_path):
    import json
    import zipfile

    prj = Project()
    prj.load(demo_files["las"])
    prj.extract_outlines()
    prj.title = "St Peter Church"
    prj.save(tmp_path / "a.vynl")
    assert Project.open(tmp_path / "a.vynl").title == "St Peter Church"
    # a file saved before titles existed has no "title" key: it opens with an empty title
    with zipfile.ZipFile(tmp_path / "a.vynl") as z:
        doc = json.loads(z.read("project.json"))
    del doc["title"]
    with zipfile.ZipFile(tmp_path / "old.vynl", "w") as z:
        z.writestr("project.json", json.dumps(doc))
    assert Project.open(tmp_path / "old.vynl").title == ""


def test_display_title_falls_back_to_the_file_name():
    p = Project()
    assert p.display_title == "Untitled design"
    p.source = "C:/data/St Peter outline.bin"
    assert p.display_title == "St Peter outline"
    p.title = "St Peter Church"
    assert p.display_title == "St Peter Church"


def test_plain_objects_drop_surface_textures(demo_files):
    prj = Project()
    prj.load(demo_files["las"])
    blds = prj.extract_outlines()
    prj.build_3d()
    prj.set_surface_texture("walls", red_image(16, 16), tile_w=2.0)
    prj.set_surface_texture("roof", red_image(8, 8), tile_w=2.0, building_ids=[blds[0].id])
    assert any(o.image is not None for o in prj.model_objects())
    plain = prj.model_objects(plain=True)
    assert plain and all(o.image is None for o in plain)
    assert sum(len(o.faces) for o in plain) == sum(len(o.faces) for o in prj.model_objects())


def test_plain_leaves_an_imported_mesh_alone(demo_files):
    prj = Project()
    prj.load(demo_files["obj"], up_axis="y")
    assert not prj.buildings
    shown = lambda objs: [(o.name, o.image is None) for o in objs]
    assert shown(prj.model_objects(plain=True)) == shown(prj.model_objects())
