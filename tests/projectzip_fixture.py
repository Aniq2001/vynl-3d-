"""A small project with every kind of thing a project file writes for a component definition: a design door
component (pushed into a wall), a painted design model, and a component holding a building with a cut window
opening (a reference to the window's own component), a sticker and a texture of its own. Used by
test_projectzip.py; tests/data/projectzip_expected.json records what Project.save wrote for it before the
definition writer moved into projectzip.py."""
import numpy as np
from shapely.geometry import box

from postterra_sketchmapper import design_materials as dm
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import OLD_COLORS, Project


def _picture(h, w, rgb):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = rgb
    img[::4] = (rgb[0] // 2, rgb[1] // 2, rgb[2] // 2)
    return img


def make_fixture() -> Project:
    prj = Project()
    prj.colors = dict(OLD_COLORS)  # as in the kept file (a new design is white)
    prj.new_scene()
    a = prj.add_building(box(0, 0, 12, 8), 9.0)
    ds.place_in_wall(prj, "door_panel", a.id, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    _g, palm = ds.place_model(prj, "tree_palm", (40.0, 0.0, 0.0))
    dm.paint_part(prj, palm.id, 0, _picture(8, 8, (90, 140, 60)), (0.5, 0.5))
    shop = prj.add_building(box(20, 0, 30, 8), 6.0)
    _b, _wg, window = ds.place_in_wall(prj, "window_casement", shop.id, (25.0, 0.0, 3.0), (0.0, -1.0, 0.0))
    prj.add_sticker(_picture(16, 32, (200, 30, 30)), (22.0, 0.0, 2.0), (0.0, -1.0, 0.0), 2.0, name="Sign")
    prj.set_surface_texture("walls", _picture(16, 16, (180, 120, 80)), 1.5, name="Shop brick",
                            building_ids=[shop.id])
    prj.make_component([shop.id], [window.id], "Shop", description="A shop with a window", glue="horizontal")
    return prj
