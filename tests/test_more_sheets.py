"""What else a drawing sheet can hold: 3D views, pictures, tables, notes, title block, units, scales, hatches (sheets/)."""
import io
import re

import ezdxf
import numpy as np
import pytest
from PIL import Image
from PySide6 import QtGui
from shapely.geometry import LineString, box

from postterra_sketchmapper.project import OLD_COLORS, Project
from postterra_sketchmapper.sheets import block, dxfout, hatches, kinds, layout, model, paint, pictures, settings, tables
from postterra_sketchmapper.sheets.drawing import Fill, Line, Picture, Text
from postterra_sketchmapper.sheets.model import Sheet, ViewSpec
from sheets_fixtures import add_model, box_mesh, design_gable, design_two_buildings, room_ring_mesh


def _texts(drawing):
    return [p.text for p in drawing.prims if isinstance(p, Text)]


def _lines(drawing, *classes):
    return [p for p in drawing.prims if isinstance(p, Line) and (not classes or p.cls in classes)]


def png(w=80, h=40, colour=(200, 30, 30)):
    b = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(b, "PNG")
    return b.getvalue()


def camera(at, to=(5, 3, 2), parallel=True, scale=8.0, angle=30.0):
    return {"position": list(map(float, at)), "focal_point": list(map(float, to)), "up": [0.0, 0.0, 1.0],
            "parallel": parallel, "parallel_scale": scale, "view_angle": angle}


@pytest.fixture
def storeys():
    """Two buildings, two storeys, two rooms, three openings, some survey points."""
    prj = design_two_buildings()
    prj.add_storey("Ground floor", elevation=0.0, height=3.0)
    prj.add_storey("First floor", elevation=3.0, height=3.0)
    prj.add_room((60, 0), (64, 3))
    prj.add_room((70, 0), (75, 3))
    for name, size in (("Panel door", (0.9, 0.05, 2.1)), ("Panel door 2", (0.9, 0.05, 2.1)), ("Window", (1.5, 0.05, 1.1))):
        add_model(prj, name, *box_mesh(0, -5, 0, size[0], -5 + size[1], size[2]))
    prj.offset = np.array([700000.0, 170000.0, 0.0])
    prj.survey_points = [{"id": 1, "name": "p", "ids": [f"P{i}" for i in range(95)],
                          "xyz": [[i * 1.5, i * 0.5, i * 0.01] for i in range(95)], "codes": []}]
    return prj


# =========================================================================== 3D view
def test_a_parallel_3d_view_is_to_scale_and_hides_what_is_behind():
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 4.0)
    spec = ViewSpec("view3d", 100, options={"camera": camera((5, -50, 2)), "projection": "parallel"})  # square on
    res = kinds.build_view(prj, spec)
    x0, y0, x1, y1 = res.drawing.bbox()
    assert (x1 - x0, y1 - y0) == pytest.approx((100.0, 40.0), abs=0.05) and res.scale_text is None
    spec.options["camera"] = camera((40, -40, 30))
    ends = [p.pts[0] for p in _lines(kinds.build_view(prj, spec).drawing)]
    _res, ctx = kinds.run_view(prj, spec)
    far = np.asarray(ctx.to_view(np.array([[0.0, 6.0, 0.0]])), float)[0]  # the corner behind everything
    assert min(np.hypot(*(e - far)) for e in ends) > 1.0
    spec.options["hidden"] = True
    dashed = _lines(kinds.build_view(prj, spec).drawing, "hidden")
    assert min(np.hypot(*(p - far)) for d in dashed for p in d.pts) < 0.01


def test_a_perspective_is_as_wide_as_asked_and_says_not_to_scale():
    prj = design_gable()
    spec = ViewSpec("view3d", 100, options={"camera": camera((30, -20, 12)), "projection": "perspective", "width_mm": 150})
    res = kinds.build_view(prj, spec)
    x0, _y0, x1, _y1 = res.drawing.bbox()
    assert x1 - x0 == pytest.approx(150, abs=2) and res.scale_text == "Not to scale"
    sd = layout.compose(prj, Sheet(views=[spec]))
    assert "Not to scale" in _texts(sd.drawing) and "NTS" in _texts(sd.drawing) and not sd.warnings
    assert not any(re.search(r"1:\d", t) for t in _texts(sd.drawing))  # and no scale bar


def test_perspective_lines_go_where_a_camera_puts_them():
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 4.0)
    cam = camera((30, -20, 12), parallel=False, angle=40)
    spec = ViewSpec("view3d", 100, options={"camera": cam, "projection": "perspective", "width_mm": 100})
    _res, ctx = kinds.run_view(prj, spec)
    eye, aim = np.array(cam["position"]), np.array(cam["focal_point"])
    look = (aim - eye) / np.linalg.norm(aim - eye)
    right = np.cross(look, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    P = np.array([[x, y, z] for x in (0, 10) for y in (0, 6) for z in (0, 4)], float) - eye
    mine = np.column_stack([P @ right, P @ up]) / (P @ look)[:, None]
    got = np.asarray(ctx.to_view(P + eye), float)
    k = np.ptp(got[:, 0]) / np.ptp(mine[:, 0])
    assert np.allclose(got - got[0], (mine - mine[0]) * k, atol=1e-3)


def test_a_saved_view_gives_its_camera():
    prj = design_two_buildings()
    prj.scenes = [{"id": "s1", "name": "Front", "camera": camera((10, -90, 3))}]
    a = kinds.build_view(prj, ViewSpec("view3d", 200, options={"scene": "s1", "projection": "parallel"}))
    b = kinds.build_view(prj, ViewSpec("view3d", 200, options={"camera": camera((10, -90, 3)), "projection": "parallel"}))
    assert a.drawing.bbox() == pytest.approx(b.drawing.bbox())
    gone = kinds.build_view(prj, ViewSpec("view3d", 200, options={"scene": "nope"}))
    assert gone.drawing.prims  # a deleted saved view: from the usual corner


def test_a_picture_of_the_model_is_drawn_off_the_screen_in_its_colours(tmp_path):
    prj = design_gable()
    prj.colors = dict(OLD_COLORS)  # (a new block is white: no colour to see)
    spec = ViewSpec("view3d", 100, options={"camera": camera((30, -20, 14)), "projection": "parallel", "draw": "both"})
    res = kinds.build_view(prj, spec)
    pic = next(p for p in res.drawing.prims if isinstance(p, Picture))
    grey = pic.image[..., :3].astype(int)
    assert pic.image.shape[1] > 400 and (np.ptp(grey, axis=2) > 25).mean() > 0.05  # the roof and walls have colour
    lines = layout.Drawing(_lines(res.drawing)).bbox()
    assert np.allclose(pic.rect, lines, atol=2.5)  # the picture lies under its lines
    w = []
    out = dxfout.export_dxf(prj, [Sheet(views=[spec])], tmp_path / "a.dxf", warnings=w)
    assert len(ezdxf.readfile(out).layout("Sheet 1").query("LWPOLYLINE")) > 15 and not w  # its lines instead


def test_map_photos_are_left_out_of_the_picture():
    prj = design_gable()
    V = np.array([[-200, -200, 0], [200, -200, 0], [200, 200, 0], [-200, 200, 0]], float)
    add_model(prj, "Map", V, np.array([[0, 1, 2], [0, 2, 3]]), source="map-photo:osm")
    spec = ViewSpec("view3d", 100, options={"camera": camera((30, -20, 14), scale=200), "projection": "parallel",
                                            "draw": "picture"})
    b = kinds.build_view(prj, spec).drawing.bbox()
    assert b[2] - b[0] < 200


def test_an_empty_project_and_bad_cameras_never_raise():
    for prj in (Project(), design_gable()):
        for o in ({}, {"camera": {"position": None}}, {"camera": camera((1, 1, 1), (1, 1, 1))}, {"scene": 7},
                  {"projection": "perspective", "width_mm": "wide"}, {"draw": "oil"}):
            layout.compose(prj, Sheet(views=[ViewSpec("view3d", 100, options=dict(o))]))


# =========================================================================== pictures and title block
def test_a_picture_keeps_its_shape_and_place_and_travels_in_the_project(tmp_path, qapp):
    (tmp_path / "a.png").write_bytes(png())
    data = pictures.encode(tmp_path / "a.png")
    prj = design_gable()
    v = ViewSpec("picture", 100, title="The site", x=200.0, y=150.0, options={"data": data, "width_mm": 60})
    prj.sheets = [model.sheet_to_dict(Sheet(views=[v]))]
    prj.save(tmp_path / "p.ptsm")
    (tmp_path / "a.png").unlink()
    back = [model.sheet_from_dict(d) for d in Project.open(tmp_path / "p.ptsm").sheets]
    sd = layout.compose(prj, back[0])
    pic = next(p for p in sd.drawing.prims if isinstance(p, Picture))
    assert pic.rect == pytest.approx((170, 135, 230, 165)) and "The site" in _texts(sd.drawing)
    img = paint.render_drawing(sd, 60)
    c = QtGui.QColor(img.pixel(round(200 / 25.4 * 60), round((297 - 150) / 25.4 * 60)))
    assert (c.red(), c.green(), c.blue()) == (200, 30, 30)


def test_pictures_are_made_smaller_and_bad_files_refused(tmp_path):
    assert pictures.decode(pictures.encode(png(5000, 100))).shape[:2] == (48, 2400)
    for bad in (b"no picture", b""):
        with pytest.raises(ValueError, match="PNG or JPEG"):
            pictures.encode(bad)
    with pytest.raises(ValueError, match="not there"):
        pictures.encode(tmp_path / "none.png")
    rgba = io.BytesIO()
    Image.new("RGBA", (10, 10), (1, 2, 3, 0)).save(rgba, "PNG")
    assert pictures.decode(pictures.encode(rgba.getvalue())).shape == (10, 10, 4)  # a logo stays see-through
    for junk in (None, "", "###", "aGVsbG8="):
        assert pictures.decode(junk) is None
        layout.compose(Project(), Sheet(views=[ViewSpec("picture", options={"data": junk})]))


def test_the_title_block_has_the_companys_words():
    sh = Sheet()
    plain = layout.compose(Project(), sh)
    assert "PostTerra" in _texts(plain.drawing) and "Client" not in _texts(plain.drawing)
    block.put(sh, {"company": "Acme Survey", "address": "1 Main Road\nKuching", "client": "City Hall", "checked_by": "Lee",
                   "logo": pictures.encode(png()), "product": False})
    sd = layout.compose(Project(), model.sheet_from_dict(model.sheet_to_dict(sh)))
    t = _texts(sd.drawing)
    assert {"Acme Survey", "1 Main Road", "Kuching", "City Hall", "Lee", "Client", "Checked by"} <= set(t)
    assert "PostTerra" not in t
    logo = next(p for p in sd.drawing.prims if isinstance(p, Picture))
    w, h = logo.rect[2] - logo.rect[0], logo.rect[3] - logo.rect[1]
    assert w / h == pytest.approx(2.0)
    assert logo.rect[0] >= 420 - 10 - layout.TITLE_W and logo.rect[3] <= 10 + layout.BAND_H
    block.set_user_defaults(block.of(sh))
    assert block.user_defaults()["company"] == "Acme Survey" and "client" not in block.user_defaults()
    block.set_user_defaults({})
    block.put(sh, {"company": "  "})
    assert block.KEY not in sh.extra


def test_long_names_stay_inside_the_title_block():
    sh = Sheet()
    block.put(sh, {"company": "The Very Long Name of a Company That Goes On " * 3, "address": "word " * 80,
                   "client": "x" * 200})
    sd = layout.compose(Project(), sh)
    x0, y1 = 420 - 10 - layout.TITLE_W, 10 + layout.BAND_H
    for p in sd.drawing.prims:
        if isinstance(p, Text) and p.pos[0] > x0:
            c = p.corners()
            assert c[:, 0].min() > x0 and c[:, 0].max() < 410.5 and c[:, 1].max() < y1 + 0.5, p.text


# =========================================================================== scales and paper
def test_scales_can_be_picked_or_typed():
    assert [model.whole_scale(v) for v in ("1:30", "75", " 1 : 1,250 ", 40, "2:1", "1:2.5", "x", "", 0, -5, None, True)] \
        == [30, 75, 1250, 40, None, None, None, None, None, None, None, None]
    for s in (1, 5, 30, 75, 1250, 5000):
        d = model.view_to_dict(ViewSpec("plan", s))
        assert d["scale"] in model.SCALES and model.view_from_dict(d).scale == s  # older copies read "scale"
    d = model.view_to_dict(ViewSpec("plan", 30))
    d["scale"] = 100  # an older copy changed it
    assert model.view_from_dict(d).scale == 100
    sd = layout.compose(design_gable(), Sheet(views=[ViewSpec("plan", 75)]))
    assert "Scale 1:75" in _texts(sd.drawing)


@pytest.mark.parametrize("scale", model.ALL_SCALES)
def test_the_scale_bar_is_true_at_every_scale(scale):
    d = layout.Drawing()
    layout._scale_bar(d, (10, 10, 200, 50), scale)
    xs = np.concatenate([p.pts[:, 0] for p in _lines(d)])
    n, unit = re.match(r"([\d.]+) (mm|m|km)$", _texts(d)[2]).groups()
    assert np.ptp(xs) * scale == pytest.approx(float(n) * {"mm": 1, "m": 1000, "km": 1e6}[unit])
    assert 4 < np.ptp(xs) < 110


def test_a_sheet_can_have_its_own_paper_size():
    sh = Sheet(views=[ViewSpec("plan", 100)])
    assert model.set_custom_size(sh, 700, 300) and model.sheet_size(sh) == (700, 300)
    sh = model.sheet_from_dict(model.sheet_to_dict(sh))
    sd = layout.compose(design_gable(), sh)
    assert (sd.width, sd.height) == (700, 300) and sh.paper == "A3"  # what an older copy draws
    for bad in ((100, 100), (0, 500), (float("nan"), 300), ("a", 1), (9000, 300)):
        assert model.custom_size(bad) is None
    sh.landscape = False
    assert model.sheet_size(sh) == (300, 700)


# =========================================================================== units, notes, labels, hatches
def _in_mm(text):
    if '"' not in text:
        return float(text)
    ft, _, rest = text.rstrip('"').rpartition("'-")
    total = float(ft or 0) * 12
    for part in rest.split():
        a, _, b = part.partition("/")
        total += float(a) / float(b or 1)
    return total * 25.4


@pytest.mark.parametrize("unit, decimals, per_mm", [("m", 3, 0.001), ("mm", 0, 1), ("cm", 1, 0.1), ("ft", 2, 1 / 304.8),
                                                    ("ft_in", 4, None)])
def test_chains_add_up_in_every_unit(unit, decimals, per_mm):
    sh = Sheet(paper="A1", views=[ViewSpec("plan", 100)], extra={"dims": {"unit": unit, "decimals": decimals}})
    sd = layout.compose(design_two_buildings(), sh)
    infos = list({id(p.dim): p.dim for p in sd.drawing.prims if getattr(p, "dim", None) is not None}.values())
    assert len(infos) > 6
    for d in infos:
        real = np.hypot(*(d.b - d.a)) / d.k * 1000  # mm
        shown = _in_mm(d.text) if per_mm is None else float(d.text) / per_mm
        assert shown == pytest.approx(real, abs=1.7 if per_mm is None else 2 * 10 ** -decimals / per_mm)
    total = max((d for d in infos if abs(d.a[1] - d.b[1]) < 1e-6), key=lambda d: (np.hypot(*(d.b - d.a)), d.a[1]))
    row = [d for d in infos if abs(d.a[1] - d.b[1]) < 1e-6 and 1 < total.a[1] - d.a[1] < 12]
    assert len(row) > 1 and sum(_in_mm(d.text) for d in row) == pytest.approx(_in_mm(total.text), abs=1e-6)
    assert settings.NOTES[unit] in _texts(sd.drawing)


def test_plain_sheets_say_metres_with_two_decimals_as_ever():
    sd = layout.compose(design_gable(), Sheet(views=[ViewSpec("plan", 100)]))
    assert "10.00" in _texts(sd.drawing) and "Dimensions in metres." in _texts(sd.drawing)
    for junk in (None, 5, {}, {"unit": "parsec"}, {"unit": "mm", "decimals": "x"}):
        layout.compose(Project(), Sheet(extra={"dims": junk}))


def test_a_note_sits_where_it_is_put_and_its_arrow_points_there():
    v = ViewSpec("note", x=100.0, y=200.0, options={"text": "Check\nthis", "to": [160.0, 120.0], "size": 4})
    sd = layout.compose(Project(), Sheet(views=[v]))
    t = next(p for p in sd.drawing.prims if isinstance(p, Text) and p.text.startswith("Check"))
    assert tuple(t.pos) == (100.0, 200.0) and t.valign == "top" and t.height == 4
    tips = [r[0] for p in sd.drawing.prims if isinstance(p, Fill) and p.cls == "dim" for r in p.rings]
    assert any(np.allclose(p, (160, 120)) for p in tips)
    for o in ({}, {"text": "a", "to": "x"}, {"text": "a", "to": [100, 199], "box": True}, {"text": 5, "size": "big"}):
        layout.compose(Project(), Sheet(views=[ViewSpec("note", x=10.0, y=10.0, options=o), ViewSpec("note", options=o)]))


def test_the_models_text_labels_show_on_the_floor_they_are_on():
    prj = design_gable()
    prj.add_text_callout("Tank", (2, 2, 1), (2, 2, 5))
    prj.add_text_callout("High up", (3, 3, 30), (3, 3, 34))

    def shown(kind, **o):
        return set(_texts(kinds.build_view(prj, ViewSpec(kind, 100, options=o)).drawing)) & {"Tank", "High up"}

    assert shown("plan") == set() and shown("plan", labels=True) == {"Tank"}
    assert shown("site", labels=True) == shown("view3d", labels=True) == {"Tank", "High up"}


@pytest.mark.parametrize("name", [n for n in hatches.NAMES if n != "none"])
def test_hatches_stay_inside_and_fill_the_cut(name):
    walls = box(0, 0, 80, 60).difference(box(3, 3, 77, 57))
    slab = box(0, 0, 40, 25).difference(box(10, 5, 20, 15))
    for shape, places in ((walls, ((1.5, 30), (40, 1.5), (78.5, 30), (40, 58.5))), (slab, ((5, 12), (30, 12)))):
        got = [g for g in hatches.lines(name, [shape]) if len(g) > 1]
        assert len(got) >= 4
        room = shape.buffer(0.01)
        assert all(room.covers(LineString(g)) for g in got)
        for x, y in places:  # every wall has some
            assert min(LineString(g).distance(LineString([(x, y), (x, y + 0.01)])) for g in got) < 5
    assert len(hatches.lines(name, [box(0, 0, 800, 600)])) < 200_000


def test_a_hatch_is_chosen_for_each_view():
    prj = Project()
    add_model(prj, "Room", *room_ring_mesh(0, 0, 8, 6, 0.3, 3))

    def count(**o):
        d = kinds.build_view(prj, ViewSpec("plan", 50, options=o)).drawing
        return len(_lines(d, "hatch")), len([p for p in d.prims if isinstance(p, Fill) and p.cls == "hatch"])

    assert count() == count(hatch="brick") and count()[1] > 0  # thin walls stay solid grey
    for h in ("concrete", "insulation", "lines"):
        n, solid = count(hatch=h, hatch_walls=True)
        assert n >= 4 and solid == 0
    assert count(hatch="none", hatch_walls=True) == (0, 0)
    d = kinds.build_view(prj, ViewSpec("elevation", 50, options={"side": "S", "earth": True})).drawing
    low = min(p.pts[:, 1].min() for p in _lines(d, "cut"))
    assert _lines(d, "hatch") and d.bbox()[1] < low - 4


# =========================================================================== tables
def test_tables_of_areas_have_the_right_sums(storeys):
    by = {k: tables.table_of(storeys, ViewSpec("table", options={"what": "areas", "by": k})) for k in tables.BY}
    feet = [b.polygon.area for b in storeys.buildings]
    assert [r[3] for r in by["building"].rows] == [f"{a:.2f} m²" for a in feet]
    assert by["building"].total[3] == f"{sum(feet):.2f} m²" and by["building"].total[5] == f"{2 * sum(feet):.2f} m²"
    ground, first = (float(r[3].split()[0]) for r in by["storey"].rows)
    outer = sum(tables._outer(r).area for r in storeys.rooms)
    assert ground == pytest.approx(sum(feet) + outer, abs=0.01) and first == pytest.approx(sum(feet), abs=0.01)
    assert outer > sum(r.area() for r in storeys.rooms)
    assert by["room"].total[3] == f"{sum(r.area() for r in storeys.rooms):.2f} m²"
    one = tables.table_of(storeys, ViewSpec("table", items={"buildings": [storeys.buildings[0].id]},
                                            options={"what": "areas"}))
    assert len(one.rows) == 1


def test_doors_and_windows_are_counted_by_type_and_size(storeys):
    t = tables.table_of(storeys, ViewSpec("table", options={"what": "openings"}))
    assert t.rows == [["D1", "Panel door", "0.90", "2.10", "2"], ["W1", "Window", "1.50", "1.10", "1"]]
    assert t.total[-1] == "3"


def test_survey_points_go_on_over_columns_and_sheets(storeys):
    o = {"what": "points", "rows": 30}
    t = _texts(kinds.build_view(storeys, ViewSpec("table", options=o)).drawing)
    assert t.count("Point") == 4 and {"P0", "P94", "700141.000", "170047.000"} <= set(t)
    t = _texts(kinds.build_view(storeys, ViewSpec("table", options={**o, "first": 91, "count": 3})).drawing)
    assert "Rows 91 to 93 of 95" in t and "P92" in t and "P94" not in t


def test_table_text_stays_inside_its_cells_and_is_real_in_a_dxf(storeys, tmp_path):
    for o in ({"what": "areas"}, {"what": "openings"}, {"what": "points"}):
        d = kinds.build_view(storeys, ViewSpec("table", options=o)).drawing
        xs = sorted({round(float(p.pts[0][0]), 4) for p in _lines(d) if np.ptp(p.pts[:, 0]) < 1e-9})
        for p in d.prims:
            if isinstance(p, Text) and p.pos[1] < 0:
                c = p.corners()[:, 0]
                assert any(a <= c.min() + 0.01 and c.max() <= b + 0.01 for a, b in zip(xs, xs[1:])), p.text
    out = dxfout.export_dxf(storeys, [Sheet(views=[ViewSpec("table")])], tmp_path / "t.dxf")
    assert "Footprint" in {e.dxf.text for e in ezdxf.readfile(out).layout("Sheet 1").query("TEXT")}


def test_empty_tables_say_what_to_do():
    for what in tables.WHAT:
        for by in tables.BY:
            d = kinds.build_view(Project(), ViewSpec("table", options={"what": what, "by": by})).drawing
            assert len(_texts(d)) == 2 and not _lines(d)


def test_old_sheets_are_read_and_written_unchanged():
    old = {"name": "S", "paper": "A3", "landscape": True, "title": "", "number": "1", "revision": "A", "drawn_by": "",
           "date": "", "note": "", "views": [{"kind": "plan", "scale": 100, "title": "", "items": None, "options": {},
                                              "x": None, "y": None}]}
    assert model.sheet_to_dict(model.sheet_from_dict(old)) == old
