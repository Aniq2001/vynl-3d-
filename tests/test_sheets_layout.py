"""Sheet layout (Task 9): views, frame, title block, scale bar, north arrow and notes in paper mm."""
import datetime

import numpy as np
import pytest

import postterra_sketchmapper.sheets  # noqa: F401  (registers the built-in views once they exist)
from postterra_sketchmapper.sheets import kinds, layout
from postterra_sketchmapper.sheets.drawing import Fill, Line, Text
from postterra_sketchmapper.sheets.model import Sheet, ViewSpec, paper_size

try:  # the built-in views are written by another task
    from postterra_sketchmapper.sheets import views  # noqa: F401
except ImportError:  # pragma: no cover
    pass

from sheets_fixtures import design_box, design_two_buildings

TODAY = datetime.date(2026, 12, 11)


def _sheet(paper="A3", landscape=True, **kw):
    kw.setdefault("views", [ViewSpec("plan", 100)])
    return Sheet(paper=paper, landscape=landscape, **kw)


def _compose(prj=None, sheet=None, **kw):
    kw.setdefault("project_name", "House One")
    kw.setdefault("today", TODAY)
    return layout.compose(prj or design_box(), sheet or _sheet(), **kw)


@pytest.mark.parametrize("paper", ["A4", "A3", "A2", "A1", "A0"])
@pytest.mark.parametrize("landscape", [True, False])
def test_everything_is_on_the_paper(paper, landscape):
    sd = _compose(sheet=_sheet(paper, landscape, note="Check all sizes on site."))
    w, h = paper_size(paper, landscape)
    assert (sd.width, sd.height) == (w, h)
    x0, y0, x1, y1 = sd.drawing.bbox()
    assert x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h
    for p in sd.drawing.prims:
        if isinstance(p, Text):
            c = p.corners()
            assert c.min() >= 0 and c[:, 0].max() <= w and c[:, 1].max() <= h


def test_title_block_fields():
    sd = _compose(sheet=_sheet(title="Ground floor", drawn_by="A. Builder"))
    t = sd.drawing.texts()
    for want in ("PostTerra", "House One", "Ground floor", "1:100", "11 Dec 2026", "A. Builder", "1", "A"):
        assert want in t, want


def test_title_block_defaults():
    sd = layout.compose(design_box(), _sheet(), today=datetime.date(2026, 1, 5))
    t = sd.drawing.texts()
    assert "Untitled design" in t and "5 Jan 2026" in t
    assert "GROUND FLOOR PLAN" in t  # Drawing falls back to the first view's title
    sd2 = _compose(sheet=_sheet(date="1 May 2026"))
    assert "1 May 2026" in sd2.drawing.texts()


def test_long_text_is_shortened_into_its_cell():
    sd = _compose(sheet=_sheet(title="x" * 400), project_name="y" * 400)
    w, h = sd.width, sd.height
    for p in sd.drawing.prims:
        if isinstance(p, Text):
            c = p.corners()
            assert c[:, 0].max() <= w - layout.MARGIN + 1e-6


def test_scale_bar_is_true_to_scale_and_bottom_left():
    sd = _compose()
    tb_x0 = sd.width - layout.MARGIN - layout.TITLE_W
    bars = [p for p in sd.drawing.prims if isinstance(p, Line) and p.cls == "sheet" and p.closed
            and np.ptp(p.pts[:, 1]) < 4 and np.ptp(p.pts[:, 0]) < 20]
    assert len(bars) == 4
    x0 = min(b.pts[:, 0].min() for b in bars)
    x1 = max(b.pts[:, 0].max() for b in bars)
    assert x1 - x0 == pytest.approx(50.0)  # 5 m at 1:100
    assert x1 < tb_x0 and x0 < sd.width / 2
    assert min(b.pts[:, 1].min() for b in bars) < layout.MARGIN + layout.BAND_H
    t = sd.drawing.texts()
    assert "0" in t and "2.5 m" in t and "5 m" in t


def test_scale_bar_follows_the_scale():
    sd = _compose(sheet=_sheet(views=[ViewSpec("plan", 200)]))
    bars = [p for p in sd.drawing.prims if isinstance(p, Line) and p.cls == "sheet" and p.closed
            and np.ptp(p.pts[:, 1]) < 4 and np.ptp(p.pts[:, 0]) < 20]
    x = np.concatenate([b.pts[:, 0] for b in bars])
    assert x.max() - x.min() == pytest.approx(50.0)  # 10 m at 1:200
    assert "10 m" in sd.drawing.texts()


def _arrow(sd):
    fills = [p for p in sd.drawing.prims if isinstance(p, Fill) and p.cls == "sheet" and len(p.rings) == 1
             and len(p.rings[0]) == 3]
    assert fills
    return fills[0].rings[0]


def test_north_arrow_turns_with_the_project_north():
    prj = design_box()
    base = _arrow(_compose(prj))
    tip = base[0] - base[2]
    assert abs(tip[0]) < 1e-6 and tip[1] > 0
    prj.location.north = 90.0
    turned = _arrow(_compose(prj))
    tip2 = turned[0] - turned[2]
    # drawing +Y is 90 deg clockwise from north: north points to drawing -X
    assert tip2[0] < 0 and abs(tip2[1]) < 1e-6
    assert "N" in _compose(prj).drawing.texts()


def test_no_north_arrow_without_plan_or_site():
    sd = _compose(sheet=_sheet(views=[ViewSpec("elevation", 100)]))
    assert not [p for p in sd.drawing.prims if isinstance(p, Fill) and p.cls == "sheet" and len(p.rings[0]) == 3]


def test_auto_placed_views_do_not_overlap():
    sd = _compose(design_two_buildings(),
                  _sheet("A1", views=[ViewSpec("plan", 100), ViewSpec("plan", 200), ViewSpec("elevation", 100)]))
    assert len(sd.boxes) == 3
    x0, y0, x1, y1 = layout.view_area(_sheet("A1"))
    for i, a in enumerate(sd.boxes):
        assert a[0] >= x0 - 1e-6 and a[2] <= x1 + 1e-6 and a[1] >= y0 - 1e-6 and a[3] <= y1 + 1e-6
        for b in sd.boxes[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_anchored_view_goes_where_it_is_told():
    sd = _compose(sheet=_sheet(views=[ViewSpec("plan", 100, x=150.0, y=200.0)]))
    a, b = sd.boxes[0][0], sd.boxes[0][2]
    assert a < 150.0 < b


def test_a_view_too_big_gives_a_warning():
    sd = _compose(design_two_buildings(), _sheet("A4", views=[ViewSpec("plan", 20)]))
    assert any("does not fit on A4 at 1:20: try 1:50 or a bigger paper." in w for w in sd.warnings)
    assert not _compose().warnings


def test_scale_reads_as_shown_when_views_differ():
    sd = _compose(sheet=_sheet(views=[ViewSpec("plan", 100), ViewSpec("plan", 200)]))
    tb_x0 = sd.width - layout.MARGIN - layout.TITLE_W
    block = [p.text for p in sd.drawing.prims if isinstance(p, Text) and p.pos[0] >= tb_x0]
    assert "As shown" in block
    assert "1:100" not in block


def test_view_title_and_scale_under_each_view():
    sd = _compose()
    t = sd.drawing.texts()
    assert "GROUND FLOOR PLAN" in t and "Scale 1:100" in t
    title = next(p for p in sd.drawing.prims if isinstance(p, Text) and p.text == "GROUND FLOOR PLAN")
    assert title.bold and title.height == 5.0
    sc = next(p for p in sd.drawing.prims if isinstance(p, Text) and p.text == "Scale 1:100")
    assert sc.height == 3.0 and sc.pos[1] < title.pos[1]
    box = sd.boxes[0]
    assert sc.pos[1] > box[1] - 1e-6  # the band is part of the box


def test_floor_note():
    sd = _compose(design_two_buildings(), _sheet(note="Roof by others."))
    t = sd.drawing.texts()
    assert "Dimensions in metres." in t
    assert "Ground floor level ±0.00 = +0.00 m." in t
    assert "Building 1: 6.00 m to the eaves" in t or any(s.endswith(": 6.00 m to the eaves") for s in t)
    assert any(s.endswith(": 9.00 m to the eaves") for s in t)
    assert "Roof by others." in t


def test_a_view_that_fails_is_drawn_as_a_note(monkeypatch):
    def boom(prj, spec):
        raise RuntimeError("bad thing")

    monkeypatch.setattr(layout, "build_view", boom)
    sd = _compose()
    assert any("could not be drawn: bad thing" in w for w in sd.warnings)
    assert "This view could not be drawn." in sd.drawing.texts()


def test_unknown_kind_view_gets_its_note():
    sd = _compose(sheet=_sheet(views=[ViewSpec("profile", 100)]))
    assert any("needs a newer SketchMapper" in s for s in sd.drawing.texts())


def test_view_area_is_inside_the_frame_above_the_band():
    s = _sheet()
    x0, y0, x1, y1 = layout.view_area(s)
    w, h = paper_size("A3", True)
    assert x0 >= layout.MARGIN and x1 <= w - layout.MARGIN and y1 <= h - layout.MARGIN
    assert y0 >= layout.MARGIN + layout.BAND_H


def test_empty_sheet_still_composes():
    sd = _compose(sheet=Sheet())
    assert "Dimensions in metres." in sd.drawing.texts()
    assert kinds is not None


def test_views_keep_clear_of_the_north_arrow():
    prj = design_two_buildings()
    sd = _compose(prj, _sheet("A3", views=[ViewSpec("plan", 100), ViewSpec("plan", 200)]))
    ax0, ay0, ax1, ay1 = layout.view_area(_sheet("A3"))
    zone = (ax1 - layout.ARROW_ZONE, ay1 - layout.ARROW_ZONE, ax1, ay1)
    for b in sd.boxes:
        assert b[2] <= zone[0] + 1e-6 or b[1] >= zone[3] - 1e-6 or b[3] <= zone[1] + 1e-6 or b[0] >= zone[2]


def test_wide_view_starts_below_the_north_arrow():
    sd = _compose(design_two_buildings(), _sheet("A3", views=[ViewSpec("plan", 50)]))
    ax0, ay0, ax1, ay1 = layout.view_area(_sheet("A3"))
    b = sd.boxes[0]
    assert b[2] <= ax1 - layout.ARROW_ZONE + 1e-6 or b[3] <= ay1 - layout.ARROW_ZONE + 1e-6


def test_a_view_inside_the_area_gives_no_false_warning():
    # a view whose box sits inside view_area (below the 3 mm placement inset) must not warn
    sheet = _sheet("A3", views=[ViewSpec("plan", 100), ViewSpec("elevation", 100)])
    sd = _compose(design_two_buildings(), sheet)
    x0, y0, x1, y1 = layout.view_area(sheet)
    inside = all(b[0] >= x0 and b[1] >= y0 and b[2] <= x1 and b[3] <= y1 for b in sd.boxes)
    assert (sd.warnings == []) == inside
    sd = _compose(design_two_buildings(), _sheet("A2", views=[ViewSpec("plan", 100), ViewSpec("elevation", 100)]))
    assert sd.warnings == []
    # inside view_area but under the 3 mm inset: no warning
    sd = _compose(design_box(), _sheet("A4", views=[ViewSpec("plan", 100, x=100.0, y=100.0)]))
    assert sd.warnings == []


def test_notes_drop_building_lines_before_the_owners_note():
    s = _sheet("A3", note="\n".join(f"Owner line {i}" for i in range(5)))
    t = _compose(design_two_buildings(), s).drawing.texts()
    assert all(f"Owner line {i}" in t for i in range(5))
    assert "Dimensions in metres." in t


def test_largest_scale_warning_only_asks_for_a_bigger_paper():
    sd = _compose(design_two_buildings(), _sheet("A4", views=[ViewSpec("plan", 1000, x=0.0, y=0.0)]))
    sd2 = _compose(design_two_buildings(), _sheet("A4", views=[ViewSpec("plan", 20)]))
    assert any(w.endswith("try 1:50 or a bigger paper.") for w in sd2.warnings)
    assert layout._bigger(1000) is None
    w = []
    layout._warn_fit(w, kinds.ViewResult(layout.Drawing(), "T", "x", 1000), _sheet("A4"))
    assert w == ["T does not fit on A4 at 1:1000: try a bigger paper."] and sd is not None


def test_floor_level_never_reads_negative_zero(monkeypatch):
    from postterra_sketchmapper.sheets import scene
    real = scene.gather

    def tiny(prj, items=None):
        sc = real(prj, items)
        return type("S", (), {"items": sc.items, "lowest_base": -1e-15})()

    monkeypatch.setattr(layout._scene, "gather", tiny)
    t = _compose().drawing.texts()
    assert "Ground floor level ±0.00 = +0.00 m." in t


# ---- final review fixes -------------------------------------------------------------------------------------------

def test_the_scale_bar_reads_its_own_scale():
    sd = _compose(sheet=_sheet(views=[ViewSpec("plan", 200), ViewSpec("plan", 100)]))
    tb_x0 = sd.width - layout.MARGIN - layout.TITLE_W
    bars = [p for p in sd.drawing.prims if isinstance(p, Line) and p.cls == "sheet" and p.closed
            and np.ptp(p.pts[:, 1]) < 4 and np.ptp(p.pts[:, 0]) < 20]
    x1 = max(b.pts[:, 0].max() for b in bars)
    (cap,) = [p for p in sd.drawing.prims if isinstance(p, Text) and p.text == "1:200"]
    assert x1 < cap.pos[0] < tb_x0 and cap.pos[1] < layout.MARGIN + layout.BAND_H  # beside the bar
    assert [p for p in sd.drawing.prims if isinstance(p, Text) and p.text == "1:100"] == []
    assert "1:100" in _compose().drawing.texts()


def test_sections_are_lettered_in_sheet_order():
    prj = design_box()
    views = [ViewSpec("plan", 100), ViewSpec("section", 200), ViewSpec("section", 200, title="CUT THROUGH HALL"),
             ViewSpec("section", 200, options={"side": "E"})]
    t = _compose(prj, _sheet("A1", views=views)).drawing.texts()
    assert "SECTION A-A" in t and "CUT THROUGH HALL" in t and "SECTION C-C" in t and "SECTION B-B" not in t
    t = _compose(prj, _sheet("A1", views=views[1:2]), first_section=3).drawing.texts()
    assert "SECTION D-D" in t and "SECTION A-A" not in t
    assert [layout.section_letter(i) for i in (0, 1, 25, 26, 27)] == ["A", "B", "Z", "AA", "AB"]
    assert layout.sections_before([_sheet(views=views), _sheet(views=views[1:2])], 1) == 3


def test_the_floor_note_and_the_level_marks_share_one_datum():
    from postterra_sketchmapper.project import Project
    from postterra_sketchmapper.sheets import scene
    from postterra_sketchmapper.sheets.edges import feature_edges
    from sheets_fixtures import box_mesh

    V, F = box_mesh(0, 0, 0.0, 4, 4, 3.0)  # a room level: slab bottom 0.0, its floor (base_z) the slab top 0.15

    def rooms(prj, items):
        if items is not None and 1 not in items.get("rooms", []):
            return []
        return [scene.GeomItem(("x", "rooms:1"), "Kitchen", V[F].copy(), feature_edges(V, F), 0.15)]

    off = scene.register_geometry_source(rooms)
    try:
        sel = {"buildings": [], "models": [], "rooms": [1]}
        t = _compose(Project(), _sheet(views=[ViewSpec("elevation", 100, items=sel)])).drawing.texts()
        assert "Ground floor level ±0.00 = +0.15 m." in t
        assert "±0.00 Ground" in t and "+2.85 Top" in t
    finally:
        off()
