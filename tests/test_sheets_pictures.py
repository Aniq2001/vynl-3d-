"""Picture checks of composed drawing sheets: PNGs at 100 dpi of Task 10's two sample sheets (design_two_buildings)
and of St Peter Church's plan (when the project is on this PC). When POSTTERRA_SHEETS_SHOTS names a folder, the PNGs
are also saved there for a person to look at.

Per picture: no layout warnings; the page size; a sensible share of dark pixels; ink inside the title block and
inside every placed view; every view inside the view area; nothing at all between the page edge and the frame."""
import os
from pathlib import Path

import numpy as np
import pytest

import postterra_sketchmapper.sheets  # noqa: F401  (registers the built-in views)
from postterra_sketchmapper.sheets import layout, paint
from postterra_sketchmapper.sheets.model import Sheet, ViewSpec, paper_size
from sheets_fixtures import design_two_buildings, stpeter_or_skip

DPI = 100
DARK_MIN, DARK_MAX = 0.005, 0.40  # share of the page's pixels
INK = 230  # a pixel with any channel below this is ink (white is 255)
DARK = 128  # a pixel whose grey value is below this is dark
EDGE_CLEAR = 0.6  # mm inside the frame line's middle that the clear border stops short of (pen and antialiasing)


def _sample_sheets():
    """Task 10's two sample sheets (tests/test_sheets_output.py _real). Sheet 1 is on A2: the plan and the elevation
    at 1:100 with their dimension chains do not both fit on A3 (the layout warns and the elevation overprints)."""
    s1 = Sheet(name="Plan and elevation", paper="A2", landscape=True, title="GROUND FLOOR PLAN", number="1",
               views=[ViewSpec("plan", 100), ViewSpec("elevation", 100, options={"side": "S"})])
    s2 = Sheet(name="Section", paper="A4", landscape=False, title="SECTION", number="2",
               views=[ViewSpec("section", 100, options={"origin": [5, 3, 0], "normal": [1, 0, 0]})])
    return s1, s2


def _stpeter_plan_sheet():
    return Sheet(name="Plan", paper="A1", landscape=True, title="GROUND FLOOR PLAN", number="1",
                 views=[ViewSpec("plan", 200)])


CASES = {
    "two_buildings_sheet1": (design_two_buildings, lambda: _sample_sheets()[0], "Two buildings"),
    "two_buildings_sheet2": (design_two_buildings, lambda: _sample_sheets()[1], "Two buildings"),
    "stpeter_plan": (stpeter_or_skip, _stpeter_plan_sheet, "St Peter Church Kuching"),
}


def _rgb(img) -> np.ndarray:
    """(H, W, 3) uint8 R, G, B of a QImage."""
    img = img.convertToFormat(img.Format.Format_RGB32)
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
    bgra = a[:, : img.width() * 4].reshape(img.height(), img.width(), 4)
    return bgra[..., [2, 1, 0]].copy()


def _px(mm: float) -> float:
    return mm / 25.4 * DPI


def _region(rgb, H_mm, rect):
    """The pixels of a paper-mm rectangle (x0, y0, x1, y1), y up from the bottom of the page."""
    x0, y0, x1, y1 = rect
    r0, r1 = int(round(_px(H_mm - y1))), int(round(_px(H_mm - y0)))
    c0, c1 = int(round(_px(x0))), int(round(_px(x1)))
    return rgb[max(r0, 0):r1, max(c0, 0):c1]


def _ink(px) -> int:
    return int((px.min(axis=-1) < INK).sum())


def _titles(prj, sheet):
    """Each view's title, as the layout's warnings name it."""
    from postterra_sketchmapper.sheets.kinds import build_view

    return [build_view(prj, v).title for v in sheet.views]


def _shrunk(rect, by):
    x0, y0, x1, y1 = rect
    return x0 + by, y0 + by, x1 - by, y1 - by


@pytest.mark.parametrize("name", list(CASES))
def test_sheet_picture(qapp, name):
    make, sheet_of, project_name = CASES[name]
    prj, sheet = make(), sheet_of()
    img = paint.render_png(prj, sheet, None, DPI, project_name)
    sd = layout.compose(prj, sheet, project_name)  # the same layout, for where the views and title block sit
    assert sd.warnings == []  # a sample sheet fits: no view overprints the notes, the scale bar or the title block
    shots = os.environ.get("POSTTERRA_SHEETS_SHOTS")
    if shots:
        Path(shots).mkdir(parents=True, exist_ok=True)
        assert img.save(str(Path(shots) / f"{name}.png"), "PNG")

    # page size
    w, h = paper_size(sheet.paper, sheet.landscape)
    assert (sd.width, sd.height) == (w, h)
    assert (img.width(), img.height()) == (round(w / 25.4 * DPI), round(h / 25.4 * DPI))
    rgb = _rgb(img)

    # share of dark pixels
    grey = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    share = float((grey < DARK).mean())
    assert DARK_MIN <= share <= DARK_MAX, f"{share:.2%} of the page is dark"

    # ink in the title block, and in its logo cell (logo and name only, no cell lines inside)
    tx, ty = w - layout.MARGIN - layout.TITLE_W, layout.MARGIN
    block = (tx, ty, tx + layout.TITLE_W, ty + layout.BAND_H)
    assert _ink(_region(rgb, h, _shrunk(block, 1.0))) > 500
    logo_cell = _shrunk((tx, ty, tx + layout.LOGO_CELL_W, ty + layout.BAND_H), 1.0)
    assert _ink(_region(rgb, h, logo_cell)) > 50

    # ink in every placed view (its drawing, above its title band)
    assert len(sd.boxes) == len(sheet.views) and all(b is not None for b in sd.boxes)
    for spec, (x0, y0, x1, y1) in zip(sheet.views, sd.boxes):
        assert _ink(_region(rgb, h, (x0, y0 + layout.VIEW_TITLE_BAND, x1, y1))) > 100, spec.kind
        assert _ink(_region(rgb, h, (x0, y0, x1, y0 + layout.VIEW_TITLE_BAND))) > 20, f"{spec.kind} title"

    # every view stays inside the view area (off the title block and the notes)
    ax0, ay0, ax1, ay1 = layout.view_area(sheet)
    for res_title, (x0, y0, x1, y1) in zip(_titles(prj, sheet), sd.boxes):
        assert ax0 - 1e-6 <= x0 and x1 <= ax1 + 1e-6 and ay0 - 1e-6 <= y0 and y1 <= ay1 + 1e-6, \
            (res_title, (x0, y0, x1, y1), (ax0, ay0, ax1, ay1))

    # no ink between the page edge and the frame
    m = layout.MARGIN - EDGE_CLEAR
    for band in ((0, 0, w, m), (0, h - m, w, h), (0, 0, m, h), (w - m, 0, w, h)):
        assert _ink(_region(rgb, h, band)) == 0, band
    # ... while the frame itself is drawn
    assert _ink(_region(rgb, h, (0, 0, w, layout.MARGIN + EDGE_CLEAR))) > _px(w - 2 * layout.MARGIN) * 0.9
