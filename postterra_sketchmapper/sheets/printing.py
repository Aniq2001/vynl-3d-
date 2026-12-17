"""Sheets to a printer at true scale, and one sheet as an SVG drawing (Qt; no windows here)."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtSvg

from .paint import paint

SLACK = 1.0  # mm a paper may be smaller than the sheet and still count as its size
SVG_DPI = 2540  # 100 units in a millimetre: round numbers in the file


def page_layout(sd) -> QtGui.QPageLayout:
    """The sheet's own paper without margins."""
    w, h = float(sd.width), float(sd.height)
    size = QtGui.QPageSize(QtCore.QSizeF(min(w, h), max(w, h)), QtGui.QPageSize.Unit.Millimeter, "",
                           QtGui.QPageSize.SizeMatchPolicy.FuzzyMatch)
    turn = QtGui.QPageLayout.Orientation.Landscape if w > h else QtGui.QPageLayout.Orientation.Portrait
    return QtGui.QPageLayout(size, turn, QtCore.QMarginsF(0, 0, 0, 0), QtGui.QPageLayout.Unit.Millimeter)


def set_paper(printer, sd) -> None:
    printer.setFullPage(True)
    want = page_layout(sd)
    printer.setPageSize(want.pageSize())
    printer.setPageOrientation(want.orientation())


def paper_of(printer) -> tuple:
    """(width, height) in mm of the paper the printer is set to."""
    r = printer.pageLayout().fullRect(QtGui.QPageLayout.Unit.Millimeter)
    return r.width(), r.height()


def too_small(printer, sds) -> bool:
    """Whether a sheet is bigger than the paper the printer is set to (either way up)."""
    a, b = sorted(paper_of(printer))
    return any(min(sd.width, sd.height) > a + SLACK or max(sd.width, sd.height) > b + SLACK for sd in sds)


def has_paper_of(printer, sd) -> bool:
    """Whether the printer is set to the sheet's own paper (either way up)."""
    return all(abs(a - b) <= SLACK for a, b in zip(sorted(paper_of(printer)), sorted((sd.width, sd.height))))


def print_sheets(printer, sds, keep_paper: bool = False, shrink: bool = False) -> int:
    """One page per sheet, 1 mm on the sheet 1 mm on the paper. *keep_paper*: on the paper the printer is set to
    (turned to suit), not each sheet's own; *shrink* then makes a sheet that is bigger than it fit, no longer to
    scale. Returns the number of pages."""
    sds = list(sds)
    if not sds:
        raise ValueError("There are no sheets to print.")
    painter = None
    try:
        for sd in sds:
            if keep_paper:
                printer.setFullPage(True)
                printer.setPageOrientation(page_layout(sd).orientation())
            else:
                set_paper(printer, sd)
            if painter is None:
                painter = QtGui.QPainter()
                if not painter.begin(printer) or not painter.isActive():
                    painter = None
                    raise OSError("The printer did not start. Check that it is on and has paper, then try again.")
            elif not printer.newPage():
                raise OSError("The printer stopped. Check it, then print again.")
            per_mm = printer.resolution() / 25.4
            w, h = paper_of(printer)
            k = min(1.0, w / sd.width, h / sd.height) if shrink else 1.0
            painter.save()
            # in the middle of a bigger paper; at the corner of a smaller one unless it is shrunk
            painter.translate(max(0.0, (w - sd.width * k) / 2) * per_mm, max(0.0, (h - sd.height * k) / 2) * per_mm)
            paint(painter, sd, per_mm * k)
            painter.restore()
    finally:
        if painter is not None:
            painter.end()
    return len(sds)


def write_svg(sd, path, title: str = "") -> Path:
    """The sheet as an SVG drawing, as big as its paper."""
    path = Path(path)
    per_mm = SVG_DPI / 25.4
    g = QtSvg.QSvgGenerator()
    g.setFileName(str(path))
    g.setResolution(SVG_DPI)
    g.setSize(QtCore.QSize(round(sd.width * per_mm), round(sd.height * per_mm)))
    g.setViewBox(QtCore.QRectF(0, 0, sd.width * per_mm, sd.height * per_mm))
    g.setTitle(title or "Drawing sheet")
    g.setDescription("PostTerra SketchMapper")
    p = QtGui.QPainter()
    if not p.begin(g):
        raise OSError(f"Could not write {path.name}: is it open in another program?")
    try:
        paint(p, sd, per_mm)
    finally:
        p.end()
    return path
