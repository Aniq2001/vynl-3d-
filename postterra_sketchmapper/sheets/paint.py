"""Paints composed sheets with QPainter: vector PDF, PNG previews.

A composed sheet ("sd") is anything with width and height (paper mm), drawing (a sheets.drawing.Drawing in paper mm,
y up, origin bottom-left) and warnings. Paper mm are turned into device pixels here, with y flipped.
"""
from __future__ import annotations

import os
from pathlib import Path

from PySide6 import QtCore, QtGui, QtSvg

from .drawing import DASH, LINE_PITCH, WEIGHTS, Fill, Line, Logo, Picture, Text

LOGO_SVG = Path(__file__).resolve().parent.parent / "icons" / "logo.svg"
PDF_DPI = 1200
LOGO_BLUE = (0x17, 0x47, 0xE6)  # the logo's background; Qt reads its width="100%" rectangle far too small
_CJK_FILES = ("msyh.ttc", "simsun.ttc")
_fonts: list | None = None


def ensure_fonts() -> list:
    """The font families to draw with, Arial first. Where the platform has no fonts (offscreen Qt), Arial and a CJK
    face are loaded from the Windows Fonts folder, once; where Arial exists nothing is added for it."""
    global _fonts
    if _fonts is not None:
        return _fonts
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

    def add(names):
        for n in names:
            f = fonts / n
            if f.is_file():
                i = QtGui.QFontDatabase.addApplicationFont(str(f))
                if i >= 0:
                    fams = QtGui.QFontDatabase.applicationFontFamilies(i)
                    if fams:
                        return fams[0]
        return None

    fams = set(QtGui.QFontDatabase.families())
    if "Arial" not in fams:
        add(("arial.ttf", "arialbd.ttf"))
    out = ["Arial"]
    cjk = next((f for f in ("Microsoft YaHei", "SimSun") if f in fams), None)
    if cjk is None:  # the platform has none: load one from the Fonts folder
        cjk = add(_CJK_FILES)
    if cjk:
        out.append(cjk)
    _fonts = out
    return out


def _color(rgb) -> QtGui.QColor:
    return QtGui.QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _pen(cls, rgb, s, weight=None, dash=None) -> QtGui.QPen:
    w = max((WEIGHTS[cls] if weight is None else weight) * s, 0.5)
    pen = QtGui.QPen(_color(rgb), w)
    pen.setCapStyle(QtCore.Qt.PenCapStyle.FlatCap)
    pen.setJoinStyle(QtCore.Qt.PenJoinStyle.MiterJoin)
    dash = DASH if dash is None and cls == "hidden" else dash
    if dash:
        pen.setDashPattern([v * s / w for v in dash])  # Qt counts dashes in pen widths
    return pen


def _path(rings, closed, H, s) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    for r in rings:
        path.moveTo(float(r[0][0]) * s, (H - float(r[0][1])) * s)
        for x, y in r[1:]:
            path.lineTo(float(x) * s, (H - float(y)) * s)
        if closed:
            path.closeSubpath()
    return path


def text_lines(t: Text):
    """[(dx, dy_up, line)]: each line's left-bottom-origin start in the text's own frame (anchor at 0, 0, not turned),
    where dx is the line's x origin for its alignment sans width (the caller adds the width share)."""
    rows = t.text.split("\n")
    total = t.height * (1 + LINE_PITCH * (len(rows) - 1))
    y0 = {"bottom": 0.0, "middle": -total / 2, "top": -total}[t.valign]
    return [(y0 + total - t.height - i * LINE_PITCH * t.height, row) for i, row in enumerate(rows)]


def _paint_text(p: QtGui.QPainter, t: Text, H, s):
    font = QtGui.QFont("Arial")
    font.setFamilies(ensure_fonts())
    font.setPixelSize(max(1, round(t.height / 0.7 * s)))
    font.setBold(bool(t.bold))
    p.setFont(font)
    p.setPen(QtGui.QPen(_color(t.rgb)))
    fm = QtGui.QFontMetricsF(font)
    p.save()
    p.translate(float(t.pos[0]) * s, (H - float(t.pos[1])) * s)
    p.rotate(-t.angle)
    for y_up, row in text_lines(t):
        w = fm.horizontalAdvance(row)
        x = {"left": 0.0, "center": -w / 2, "right": -w}[t.align]
        p.drawText(QtCore.QPointF(x, -y_up * s), row)
    p.restore()


def _qimage(a) -> QtGui.QImage:
    import numpy as np

    a = np.ascontiguousarray(np.asarray(a, np.uint8))
    if a.ndim == 2:
        a = np.ascontiguousarray(np.repeat(a[:, :, None], 3, axis=2))
    h, w, n = a.shape
    fmt = QtGui.QImage.Format.Format_RGBA8888 if n == 4 else QtGui.QImage.Format.Format_RGB888
    return QtGui.QImage(a.data, w, h, w * n, fmt).copy()


def _paint_picture(p: QtGui.QPainter, prim: Picture, H, s):
    img = _qimage(prim.image)
    if img.isNull():
        return
    x0, y0, x1, y1 = prim.rect
    box = QtCore.QRectF(min(x0, x1) * s, (H - max(y0, y1)) * s, abs(x1 - x0) * s, abs(y1 - y0) * s)
    if box.width() < img.width() / 2:  # much smaller than the picture (the preview): smooth, not speckled
        size = QtCore.QSize(max(1, round(box.width())), max(1, round(box.height())))
        img = img.scaled(size, QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)
    p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
    if prim.angle:
        p.save()
        p.translate(box.center())
        p.rotate(-prim.angle)
        p.translate(-box.center())
        p.drawImage(box, img)
        p.restore()
        return
    p.drawImage(box, img)


def paint(painter: QtGui.QPainter, sd, px_per_mm: float) -> None:
    """Draw every primitive of sd.drawing in list order; paper mm y up becomes device y down."""
    s = float(px_per_mm)
    H = float(sd.height)
    painter.save()
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
    renderer = None
    for prim in sd.drawing.prims:
        if isinstance(prim, Line):
            painter.setPen(_pen(prim.cls, prim.rgb, s, prim.weight, prim.dash))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawPath(_path([prim.pts], prim.closed, H, s))
        elif isinstance(prim, Fill):
            path = _path(prim.rings, True, H, s)
            path.setFillRule(QtCore.Qt.FillRule.OddEvenFill)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QBrush(_color(prim.rgb)))
            painter.drawPath(path)
        elif isinstance(prim, Text):
            _paint_text(painter, prim, H, s)
        elif isinstance(prim, Picture):
            _paint_picture(painter, prim, H, s)
        elif isinstance(prim, Logo):
            if renderer is None:
                renderer = QtSvg.QSvgRenderer(str(LOGO_SVG))
            x0, y0, x1, y1 = prim.rect
            box = QtCore.QRectF(min(x0, x1) * s, (H - max(y0, y1)) * s, abs(x1 - x0) * s, abs(y1 - y0) * s)
            vb = renderer.viewBoxF()
            if vb.width() > 0 and vb.height() > 0:  # keep the logo's proportions, centred in its rectangle
                k = min(box.width() / vb.width(), box.height() / vb.height())
                w, h = vb.width() * k, vb.height() * k
                box = QtCore.QRectF(box.center().x() - w / 2, box.center().y() - h / 2, w, h)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QBrush(_color(LOGO_BLUE)))
            painter.drawRect(box)
            renderer.render(painter, box)
    painter.restore()


def render_drawing(sd, dpi: int = 100) -> QtGui.QImage:
    """A white page image of a composed sheet at dpi."""
    w = max(1, round(sd.width / 25.4 * dpi))
    h = max(1, round(sd.height / 25.4 * dpi))
    img = QtGui.QImage(w, h, QtGui.QImage.Format.Format_RGB32)
    img.fill(QtGui.QColor("white"))
    img.setDotsPerMeterX(round(dpi / 0.0254))
    img.setDotsPerMeterY(round(dpi / 0.0254))
    p = QtGui.QPainter(img)
    try:
        paint(p, sd, dpi / 25.4)
    finally:
        p.end()
    return img


def write_pdf(sds, path) -> Path:
    """One vector PDF page per composed sheet, each with its own page size."""
    path = Path(path)
    sds = list(sds)
    if not sds:
        raise ValueError("There are no sheets to export.")
    writer = QtGui.QPdfWriter(str(path))
    writer.setResolution(PDF_DPI)
    writer.setCreator("PostTerra SketchMapper")
    painter = None
    try:
        for i, sd in enumerate(sds):
            writer.setPageSize(QtGui.QPageSize(QtCore.QSizeF(sd.width, sd.height), QtGui.QPageSize.Unit.Millimeter))
            writer.setPageMargins(QtCore.QMarginsF(0, 0, 0, 0), QtGui.QPageLayout.Unit.Millimeter)
            if painter is None:
                painter = QtGui.QPainter()
                if not painter.begin(writer) or not painter.isActive():
                    painter = None
                    raise OSError(f"Could not write {path.name}: is it open in another program?")
            else:
                writer.newPage()
            paint(painter, sd, PDF_DPI / 25.4)
    finally:
        if painter is not None:
            painter.end()
    return path


def _layout():
    import postterra_sketchmapper.sheets  # noqa: F401  (registers the built-in views)
    from . import layout

    return layout


def render_png(prj, sheet, path=None, dpi=100, project_name="", warnings: list | None = None,
               first_section: int = 0) -> QtGui.QImage:
    """The sheet as a picture (saved to path when given). The sheet's warnings, each starting with its name, are
    added to *warnings* when it is given; first_section: how many section views the sheets before it have."""
    sd = _layout().compose(prj, sheet, project_name, first_section=first_section)
    if warnings is not None:
        warnings.extend(f"{sheet.name}: {w}" for w in sd.warnings)
    img = render_drawing(sd, dpi)
    if path is not None:
        if not img.save(str(path), "PNG"):
            raise OSError(f"Could not write {Path(path).name}: is it open in another program?")
    return img


def export_pdf(prj, sheets, path, project_name="", warnings: list | None = None) -> Path:
    """One page per sheet (sections lettered across them); every sheet's warnings, each starting with its sheet's
    name, are added to *warnings* when it is given."""
    return write_pdf(_layout().compose_all(prj, sheets, project_name, warnings), path)
