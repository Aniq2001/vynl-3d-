"""A watermark on the 3D view: a logo (a picture) or a text in a corner, drawn over everything.

It is part of the view, so every saved picture and film of the view has it, at the same size compared with the view. No
Qt here. The mark is described by a plain dict (:func:`clean_mark`), so it can be kept in a saved look.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkImageData, vtkPolyData
from vtkmodules.vtkRenderingCore import vtkPolyDataMapper2D, vtkTexture, vtkTexturedActor2D

CORNERS = (("top right", "Top right"), ("top left", "Top left"), ("bottom right", "Bottom right"),
           ("bottom left", "Bottom left"), ("middle", "Middle"))
MAX_TEXT = 200
MAX_PIXELS = 2048  # a bigger logo is made smaller first
MARGIN = 0.02  # of the view's smaller side
FONTS = ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")
ASIAN_FONTS = ("msyh.ttc", "simsun.ttc", "msgothic.ttc", "malgun.ttf")  # for Chinese, Japanese and Korean letters


class MarkError(ValueError):
    """The watermark cannot be made; the text says why."""


def _number(value, lo, hi, default) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(default) if not np.isfinite(v) else float(min(hi, max(lo, v)))


def clean_mark(raw) -> dict | None:
    """The mark as {"kind": "text" | "picture", "text", "path", "corner", "size", "opacity", "color"}, every value in
    its range, or None when *raw* holds no mark. *size*: the mark's width as per cent of the view's."""
    if not isinstance(raw, dict):
        return None
    text = str(raw.get("text") or "").strip()[:MAX_TEXT]
    path = str(raw.get("path") or "").strip()
    kind = raw.get("kind")
    if kind not in ("text", "picture"):
        kind = "picture" if path else "text"
    if not (path if kind == "picture" else text):
        return None
    corner = str(raw.get("corner") or "").lower()
    colour = raw.get("color")
    if isinstance(colour, str):
        colour = list(bytes.fromhex(colour[1:])) if re.fullmatch("#[0-9a-fA-F]{6}", colour) else []
    try:
        colour = [int(_number(c, 0, 255, 128)) for c in colour][:3]
    except TypeError:
        colour = []
    if len(colour) != 3:
        colour = [90, 96, 104]
    return {"kind": kind, "text": text, "path": path,
            "corner": corner if corner in dict(CORNERS) else "top right",
            "size": _number(raw.get("size"), 2, 100, 18), "opacity": _number(raw.get("opacity"), 5, 100, 60),
            "color": colour}


def label_font(px: int, text: str = ""):
    """A plain font that has the letters of *text*, *px* pixels high."""
    from PIL import ImageFont

    for name in (*ASIAN_FONTS, *FONTS) if any(ord(c) > 0x2E7F for c in text) else FONTS:
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default(px)


def mark_picture(mark: dict) -> np.ndarray:
    """The mark as (H, W, 4) bytes, its opacity already in it."""
    from PIL import Image, ImageDraw

    if mark["kind"] == "text":
        font = label_font(96, mark["text"])
        probe = ImageDraw.Draw(Image.new("L", (4, 4)))
        box = probe.multiline_textbbox((0, 0), mark["text"], font=font, spacing=12)
        pad = 10
        w, h = int(box[2] - box[0]) + 2 * pad, int(box[3] - box[1]) + 2 * pad
        shape = Image.new("L", (max(w, 1), max(h, 1)), 0)
        ImageDraw.Draw(shape).multiline_text((pad - box[0], pad - box[1]), mark["text"], font=font, fill=255, spacing=12)
        if max(shape.size) > MAX_PIXELS:
            shape.thumbnail((MAX_PIXELS, MAX_PIXELS))
        a = np.asarray(shape)
        out = np.empty((*a.shape, 4), np.uint8)
        out[..., :3] = mark["color"]
        out[..., 3] = a
    else:
        path = Path(mark["path"])
        if not path.is_file():
            raise MarkError(f"The logo picture is not there any more: {path}. Pick it again.")
        try:
            with Image.open(path) as img:
                img = img.convert("RGBA")
                img.thumbnail((MAX_PIXELS, MAX_PIXELS))
                out = np.array(img, np.uint8)
        except MarkError:
            raise
        except Exception as e:  # noqa: BLE001 - not a picture, too big, cut short ...
            raise MarkError(f"{path.name} could not be read as a picture. Use a PNG or JPG file.") from e
    out[..., 3] = np.rint(out[..., 3] * (mark["opacity"] / 100.0)).astype(np.uint8)
    return out


def mark_box(view, picture, mark: dict) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) in pixels from the lower left corner of a view *view* = (width, height) pixels."""
    vw, vh = max(1, int(view[0])), max(1, int(view[1]))
    ph, pw = picture.shape[:2]
    w = vw * mark["size"] / 100.0
    h = w * ph / pw
    gap = MARGIN * min(vw, vh)
    room = (max(1.0, vw - 2 * gap), max(1.0, vh - 2 * gap))
    f = min(1.0, room[0] / w, room[1] / h)
    w, h = w * f, h * f
    if mark["corner"] == "middle":
        x, y = (vw - w) / 2, (vh - h) / 2
    else:
        up, side = mark["corner"].split()
        x = vw - gap - w if side == "right" else gap
        y = vh - gap - h if up == "top" else gap
    return x, y, x + w, y + h


class ViewMark:
    """The mark on one renderer (the main 3D view's; split views copy it from there, each in its own corner)."""

    def __init__(self, renderer):
        self._ren = renderer
        self.mark: dict | None = None
        self.actor = None
        self._picture = None
        self._tag = None
        self._key = None

    def show(self, mark: dict | None) -> None:
        """Put *mark* (see :func:`clean_mark`) on the view, or take the mark off (None). Raises MarkError, with the
        mark that was there left as it was."""
        mark = clean_mark(mark)
        if mark is None:
            return self.clear()
        picture = mark_picture(mark)
        self.clear()
        h, w = picture.shape[:2]
        image = vtkImageData()
        image.SetDimensions(w, h, 1)
        colours = numpy_to_vtk(np.ascontiguousarray(picture[::-1]).reshape(-1, 4), deep=True)
        colours.SetName("rgba")
        image.GetPointData().SetScalars(colours)
        texture = vtkTexture()
        texture.SetInputData(image)
        texture.SetColorModeToDirectScalars()
        texture.InterpolateOn()
        texture.MipmapOn()
        texture.RepeatOff()
        self._points = vtkPoints()
        self._points.SetNumberOfPoints(4)
        cells = vtkCellArray()
        cells.InsertNextCell(4)
        for i in range(4):
            cells.InsertCellPoint(i)
        self._data = vtkPolyData()
        self._data.SetPoints(self._points)
        self._data.SetPolys(cells)
        uv = numpy_to_vtk(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), deep=True)
        uv.SetName("uv")
        self._data.GetPointData().SetTCoords(uv)
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(self._data)
        self.actor = vtkTexturedActor2D()
        self.actor.SetTexture(texture)
        self.actor.SetMapper(mapper)
        self.actor.PickableOff()
        self.actor.SetLayerNumber(1)
        self.mark, self._picture, self._key = mark, picture, None
        self._place()
        self._ren.AddViewProp(self.actor)
        self._tag = self._ren.AddObserver("StartEvent", self._place)

    def _place(self, *_):
        size = self._ren.GetSize()
        if self.actor is None or size == self._key:
            return
        x0, y0, x1, y1 = mark_box(size, self._picture, self.mark)
        for i, (x, y) in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1))):
            self._points.SetPoint(i, x, y, 0.0)
        self._points.Modified()
        self._data.Modified()
        self._key = size

    def clear(self) -> None:
        if self._tag is not None:
            self._ren.RemoveObserver(self._tag)
        if self.actor is not None:
            self._ren.RemoveViewProp(self.actor)
        self.actor = self.mark = self._picture = self._tag = self._key = None
