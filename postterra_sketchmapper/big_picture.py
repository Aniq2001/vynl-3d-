"""The 3D view as a big picture: any width up to 8000 pixels, with a clear background if wanted. No Qt here.

The picture is drawn off the screen in a window of its own, with the view's own surfaces, lights and camera, so the view
on the screen does not move. It is made of tiles of at most TILE pixels: a card that cannot hold a picture of 8000
pixels in one piece still makes it. Lines, points and letters grow with the picture, so it looks like the view does.
A clear background is worked out from two drawings, one on black and one on white: what differs is see-through.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from vtkmodules.vtkRenderingCore import vtkActor

MIN_WIDTH, MAX_WIDTH = 64, 8000
TILE = 2000
EDGE = 160  # pixels drawn round each tile and cut off again, so that a letter on a seam is whole
SUFFIXES = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".tif": "TIFF", ".tiff": "TIFF"}


class PictureError(ValueError):
    """The picture cannot be made; the text says why."""


def check_width(width) -> int:
    try:
        w = float(width)
    except (TypeError, ValueError):
        raise PictureError(f"Type the width in pixels, from {MIN_WIDTH} to {MAX_WIDTH}.") from None
    if not math.isfinite(w) or not MIN_WIDTH <= w <= MAX_WIDTH:
        raise PictureError(f"The width goes from {MIN_WIDTH} to {MAX_WIDTH} pixels.")
    return int(round(w))


def size_for(width, view) -> tuple[int, int]:
    """(width, height) in the shape of the view; a tall view is kept within MAX_WIDTH too."""
    w = check_width(width)
    vw, vh = max(1, int(view[0])), max(1, int(view[1]))
    h = max(1, int(round(w * vh / vw)))
    if h > MAX_WIDTH:
        w, h = max(1, int(round(MAX_WIDTH * vw / vh))), MAX_WIDTH
    return w, h


def tiles(size, tile: int = TILE) -> list[tuple[int, int, int, int]]:
    """(x, y, width, height) of each tile, from the lower left corner."""
    out = []
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            out.append((x, y, min(tile, size[0] - x), min(tile, size[1] - y)))
    return out


def aim_at_tile(cam, view_cam, size, part) -> None:
    """Point *cam* as *view_cam*, showing only *part* = (x, y, width, height) of a picture of *size* pixels."""
    cam.DeepCopy(view_cam)
    w, h = size
    x, y, tw, th = part
    cx, cy = view_cam.GetWindowCenter()
    middle = ((x + tw / 2) / w * 2 - 1, (y + th / 2) / h * 2 - 1)
    cam.SetWindowCenter((cx + middle[0]) * w / tw, (cy + middle[1]) * h / th)
    share = th / h
    if view_cam.GetParallelProjection():
        cam.SetParallelScale(view_cam.GetParallelScale() * share)
    else:
        cam.SetViewAngle(2 * math.degrees(math.atan(math.tan(math.radians(view_cam.GetViewAngle()) / 2) * share)))


class _Grown:
    """Lines and points *scale* times as thick while the picture is drawn."""

    def __init__(self, props, scale: float, lines: float = 1.0):
        self.kept = []
        for a in props:
            if isinstance(a, vtkActor):
                p = a.GetProperty()
                self.kept.append((p, p.GetLineWidth(), p.GetPointSize()))
                p.SetLineWidth(max(1.0, p.GetLineWidth() * scale * lines))
                p.SetPointSize(max(1.0, p.GetPointSize() * scale))

    def back(self):
        for p, line, point in self.kept:
            p.SetLineWidth(line)
            p.SetPointSize(point)


def _props(renderer) -> list:
    coll = renderer.GetViewProps()
    return [coll.GetItemAsObject(i) for i in range(coll.GetNumberOfItems())]


def render(renderer, width, *, clear: bool = False, line: float = 1.0, leave_out=(), prepare=None, on_tile=None,
           tile: int = TILE, over: int = 1, view=None, each=None) -> np.ndarray:
    """(H, W, 3) bytes, or (H, W, 4) with a clear background, of what *renderer* (a vtkRenderer) shows.

    *line*: the lines this much thicker than in the view. *leave_out*: addresses of things that are not drawn.
    *prepare*(window, renderer): called once for the new window (fog, shadow, the sky's light); may
    return a function to end with.
    *on_tile*(done, all): returns False to stop. *over*: drawn this many times bigger first, for smoother edges.
    *view*: the size of the view in pixels, when the renderer has none yet. *each*(renderer): called before each
    tile is drawn, with the tile's camera."""
    import pyvista as pv

    view = view or renderer.GetSize()
    w, h = size_for(width, view)
    scale = w / max(1, view[0])
    big = (w * over, h * over)
    parts = tiles(big, tile)
    side = EDGE if len(parts) > 1 else 0
    tw, th = max(p[2] for p in parts) + 2 * side, max(p[3] for p in parts) + 2 * side
    out = np.zeros((h, w, 4 if clear else 3), np.uint8)
    strip = None
    p = grown = end = None
    props = [a for a in _props(renderer) if a.__this__ not in leave_out]
    try:
        p = pv.Plotter(off_screen=True, window_size=(tw, th), lighting="none")
        ren, win = p.renderer, p.render_window
        win.SetMultiSamples(0)
        win.SetDPI(max(1, int(round(72 * scale * over))))
        for a in props:
            ren.AddViewProp(a)
        lights = renderer.GetLights()
        for i in range(lights.GetNumberOfItems()):
            ren.AddLight(lights.GetItemAsObject(i))
        ren.SetAmbient(*renderer.GetAmbient())
        ren.SetUseDepthPeeling(renderer.GetUseDepthPeeling())
        ren.SetMaximumNumberOfPeels(max(4, renderer.GetMaximumNumberOfPeels()))
        ren.SetUseFXAA(renderer.GetUseFXAA())
        grown = _Grown(props, scale * over, line)
        if prepare is not None:
            end = prepare(win, ren)
        cam = ren.GetActiveCamera()
        for n, (x, y, pw, ph) in enumerate(parts):
            if on_tile is not None and on_tile(n, len(parts)) is False:
                raise PictureError("The picture was stopped.")
            aim_at_tile(cam, renderer.GetActiveCamera(), big, (x - side, y - side, tw, th))
            cam.SetClippingRange(*renderer.GetActiveCamera().GetClippingRange())
            if each is not None:
                each(ren)
            if clear:
                dark, light = (_drawn(ren, win, c) for c in ((0, 0, 0), (1, 1, 1)))
                seen = np.clip(255.0 - (light.astype(np.float32) - dark).max(axis=2), 0, 255)
                rgb = np.where(seen[..., None] > 0, dark * (255.0 / np.maximum(seen, 1.0))[..., None], 0)
                img = np.dstack([np.clip(rgb, 0, 255), seen])
            else:
                img = _drawn(ren, win, None, renderer, (x - side, y - side, tw, th), big).astype(np.float32)
            img = img[side:side + ph, side:side + pw]
            if over == 1:
                out[h - y - ph:h - y, x:x + pw] = np.rint(img)[::-1].astype(np.uint8)
            else:
                if strip is None:
                    strip = np.zeros((big[1], big[0], out.shape[2]), np.uint8)
                strip[y:y + ph, x:x + pw] = np.rint(img).astype(np.uint8)
    finally:
        if end is not None:
            end()
        if grown is not None:
            grown.back()
        if p is not None:
            for a in props:
                p.renderer.RemoveViewProp(a)
                a.ReleaseGraphicsResources(p.render_window)
            p.close()
    if strip is not None:
        small = strip.reshape(h, over, w, over, -1).astype(np.float32)
        if clear:  # the colours count by how solid they are
            solid = small[..., 3:] / 255.0
            small[..., :3] *= solid
            mean = small.mean(axis=(1, 3))
            mean[..., :3] /= np.maximum(mean[..., 3:] / 255.0, 1e-6)
        else:
            mean = small.mean(axis=(1, 3))
        out = np.rint(np.clip(mean, 0, 255))[::-1].astype(np.uint8)
    return out


def _drawn(ren, win, flat, like=None, part=None, size=None) -> np.ndarray:
    """One drawing, the first row at the bottom, on the colour *flat* or on the background of the renderer *like*."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter

    if flat is not None:
        ren.SetGradientBackground(False)
        ren.SetBackground(*flat)
    else:
        low = np.array(like.GetBackground())
        top = np.array(like.GetBackground2()) if like.GetGradientBackground() else low
        a, b = part[1] / size[1], (part[1] + part[3]) / size[1]  # the tile's piece of the sky
        ren.SetGradientBackground(True)
        ren.SetBackground(*np.clip(low + (top - low) * a, 0, 1))
        ren.SetBackground2(*np.clip(low + (top - low) * b, 0, 1))
    win.Render()
    grab = vtkWindowToImageFilter()
    grab.SetInput(win)
    grab.SetInputBufferTypeToRGB()
    grab.ReadFrontBufferOff()
    grab.ShouldRerenderOff()
    grab.Update()
    img = grab.GetOutput()
    w, h, _ = img.GetDimensions()
    return vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, -1)[..., :3].copy()


def put_mark(img, mark, picture) -> np.ndarray:
    """The watermark (view_mark.py) on the finished picture, where the view has it."""
    from PIL import Image

    from .view_mark import mark_box

    h, w = img.shape[:2]
    x0, y0, x1, y1 = mark_box((w, h), picture, mark)
    stamp = Image.fromarray(picture).resize((max(1, round(x1 - x0)), max(1, round(y1 - y0))), Image.LANCZOS)
    whole = Image.fromarray(img).convert("RGBA")
    layer = Image.new("RGBA", whole.size)
    layer.paste(stamp, (round(x0), round(h - y1)))
    whole = Image.alpha_composite(whole, layer)
    return np.asarray(whole if img.shape[2] == 4 else whole.convert("RGB")).copy()


def save(img, path, dpi: int = 300) -> Path:
    """Write the picture as its name's ending says; the whole file or none."""
    from PIL import Image

    from .export_nodes import write_whole

    import io

    path = Path(path)
    kind = SUFFIXES.get(path.suffix.lower())
    if kind is None:
        raise PictureError("Save the picture as .png, .jpg or .tif.")
    im = Image.fromarray(img)
    if kind == "JPEG" and im.mode == "RGBA":
        raise PictureError("A JPG has no clear background. Save as PNG or TIFF, or keep the background.")
    buf = io.BytesIO()
    im.save(buf, kind, **({"quality": 95, "subsampling": 0} if kind == "JPEG" else
                          {"compression": "tiff_lzw"} if kind == "TIFF" else {}), dpi=(dpi, dpi))
    return Path(write_whole(path, buf.getvalue()))
