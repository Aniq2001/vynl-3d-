"""A picture of the sky all round: the background of the 3D view and, if wanted, the light for shiny materials. No Qt.

The picture is an equirectangular one (twice as wide as high: all directions, the horizon in the middle), from a file
(.hdr, .jpg, .png) or one of the ready skies, which are worked out here. Its middle is north (+y) and it goes round
clockwise; *turn* degrees turn it clockwise too.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

MAX_WIDTH = 4096
READY = ("Clear day", "Golden evening", "Cloudy day", "Blue night", "White studio")
SUFFIXES = (".hdr", ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
LIGHT_WIDTH = 512  # the light needs no small things

_VIEW = """
  vec3 skyDir = normalize(ptSkyMiddle + (2.0 * tcoordVCVSOutput.x - 1.0) * ptSkyRight
                          + (2.0 * tcoordVCVSOutput.y - 1.0) * ptSkyUp);
  vec2 skyAt = vec2(0.5 + atan(skyDir.x, skyDir.y) / 6.28318530718 - ptSkyTurn, 0.5 + asin(skyDir.z) / 3.14159265359);
  gl_FragData[0] = vec4(textureLod(actortexture, vec2(fract(skyAt.x), clamp(skyAt.y, 0.0005, 0.9995)), 0.0).rgb, 1.0);
"""


class SkyError(ValueError):
    """The sky cannot be used; the text says why."""


def clean_sky(raw) -> dict | None:
    """{"picture": a path or "ready:Clear day", "turn": 0..360, "show": bool, "light": bool} or None."""
    if not isinstance(raw, dict):
        return None
    picture = raw.get("picture")
    if not isinstance(picture, str) or not picture.strip() or len(picture) > 2000:
        return None
    if picture.startswith("ready:") and picture[6:] not in READY:
        return None
    try:
        turn = float(raw.get("turn", 0.0))
    except (TypeError, ValueError):
        turn = 0.0
    show, light = raw.get("show", True) is not False, raw.get("light", True) is not False
    if not (show or light):
        return None
    return {"picture": picture.strip(), "turn": turn % 360.0 if math.isfinite(turn) else 0.0, "show": show,
            "light": light}


# ------------------------------------------------------------------ the ready skies
def _noise(w: int, h: int, seed: int) -> np.ndarray:
    """Soft clouds from 0 to 1 without a seam at the left and right ends, finer ones laid on coarser ones."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w))
    size, total = 1.0, 0.0
    for n in (6, 12, 24, 48, 96):
        grid = rng.random((n + 1, 2 * n))
        y, x = np.linspace(0, n, h, endpoint=False), np.linspace(0, 2 * n, w, endpoint=False)
        i, j = y.astype(int), x.astype(int)
        a, b = y - i, x - j
        a, b = (a * a * (3 - 2 * a))[:, None], (b * b * (3 - 2 * b))[None]
        j1 = (j + 1) % (2 * n)
        out += size * ((grid[i][:, j] * (1 - b) + grid[i][:, j1] * b) * (1 - a)
                       + (grid[i + 1][:, j] * (1 - b) + grid[i + 1][:, j1] * b) * a)
        total += size
        size *= 0.55
    return out / total


def ready_sky(name: str, width: int = 2048) -> np.ndarray:
    """(H, W, 3) light values (1 = white on the screen, the sun far more), the upper row first."""
    if name not in READY:
        raise SkyError(f"There is no ready sky called \"{name}\". There are: {', '.join(READY)}.")
    w, h = int(width), int(width) // 2
    up = np.sin((0.5 - (np.arange(h) + 0.5) / h) * math.pi)[:, None]  # -1 down to 1 up
    round_ = ((np.arange(w) + 0.5) / w - 0.5)[None] * 2 * math.pi  # 0 north, clockwise
    flat = np.sqrt(1 - up ** 2)

    def mix(a, b, t):
        return np.asarray(a, float) + (np.asarray(b, float) - a) * np.clip(t, 0, 1)[..., None]

    def sun(height, size, strength, glow, colour):
        near = up * math.sin(math.radians(height)) + flat * math.cos(math.radians(height)) * np.cos(round_)
        off = np.degrees(np.arccos(np.clip(near, -1, 1)))
        return (strength * np.clip((size - off) / (0.2 * size) + 0.5, 0, 1)
                + glow * np.exp(-off / 9.0))[..., None] * np.asarray(colour, float)

    high = np.broadcast_to(np.clip(up, 0, 1), (h, w))
    low = np.broadcast_to(np.clip(-up * 6, 0, 1), (h, w))  # the ground under the horizon
    if name == "White studio":
        img = mix((0.80, 0.81, 0.83), (0.97, 0.97, 0.98), high ** 0.6)
        img = np.where((up < 0)[..., None], mix((0.80, 0.81, 0.83), (0.60, 0.61, 0.63), low), img)
        for at, half in ((-60, 25), (70, 18), (180, 30)):  # soft lamps: something for a shiny thing to mirror
            off = np.abs((np.degrees(round_) - at + 180) % 360 - 180)
            on = np.clip((half - off) / 4, 0, 1) * np.clip((0.75 - up) / 0.05, 0, 1) * np.clip((up - 0.12) / 0.05, 0, 1)
            img = img + 2.2 * on[..., None]
        return img.astype(np.float32)
    clouds = _noise(w, h, 5)
    if name == "Clear day":
        img = mix((0.80, 0.88, 0.95), (0.22, 0.43, 0.76), high ** 0.55) + sun(48, 1.2, 60.0, 0.45, (1.0, 0.95, 0.85))
        img = mix_layers(img, (0.98, 0.98, 1.0), np.clip((clouds - 0.60) / 0.16, 0, 1) * np.clip(high * 5, 0, 1) * 0.75)
        ground = (0.42, 0.42, 0.38)
    elif name == "Golden evening":
        img = mix((1.0, 0.66, 0.38), (0.24, 0.33, 0.56), high ** 0.42) + sun(6, 1.6, 45.0, 0.9, (1.0, 0.70, 0.36))
        img = mix_layers(img, (1.0, 0.62, 0.48), np.clip((clouds - 0.55) / 0.2, 0, 1) * np.clip(high * 6, 0, 1) * 0.6)
        ground = (0.24, 0.20, 0.18)
    elif name == "Cloudy day":
        img = mix((0.80, 0.82, 0.84), (0.62, 0.65, 0.69), high ** 0.8) * (0.82 + 0.36 * clouds[..., None])
        ground = (0.36, 0.36, 0.34)
    else:  # Blue night
        img = mix((0.20, 0.25, 0.40), (0.02, 0.03, 0.09), high ** 0.5) + sun(38, 0.9, 5.0, 0.10, (0.85, 0.90, 1.0))
        stars = np.random.default_rng(9).random((h, w)) > 0.9993
        img = img + (stars * np.clip(high * 3 - 0.2, 0, 1) * 0.8)[..., None]
        ground = (0.05, 0.06, 0.09)
    return mix_layers(img, ground, low).astype(np.float32)


def mix_layers(img, colour, share) -> np.ndarray:
    return img + (np.asarray(colour, float) - img) * np.asarray(share)[..., None]


# ------------------------------------------------------------------ pictures
def load(picture: str) -> np.ndarray:
    """(H, W, 3): bytes for an ordinary picture, light values (float) for a ready sky and for an .hdr."""
    if picture.startswith("ready:"):
        return ready_sky(picture[6:])
    path = Path(picture)
    if path.suffix.lower() not in SUFFIXES:
        raise SkyError("Use a sky picture as .hdr, .jpg or .png.")
    if not path.is_file():
        raise SkyError(f"The sky picture is not there any more: {path}. Pick it again.")
    try:
        img = _read_hdr(path) if path.suffix.lower() == ".hdr" else _read_plain(path)
    except Exception as e:  # noqa: BLE001 - not a picture, cut short, too big
        raise SkyError(f"{path.name} could not be read as a picture. Use an .hdr, .jpg or .png.") from e
    h, w = img.shape[:2]
    if not 1.8 <= w / h <= 2.2:
        raise SkyError(f"This picture is {w} x {h}. A sky picture shows all directions and is twice as wide as it is "
                       "high (they are called equirectangular or HDRI panoramas).")
    return img


def _read_plain(path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        im.draft("RGB", (MAX_WIDTH, MAX_WIDTH // 2))
        im = im.convert("RGB")
        im.thumbnail((MAX_WIDTH, MAX_WIDTH), Image.LANCZOS)
        return np.asarray(im).copy()


def _read_hdr(path) -> np.ndarray:
    """A Radiance .hdr picture (RGBE, run-length packed or not), upper row first."""
    data = Path(path).read_bytes()
    if not data.startswith(b"#?"):
        raise ValueError("not a Radiance picture")
    head = data.index(b"\n\n") + 2
    end = data.index(b"\n", head)
    words = data[head:end].split()
    if len(words) != 4 or words[0] not in (b"-Y", b"+Y") or words[2] != b"+X":
        raise ValueError("turned pictures are not read")
    h, w = int(words[1]), int(words[3])
    if not (0 < h <= 16384 and 0 < w <= 32768):
        raise ValueError("size")
    raw = np.frombuffer(data, np.uint8, offset=end + 1)
    if len(raw) == 4 * w * h:
        rgbe = raw.reshape(h, w, 4)
    else:
        step = max(1, w // MAX_WIDTH)
        rgbe = np.empty((len(range(0, h, step)), w, 4), np.uint8)
        at = 0
        line = np.empty(4 * w, np.uint8)
        for y in range(h):
            if raw[at] != 2 or raw[at + 1] != 2 or int(raw[at + 2]) * 256 + int(raw[at + 3]) != w:
                raise ValueError("an old kind of packing")
            at += 4
            x = 0
            while x < 4 * w:
                n = int(raw[at])
                if n > 128:
                    line[x:x + n - 128] = raw[at + 1]
                    x, at = x + n - 128, at + 2
                else:
                    if not n:
                        raise ValueError("damaged")
                    line[x:x + n] = raw[at + 1:at + 1 + n]
                    x, at = x + n, at + 1 + n
            if y % step == 0:
                rgbe[y // step] = line.reshape(4, w).T
        rgbe = rgbe[:, ::step]
    e = rgbe[..., 3].astype(np.int32)
    out = np.ldexp(rgbe[..., :3].astype(np.float32) + 0.5, (e - 136)[..., None]).astype(np.float32)
    out[e == 0] = 0.0
    return out if words[0] == b"-Y" else out[::-1].copy()


def for_screen(img) -> np.ndarray:
    """Bytes to show; light values from a file are made as bright as a picture usually is."""
    if img.dtype == np.uint8:
        return img
    return np.rint(255 * np.clip(img, 0, 1)).astype(np.uint8)


def as_light(img) -> np.ndarray:
    """(H, W, 3) linear light of at most LIGHT_WIDTH pixels across, its sun held back: one very bright spot makes
    flecks on rough things."""
    f = img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else np.asarray(img, np.float32)
    f = np.where(f <= 1.0, np.maximum(f, 0.0) ** 2.2, f)
    k = max(1, f.shape[1] // LIGHT_WIDTH)
    h, w = f.shape[0] // k * k, f.shape[1] // k * k
    f = f[:h, :w].reshape(h // k, k, w // k, k, 3).mean(axis=(1, 3))
    return np.minimum(f, 20.0).astype(np.float32)


def shown_hdr(img) -> np.ndarray:
    """Light values of a file as they are to be shown (0 to 1): the mean grey at a usual brightness, the highlights
    bent in."""
    mid = float(np.exp(np.log(np.maximum(img.mean(axis=2), 1e-5)).mean()))
    x = img * (0.35 / max(mid, 1e-5))
    return np.clip(x / (1 + 0.6 * x), 0, 1) ** (1 / 2.2)


def _texture(img, floats: bool):
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkRenderingCore import vtkTexture

    image = vtkImageData()
    image.SetDimensions(img.shape[1], img.shape[0], 1)
    image.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(img[::-1]).reshape(-1, 3), deep=True))
    tex = vtkTexture()
    tex.SetInputData(image)
    tex.SetColorModeToDirectScalars()
    tex.InterpolateOn()
    tex.RepeatOn()
    tex.SetMipmap(floats)
    return tex


class Sky:
    """One sky for all the 3D views: :meth:`set`, then :meth:`place` for a view just before it is drawn."""

    def __init__(self):
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        self._points = vtkPoints()
        self._points.SetDataTypeToDouble()
        self._points.SetNumberOfPoints(4)
        cells = vtkCellArray()
        cells.InsertNextCell(4)
        for i in range(4):
            cells.InsertCellPoint(i)
        self.data = vtkPolyData()
        self.data.SetPoints(self._points)
        self.data.SetPolys(cells)
        uv = numpy_to_vtk(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), deep=True)
        uv.SetName("uv")
        self.data.GetPointData().SetTCoords(uv)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(self.data)
        self.actor = vtkActor()
        self.actor.SetMapper(mapper)
        self.actor.GetProperty().SetLighting(False)
        self.actor.PickableOff()
        self.actor.UseBoundsOff()
        self.actor.ForceOpaqueOn()
        sp = self.actor.GetShaderProperty()
        sp.AddFragmentShaderReplacement("//VTK::TCoord::Impl", True, _VIEW, False)
        self._uniforms = sp.GetFragmentCustomUniforms()
        self.picture = None
        self.turn = 0.0
        self.light = None  # the texture for shiny things

    def set(self, picture: str, turn: float = 0.0) -> None:
        """Raises SkyError and stays as it was when the picture cannot be used."""
        if picture != self.picture:
            img = load(picture)
            show = img if img.dtype == np.uint8 or picture.startswith("ready:") else shown_hdr(img)
            self.actor.SetTexture(_texture(for_screen(show), False))
            self.light = _texture(as_light(img), True)
            self.picture = picture
        self.turn = float(turn)

    def right(self) -> tuple:
        """Where the middle of the picture is in the design."""
        a = math.radians(self.turn)
        return math.sin(a), math.cos(a), 0.0

    def place(self, renderer) -> bool:
        """Fit the background to the renderer's camera as it is now. False (hidden): a parallel view has no sky."""
        cam = renderer.GetActiveCamera()
        ok = not cam.GetParallelProjection()
        if bool(self.actor.GetVisibility()) != ok:
            self.actor.SetVisibility(ok)
        if not ok:
            return False
        from vtkmodules.vtkCommonMath import vtkMatrix4x4

        m = cam.GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), -1.0, 1.0)
        inv = vtkMatrix4x4()
        vtkMatrix4x4.Invert(m, inv)
        a = np.array([[inv.GetElement(i, j) for j in range(4)] for i in range(4)])
        eye = np.array(cam.GetPosition())
        rays = []
        for i, (x, y) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            near, far = (a @ np.array([x, y, z, 1.0]) for z in (-1.0, 1.0))
            near, far = near[:3] / near[3], far[:3] / far[3]
            p = near + 0.996 * (far - near)
            self._points.SetPoint(i, *p)
            rays.append(p - eye)
        self._points.Modified()
        self.data.Modified()
        size = np.linalg.norm(rays[0]) or 1.0
        u = self._uniforms
        u.SetUniform3f("ptSkyMiddle", [float(v) for v in (rays[0] + rays[2]) / 2 / size])
        u.SetUniform3f("ptSkyRight", [float(v) for v in (rays[1] - rays[0]) / 2 / size])
        u.SetUniform3f("ptSkyUp", [float(v) for v in (rays[3] - rays[0]) / 2 / size])
        u.SetUniformf("ptSkyTurn", float(self.turn / 360.0))
        return True

    def light_up(self, renderer, on: bool = True) -> None:
        """The sky as the light that shiny materials mirror."""
        if on and self.light is not None:
            renderer.SetEnvironmentTexture(self.light, False)
            renderer.SetEnvironmentUp(0.0, 0.0, 1.0)
            renderer.SetEnvironmentRight(*self.right())
            renderer.UseImageBasedLightingOn()
        else:
            renderer.UseImageBasedLightingOff()
            renderer.SetEnvironmentTexture(None)
