"""A site photo matched to the design: where the camera stood, which way it looked and how wide it saw. No Qt here.

Two pairs of lines in the photo, each pair parallel in the real world and the two directions square to each other and
level, meet in two vanishing points. These give the field of view and the direction of the camera. One corner of the
design and one length that can be seen in the photo then give its place. Photo places are parts of the photo's width
and height, from the upper left corner (0 to 1). The photo must be a whole one, not cut at one side: the middle of the
picture is taken as the middle of the lens.

:func:`paint` puts the photo on the faces of the buildings it shows, as ordinary pictures, straightened per face.
"""
from __future__ import annotations

import base64
import io
import math
import re
from pathlib import Path

import numpy as np

MAX_SIDE = 2048  # the kept photo
MAX_FACES = 300  # each gets a picture of its own
MAX_TEXT = 12_000_000
ALONG = ("up", "first", "second")


class PhotoError(ValueError):
    """The photo cannot be used or matched; the text says what to do."""


# ------------------------------------------------------------------ the photo
def open_photo(path) -> dict:
    """{"name", "image": JPEG as base64, "size": [w, h], "fov": upright field of view from the camera's own note or
    None}."""
    from PIL import Image, ImageOps

    path = Path(path)
    try:
        with Image.open(path) as im:
            wide = im.getexif().get_ifd(0x8769).get(41989)  # the focal length as on 35 mm film
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=90)
            size = list(im.size)
    except Exception as e:  # noqa: BLE001 - not there, not a picture, cut short
        raise PhotoError(f"{path.name or 'The photo'} could not be opened. Use a JPG, PNG or TIFF photo.") from e
    if min(size) < 40:
        raise PhotoError("The photo is too small to mark lines on.")
    fov = None
    try:
        if wide and 5 <= float(wide) <= 1000:  # the diagonal of the film is 43.27 mm
            focal = float(wide) / 43.27 * math.hypot(w, h)
            fov = math.degrees(2 * math.atan(h / 2 / focal))
    except (TypeError, ValueError):
        pass
    return {"name": path.stem[:80], "image": base64.b64encode(buf.getvalue()).decode(), "size": size, "fov": fov}


def pixels(photo) -> np.ndarray:
    """The kept photo as (H, W, 3) bytes."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(base64.b64decode(photo["image"]))) as im:
            return np.asarray(im.convert("RGB")).copy()
    except Exception as e:  # noqa: BLE001 - a damaged project file
        raise PhotoError("The photo in this project is damaged. Match it again.") from e


def _numbers(raw, n) -> list | None:
    try:
        out = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    return out if len(out) == n and all(math.isfinite(v) and abs(v) < 1e9 for v in out) else None


def clean_camera(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out = {k: _numbers(raw.get(k), 3) for k in ("position", "focal_point", "up")}
    fov = _numbers([raw.get("view_angle")], 1)
    if None in out.values() or fov is None or not 0.5 <= fov[0] <= 170:
        return None
    look = np.subtract(out["focal_point"], out["position"])
    if np.linalg.norm(np.cross(look, out["up"])) < 1e-9:
        return None
    return {**out, "view_angle": fov[0]}


def clean_photo(raw) -> dict | None:
    """One matched photo from a file, or None when it cannot be used."""
    if not isinstance(raw, dict):
        return None
    camera, size = clean_camera(raw.get("camera")), _numbers(raw.get("size"), 2)
    image = raw.get("image")
    if camera is None or size is None or not isinstance(image, str) or not 100 < len(image) < MAX_TEXT:
        return None
    if not all(40 <= s <= 20000 for s in size) or not image.startswith("/9j/"):
        return None
    out = {"name": str(raw.get("name") or "Photo")[:80], "image": image, "size": [int(s) for s in size],
           "camera": camera, "opacity": int(min(100, max(0, (_numbers([raw.get("opacity", 100)], 1) or [100])[0])))}
    marks = raw.get("marks")
    if isinstance(marks, dict):
        good = {}
        for key, n in (("first", 8), ("second", 8), ("corner", 2), ("end", 2), ("place", 3), ("length", 1),
                       ("angle", 1)):
            v = _numbers(marks.get(key) or (), n)
            if v is not None:
                good[key] = v
        good["along"] = marks["along"] if marks.get("along") in ALONG else "up"
        if len(good) == 8:
            out["marks"] = good
    return out


# ------------------------------------------------------------------ where the camera stood
def _meet(lines) -> np.ndarray:
    """The point (x, y, w) where two lines (x0, y0, x1, y1) meet; w = 0 when they are parallel in the picture."""
    out = []
    for x0, y0, x1, y1 in lines:
        a = np.cross([x0, y0, 1.0], [x1, y1, 1.0])
        if math.hypot(x1 - x0, y1 - y0) < 0.01:
            raise PhotoError("One of the lines is too short. Pull its ends apart, along an edge in the photo.")
        out.append(a / math.hypot(a[0], a[1]))
    p = np.cross(*out)
    if np.linalg.norm(p) < 1e-9:
        raise PhotoError("Two lines of one colour lie on each other. Put them on two different edges.")
    return p / np.linalg.norm(p)


def solve(size, first, second, corner, end, place, length, along="up", angle=0.0, fov=None) -> dict:
    """The camera {"position", "focal_point", "up", "view_angle"} of a photo of *size* = (width, height).

    *first*, *second*: the two pairs of lines, each two (x0, y0, x1, y1). *corner* is where the design's point *place*
    = (x, y, z) is in the photo; from there to *end* the real length is *length* metres, *along* "up", "first" or
    "second". *angle*: the direction of the first lines in the design's plan, in degrees, going away from the camera.
    *fov*: the upright field of view, used only when the lines do not tell it. Raises PhotoError."""
    w, h = float(size[0]), float(size[1])

    def flat(x, y):  # to a picture 1 high with its middle at 0 and y up
        return (float(x) - 0.5) * w / h, 0.5 - float(y)

    def lines(raw):
        return [(*flat(a, b), *flat(c, d)) for a, b, c, d in np.asarray(raw, float).reshape(2, 4)]

    try:
        length = float(length)
        place = np.asarray(place, float).reshape(3)
        angle = float(angle)
    except (TypeError, ValueError):
        raise PhotoError("Type the known length in metres and the corner as x, y, z.") from None
    if not (math.isfinite(length) and length > 0):
        raise PhotoError("Type the known length: more than 0 metres.")
    if not np.all(np.isfinite(place)) or not math.isfinite(angle):
        raise PhotoError("Type the corner as three numbers: x, y, z.")
    v1, v2 = _meet(lines(first)), _meet(lines(second))
    both = float(v1[2] * v2[2])
    f2 = -float(v1[0] * v2[0] + v1[1] * v2[1]) / both if abs(both) > 1e-4 else -1.0
    guessed = False
    if not 0.05 < f2 < 400:  # the lines do not tell how wide the camera sees
        if not fov:
            raise PhotoError("These lines do not show how wide the camera sees: the two lines of one colour are "
                             "nearly parallel in the photo, or red and green run the same way. Use a photo of a corner, "
                             "with one wall going away to the left and one to the right.")
        f2 = (0.5 / math.tan(math.radians(float(fov)) / 2)) ** 2
        guessed = True
    f = math.sqrt(f2)

    def direction(v):  # in the camera's own axes: x right, y up, z back; pointing away from the camera
        d = np.array([v[0], v[1], -f * v[2]])
        d /= np.linalg.norm(d)
        return -d if d[2] > 1e-9 or (abs(d[2]) <= 1e-9 and d[0] < 0) else d

    d1, d2 = direction(v1), direction(v2)
    up = np.cross(d1, d2)
    if np.linalg.norm(up) < 0.2:
        raise PhotoError("Red and green lines run nearly the same way. Put the green lines on the other wall.")
    up /= np.linalg.norm(up)
    up = -up if up[1] < 0 else up
    turned = np.cross(d2, up)  # where the second pair says the first direction is
    d1 = d1 + turned * (1.0 if turned @ d1 > 0 else -1.0)  # what is left of the error is shared by the two
    d1 /= np.linalg.norm(d1)
    d2 = np.cross(up, d1)
    a = math.radians(angle)
    world = np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    R = np.column_stack([d1, d2, up]) @ world  # design -> camera

    def ray(p):
        x, y = flat(*p)
        return np.array([x, y, -f])

    r0, r1 = ray(corner), ray(end)
    if math.hypot(*(r1 - r0)[:2]) < 0.01:
        raise PhotoError("The known length is too short in the photo. Pull its end along an edge you know.")
    d = {"up": up, "first": d1, "second": d2}.get(along, up)
    best = None
    for sign in (1.0,) if along == "up" else (1.0, -1.0):
        (s, t), *_ = np.linalg.lstsq(np.column_stack([-r0, r1]), sign * length * d, rcond=None)
        left = np.linalg.norm(r1 * t - r0 * s - sign * length * d)
        if s > 0 and t > 0 and (best is None or left < best[0]):
            best = (left, s)
    if best is None or best[0] > 0.35 * length:
        raise PhotoError("The known length does not run the way that is chosen. Pull its end along such an edge in the "
                         "photo, or choose another way.")
    eye = place - R.T @ (r0 * best[1])
    look, top = R.T @ np.array([0.0, 0.0, -1.0]), R.T @ np.array([0.0, 1.0, 0.0])
    return {"position": [float(v) for v in eye], "focal_point": [float(v) for v in eye + look * f * best[1]],
            "up": [float(v) for v in top], "view_angle": math.degrees(2 * math.atan(0.5 / f)), "guessed": guessed}


def axes_of(camera) -> np.ndarray:
    """Rows: right, up, back of the camera in the design."""
    back = np.subtract(camera["position"], camera["focal_point"]).astype(float)
    back /= np.linalg.norm(back)
    right = np.cross(camera["up"], back)
    right /= np.linalg.norm(right)
    return np.array([right, np.cross(back, right), back])


def to_photo(camera, size, points) -> tuple:
    """((n, 2) places in the photo, (n,) metres in front of the camera) of points of the design."""
    c = (np.asarray(points, float).reshape(-1, 3) - camera["position"]) @ axes_of(camera).T
    f = 0.5 / math.tan(math.radians(camera["view_angle"]) / 2)
    deep = -c[:, 2]
    safe = np.where(np.abs(deep) < 1e-9, 1e-9, deep)
    return np.column_stack([0.5 + c[:, 0] * f / safe * size[1] / size[0], 0.5 - c[:, 1] * f / safe]), deep


def edges_on_photo(camera, size, P, Q) -> np.ndarray:
    """(n, 4) the edges P -> Q as lines (x0, y0, x1, y1) on the photo, cut off just before the camera."""
    P, Q = np.asarray(P, float).reshape(-1, 3), np.asarray(Q, float).reshape(-1, 3)
    if not len(P):
        return np.zeros((0, 4))
    look = -axes_of(camera)[2]
    a, b = (P - camera["position"]) @ look, (Q - camera["position"]) @ look
    near = max(0.05, 1e-3 * float(max(a.max(), b.max(), 0.0)))
    keep = (a > near) | (b > near)
    P, Q, a, b = P[keep], Q[keep], a[keep], b[keep]
    t = ((near - a) / np.where(a == b, 1.0, b - a))[:, None]
    at = P + (Q - P) * t
    P, Q = np.where((a < near)[:, None], at, P), np.where((b < near)[:, None], at, Q)
    out = np.hstack([to_photo(camera, size, P)[0], to_photo(camera, size, Q)[0]])
    return out[np.all(np.abs(out) < 50, axis=1)]


def view_angle_for(camera, size, view) -> float:
    """The view's upright angle that shows the whole photo in a view of *view* = (width, height)."""
    half = math.tan(math.radians(camera["view_angle"]) / 2)
    return math.degrees(2 * math.atan(half * max(1.0, (size[0] / size[1]) / (view[0] / view[1]))))


def vtk_camera(camera):
    from vtkmodules.vtkRenderingCore import vtkCamera

    c = vtkCamera()
    c.SetPosition(*camera["position"])
    c.SetFocalPoint(*camera["focal_point"])
    c.SetViewUp(*camera["up"])
    c.SetViewAngle(camera["view_angle"])
    return c


# ------------------------------------------------------------------ the photo behind the design
class PhotoSheet:
    """The photo as a surface far behind the design, seen only from the photo's own place."""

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
        p = self.actor.GetProperty()
        p.SetLighting(False)
        p.SetColor(1, 1, 1)
        self.actor.PickableOff()
        self.actor.UseBoundsOff()
        self.camera = self.size = None

    def show(self, photo) -> None:
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkCommonDataModel import vtkImageData
        from vtkmodules.vtkRenderingCore import vtkTexture

        img = pixels(photo)
        image = vtkImageData()
        image.SetDimensions(img.shape[1], img.shape[0], 1)
        image.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(img[::-1]).reshape(-1, 3), deep=True))
        tex = vtkTexture()
        tex.SetInputData(image)
        tex.SetColorModeToDirectScalars()
        tex.InterpolateOn()
        tex.MipmapOn()
        tex.RepeatOff()
        self.actor.SetTexture(tex)
        self.camera, self.size = photo["camera"], photo["size"]
        self.set_opacity(photo.get("opacity", 100))

    def set_opacity(self, percent) -> None:
        self.actor.GetProperty().SetOpacity(min(100.0, max(0.0, float(percent))) / 100.0)

    def place(self, renderer) -> bool:
        """Put it right for the renderer's camera as it is now. False (and hidden): the view has left the photo."""
        ok = self.camera is not None and bool(self.at_home(renderer.GetActiveCamera()))
        if ok:
            near, far = renderer.GetActiveCamera().GetClippingRange()
            deep = near + 0.995 * (far - near)
            right, up, back = axes_of(self.camera)
            half = math.tan(math.radians(self.camera["view_angle"]) / 2)
            wide = half * self.size[0] / self.size[1]
            for i, (x, y) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
                self._points.SetPoint(i, *(np.array(self.camera["position"])
                                           + deep * (right * x * wide + up * y * half - back)))
            self._points.Modified()
            self.data.Modified()
        if bool(self.actor.GetVisibility()) != ok:
            self.actor.SetVisibility(ok)
        return ok

    def at_home(self, cam) -> bool:
        c = self.camera
        size = np.linalg.norm(np.subtract(c["position"], c["focal_point"])) + 1e-9
        axes = axes_of(c)
        return (not cam.GetParallelProjection()
                and np.linalg.norm(np.subtract(cam.GetPosition(), c["position"])) < 1e-4 * size
                and float(np.dot(cam.GetDirectionOfProjection(), -axes[2])) > 1 - 1e-8
                and float(np.dot(cam.GetViewUp(), axes[1])) > 0.5)


# ------------------------------------------------------------------ the photo on the faces
def paint(project, photo, V, F, hidden=(), least: float = 0.08, max_side: int = 1024, only=None) -> int:
    """Put the photo on the faces of the buildings that it shows, as one undo step; the number of faces.

    (V, F): everything that can stand in front. *least*: a face of which less than this part is in sight stays as it
    is. *only*: building ids. What another thing hides of a face gets the mean colour of the part in sight."""
    from .line_drawing import DepthView
    from .project import SurfaceTexture

    bm = project.building_mesh
    if bm is None or not len(bm.faces) or getattr(bm, "face_keys", None) is None:
        raise PhotoError("There are no buildings to put the photo on. Draw one first.")
    img = pixels(photo)
    cam, size = photo["camera"], photo["size"]
    sight = DepthView(V, F, vtk_camera(cam), size)
    base = {b.id: b.base_z for b in project.buildings}
    eye = np.array(cam["position"], float)
    hidden = {int(i) for i in hidden}
    tri = np.asarray(bm.vertices, float)[bm.faces]
    face_keys = np.asarray(bm.face_keys)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area, to_eye = np.linalg.norm(normal, axis=1), eye - tri[:, 0]
    front = (np.einsum("ij,ij->i", normal, to_eye) > 1e-3 * area * np.linalg.norm(to_eye, axis=1)) & (area > 1e-9) \
        & (face_keys != "")
    done: dict = {}
    for bid in np.unique(bm.building_ids[front]):
        bid = int(bid)
        if bid in hidden or bid not in base or (only is not None and bid not in only):
            continue
        mine = front & (bm.building_ids == bid)
        been = set()
        for key in np.unique(face_keys[mine]):
            if key in been:
                continue
            keys = project.merged_face_keys(bid, str(key))
            been.update(keys)
            pick = mine & np.isin(face_keys, keys)
            made = _straight(tri[pick], normal[pick], base[bid], img, cam, size, sight, least, max_side)
            if made is not None:
                tex = SurfaceTexture(made[0], made[1], made[2], f"Photo {photo['name']}"[:60])
                done.update({(bid, k): tex for k in keys})
                if len(done) > MAX_FACES:
                    raise PhotoError(f"The photo shows more than {MAX_FACES} faces, too many pictures for one go. Select "
                                     "the buildings that matter first; only those get the photo.")
    if not done:
        raise PhotoError("The photo shows no face of a building that is in sight. Match the photo to the design first.")
    project.checkpoint()
    for (bid, key), tex in done.items():
        project.building_face_textures.setdefault(bid, {})[key] = tex
    return len({id(t) for t in done.values()})


def _straight(tri, normals, z0, img, cam, size, sight, least, max_side):
    """(picture, width, height in metres) that texturing.box_uv lays exactly on one flat face, or None."""
    n = normals.sum(axis=0)
    n /= np.linalg.norm(n)
    pts = tri.reshape(-1, 3)
    d = float((pts @ n).mean())
    if abs(n[2]) >= 0.5:  # as box_uv: seen from above
        rows = np.array([[1.0, 0, 0], [0, 1.0, 0], n])
        low = 0.0
    else:
        t = np.array([-n[1], n[0]]) / math.hypot(n[0], n[1])
        rows = np.array([[t[0], t[1], 0], [0, 0, 1.0], n])
        low = float(z0)
    uv = pts @ rows[:2].T - [0.0, low]
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    wide, high = hi - lo
    if min(wide, high) < 0.02:
        return None
    at, deep = to_photo(cam, size, pts)
    long = max_side
    if (deep > 0).all():
        long = int(min(max_side, max(32, 1.3 * float(((at.max(axis=0) - at.min(axis=0)) * size).max()))))
    nu, nv = (long, max(16, int(round(long * high / wide)))) if wide >= high else (
        max(16, int(round(long * wide / high))), long)
    # pixel (row, column) shows the spot whose u is (column + 0.5) / nu of a tile, wherever the tile begins; the
    # tile is a little bigger than the face, so that the seam is not on it
    cut_u, cut_v = wide * 1.004, high * 1.004
    u = lo[0] + np.mod((np.arange(nu) + 0.5) / nu * cut_u - lo[0], cut_u)
    v = lo[1] + np.mod((1 - (np.arange(nv) + 0.5) / nv) * cut_v - lo[1], cut_v)
    u = np.where(u > hi[0], np.where(u - hi[0] < 0.002 * wide, hi[0], lo[0]), u)
    v = np.where(v > hi[1], np.where(v - hi[1] < 0.002 * high, hi[1], lo[1]), v)
    uu, vv = np.meshgrid(u, v)
    spots = np.column_stack([uu.ravel(), vv.ravel() + low, np.full(uu.size, d)]) @ np.linalg.inv(rows).T
    p, deep = to_photo(cam, size, spots)
    ok = (deep > 0) & np.all((p >= 0) & (p <= 1), axis=1)
    ok[ok] = sight.sees(spots[ok] + n * 0.01)
    on = _inside(uv.reshape(-1, 3, 2), np.column_stack([uu.ravel(), vv.ravel()]), nu, nv, lo, hi)
    if not on.any() or (ok & on).sum() < max(1, least * on.sum()):
        return None
    colours = np.zeros((len(p), 3), np.float32)
    colours[ok] = _sample(img, p[ok])
    colours[~ok] = colours[ok & on].mean(axis=0)
    return np.rint(np.clip(colours, 0, 255)).astype(np.uint8).reshape(nv, nu, 3), cut_u, cut_v


def _inside(tris, at, nu, nv, lo, hi) -> np.ndarray:
    """Which of the spots lie on the face (its triangles in u, v)."""
    from PIL import Image, ImageDraw

    size = np.maximum(hi - lo, 1e-9)
    grid = np.array([max(nu, 8) - 1, max(nv, 8) - 1])
    im = Image.new("1", (int(grid[0]) + 1, int(grid[1]) + 1))
    pen = ImageDraw.Draw(im)
    for t in (tris - lo) / size * grid:
        pen.polygon([tuple(p) for p in t], fill=1)
    k = np.clip(np.rint((at - lo) / size * grid).astype(int), 0, grid)
    return np.asarray(im)[k[:, 1], k[:, 0]]


def _sample(img, p) -> np.ndarray:
    h, w = img.shape[:2]
    x, y = np.clip(p[:, 0] * w - 0.5, 0, w - 1), np.clip(p[:, 1] * h - 0.5, 0, h - 1)
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    i1, j1 = np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
    a, b = (x - i)[:, None], (y - j)[:, None]
    f = img.astype(np.float32)
    return (f[j, i] * (1 - a) + f[j, i1] * a) * (1 - b) + (f[j1, i] * (1 - a) + f[j1, i1] * a) * b


def three_numbers(text) -> list | None:
    """"3, 4.5 0" -> [3.0, 4.5, 0.0]"""
    found = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(text))
    return [float(v) for v in found] if len(found) == 3 else None
