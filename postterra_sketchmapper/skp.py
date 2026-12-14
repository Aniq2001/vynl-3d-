"""SketchUp files (.skp): open them as models and save the design as one.

Every version opens without anything extra: skp_native.py reads SketchUp 2021 and newer, skp_open.py (OpenSKP) reads
older files, and Save as SKP writes SketchUp 2017 files by itself (skp_save.py). Trimble's free SketchUp C SDK
(SketchUpAPI.dll and SketchUpCommonPreferences.dll, Windows 64-bit) is optional: it is used for saving when it is set
up, and as a last try for a file the built-in readers can't open. It can't be shipped with this app: sign in at
https://extensions.sketchup.com/sketchup-sdk with a Trimble ID, download the C SDK for Windows, and unzip it into
the "sketchup-sdk" folder (☰ File → SketchUp files…), or set POSTTERRA_SKETCHUP_SDK to where it is.
When the SDK is set up it reads every .skp (it brings textures too).

Reading with the SDK: every face (inside groups and components too, with their placement) is turned into
triangles; faces are grouped by material, textures come along. SketchUp works in inches; models come in metres, Z up.
Writing: one group per surface of the design, its material and texture, the edges between flat neighbouring
triangles softened so walls and roofs look like single faces.
"""
from __future__ import annotations

import atexit
import ctypes
import os
import tempfile
from ctypes import POINTER, Structure, byref, c_bool, c_char_p, c_double, c_int, c_long, c_size_t, c_ubyte, c_void_p
from pathlib import Path

import numpy as np

INCH = 0.0254  # metres
SDK_PAGE = "https://extensions.sketchup.com/sketchup-sdk"
ENV = "POSTTERRA_SKETCHUP_SDK"


class SketchUpUnavailable(RuntimeError):
    """The SketchUp SDK is not set up on this computer."""


class SketchUpError(RuntimeError):
    """The SketchUp SDK reported a problem."""


# --------------------------------------------------------------------------- where the SDK is
def sdk_folder() -> Path:
    """The folder the app looks in for the SDK by default (created on demand)."""
    from .ui.store import app_data_dir

    return app_data_dir() / "sketchup-sdk"


def _search_dirs() -> list[Path]:
    dirs = []
    if os.environ.get(ENV):
        dirs.append(Path(os.environ[ENV]))
    try:
        from .ui.store import settings

        chosen = settings().value("sketchup_sdk", "")
        if chosen:
            dirs.append(Path(str(chosen)))
    except Exception:
        pass
    try:
        dirs.append(sdk_folder())
    except Exception:
        pass
    return dirs


def find_dll() -> Path | None:
    for d in _search_dirs():
        if not d.is_dir():
            continue
        if (d / "SketchUpAPI.dll").is_file():
            return d / "SketchUpAPI.dll"
        found = sorted(d.rglob("SketchUpAPI.dll"), key=lambda p: ("x64" not in str(p).lower(), len(str(p))))
        if found:
            return found[0]
    return None


def _api_in_zip(names) -> str | None:
    """The zip member that is SketchUpAPI.dll (the 64-bit one first), or None."""
    from pathlib import PurePosixPath

    found = [n for n in names if PurePosixPath(n).name.lower() == "sketchupapi.dll"]
    found.sort(key=lambda n: ("x64" not in n.lower(), len(n)))
    return found[0] if found else None


def downloaded_sdk_zips(folder=None) -> list[Path]:
    """SketchUp C SDK zips in the Downloads folder (or *folder*), newest first: zips with SketchUpAPI.dll inside."""
    import zipfile

    folder = Path(folder) if folder is not None else Path.home() / "Downloads"
    try:
        zips = sorted((p for p in folder.glob("*.zip") if "sdk" in p.name.lower() or "sketchup" in p.name.lower()),
                      key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []
    found = []
    for z in zips[:20]:
        try:
            with zipfile.ZipFile(z) as f:
                if _api_in_zip(f.namelist()):
                    found.append(z)
        except (zipfile.BadZipFile, OSError):
            continue
    return found


def install_sdk_zip(zip_path, folder=None) -> Path:
    """Unpack the SketchUp C SDK zip that Trimble's page gives into the SketchUp SDK folder (or *folder*): only the
    folder with SketchUpAPI.dll (it and the DLLs it needs, not the headers, samples and documents). Returns the new
    SketchUpAPI.dll. A zip without it raises SketchUpUnavailable with what to download instead."""
    import shutil
    import zipfile
    from pathlib import PurePosixPath

    zip_path = Path(zip_path)
    try:
        z = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as e:
        raise SketchUpUnavailable(f"{zip_path.name} can't be read as a zip file ({e}).") from None
    with z:
        api = _api_in_zip(z.namelist())
        if api is None:
            raise SketchUpUnavailable(f"{zip_path.name} has no SketchUpAPI.dll in it. Download the SketchUp C API "
                                      f"SDK for Windows at {SDK_PAGE} (not the Ruby API or another SDK).")
        where = PurePosixPath(api).parent
        name = "".join(c if c.isalnum() or c in "-_." else "_" for c in zip_path.stem) or "sdk"
        target = (Path(folder) if folder is not None else sdk_folder()) / name
        target.mkdir(parents=True, exist_ok=True)
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            if info.is_dir() or p.parent != where:
                continue
            with z.open(info) as src, open(target / p.name, "wb") as dst:  # its own name only: nothing lands outside
                shutil.copyfileobj(src, dst)
    return target / PurePosixPath(api).name


def status() -> tuple[bool, str]:
    """(ready, a sentence for the user)."""
    dll = find_dll()
    if dll is None:
        return False, (f"Saving .skp files, and opening ones from SketchUp 2020 or older, needs the free SketchUp C "
                       f"SDK from Trimble. Download the Windows SDK at {SDK_PAGE} (sign in with a Trimble ID) and "
                       f"unzip it into {sdk_folder()}.")
    try:
        _api()
    except SketchUpUnavailable as e:
        return False, str(e)
    return True, f"SketchUp SDK found: {dll}"


# --------------------------------------------------------------------------- C types
class _Ref(Structure):
    _fields_ = [("ptr", c_void_p)]


class SUPoint2D(Structure):
    _fields_ = [("x", c_double), ("y", c_double)]


class SUPoint3D(Structure):
    _fields_ = [("x", c_double), ("y", c_double), ("z", c_double)]


class SUTransformation(Structure):
    _fields_ = [("values", c_double * 16)]


class SUColor(Structure):
    _fields_ = [("red", c_ubyte), ("green", c_ubyte), ("blue", c_ubyte), ("alpha", c_ubyte)]


class SUMaterialInput(Structure):
    _fields_ = [("num_uv_coords", c_size_t), ("uv_coords", SUPoint2D * 4), ("vertex_indices", c_size_t * 4),
                ("material", _Ref)]


R, PR = _Ref, POINTER(_Ref)
_SIGNATURES = {
    "SUInitialize": [], "SUTerminate": [],
    "SUModelCreate": [PR], "SUModelCreateFromFile": [PR, c_char_p], "SUModelRelease": [PR],
    "SUModelGetEntities": [R, PR], "SUModelSaveToFile": [R, c_char_p],
    "SUModelAddMaterials": [R, c_size_t, PR],
    "SUEntitiesGetNumFaces": [R, POINTER(c_size_t)], "SUEntitiesGetFaces": [R, c_size_t, PR, POINTER(c_size_t)],
    "SUEntitiesGetNumGroups": [R, POINTER(c_size_t)], "SUEntitiesGetGroups": [R, c_size_t, PR, POINTER(c_size_t)],
    "SUEntitiesGetNumInstances": [R, POINTER(c_size_t)],
    "SUEntitiesGetInstances": [R, c_size_t, PR, POINTER(c_size_t)],
    "SUEntitiesAddGroup": [R, R], "SUEntitiesFill": [R, R, c_bool],
    "SUGroupCreate": [PR], "SUGroupSetName": [R, c_char_p], "SUGroupGetEntities": [R, PR],
    "SUGroupGetTransform": [R, POINTER(SUTransformation)],
    "SUComponentInstanceGetTransform": [R, POINTER(SUTransformation)],
    "SUComponentInstanceGetDefinition": [R, PR], "SUComponentDefinitionGetEntities": [R, PR],
    "SUDrawingElementGetMaterial": [R, PR], "SUDrawingElementGetHidden": [R, POINTER(c_bool)],
    "SUFaceGetFrontMaterial": [R, PR],
    "SUMaterialCreate": [PR], "SUMaterialSetName": [R, c_char_p], "SUMaterialSetColor": [R, POINTER(SUColor)],
    "SUMaterialGetColor": [R, POINTER(SUColor)], "SUMaterialSetTexture": [R, R],
    "SUMaterialGetTexture": [R, PR], "SUMaterialSetOpacity": [R, c_double], "SUMaterialGetOpacity": [R, POINTER(c_double)],
    "SUMaterialSetUseOpacity": [R, c_bool], "SUMaterialGetUseOpacity": [R, POINTER(c_bool)],
    "SUTextureCreateFromFile": [PR, c_char_p, c_double, c_double],
    "SUTextureWriterCreate": [PR], "SUTextureWriterRelease": [PR],
    "SUTextureWriterLoadFace": [R, R, POINTER(c_long), POINTER(c_long)],
    "SUTextureWriterWriteTexture": [R, c_long, c_char_p, c_bool],
    "SUMeshHelperCreateWithTextureWriter": [PR, R, R], "SUMeshHelperRelease": [PR],
    "SUMeshHelperGetNumVertices": [R, POINTER(c_size_t)],
    "SUMeshHelperGetVertices": [R, c_size_t, POINTER(SUPoint3D), POINTER(c_size_t)],
    "SUMeshHelperGetNumTriangles": [R, POINTER(c_size_t)],
    "SUMeshHelperGetVertexIndices": [R, c_size_t, POINTER(c_size_t), POINTER(c_size_t)],
    "SUMeshHelperGetFrontSTQCoords": [R, c_size_t, POINTER(SUPoint3D), POINTER(c_size_t)],
    "SUGeometryInputCreate": [PR], "SUGeometryInputRelease": [PR],
    "SUGeometryInputSetVertices": [R, c_size_t, POINTER(SUPoint3D)],
    "SUGeometryInputAddFace": [R, PR, POINTER(c_size_t)],
    "SUGeometryInputFaceSetFrontMaterial": [R, c_size_t, POINTER(SUMaterialInput)],
    "SUGeometryInputFaceSetBackMaterial": [R, c_size_t, POINTER(SUMaterialInput)],
    "SULoopInputCreate": [PR], "SULoopInputAddVertexIndex": [R, c_size_t],
    "SULoopInputEdgeSetSoft": [R, c_size_t, c_bool], "SULoopInputEdgeSetSmooth": [R, c_size_t, c_bool],
}
_REF_RETURNING = ("SUGroupToDrawingElement", "SUComponentInstanceToDrawingElement", "SUFaceToDrawingElement")


class _API:
    def __init__(self, dll_path: Path):
        if os.name != "nt":
            raise SketchUpUnavailable("The SketchUp SDK used here is for Windows.")
        try:
            self._dir = os.add_dll_directory(str(dll_path.parent))  # SketchUpCommonPreferences.dll is beside it
            self.lib = ctypes.CDLL(str(dll_path))
        except OSError as e:
            raise SketchUpUnavailable(f"Could not load {dll_path} ({e}). Use the 64-bit Windows SDK, and keep "
                                      "SketchUpCommonPreferences.dll in the same folder.") from e
        for name, args in _SIGNATURES.items():
            fn = getattr(self.lib, name, None)
            if fn is None:
                continue
            fn.argtypes, fn.restype = args, c_int
        for name in _REF_RETURNING:
            fn = getattr(self.lib, name, None)
            if fn is not None:
                fn.argtypes, fn.restype = [R], R
        self.lib.SUInitialize()
        atexit.register(self.lib.SUTerminate)

    def __call__(self, name, *args, ok=(0,)):
        fn = getattr(self.lib, name, None)
        if fn is None:
            raise SketchUpError(f"This SketchUp SDK has no {name}; use a newer SDK.")
        res = fn(*args)
        if res not in ok:
            raise SketchUpError(f"SketchUp SDK: {name} failed (error {res}).")
        return res

    def has(self, name) -> bool:
        return getattr(self.lib, name, None) is not None


_api_instance = None


def _api() -> _API:
    global _api_instance
    if _api_instance is None:
        dll = find_dll()
        if dll is None:
            raise SketchUpUnavailable(status()[1])
        _api_instance = _API(dll)
    return _api_instance


def _path_arg(path) -> bytes:
    return str(Path(path)).encode("utf-8")


# --------------------------------------------------------------------------- reading
def _matrix(t: SUTransformation) -> np.ndarray:
    return np.array(list(t.values), float).reshape(4, 4).T  # SketchUp stores it column by column


def _children(api, entities, count_fn, get_fn):
    n = c_size_t(0)
    api(count_fn, entities, byref(n))
    if not n.value:
        return []
    arr = (_Ref * n.value)()
    got = c_size_t(0)
    api(get_fn, entities, n, arr, byref(got))
    return list(arr)[:got.value]


def _material_of(api, element_ref, to_element):
    if not api.has(to_element):
        return None
    mat = _Ref()
    el = getattr(api.lib, to_element)(element_ref)
    res = api.lib.SUDrawingElementGetMaterial(el, byref(mat))
    return mat if res == 0 and mat.ptr else None


def _hidden(api, element_ref, to_element) -> bool:
    if not api.has(to_element) or not api.has("SUDrawingElementGetHidden"):
        return False
    flag = c_bool(False)
    api.lib.SUDrawingElementGetHidden(getattr(api.lib, to_element)(element_ref), byref(flag))
    return bool(flag.value)


class _Collector:
    """Triangles per material key while walking the model."""

    def __init__(self, api, writer, tmp: Path):
        self.api, self.writer, self.tmp = api, writer, tmp
        self.groups = {}  # key -> dict(verts=[], uv=[], tex=..., color=...)

    def material_info(self, mat):
        api = self.api
        if mat is None or not mat.ptr:
            return ("default",), (200, 200, 200), 1.0
        col = SUColor()
        api.lib.SUMaterialGetColor(mat, byref(col))
        opacity = c_double(1.0)
        use = c_bool(False)
        if api.has("SUMaterialGetUseOpacity"):
            api.lib.SUMaterialGetUseOpacity(mat, byref(use))
            if use.value:
                api.lib.SUMaterialGetOpacity(mat, byref(opacity))
        return ("mat", mat.ptr), (col.red, col.green, col.blue), float(opacity.value) if use.value else 1.0

    def face(self, face, matrix, inherited):
        api = self.api
        mat = _Ref()
        own = api.lib.SUFaceGetFrontMaterial(face, byref(mat)) == 0 and mat.ptr
        material = mat if own else inherited
        key, colour, opacity = self.material_info(material)
        front, back = c_long(0), c_long(0)
        api("SUTextureWriterLoadFace", self.writer, face, byref(front), byref(back), ok=(0, 1, 2, 4, 6, 8, 9))
        tex_id = int(front.value)
        helper = _Ref()
        api("SUMeshHelperCreateWithTextureWriter", byref(helper), face, self.writer)
        try:
            nv, nt = c_size_t(0), c_size_t(0)
            api("SUMeshHelperGetNumVertices", helper, byref(nv))
            api("SUMeshHelperGetNumTriangles", helper, byref(nt))
            if not nv.value or not nt.value:
                return
            pts = (SUPoint3D * nv.value)()
            got = c_size_t(0)
            api("SUMeshHelperGetVertices", helper, nv, pts, byref(got))
            idx = (c_size_t * (nt.value * 3))()
            api("SUMeshHelperGetVertexIndices", helper, c_size_t(nt.value * 3), idx, byref(got))
            stq = (SUPoint3D * nv.value)()
            api("SUMeshHelperGetFrontSTQCoords", helper, nv, stq, byref(got))
        finally:
            api("SUMeshHelperRelease", byref(helper))
        v = np.array([(p.x, p.y, p.z, 1.0) for p in pts], float) @ matrix.T
        q = np.array([(s.x, s.y, s.z) for s in stq], float)
        uv = q[:, :2] / np.where(np.abs(q[:, 2:3]) > 1e-12, q[:, 2:3], 1.0)
        tri = np.array(list(idx), np.int64).reshape(-1, 3)
        if np.linalg.det(matrix[:3, :3]) < 0:  # a mirrored copy: keep the faces pointing out
            tri = tri[:, ::-1]
        gkey = key + (("tex", tex_id),) if tex_id else key
        g = self.groups.setdefault(gkey, {"verts": [], "uv": [], "tex": tex_id, "color": colour,
                                          "opacity": opacity, "n": 0})
        g["verts"].append(v[tri.ravel(), :3])
        g["uv"].append(uv[tri.ravel()])
        g["n"] += len(tri)

    def walk(self, entities, matrix, inherited, depth=0):
        api = self.api
        if depth > 64:
            return
        for face in _children(api, entities, "SUEntitiesGetNumFaces", "SUEntitiesGetFaces"):
            if not _hidden(api, face, "SUFaceToDrawingElement"):
                self.face(face, matrix, inherited)
        for grp in _children(api, entities, "SUEntitiesGetNumGroups", "SUEntitiesGetGroups"):
            if _hidden(api, grp, "SUGroupToDrawingElement"):
                continue
            t = SUTransformation()
            api("SUGroupGetTransform", grp, byref(t))
            inner = _Ref()
            api("SUGroupGetEntities", grp, byref(inner))
            mat = _material_of(api, grp, "SUGroupToDrawingElement") or inherited
            self.walk(inner, matrix @ _matrix(t), mat, depth + 1)
        for inst in _children(api, entities, "SUEntitiesGetNumInstances", "SUEntitiesGetInstances"):
            if _hidden(api, inst, "SUComponentInstanceToDrawingElement"):
                continue
            t = SUTransformation()
            api("SUComponentInstanceGetTransform", inst, byref(t))
            definition, inner = _Ref(), _Ref()
            api("SUComponentInstanceGetDefinition", inst, byref(definition))
            api("SUComponentDefinitionGetEntities", definition, byref(inner))
            mat = _material_of(api, inst, "SUComponentInstanceToDrawingElement") or inherited
            self.walk(inner, matrix @ _matrix(t), mat, depth + 1)

    def parts(self):
        from PIL import Image

        from .loaders import MeshPart

        out = []
        for i, (key, g) in enumerate(self.groups.items()):
            v = np.vstack(g["verts"]) * INCH
            faces = np.arange(len(v), dtype=np.int64).reshape(-1, 3)
            uv = image = None
            if g["tex"]:
                file = self.tmp / f"tex{g['tex']}.png"
                try:
                    self.api("SUTextureWriterWriteTexture", self.writer, c_long(g["tex"]), _path_arg(file),
                             c_bool(False))
                    image = np.asarray(Image.open(file).convert("RGBA"))
                    uv = np.vstack(g["uv"])
                except (SketchUpError, OSError):
                    image = None
            out.append(MeshPart(vertices=v, faces=faces, uv=uv, image=image, color=tuple(int(c) for c in g["color"]),
                                name=f"material{i}"))
        return out


def load_skp(path):
    """A SketchUp file as a MeshModel (metres, Z up): with the SketchUp SDK when it is set up (textures come too),
    otherwise with the built-in reader for SketchUp 2021+ files. Raises SketchUpUnavailable for an older file when
    the SDK is not set up. With the "skp_open" feature on, skp_open.load_any reads it instead (SDK last)."""
    from . import skp_native
    from . import features
    if features.enabled("skp_open"):
        from . import skp_open
        return skp_open.load_any(path)

    name = Path(path).name
    native = skp_native.can_read(path)
    if find_dll() is not None:
        try:
            return _load_with_sdk(path)
        except (SketchUpUnavailable, SketchUpError):
            if not native:
                raise
    if not native:
        raise SketchUpUnavailable(f"{name} is from SketchUp 2020 or older. {status()[1]}")
    try:
        return skp_native.load(path)
    except skp_native.SkpFormatError as e:
        raise SketchUpUnavailable(f"The built-in SketchUp reader could not follow {name} ({e}). "
                                  f"{status()[1]}") from e


def _load_with_sdk(path):
    from .loaders import MeshModel, _recentre_offset

    api = _api()
    model = _Ref()
    res = api.lib.SUModelCreateFromFile(byref(model), _path_arg(path))
    if res != 0:
        hint = " (it may be from a newer SketchUp than this SDK: update the SDK)" if res in (11, 12, 13) else ""
        raise SketchUpError(f"SketchUp could not open {Path(path).name} (error {res}){hint}.")
    writer = _Ref()
    try:
        entities = _Ref()
        api("SUModelGetEntities", model, byref(entities))
        api("SUTextureWriterCreate", byref(writer))
        with tempfile.TemporaryDirectory() as tmp:
            col = _Collector(api, writer, Path(tmp))
            col.walk(entities, np.eye(4), None)
            parts = col.parts()
    finally:
        if writer.ptr:
            api.lib.SUTextureWriterRelease(byref(writer))
        api.lib.SUModelRelease(byref(model))
    parts = [p for p in parts if len(p.faces)]
    if not parts:
        raise ValueError(f"No faces found in {Path(path).name}")
    off = _recentre_offset(np.vstack([p.vertices for p in parts]))
    for p in parts:
        p.vertices = p.vertices - off
    return MeshModel(parts=parts, offset=off, source=str(path))


# --------------------------------------------------------------------------- writing
def soft_edges(faces: np.ndarray, normals: np.ndarray, cos_limit: float = 0.9999) -> np.ndarray:
    """(M, 3) bool: edge k of triangle i (from corner k to k+1) lies between two triangles facing the same way, so
    SketchUp should draw it soft (the two look like one face)."""
    faces = np.asarray(faces, np.int64).reshape(-1, 3)
    out = np.zeros(faces.shape, bool)
    owners = {}
    for i, f in enumerate(faces):
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            owners.setdefault((min(a, b), max(a, b)), []).append((i, k))
    for pair in owners.values():
        if len(pair) == 2:
            (i, k), (j, m) = pair
            if float(np.dot(normals[i], normals[j])) >= cos_limit:
                out[i, k] = out[j, m] = True
    return out


def _weld(vertices, faces, tol=1e-6):
    """Shared corners for triangles that touch (so soft edges can be found), duplicates removed."""
    key = np.round(np.asarray(vertices, float) / tol).astype(np.int64)
    _u, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return np.asarray(vertices, float)[first], inverse.reshape(-1)[np.asarray(faces, np.int64)]


def export_skp(objects, path, offset=None):
    """Save SceneObjects (local metres, Z up) as a SketchUp file: one named group per object. With the "skp_open"
    feature on and the SDK not set up, skp_save writes it (SketchUp 2017, through OpenSKP) instead."""
    from . import features
    if features.enabled("skp_open") and not status()[0]:
        from .skp_save import save
        return save(objects, path, offset)
    from PIL import Image

    from .export import _safe, base_rgba

    api = _api()
    model = _Ref()
    api("SUModelCreate", byref(model))
    try:
        entities = _Ref()
        api("SUModelGetEntities", model, byref(entities))
        shift = np.asarray(offset, float) if offset is not None else np.zeros(3)
        with tempfile.TemporaryDirectory() as tmp:
            for i, o in enumerate(objects):
                f = np.asarray(o.faces, np.int64).reshape(-1, 3)
                if not len(f):
                    continue
                textured = o.uv is not None and o.image is not None
                mat = _Ref()
                api("SUMaterialCreate", byref(mat))
                api("SUMaterialSetName", mat, f"{_safe(o.name)}_{i}".encode("utf-8"))
                r, g, b, a = base_rgba(o)
                api("SUMaterialSetColor", mat, byref(SUColor(r, g, b, 255)))
                if float(o.opacity) < 1.0:
                    api("SUMaterialSetUseOpacity", mat, c_bool(True))
                    api("SUMaterialSetOpacity", mat, c_double(float(o.opacity)))
                if textured:
                    file = Path(tmp) / f"tex{i}.png"
                    Image.fromarray(np.ascontiguousarray(np.asarray(o.image, np.uint8))).save(file)
                    tex = _Ref()
                    api("SUTextureCreateFromFile", byref(tex), _path_arg(file), c_double(1.0), c_double(1.0))
                    api("SUMaterialSetTexture", mat, tex)
                api("SUModelAddMaterials", model, c_size_t(1), byref(mat))

                group, inner = _Ref(), _Ref()
                api("SUGroupCreate", byref(group))
                api("SUEntitiesAddGroup", entities, group)
                api("SUGroupSetName", group, str(o.name or f"Surface {i + 1}").encode("utf-8"))
                api("SUGroupGetEntities", group, byref(inner))
                _fill(api, inner, o, f, shift, mat, textured)
        from .skp_save import replacing

        with replacing(path) as part:  # written beside, then swapped in: a failed save keeps the old file
            api("SUModelSaveToFile", model, _path_arg(part))
    finally:
        api.lib.SUModelRelease(byref(model))


def _fill(api, entities, o, faces, shift, mat, textured):
    v = np.asarray(o.vertices, float) + shift
    uv_all = np.asarray(o.uv, float) if textured else None
    if textured:  # each triangle keeps its own corners, so each can carry its own texture coordinates
        tri_v = v[faces].reshape(-1, 3)
        tri_f = np.arange(len(tri_v), dtype=np.int64).reshape(-1, 3)
        verts, idx = _weld(tri_v, tri_f)
        uv_tri = uv_all[faces]
    else:
        verts, idx = _weld(v, faces)
        uv_tri = None
    tri = verts[idx]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 1e-12  # SketchUp refuses faces without area
    normals = normals / np.maximum(lengths, 1e-12)[:, None]
    soft = soft_edges(idx, normals)
    geom = _Ref()
    api("SUGeometryInputCreate", byref(geom))
    try:
        pts = (SUPoint3D * len(verts))(*[SUPoint3D(*(p / INCH)) for p in verts])
        api("SUGeometryInputSetVertices", geom, c_size_t(len(verts)), pts)
        for t in np.flatnonzero(keep):
            loop = _Ref()
            api("SULoopInputCreate", byref(loop))
            for k in range(3):
                api("SULoopInputAddVertexIndex", loop, c_size_t(int(idx[t, k])))
                if soft[t, k]:
                    api("SULoopInputEdgeSetSoft", loop, c_size_t(k), c_bool(True))
                    api("SULoopInputEdgeSetSmooth", loop, c_size_t(k), c_bool(True))
            face_index = c_size_t(0)
            api("SUGeometryInputAddFace", geom, byref(loop), byref(face_index))
            mi = SUMaterialInput()
            mi.material = mat
            if textured:
                mi.num_uv_coords = 3
                for k in range(3):
                    mi.uv_coords[k] = SUPoint2D(float(uv_tri[t, k, 0]), float(uv_tri[t, k, 1]))
                    mi.vertex_indices[k] = int(idx[t, k])
            api("SUGeometryInputFaceSetFrontMaterial", geom, face_index, byref(mi))
            api("SUGeometryInputFaceSetBackMaterial", geom, face_index, byref(mi))
        api("SUEntitiesFill", entities, geom, c_bool(True))
    finally:
        api.lib.SUGeometryInputRelease(byref(geom))
