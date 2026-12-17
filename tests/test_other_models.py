"""FBX, 3DS and USD files: hand-written ones, our own exports read back, damaged and hostile ones."""
import io
import struct
import time
import zipfile

import numpy as np
import pytest
from PIL import Image
from shapely import box

from postterra_sketchmapper import fbx_export as fx
from postterra_sketchmapper import other_models as om
from postterra_sketchmapper import usd_export as ux
from postterra_sketchmapper.csg import mesh_volume
from postterra_sketchmapper.loaders import load_mesh
from postterra_sketchmapper.project import Project

I32 = fx.I32


def png(colour=(255, 0, 0), size=(4, 4)) -> bytes:
    """A picture with *colour* on its top half and blue below."""
    a = np.zeros((size[1], size[0], 3), np.uint8)
    a[:size[1] // 2], a[size[1] // 2:] = colour, (0, 0, 255)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


def bounds(m):
    V = np.vstack([p.vertices for p in m.parts]) + m.offset
    return np.round(V.min(axis=0), 4).tolist(), np.round(V.max(axis=0), 4).tolist()


def volume(m):
    return sum(mesh_volume(p.vertices, p.faces) for p in m.parts)


CUBE = np.array([(x, y, z) for z in (0, 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], float)
QUADS = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


# =========================================================================== FBX
def fbx_bytes(recs, version=7400) -> bytes:
    out = io.BytesIO()
    out.write(fx._HEAD + struct.pack("<I", version))
    for r in recs:
        r.write(out)
    out.write(b"\0" * 13)
    return out.getvalue()


def cube_scene(models, unit=1.0, up=1, material=None, extra=(), links=(), uv=False):
    """Records of a file with one cube mesh (number 10) and *models*: (number, parent, property rows, has the mesh)."""
    g = fx.Rec("GlobalSettings")
    front = {1: 2, 2: 1}[up]
    fx._properties(g, [("UpAxis", "int", "Integer", "", I32(up)), ("UpAxisSign", "int", "Integer", "", I32(1)),
                       ("FrontAxis", "int", "Integer", "", I32(front)),
                       ("FrontAxisSign", "int", "Integer", "", I32(1 if up == 1 else -1)),
                       ("CoordAxis", "int", "Integer", "", I32(0)), ("CoordAxisSign", "int", "Integer", "", I32(1)),
                       ("UnitScaleFactor", "double", "Number", "", float(unit))])
    geo = fx.Rec("Geometry", 10, b"Cube\0\1Geometry", "Mesh")
    geo.add("Vertices", CUBE.ravel())
    geo.add("PolygonVertexIndex", np.array([c if k < 3 else ~c for q in QUADS for k, c in enumerate(q)], np.int32))
    if uv:
        e = geo.add("LayerElementUV", I32(0))
        e.add("MappingInformationType", "ByPolygonVertex")
        e.add("ReferenceInformationType", "IndexToDirect")
        e.add("UV", np.array([0, 0, 1, 0, 1, 1, 0, 1.0]))
        e.add("UVIndex", np.tile(np.arange(4), 6).astype(np.int32))
    objects, cons = [geo], []
    for i, parent, rows, mesh in models:
        m = fx.Rec("Model", i, f"M{i}".encode() + b"\0\1Model", "Mesh" if mesh else "Null")
        fx._properties(m, rows)
        objects.append(m)
        cons.append(fx.Rec("C", "OO", i, parent))
        if mesh:
            cons.append(fx.Rec("C", "OO", 10, i))
            if material:
                cons.append(fx.Rec("C", "OO", 20, i))
    if material:
        m = fx.Rec("Material", 20, b"Red\0\1Material", "")
        fx._properties(m, [("DiffuseColor", "Color", "", "A", *material)])
        objects.append(m)
    return [g, fx.Rec("Objects", kids=[*objects, *extra]), fx.Rec("Connections", kids=[*cons, *links])]


def vec(name, *v):
    return (name, name if name.startswith("Lcl") else "Vector3D", "" if name.startswith("Lcl") else "Vector", "A",
            *map(float, v))


def test_fbx_own_export_comes_back(tmp_path):
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 5.0)
    prj.add_building(box(20, 0, 24, 6), 3.0)
    n = fx.export_fbx(prj, tmp_path / "a.fbx")
    m = load_mesh(tmp_path / "a.fbx")
    assert n == 2 and m.note == ""
    lo, hi = prj.scene_bounds()
    assert np.allclose(bounds(m), (lo, hi), atol=1e-4)
    assert volume(m) == pytest.approx(10 * 6 * 5 + 4 * 6 * 3, rel=1e-5)


@pytest.mark.parametrize("version", [7400, 7500])
def test_fbx_units_axes_parents_turns_and_pivots(tmp_path, version, monkeypatch):
    # centimetres, Y up: a parent 500 cm up, turned 90 degrees round Y; the cube made 100 times bigger round a pivot
    recs = cube_scene([(1, 0, [vec("Lcl Translation", 0, 500, 0), vec("Lcl Rotation", 0, 90, 0)], False),
                       (2, 1, [vec("Lcl Scaling", 100, 100, 100), vec("ScalingPivot", 1, 0, 0),
                               vec("GeometricTranslation", 0, 1, 0)], True)], material=(1, 0.5, 0))
    if version == 7500:  # the same records with 64-bit heads
        def write(self, out):
            start = out.tell()
            out.write(b"\0" * 24 + bytes([len(self.name)]) + self.name + b"".join(self.props))
            for k in self.kids:
                k.write(out)
            if self.kids or not self.props:
                out.write(b"\0" * 25)
            end = out.tell()
            out.seek(start)
            out.write(struct.pack("<QQQ", end, len(self.props), sum(map(len, self.props))))
            out.seek(end)
        monkeypatch.setattr(fx.Rec, "write", write)
    p = tmp_path / "c.fbx"
    p.write_bytes(fbx_bytes(recs, version))
    m = load_mesh(p)
    # in the file: x from -99 to 1 (size 100 round x = 1), y 100..200, z 0..100; turned: x' = z, z' = -x; then up
    assert bounds(m) == ([0, -0.99, 6.0], [1, 0.01, 7.0])
    assert volume(m) == pytest.approx(1.0) and m.parts[0].color == (255, 128, 0)


def test_fbx_mirrored_things_still_face_out_and_hidden_ones_stay_out(tmp_path):
    p = tmp_path / "m.fbx"
    p.write_bytes(fbx_bytes(cube_scene([(1, 0, [vec("Lcl Scaling", -1, 1, 1)], True),
                                        (2, 0, [("Visibility", "Visibility", "", "A", 0.0)], True)], 100.0, 2)))
    m = load_mesh(p)
    assert volume(m) == pytest.approx(1.0) and bounds(m) == ([-1, 0, 0], [0, 1, 1])
    assert m.note == "Left out: 1 hidden thing"


def test_fbx_pictures_inside_and_beside_the_file(tmp_path):
    def texture(content, name):
        v = fx.Rec("Video", 31, b"v\0\1Video", "Clip")
        if content:
            v.add("Content", fx.Raw(content))
        v.add("RelativeFilename", name)
        t = fx.Rec("Texture", 30, b"t\0\1Texture", "")
        return [v, t], [fx.Rec("C", "OO", 31, 30), fx.Rec("C", "OP", 30, 20, "DiffuseColor")]

    def read(content, name):
        extra, links = texture(content, name)
        p = tmp_path / "t.fbx"
        p.write_bytes(fbx_bytes(cube_scene([(1, 0, [], True)], 100.0, 2, (1, 1, 1), extra, links, uv=True)))
        return load_mesh(p)

    m = read(png(), "x.png")
    part = m.parts[0]
    assert part.image.shape == (4, 4, 3) and part.image[0, 0].tolist() == [255, 0, 0]
    assert part.uv.min() == 0 and part.uv.max() == 1 and volume(m) == pytest.approx(1)
    (tmp_path / "textures").mkdir()
    (tmp_path / "textures" / "wall.png").write_bytes(png((0, 255, 0)))
    assert read(None, "C:\\Users\\someone\\wall.png").parts[0].image[0, 0].tolist() == [0, 255, 0]
    gone = read(None, "nowhere.png")
    assert gone.parts[0].image is None and "1 picture that was not found" in gone.note


def test_a_file_cannot_make_us_open_places_outside_its_folder(tmp_path, monkeypatch):
    from pathlib import Path

    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "s.png").write_bytes(png())
    folder = tmp_path / "in" / "here"
    folder.mkdir(parents=True)
    asked = []
    real = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda self: asked.append(str(self)) or real(self))
    for name in ("../../secret/s.png", str(tmp_path / "secret" / "s.png"), "\\\\server\\share\\s.png", "//server/s.png",
                 "file:///c:/s.png", "..\\..\\secret\\s.png", "s.txt", "", None):
        assert om.picture_beside(folder, name) is None
    assert asked and all(Path(a).resolve().is_relative_to(folder.resolve()) for a in asked)


ASCII = """; FBX 7.3.0 project file
FBXHeaderExtension:  {
	FBXHeaderVersion: 1003
	FBXVersion: 7300
}
GlobalSettings:  {
	Version: 1000
	Properties70:  {
		P: "UpAxis", "int", "Integer", "",2
		P: "FrontAxis", "int", "Integer", "",1
		P: "FrontAxisSign", "int", "Integer", "",-1
		P: "UnitScaleFactor", "double", "Number", "",100
	}
}
Objects:  {
	Geometry: 10, "Geometry::", "Mesh" {
		Vertices: *15 {
			a: 0,0,0,2,0,0,2,2,0,0,2,0,
1,1,3
		}
		PolygonVertexIndex: *16 {
			a: 3,2,1,-1,0,1,-5,1,2,-5,2,3,-5,3,0,-5
		}
		LayerElementMaterial: 0 {
			MappingInformationType: "ByPolygon"
			ReferenceInformationType: "IndexToDirect"
			Materials: *5 {
				a: 1,0,0,0,0
			}
		}
	}
	Model: 1, "Model::Tent", "Mesh" {
		Version: 232
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",5,0,0
		}
		Shading: T
		Culling: "CullingOff"
	}
	Material: 20, "Material::Cloth", "" {
		Properties70:  {
			P: "DiffuseColor", "Color", "", "A",0,1,0
		}
	}
	Material: 21, "Material::Floor", "" {
		Properties70:  {
			P: "DiffuseColor", "Color", "", "A",0,0,1
		}
	}
}
; the links
Connections:  {
	;Model::Tent, Model::RootNode
	C: "OO",1,0
	C: "OO",10,1
	C: "OO",20,1
	C: "OO",21,1
}
"""


def test_fbx_as_text(tmp_path):
    p = tmp_path / "t.fbx"
    p.write_text(ASCII)
    m = load_mesh(p)
    assert bounds(m) == ([5, 0, 0], [7, 2, 3]) and volume(m) == pytest.approx(4)
    assert {q.color: len(q.faces) for q in m.parts} == {(0, 255, 0): 4, (0, 0, 255): 2}
    p.write_text(ASCII.replace("FBXVersion: 7300", "FBXVersion: 6100"))
    with pytest.raises(om.NotReadable, match="old FBX"):
        load_mesh(p)


# =========================================================================== 3DS
def chunk(kind, body=b"", *kids):
    body = body + b"".join(kids)
    return struct.pack("<HI", kind, len(body) + 6) + body


def tds(picture=b"wall.png"):
    mat = chunk(0xAFFF, b"", chunk(0xA000, b"Paint\0"), chunk(0xA020, b"", chunk(0x0011, bytes([10, 200, 30]))))
    tex = chunk(0xAFFF, b"", chunk(0xA000, b"Photo\0"), chunk(0xA020, b"", chunk(0x0010, struct.pack("<3f", 1, 1, 1))),
                chunk(0xA200, b"", chunk(0xA300, picture + b"\0"), chunk(0xA354, struct.pack("<f", 2.0))))
    F = np.array([(q[0], q[1], q[2], 0, q[0], q[2], q[3], 0) for q in QUADS], "<u2").tobytes()
    mesh = chunk(0x4100, b"", chunk(0x4110, struct.pack("<H", 8) + CUBE.astype("<f4").tobytes()),
                 chunk(0x4140, struct.pack("<H", 8) + CUBE[:, :2].astype("<f4").tobytes()),
                 chunk(0x4120, struct.pack("<H", 12) + F,
                       chunk(0x4130, b"Paint\0" + struct.pack("<H4H", 4, 0, 1, 2, 3)),
                       chunk(0x4130, b"Photo\0" + struct.pack("<H4H", 4, 4, 5, 6, 7))))
    return chunk(0x4D4D, b"", chunk(0x0002, struct.pack("<I", 3)),
                 chunk(0x3D3D, b"", mat, tex, chunk(0x4000, b"Box01\0", mesh)))


def test_3ds_with_colours_and_a_picture(tmp_path):
    (tmp_path / "wall.png").write_bytes(png())
    p = tmp_path / "a.3ds"
    p.write_bytes(tds())
    m = load_mesh(p)
    assert volume(m) == pytest.approx(1) and bounds(m) == ([0, 0, 0], [1, 1, 1])
    a, b, c = m.parts
    assert a.color == (10, 200, 30) and len(a.faces) == 4
    assert b.image is not None and b.uv[:, 1].max() == 2 and len(b.faces) == 4
    assert c.color is None and len(c.faces) == 4 and "unit" in m.note
    prj = Project()
    assert np.ptp(prj.import_model(p, unit_scale=0.5).bounds(), axis=0).tolist() == [0.5, 0.5, 0.5]


# =========================================================================== USD
USDA = '''#usda 1.0
(
    "a note"
    defaultPrim = "World"
    metersPerUnit = 0.01
    upAxis = "Y"
    customLayerData = { string by = "me"; dictionary more = { int n = 3 } }
)

# a comment
def Xform "World" (
    kind = "component"
)
{
    float3 xformOp:rotateXYZ = (0, 90, 0)
    double3 xformOp:translate = (0, 100, 0)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]

    def Mesh "Cube" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [3,2,1,0, 4,5,6,7, 0,1,5,4, 1,2,6,5, 2,3,7,6, 3,0,4,7]
        point3f[] points = [(0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 0),
            (0, 0, 100), (100, 0, 100), (100, 100, 100), (0, 100, 100)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
            interpolation = "faceVarying"
        )
        int[] primvars:st:indices = [0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3]
        rel material:binding = </World/Looks/Red>
        def GeomSubset "top"
        {
            uniform token elementType = "face"
            int[] indices = [1]
            rel material:binding = </World/Looks/Photo>
        }
    }
    def "Again" ( prepend references = </World/Cube> )
    {
        double3 xformOp:translate = (0, 0, 300)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Cylinder "Post"
    {
        double height = 200
        double radius = 10
        uniform token axis = "Y"
        color3f[] primvars:displayColor = [(0, 1, 0)]
        matrix4d xformOp:transform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (500, 0, 0, 1) )
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }
    def Sphere "Ghost" { token visibility = "invisible" }
    def PointInstancer "Trees" { rel prototypes = [</World/Cube>] }
    def Scope "Looks"
    {
        def Material "Red"
        {
            token outputs:surface.connect = </World/Looks/Red/S.outputs:surface>
            def Shader "S" { uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (1, 0, 0)
                token outputs:surface }
        }
        def Material "Photo"
        {
            token outputs:surface.connect = </World/Looks/Photo/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </World/Looks/Photo/T.outputs:rgb>
            }
            def Shader "T"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/wall.png@
            }
        }
    }
}
'''


def test_usda_units_axes_materials_subsets_and_references(tmp_path):
    (tmp_path / "textures").mkdir()
    (tmp_path / "textures" / "wall.png").write_bytes(png())
    p = tmp_path / "a.usda"
    p.write_text(USDA)
    m = load_mesh(p)
    red, photo, green = (next(q for q in m.parts if w(q)) for w in (
        lambda q: q.color == (255, 0, 0), lambda q: q.image is not None, lambda q: q.color == (0, 255, 0)))
    assert len(red.faces) == 20 and len(photo.faces) == 4 and len(photo.uv) == 8
    cubes = np.vstack([red.vertices, photo.vertices])
    # turned 90 degrees round "up", 1 m up: x' = z, z' = -x; the other one 3 m along the old z
    assert np.allclose(cubes.min(axis=0), (0, 0, 1)) and np.allclose(cubes.max(axis=0), (4, 1, 2))
    assert np.allclose(np.ptp(green.vertices, axis=0), (0.2, 0.2, 2), atol=0.01)
    assert volume(m) == pytest.approx(2 + 2 * 12 * np.sin(np.pi / 12) * 0.01)
    assert "1 hidden thing" in m.note and "1 instancer" in m.note


def test_usdz_export_is_laid_out_as_the_format_asks_and_comes_back(tmp_path):
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 5.0)
    (tmp_path / "wall.png").write_bytes(png())
    (tmp_path / "a.3ds").write_bytes(tds())
    mo = prj.import_model(tmp_path / "a.3ds", position=(20, 0, 0))
    prj.models[0].name = 'Say "hi" / 2'
    assert ux.export_usdz(prj, tmp_path / "d.usdz") == 2
    raw = (tmp_path / "d.usdz").read_bytes()
    with zipfile.ZipFile(tmp_path / "d.usdz") as z:
        assert z.testzip() is None and z.namelist() == ["design.usda", "textures/picture_1.png"]
        for i in z.infolist():
            n, e = struct.unpack_from("<HH", raw, i.header_offset + 26)
            assert i.compress_type == 0 and (i.header_offset + 30 + n + e) % 64 == 0
    m = load_mesh(tmp_path / "d.usdz")
    assert np.allclose(bounds(m), prj.scene_bounds(), atol=1e-3) and m.note == ""
    assert volume(m) == pytest.approx(301, rel=1e-4)
    assert sum(p.image is not None for p in m.parts) == 1 and (10, 200, 30) in [p.color for p in m.parts]
    ux.export_usda(prj, tmp_path / "d.usda")
    assert volume(load_mesh(tmp_path / "d.usda")) == pytest.approx(301, rel=1e-4)
    with pytest.raises(ValueError, match="nothing to export"):
        ux.export_usdz(Project(), tmp_path / "e.usdz")
    assert mo.id


def test_binary_usd_is_refused_plainly(tmp_path):
    prj = Project()
    for name, data in (("a.usdc", b"PXR-USDC" + b"\0" * 80), ("b.usd", b"PXR-USDC" + b"\0" * 80),
                       ("c.usdz", ux.package({"scene.usdc": b"PXR-USDC" + b"\0" * 80}))):
        (tmp_path / name).write_bytes(data)
        with pytest.raises(ValueError, match="binary USD"):
            prj.import_model(tmp_path / name)
    (tmp_path / "t.usd").write_text(USDA)
    assert prj.import_model(tmp_path / "t.usd").triangles > 24


# =========================================================================== damage
def test_damaged_files_are_refused_and_never_hang(tmp_path):
    good = {".fbx": fbx_bytes(cube_scene([(1, 0, [vec("Lcl Scaling", 2, 1, 1)], True)], material=(1, 0, 0), uv=True)),
            ".3ds": tds(), ".usda": USDA.encode()}
    rng = np.random.default_rng(3)
    start = time.monotonic()
    for ext, data in [*good.items(), (".fbx", ASCII.encode())]:
        p = tmp_path / f"x{ext}"
        for k in range(150):
            b = bytearray(data)
            for _ in range(int(rng.integers(1, 10))):
                b[int(rng.integers(0, len(b)))] = int(rng.integers(0, 256))
            p.write_bytes(bytes(b[:int(rng.integers(5, len(b)))]) if k % 3 == 0 else bytes(b))
            try:
                load_mesh(p)
            except om.NotReadable:
                pass
        for junk in (b"", b"x", b"#usda 1.0\n" + b"def Xform \"a\" {\n" * 3000, b"#usda 1.0\n(" + b"[" * 100000,
                     b"Kaydara FBX Binary  \0\x1a\0"):
            p.write_bytes(junk)
            with pytest.raises(om.NotReadable):
                load_mesh(p)
    assert time.monotonic() - start < 60


def test_a_zip_bomb_array_and_parents_in_a_ring(tmp_path):
    import zlib

    recs = cube_scene([(1, 2, [], True), (2, 1, [], False)])
    p = tmp_path / "r.fbx"
    p.write_bytes(fbx_bytes(recs))
    assert volume(load_mesh(p)) == pytest.approx(1e-6)
    bomb = fx.Rec("Vertices")
    packed = zlib.compress(b"\0" * 50_000_000)
    bomb.props = [b"d" + struct.pack("<III", 0xFFFFFFFF, 1, len(packed)) + packed]
    p.write_bytes(fbx_bytes([bomb]))
    with pytest.raises(om.NotReadable, match="too big"):
        load_mesh(p)


# =========================================================================== in the window
def test_the_window_takes_them_and_exports_usdz(qapp, tmp_path):
    from postterra_sketchmapper import gui

    win = gui.MainWindow()
    win.synchronous = True
    win._may_close = lambda *a: True
    try:
        for ext in ("*.fbx", "*.3ds", "*.usdz", "*.usda"):
            assert ext in gui.OPEN_FILTER
        (tmp_path / "a.usda").write_text(USDA)
        win.open_data(str(tmp_path / "a.usda"))
        assert len(win.project.models) == 1 and "hidden" in win.statusBar().currentMessage()
        win.run_command("usdz " + str(tmp_path / "out.usdz")) if hasattr(win, "run_command") else \
            win.mt_export_usdz(str(tmp_path / "out.usdz"))
        assert (tmp_path / "out.usdz").stat().st_size > 500
        assert any("USDZ" in a.text() for a in win._morefiles_menu.actions())
    finally:
        win.close()
