"""Makes arcgis_textured_gdb.zip (the textured MultiPatch test_gdb_import reads): a 10 m box in UTM 49N written as an
OBJ with known pictures, then turned into a File Geodatabase by ArcGIS Pro's own Import 3D Files.

Run it with ArcGIS Pro's Python (3D Analyst licence):
    "C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe" make_arcgis_textured_gdb.py

The box's roof wears quad.jpg (red top left, green top right, blue bottom left, yellow bottom right), its south wall
stripes.jpg (8-pixel bands, brown first from the top), its other faces the plain colour Kd 0.8 0.2 0.2, and a plate
beside it quad.jpg tiled 3 x 3. The OBJ's texture coordinates: roof (x / 10, y / 10), south wall (x / 10, z / 10),
plate ((x - 20) / 2, y / 2), metres from the box's corner (427927, 171946, 10)."""
import os
import shutil
import tempfile
import zipfile

from PIL import Image

X0, Y0, Z0 = 427927.0, 171946.0, 10.0
HERE = os.path.dirname(os.path.abspath(__file__))


def write_obj(folder):
    quad = Image.new("RGB", (64, 64))
    for c, at in (((220, 20, 20), (0, 0)), ((20, 200, 40), (32, 0)), ((20, 20, 220), (0, 32)),
                  ((230, 210, 20), (32, 32))):
        quad.paste(Image.new("RGB", (32, 32), c), at)
    quad.save(os.path.join(folder, "quad.jpg"), quality=95)
    stripes = Image.new("RGB", (32, 64), (240, 240, 240))
    for y in range(0, 64, 16):
        stripes.paste(Image.new("RGB", (32, 8), (120, 60, 20)), (0, y))
    stripes.save(os.path.join(folder, "stripes.jpg"), quality=95)
    with open(os.path.join(folder, "box.mtl"), "w") as f:
        f.write("newmtl quad\nKd 1 1 1\nmap_Kd quad.jpg\nnewmtl stripes\nKd 1 1 1\nmap_Kd stripes.jpg\n"
                "newmtl paint\nKd 0.8 0.2 0.2\n")
    pts = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (0, 0, 10), (10, 0, 10), (10, 10, 10), (0, 10, 10),
           (20, 0, 0), (26, 0, 0), (26, 6, 0), (20, 6, 0)]
    a, b, c, d, e, f_, g, h, p, q, r, s = range(1, 13)
    lines = ["mtllib box.mtl", "o box"] + [f"v {X0 + x:.3f} {Y0 + y:.3f} {Z0 + z:.3f}" for x, y, z in pts]
    lines += ["vt 0 0", "vt 1 0", "vt 1 1", "vt 0 1", "vt 3 0", "vt 3 3", "vt 0 3"]
    lines += ["usemtl quad", f"f {e}/1 {f_}/2 {g}/3 {h}/4",
              "usemtl stripes", f"f {a}/1 {b}/2 {f_}/3 {e}/4",
              "usemtl paint", f"f {b}/1 {c}/2 {g}/3 {f_}/4", f"f {c}/1 {d}/2 {h}/3 {g}/4", f"f {d}/1 {a}/2 {e}/3 {h}/4",
              f"f {a}/1 {d}/2 {c}/3 {b}/4",
              "usemtl quad", f"f {p}/1 {q}/5 {r}/6 {s}/7"]
    with open(os.path.join(folder, "box.obj"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    import arcpy

    work = tempfile.mkdtemp(prefix="arcgis_textured_")
    write_obj(work)
    arcpy.CheckOutExtension("3D")
    arcpy.management.CreateFileGDB(work, "arcgis_textured.gdb")
    gdb = os.path.join(work, "arcgis_textured.gdb")
    arcpy.ddd.Import3DFiles(os.path.join(work, "box.obj"), os.path.join(gdb, "Box"), "ONE_FILE_ONE_FEATURE",
                            arcpy.SpatialReference(32649), "Z_IS_UP")
    arcpy.management.ClearWorkspaceCache()
    out = os.path.join(HERE, "arcgis_textured_gdb.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for n in sorted(os.listdir(gdb)):
            if not n.endswith(".lock"):
                z.write(os.path.join(gdb, n), f"arcgis_textured.gdb/{n}")
    shutil.rmtree(work, ignore_errors=True)
    print("written", out)


if __name__ == "__main__":
    main()
