"""USDZ files (.usdz), the 3D files phones show in the room ("AR"), written here (no USD package, no Qt).

A zip that is not compressed, with a USD scene in text form and the pictures (PNG), each starting at a place that
divides by 64 as the format asks. One part for each building, placed model, room wall and sticker, under its own
name; metres, Y up (what the phones expect)."""
from __future__ import annotations

import io
import re
import struct
import zipfile
from pathlib import Path

import numpy as np

from . import export_nodes as en
from .loaders import z_up_to_y_up

ALIGN = 64


def _rows(a, digits: int) -> str:
    """(n, k) numbers as "(1, 2, 3), (4, 5, 6)"."""
    a = np.round(np.asarray(a, float), digits) + 0.0
    return ", ".join("(" + ", ".join(f"{x:.{digits}f}".rstrip("0").rstrip(".") for x in r) + ")" for r in a.tolist())


def _identifier(name: str, taken: set) -> str:
    """A name USD allows (letters, digits, _), used once."""
    stem = re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_") or "Thing"
    stem = "_" + stem if stem[0].isdigit() else stem
    out, n = stem, 2
    while out in taken:
        out, n = f"{stem}_{n}", n + 1
    taken.add(out)
    return out


def _quoted(s: str) -> str:
    clean = "".join(c if ord(c) >= 32 else " " for c in str(s))
    return '"' + clean.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _material(name: str, colour, opacity: float, picture: str | None, clear: bool) -> list:
    at = f"/Design/Looks/{name}"
    rgb = ", ".join(f"{c / 255:.4f}" for c in colour)
    out = [f'        def Material "{name}"', "        {", f"            token outputs:surface.connect = <{at}/Surface.outputs:surface>",
           '            def Shader "Surface"', "            {", '                uniform token info:id = "UsdPreviewSurface"']
    if picture:
        out.append(f"                color3f inputs:diffuseColor.connect = <{at}/Picture.outputs:rgb>")
    else:
        out.append(f"                color3f inputs:diffuseColor = ({rgb})")
    if picture and clear:
        out += [f"                float inputs:opacity.connect = <{at}/Picture.outputs:a>",
                "                float inputs:opacityThreshold = 0.1"]
    else:
        out.append(f"                float inputs:opacity = {opacity:.3f}")
    out += ["                float inputs:roughness = 0.85", "                float inputs:metallic = 0",
            "                token outputs:surface", "            }"]
    if picture:
        out += ['            def Shader "Place"', "            {",
                '                uniform token info:id = "UsdPrimvarReader_float2"',
                '                string inputs:varname = "st"', "                float2 outputs:result", "            }",
                '            def Shader "Picture"', "            {",
                '                uniform token info:id = "UsdUVTexture"', f"                asset inputs:file = @{picture}@",
                f"                float2 inputs:st.connect = <{at}/Place.outputs:result>",
                '                token inputs:wrapS = "repeat"', '                token inputs:wrapT = "repeat"',
                '                token inputs:sourceColorSpace = "sRGB"', "                float3 outputs:rgb",
                "                float outputs:a", "            }"]
    return out + ["        }"]


def scene_text(project) -> tuple:
    """(the .usda text, {file name: picture bytes}, how many things)."""
    from PIL import Image

    nodes = en.scene_nodes(project)
    if not nodes:
        raise ValueError("There is nothing to export yet: draw a building or place a model first.")
    looks, pictures, files, names, keep = {}, {}, {}, set(), []
    taken, body, mats, done = {"Looks"}, [], [], 0
    for node in nodes:
        pieces = [p for p in node.pieces if len(p.faces)]
        if not pieces:
            continue
        done += 1
        body += [f'    def Xform "{_identifier(node.name, taken)}" (', f"        customData = {{ string name = {_quoted(node.name)} }}",
                 "    )", "    {"]
        inside: set = set()
        for p in pieces:
            colour = tuple(int(c) for c in p.color)
            key = (id(p.image) if p.image is not None else None, colour if p.image is None else None, round(p.opacity, 3))
            if key not in looks:
                file = None
                if p.image is not None:
                    keep.append(p.image)  # so that its id stays its own
                    file = pictures.get(id(p.image))
                    if file is None:
                        file = pictures[id(p.image)] = f"textures/picture_{len(pictures) + 1}.png"
                        buf = io.BytesIO()
                        Image.fromarray(p.image).save(buf, format="PNG")
                        files[file] = buf.getvalue()
                looks[key] = _identifier(p.name or "Look", names)
                mats += _material(looks[key], colour, p.opacity, file, en.see_through(p.image))
            V, uv = z_up_to_y_up(np.asarray(p.vertices, float)), p.uv
            lo, hi = V.min(axis=0), V.max(axis=0)
            N = z_up_to_y_up(en.corner_normals(np.asarray(p.vertices, float), p.faces).reshape(-1, 3))
            body += [f'        def Mesh "{_identifier(p.name or "Part", inside)}" (',
                     '            prepend apiSchemas = ["MaterialBindingAPI"]', "        )", "        {",
                     "            uniform bool doubleSided = 1", f"            float3[] extent = [{_rows([lo, hi], 4)}]",
                     f"            int[] faceVertexCounts = [{', '.join(['3'] * len(p.faces))}]",
                     f"            int[] faceVertexIndices = [{', '.join(map(str, np.asarray(p.faces).ravel().tolist()))}]",
                     f"            rel material:binding = </Design/Looks/{looks[key]}>",
                     f"            normal3f[] normals = [{_rows(N, 4)}] (", '                interpolation = "faceVarying"',
                     "            )", f"            point3f[] points = [{_rows(V, 5)}]"]
            if uv is not None:
                body += [f"            texCoord2f[] primvars:st = [{_rows(uv, 6)}] (",
                         '                interpolation = "vertex"', "            )"]
            body += ['            uniform token subdivisionScheme = "none"', "        }"]
        body.append("    }")
    if not done:
        raise ValueError("Nothing in the design has a shape that can be exported.")
    head = ["#usda 1.0", "(", '    defaultPrim = "Design"', "    metersPerUnit = 1", '    upAxis = "Y"', ")", "",
            'def Xform "Design" (', '    kind = "component"', ")", "{", '    def Scope "Looks"', "    {"]
    return "\n".join(head + mats + ["    }"] + body + ["}", ""]), files, done


def package(files: dict) -> bytes:
    """The files in a zip without compression, each one's content starting at a multiple of 64 bytes."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for name, data in files.items():
            info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            start = out.tell() + 30 + len(name.encode("utf-8"))
            pad = -start % ALIGN
            if pad:
                pad += ALIGN if pad < 4 else 0
                info.extra = struct.pack("<HH", 0x1986, pad - 4) + b"\0" * (pad - 4)
            z.writestr(info, data)
    return out.getvalue()


def export_usdz(project, path) -> int:
    """Write the design as a USDZ file. Returns how many things are in it."""
    text, pictures, done = scene_text(project)
    en.write_whole(Path(path), package({"design.usda": text.encode("utf-8"), **pictures}))
    return done


def export_usda(project, path) -> int:
    """Write the design as a USD scene in text form, with a "textures" folder beside it."""
    path = Path(path)
    text, pictures, done = scene_text(project)
    folder = path.stem + "_textures"
    if pictures:
        (path.parent / folder).mkdir(exist_ok=True)
        for name, data in pictures.items():
            en.write_whole(path.parent / folder / Path(name).name, data)
        text = text.replace("@textures/", f"@./{folder}/")
    en.write_whole(path, text.encode("utf-8"))
    return done
