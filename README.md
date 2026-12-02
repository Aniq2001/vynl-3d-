# Vynl 3D

Desktop app that turns **LAS/LAZ point clouds, `.bin` LiDAR scans and OBJ meshes** into **building outlines**,
builds simple 3D buildings from them, and lets you **put stickers and textures on the 3D buildings**.

## Install and run

```
python -m pip install -r requirements.txt
python -m vynl3d
```

Or double-click **`Vynl 3D.bat`** (you can also drop a data file onto it).
No data yet? Use **File → Generate demo files** to make a demo `.las`, `.bin` and `.obj`.

## Workflow

| Tab | What you do |
|---|---|
| **1 · Data** | Open a file. Choose the up axis for meshes (OBJ/GLB are usually Y-up) and the `.bin` layout if auto-detect guesses wrong. Colour points by RGB, elevation or LAS class. |
| **2 · Outlines** | *Extract outlines*. Select wrong ones (they turn pink) and *Delete selected*, or fix a height. *Build 3D blocks* turns the outlines into solid buildings. |
| **3 · Stickers & Textures** | *Add image…* (PNG with transparency works) or *Add text…*, pick **Place sticker**, then click on a wall or roof. Click a placed sticker (with **Rotate view** on) to select it and change size, rotation or opacity; with **Move sticker** on, drag it along the walls. *Surface material* tiles brick, windows, glass, roof tiles, concrete or your own image over walls/roofs at a real-world size in metres, on **all buildings** or only the **selected buildings** (click a building to select it, Ctrl+click for more). |
| **4 · Export** | Outlines → **GeoJSON** (QGIS/ArcGIS) or **DXF** (CAD). Decorated model → **GLB** or **OBJ+MTL+PNG**. Screenshot. Save/open the project (`.vynl`). |

Mouse: left-drag rotate · wheel/right-drag zoom · middle-drag or Shift+left-drag pan.
Keys: **Ctrl+Z / Ctrl+Y** undo / redo · **R** reset view · **T** top view · **P** points on/off · **O** outlines on/off · **Delete** removes the selected sticker.

## Supported input

* **`.las` / `.laz`**: uses class 6 (building) and class 2 (ground) when the file is classified; otherwise finds ground
  itself and keeps things that stand above it. Trees are removed using multi-return info and a "flat surfaces" test.
* **`.bin`**: raw binary points: float32 X Y Z I (KITTI/Velodyne), float32 X Y Z, float64 X Y Z or X Y Z I.
* **`.obj`, `.ply`, `.stl`, `.glb/.gltf`, `.off`**: meshes (textures kept for display/export). A PLY with only
  vertices is treated as a point cloud. Meshes can be decorated directly; *Build 3D blocks* is optional.
* **`.xyz` / `.pts`**: text point clouds (X Y Z [R G B]).

Large projected coordinates (UTM etc.) are moved near 0,0 for display. Outline exports always use the original
coordinates; 3D exports do when *Use real-world coordinates* is ticked.

## Settings that matter most

* **Min height above ground**: lower it for small sheds; raise it to ignore cars/fences.
* **Max building size**: the ground filter window. Raise it for halls larger than 60 m, or their roofs are taken as ground.
* **Simplify / Square up corners**: how hard outlines are straightened and set to right angles.
* Mesh **Footprint** includes roof overhangs; **Section** cuts through the walls at the given height.

## Limits

* 3D blocks are flat-roofed (LOD1) at the median roof height.
* Potree `.bin` tiles and other formats that store extra header data aren't supported. Convert them to LAS/LAZ first.
* GeoJSON/DXF don't record the coordinate system. Set the CRS in your GIS when you open them.
* Very large areas at 0.5 m cells use a lot of memory. Tiles of a few km² are fine, or raise *Cell size*.

## Development

```
python -m pytest -p no:anyio        # 63 tests for loaders, outlines, stickers, export, project, undo
python -m vynl3d --selftest out.png   # drives the real window with real mouse clicks/drags and saves screenshots
```

Code: `vynl3d/loaders.py` (file reading) · `outlines.py` (footprints, regularisation, extrusion) ·
`texturing.py` (decals, tiling, presets, text) · `export.py` · `project.py` (job state, save/open) · `gui.py`.
