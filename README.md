# Vynl 3D

Desktop app that turns **LAS/LAZ point clouds, `.bin` LiDAR scans and OBJ meshes** into **building outlines**,
builds simple 3D buildings from them, lets you **model buildings** with push/pull style tools, and **put stickers
and textures on the 3D buildings**.
Outlines already drawn and saved in **CloudCompare / Cloud Mapper (`.bin`)** open straight as 3D blocks, ready for stickers.

## Install and run

```
python -m pip install -r requirements.txt
python -m vynl3d
```

Or double-click **`Vynl 3D.bat`** (you can also drop a data file onto it).

### Launcher page

Double-click **`Vynl 3D Launcher.bat`** (or run `python -m vynl3d.launcher`). Your web browser opens a page where you can:

* **Start Vynl 3D**, or **Open a file…** (the app opens straight into its Open dialog);
* reopen a **recent file**, or try the **demo data** (LiDAR `.las`, raw `.bin` scan, `.obj` model; made on first use);
* run the **checks**: setup (are all parts installed, with an *Install missing parts* button), the window self-test
  (with its screenshot) and the unit tests. Handy on a tester's PC;
* open the **tester checklist** (`docs/prototype-test.html`) and see the **GitHub sync** state.

If Vynl 3D crashes on start, the page shows the error so it can be copied and sent.
A web page can't start programs by itself, so a small helper (`vynl3d/launcher.py`) does it for the page. The helper
listens on 127.0.0.1 only, so other computers can't reach it. It only accepts requests from its own page that carry
the page's secret token, and only does the fixed jobs listed above. It stops when you close the page, or with
**Close launcher**.

No data yet? Use **File → Generate demo files** to make a demo `.las`, `.bin`, `.obj` and a CloudCompare outline
file `demo_outlines.bin`, or **File → New empty scene** to draw buildings from scratch.
Both Open buttons accept every format, projects (`.vynl`) included.

## Workflow

| Tab | What you do |
|---|---|
| **1 · Data** | Open a file. Choose the up axis for meshes (OBJ/GLB are usually Y-up) and the `.bin` layout if auto-detect guesses wrong. Colour points by RGB, elevation or LAS class. |
| **2 · Outlines** | *Extract outlines*. Select wrong ones (they turn pink) and *Delete selected*, or fix a height. *Build 3D blocks* turns the outlines into solid buildings. |
| **3 · Stickers** | *Add image…* (PNG with transparency works) or *Add text…*, pick **Place sticker**, then click on a wall or roof. With **Select** on, click a placed sticker to select it and change size, rotation or opacity; with **Move sticker** on, drag it along the walls. *Surface material* tiles brick, windows, glass, roof tiles, concrete or your own image over walls/roofs at a real-world size in metres, on **all buildings** or only the **selected buildings**. |
| **4 · Export** | Outlines → **GeoJSON** (QGIS/ArcGIS) or **DXF** (CAD). Decorated model → **GLB** or **OBJ+MTL+PNG**. Screenshot. Save/open the project (`.vynl`). |
| **5 · Sun** | Date, time and latitude: the scene is lit from the sun's position and the buildings cast shadows on the ground. |

## Modelling toolbar

| Tool | Key | Use |
|---|---|---|
| **Select** | Esc | Click a building (Ctrl+click adds more) or a sticker. Selected buildings show their wall lengths and height. Esc also cancels a drawing. |
| **Rectangle** | R | Click two corners on the ground: a new building of the *New height*. |
| **Polygon** | L | Click the corners; click the first corner again (or press Enter) to finish. |
| **Push/Pull** | U | Drag a roof up/down to change the height, or a wall out/in to grow or shrink the building. |
| **Move** | M | Drag a building (all selected buildings move together). Its stickers come along. |
| **Rotate** | Q | Drag around a building to turn it. |
| **Measure** | T | Click two points for the distance (View → Clear measurements). |
| **Paint** | B | Click a wall or roof: that building gets the material chosen under *Surface material*. |

**Snap** rounds drawn corners and drag distances to the grid, catches existing corners, and turns in 15° steps.
The toolbar starts with **Undo**, **Redo** and **Delete** (removes the selected buildings, with their stickers, or the
selected sticker); they are greyed out when there is nothing to do. Every tool can be undone (also **Ctrl+Z**). A drag tool only takes the mouse when you press on a building;
dragging anywhere else still orbits the view.

Mouse: left-drag orbit · wheel/right-drag zoom · middle-drag or Shift+left-drag pan.
Keys: **Ctrl+Z / Ctrl+Y** undo / redo · **Delete** removes the selection · **Home** reset view · **V** top view ·
**P** points on/off · **O** outlines on/off.

## Scene tree and split view

* **Scene tree** (left panel): every building with its wall/roof material and its stickers. Click to select,
  untick to hide (hidden buildings are still exported), double-click (or F2) to rename, right-click for
  *Zoom to*, *Hide/Show*, *Delete*.
* **Split view** (View → Split view, **Ctrl+1 / 2 / 3**): one, two or three views side by side, each with its own
  camera. Above each view: choose **3D / Top / Front / Back / Left / Right**, move it with **◀ ▶**, or **Fit** it.
  All tools work in every view, e.g. draw rectangles in the Top view.
* **Panels left or right**: drag a panel by its title, or use View → Panels (*on the left / on the right*,
  *Swap left and right*, show/hide).

## Supported input

* **`.las` / `.laz`**: uses class 6 (building) and class 2 (ground) when the file is classified; otherwise finds ground
  itself and keeps things that stand above it. Trees are removed using multi-return info and a "flat surfaces" test.
* **`.bin` from CloudCompare / Cloud Mapper** (recognised automatically):
  * **Saved building outlines** open as 3D blocks you can sticker right away, and the lines are drawn as saved.
    * Cloud Mapper outlines use their Base Z / Eave Z metadata, cut out courtyards and stack towers on the roof.
    * PostTerra outlines use the ground outline and the roof edge, and add the upper roof parts and columns.
    * Any other closed, level polylines become footprints, with heights taken from the saved scan if there is one.
  * A scan or GLB mesh saved in the same file is shown too. A textured mesh can take stickers directly; use
    *Build 3D blocks* to sticker the outlines instead.
  * Files with only a mesh or only points open like any other mesh or point cloud.
* **`.bin`** (other): raw binary points: float32 X Y Z I (KITTI/Velodyne), float32 X Y Z, float64 X Y Z or X Y Z I.
* **`.obj`, `.ply`, `.stl`, `.glb/.gltf`, `.off`**: meshes (textures kept for display/export). A PLY with only
  vertices is treated as a point cloud. Meshes can be decorated directly; *Build 3D blocks* is optional.
* **`.xyz` / `.pts`**: text point clouds (X Y Z [R G B]).

Large projected coordinates (UTM etc.) are moved near 0,0 for display. Outline exports always use the original
coordinates; 3D exports do when *Use real-world coordinates* is ticked. Buildings drawn on top of a scan stand on
the scanned ground.

## Settings that matter most

* **Min height above ground**: lower it for small sheds; raise it to ignore cars/fences.
* **Max building size**: the ground filter window. Raise it for halls larger than 60 m, or their roofs are taken as ground.
* **Simplify / Square up corners**: how hard outlines are straightened and set to right angles.
* Mesh **Footprint** includes roof overhangs; **Section** cuts through the walls at the given height.

## Limits

* Buildings are flat-roofed blocks (LOD1). Shadows fall on the ground only, not on other buildings.
* The modelling tools work on these blocks; an imported mesh can be decorated but not reshaped.
* Sun times are local solar time (12:00 = sun highest) and north is +Y.
* Potree `.bin` tiles and other formats that store extra header data aren't supported. Convert them to LAS/LAZ first.
* GeoJSON/DXF don't record the coordinate system. Set the CRS in your GIS when you open them.
* Very large areas at 0.5 m cells use a lot of memory. Tiles of a few km² are fine, or raise *Cell size*.

## Development

```
python -m pytest -p no:anyio          # 110 tests: loaders, CloudCompare BIN, outlines, stickers, export, project, undo, modelling, sync
python -m vynl3d --selftest out.png   # drives the real window with real mouse clicks/drags and saves screenshots
```

Code: `vynl3d/loaders.py` (file reading) · `ccbin.py` (CloudCompare BIN reader/writer) · `outlines.py` (footprints,
regularisation, extrusion) · `modeling.py` (push/pull, snapping, picking rays, sun and shadows) ·
`texturing.py` (decals, tiling, presets, text) · `export.py` · `project.py` (job state, undo, modelling operations,
save/open) · `gui.py` · `launcher.py` + `launcher.html` (the launcher page) · `tools/autosync.py` (GitHub auto-sync;
extra GitHub copies: `git config --add autosync.mirror <remote>`).
