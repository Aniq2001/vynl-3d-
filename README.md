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

## The window

```
☰  Vynl 3D  file │ ✓ Open file ─ ✓ Buildings ─ ③ Stickers ─ ④ Export │ ↶ ↷  Design|Present  ☾  Export
tool │ step panel        │ 3D | Plan + 3D | 3 views          Fit  Show ▾ │ Scene
rail │ (changes with     │ ┌ Plan ─────┐┌ 3D ───────────────────────┐ │ Selected sticker /
     │  the step)        │ └───────────┘└────────────── status chip ─┘ │ building / Drawing /
 Sun │ Next: … →         │ wall bar: South wall · 1 sticker │ East wall │ Sun and shadows
```

* **Top bar**: **☰** opens the menus (File, Edit, Tools, View, Help); every shortcut works without opening it. Then
  the steps, **Undo / Redo**, the **Design | Present** switch, the **theme** button and **Export** (jumps to step 4).
* **Left**: the tool rail and the step panel. **Centre**: the views and the wall bar. **Right**: the Scene list and
  the properties of whatever is selected.

## Light and dark

The moon / sun button in the top bar switches between the **light** theme (the default) and the **dark** theme. The
3D background, the plan, the labels in the 3D view and the outline colours follow the theme. Vynl 3D remembers the
choice for the next start.

## Workflow

The steps across the top (**Open file → Buildings → Stickers → Export**) choose what the step panel shows. A step gets
a tick once it has something in it, and you can visit the steps in any order. Each page ends with a hint card that says
what to do next and a **Next: … →** button. Settings you rarely need are folded away under **Advanced ▸**.

| Step | What you do |
|---|---|
| **1 · Open file** | *Open file…* (every format, projects included), *New empty scene*, *Generate demo files*, or one of the **Recent files**. *Advanced ▸*: the up axis for meshes (OBJ/GLB are usually Y-up), the `.bin` layout if auto-detect guesses wrong, and how points are drawn (RGB, elevation or LAS class; point size). |
| **2 · Buildings** | A summary of what was found. Rename the selected building, change its height, hide it or delete it. *Build 3D blocks* turns the outlines into solid buildings. For a scan or a mesh, *Find outlines* extracts the footprints; its settings are under *Advanced: find outlines in a scan ▸*. |
| **3 · Stickers** | The **sticker library** (below): click a sticker, then click a wall or roof to place it. *Surface material ▸* tiles brick, windows, glass, roof tiles, concrete or your own image over walls/roofs at a real-world size in metres, on **all buildings** or only the **selected buildings**. |
| **4 · Export** | Outlines → **GeoJSON** (QGIS/ArcGIS) or **DXF** (CAD). Decorated model → **GLB** or **OBJ+MTL+PNG**. Screenshot. Save/open the project (`.vynl`). |

Opening a scan or a mesh goes to Buildings. Opening an outline file with 3D blocks, or *Build 3D blocks*, goes to
Stickers.

## Tool rail

The rail down the left edge holds the tools (also in ☰ Tools). Hover a tool for its key and what it does.

| Tool | Key | Use |
|---|---|---|
| **Select** | Esc | Click a building (Ctrl+click adds more) or a sticker. Selected buildings show their wall lengths and height; a selected sticker gets handles to resize and turn it. Esc also cancels a drawing. |
| **Rectangle** | R | Click two corners on the ground: a new building of the *New height*. |
| **Polygon** | L | Click the corners; click the first corner again (or press Enter) to finish. |
| **Push/Pull** | U | Drag a roof up/down to change the height, or a wall out/in to grow or shrink the building. |
| **Move** | M | Drag a building (all selected buildings move together). Its stickers come along. |
| **Rotate** | Q | Drag around a building to turn it. |
| **Measure** | T | Click two points for the distance (Show ▾ → *Clear measurements*). |
| **Paint** | B | Click a wall or roof: that building gets the material chosen under *Surface material*. |
| **Place sticker** | K | Click a wall or roof to place the sticker chosen in the library. |
| **Move sticker** | J | Drag a sticker along the walls, or click where the selected sticker should go. |
| **Sun** | | At the bottom of the rail: turns sunlight and shadows on and shows the date, time and latitude in the right panel. The buildings cast shadows on the ground. |

**Snap** and **New height** are in the right panel's *Drawing* section while a drawing or drag tool is on. Snap rounds
drawn corners and drag distances to the grid, catches existing corners, and turns in 15° steps. Every tool can be
undone (**Ctrl+Z**). A drag tool only takes the mouse when you press on a building; dragging anywhere else still orbits
the view.

Mouse: left-drag orbit · wheel/right-drag zoom · middle-drag or Shift+left-drag pan.
Keys: **Ctrl+Z / Ctrl+Y** undo / redo · **Delete** removes the selected buildings (with their stickers) or the selected
sticker · **Enter** finishes a polygon · **Home** reset view · **V** top view · **P** points on/off · **O** outlines
on/off · **Ctrl+1 / 2 / 3** one, two or three views · **F2** rename in the Scene list · **F5** Present mode ·
**Ctrl+N** new empty scene · **Ctrl+O** open · **Ctrl+S** save project · **F1** quick guide.

## Scene and properties (right panel)

* **Scene**: every building with its wall/roof material and its stickers. Click to select, untick to hide (hidden
  buildings are still exported), double-click (or F2) to rename, right-click for *Zoom to*, *Hide/Show*, *Delete*.
* Under it, sections appear for what is selected or switched on:
  * **Selected sticker**: where it is ("Building 1 · South wall"), width and height (*Keep proportions*), rotation,
    opacity, *Delete sticker*;
  * **Selected building**: area, height, walls, ground height, wall and roof materials, *Delete*;
  * **Drawing**: New height and Snap;
  * **Sun and shadows**: date, time and latitude.
* **Panels left or right**: drag a panel by its title, or use ☰ View → Panels (*on the left / on the right*,
  *Swap left and right*, show/hide).

## Views, plan and wall bar

* **View bar** above the views: **3D** (one view), **Plan + 3D** (the plan left, 3D right) or **3 views** (Plan, 3D,
  Front). **Fit** fits every view. **Show ▾** turns scan points, outlines, ground and grid and measurements on or
  off, and clears the measurements.
* Each view has its own camera and a small header: choose **3D / Plan (top) / Front / Back / Left / Right**, move it
  with **◀ ▶**, or **Fit** it.
* The **plan** is a flat drawing seen from above: footprints, the selected buildings in the accent colour, a
  coloured mark on the wall under each sticker, the selected building's wall lengths, a north arrow and a scale bar.
  Click a footprint to select its building, or near a wall to pick that wall (the 3D view turns to it, as with its
  chip). Rectangle, Polygon, Measure, Move and
  Rotate work in the plan; the other tools need the 3D view.
* The **wall bar** under the views lists the selected building's walls by the way they face, with how many stickers
  each has ("South wall · 1 sticker"), then **Roof**. Click one to turn the 3D view towards it.
* The **status chip** in the corner of the 3D view says what the current tool does, or what is selected.

## Sticker library

* Search by name, pick a category (**All, Logos, Text, Signs, Patterns**) and click a thumbnail: the tool switches to
  **Place sticker**, so one click on a wall places it. You can also drag a thumbnail onto the 3D view.
* **Upload image** (PNG with transparency works) adds to the chosen category (Logos when *All* is chosen). **Add text**
  makes a text sticker. Right-click a thumbnail to *Rename*, *Move to category* or *Remove from library*.
* The library is kept between sessions, in `%APPDATA%\Vynl 3D\stickers`. The first start adds a few starter stickers
  (OPEN, SALE, WELCOME, VYNL, an arrow, stripes); remove the ones you don't want.

## Sticker handles

With **Select** on, the selected sticker shows its outline, a handle on each corner and one above it:

* drag a **corner** to resize it on its wall (it keeps its shape when *Keep proportions* is ticked);
* drag the **top handle** to turn it;
* drag the **middle** to move it along the walls.

Each drag is one undo step, and the right panel shows the new size and rotation.

## Present mode

For showing a design to a customer. Turn it on with **Design | Present** in the top bar, ☰ View → *Present to a
customer*, or **F5**.

* The panels, the tool rail, the steps, the wall bar, the outlines and the selection marks go away. One 3D view is
  shown against a sky. Orbit and zoom still work, but clicks don't change anything.
* The **title card** (top left) shows the design's title and today's date. The title starts as the file name;
  double-click it to change it. *Save project* keeps it.
* The bar at the bottom: **Turn around** (a slow orbit), **Before | After** (Before hides the stickers and the
  materials you added, so walls and roofs look plain; an imported mesh keeps its own textures), the **sun** slider
  (time of day, with shadows) and **Save picture** (the 3D view without the overlays).
* The button at the top right goes full screen. **Esc** leaves full screen first, then Present mode; clicking
  **Design** leaves it too. The panels, views, camera and sun come back as they were.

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
python -m pytest -p no:anyio          # 228 tests: loaders, CloudCompare BIN, outlines, stickers, export, project, undo, modelling, sync, walls, plan, library, handles, UI widgets
python -m vynl3d --selftest out.png   # drives the real window with real mouse clicks/drags and saves screenshots
python tools/ui_screens.py out_dir     # light and dark screenshots of every step and of Present mode
```

Code: `vynl3d/loaders.py` (file reading) · `ccbin.py` (CloudCompare BIN reader/writer) · `outlines.py` (footprints,
regularisation, extrusion) · `modeling.py` (push/pull, snapping, picking rays, sun and shadows) ·
`texturing.py` (decals, tiling, presets, text) · `export.py` · `project.py` (job state, undo, modelling operations,
save/open) · `steps.py` (the four steps) · `walls.py` (wall names, which wall a sticker is on) · `plan.py` (what the
plan view draws) · `library.py` (the sticker library on disk) · `handles.py` (sticker handle geometry) · `gui.py` ·
`ui/` (theme, top bar, tool rail, right panel, view bar, wall bar, library panel, Present overlay) · `launcher.py` + `launcher.html` (the launcher page) · `tools/autosync.py` (GitHub auto-sync;
extra GitHub copies: `git config --add autosync.mirror <remote>`).
