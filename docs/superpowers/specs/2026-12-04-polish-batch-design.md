# Polish batch: start-up card, high contrast, sounds, architectural plan, before/after slider, smooth big scenes, map under the design, stickers on a photo

Approved 2026-12-04. The user picked these items from the "make it look better" list: 34, 36, 31 ("high control
theme"), 33, 18, 20, 7 and 11. They chose "OpenStreetMap + photo" for the map. Each item's description below was
given in the conversation before the choice. Anything not in that description is marked *(builder's call)*.

## Why

PostTerra SketchMapper is a desktop modeller for buildings and their vinyl wraps. The goal is to show those designs
to customers. The app already has the liquid glass look and animations, and the user wants it to look and feel
better still:

- a polished start;
- easier reading for people who need it;
- proper drawings;
- a convincing customer presentation, with the before/after slider and stickers on a photo of the real building;
- designs placed on a real map.

## Constraints

- **Stack:** PySide6 + PyVista/VTK, Python 3.13, on Windows. Build on what's there:
  - the theme tokens and QSS in `ui/theme.py`;
  - glass in `ui/glass.py`, motion in `ui/motion.py`;
  - the plan geometry in `plan.py`;
  - Anthony's `geo.GeoFrame`;
  - settings in `ui/store.py`.
- **Tests:** written first. Tests and the self-test never touch real settings (`POSTTERRA_HOME`). The self-test makes
  no network calls.
- **Dependencies:** no new pip packages. Sounds are made by the app itself; there are no downloaded assets.
- **OpenStreetMap tile use** follows the tile usage policy:
  - a User-Agent naming the app;
  - the "© OpenStreetMap contributors" credit shown whenever the map is on screen;
  - tiles cached on disk and re-used;
  - no bulk or ahead-of-time downloading, so only the tiles the design's area needs, capped at 64 per view;
  - tiles are fetched only for a design the user has placed on Earth (it has a Location), and only while the map is
    on. It's on by default and can be switched off.
- **Privacy:** never send personal data. The User-Agent carries only the app's name and version.
- **Anthony's code:** he pushes often, through the auto-sync. Keep each item's changes contained, and commit each
  item separately when the user asks.

## The items

### 34. An animated card at start-up

- A small frameless glass card shows the app icon, the name and a soft shine sweeping across.
- It appears as soon as the app starts, before the heavy 3D libraries load, so `__main__` shows it before importing
  `gui`.
- It fades out as the main window fades in.
- There's no card for `--selftest`. With Animations off it's shown still, with no shine and no fades.
- It follows the saved theme.
- *(builder's call)* It stays up at least 0.6 s, so it doesn't flash.

### 31. High-contrast theme

- A third theme, "contrast", next to "light" and "dark", based on a dark scheme like Windows' High Contrast Black:
  - solid panels with no see-through glass and no backdrop picture;
  - bolder text and 2 px borders;
  - a bright yellow accent and focus outline;
  - a black 3D background.
- It's chosen from View → Theme → Light / Dark / High contrast, and the choice is saved.
- The moon/sun button keeps swapping between light and dark; in contrast it goes to light.
- Every place that branches on the theme name handles "contrast". There are about 15 of them, for example the
  palettes, `view_style`, `retint` and the glass enable flag.

### 33. Sounds (optional)

- **The sounds:** a soft tick when a point snaps (only when the snap target changes), a gentle two-note chime when a
  long job finishes (more than 1 s: import, export, Find outlines, open), and a low soft tone on an error message.
- **How they're made:** short WAVs generated in numpy, written once to the app data folder and played with Qt's
  `QSoundEffect`.
- **Setting:** off by default, with a checkable "Sounds" item in the View menu, saved in settings.
- *(builder's call)* Volume is quiet, about 35%. Sounds play at most once every 80 ms.

### 7. Architectural plan look

The Plan view already draws footprints, sticker bars, wall lengths, a north arrow and a scale bar. Add:

- **Hatching:** 45° lines inside each footprint, plus a heavier outline (holes stay clear).
- **Dimension lines:** the selected building's wall lengths get dimension lines with tick marks, offset from the
  wall, instead of loose labels.
- **Scale bar:** an alternating black-and-white striped bar with 0 and end labels.
- **North arrow:** a proper half-filled arrow.
- **Setting:** an "Architectural plan" switch in the Show menu, on by default. Off gives today's look.
- *(builder's call)* The hatch spacing follows the zoom, about 12 px on screen, rebuilt with the plan.

### 18. Before/after slider in Present

- In Present, the Before | After toggle gains "Compare". A vertical glass handle appears across the 3D view.
  - Left of the line shows the plain buildings without stickers, as Before does today.
  - Right of the line shows them wrapped.
  - Dragging moves the line, and the turntable keeps working while comparing.
- **How the split works** *(builder's call)*: a second VTK renderer on a higher layer covers the left part of the
  view (viewport 0..s).
  - Its camera copies the main camera every frame, with `SetWindowCenter` shifted so its picture lines up exactly
    with the full view.
  - It holds the ground, the models and plain copies of the buildings, and no sticker actors.
  - The main renderer is unchanged, so picking, the chip and the glass keep working.
- Leaving Present or choosing Before/After removes the split.

### 36. Smooth on huge scenes

- **Measure first:** frame time while orbiting, on a synthetic big scene with 3 M scan points and models totalling
  about 2 M triangles.
- **While the camera moves** (interactor StartInteraction to EndInteraction, which covers mouse orbit, pan and wheel
  zoom), big actors swap to light copies:
  - scans down to about 300 k points;
  - models above 200 k triangles decimated to about 15%.
- Full detail comes back on EndInteraction.
- Light copies are made once per scan or model change (cached), not during the drag.
- Present's turntable keeps full detail.
- Done means a measured frame time while orbiting, before and after, reported in the commit.

### 11. Map under the design (OpenStreetMap, or your own photo)

**OpenStreetMap street map:**

- **It opens by itself, like SketchUp** (the user asked for this on 2026-12-04, "like the building auto open map under
  it like sketchup"). As soon as the design has a Location, the map appears under the buildings with no extra step:
  - right after Location… is OK'd;
  - when a project that has a Location is opened;
  - when an import gives the design a Location.
- **It follows the design:** when the buildings grow past the mapped area, the map is fetched again for the bigger
  area, once editing pauses for a second. Tiles already saved are reused.
- **The switch:** "Map under the design" in the Show menu is on by default, and the choice is saved. Off hides the map
  and stops fetching.
  - Choosing it on a design without a Location says the map needs the design's place and offers Location….
  - Without a Location nothing happens by itself: there's no message and no fetch.
- *(builder's call)* There's no address search: the place is set with Anthony's Location… window (EPSG code or
  latitude/longitude). A search box like SketchUp's would need a second online service.
- It covers the area of the design's bounding box plus a margin *(builder's call: 40 m or 30%)*.
- The zoom level is picked so a tile pixel is about 0.3–1 m, capped at 64 tiles.
- Tiles are fetched in the background with a User-Agent of "PostTerra-SketchMapper/<version>", cached in
  `app_data_dir()/tiles/{z}/{x}/{y}.png`, and stitched into one picture.
- The picture is draped on a ground grid mesh, 33×33 vertices, in local coordinates. Each vertex's texture
  coordinate comes from GeoFrame.lonlat → Web Mercator pixel, so a map grid that is turned from the design's grid is
  handled.
- The map sits just above the ground plane, and the ground grid hides while it's shown.
- The credit "© OpenStreetMap contributors" shows in the lower-right of the 3D view while the map is visible.
- If there's no network: a clear message, and the tiles already cached are still used.

**Putting the design on the map, easier than SketchUp** (the user asked on 2026-12-04: "make more easier for the user
to put the model without pinning the map on the building"):

- SketchUp makes you search, select an area of the map, and import it, and then the model has to be moved onto it.
  Here there's no area to select and nothing to pin. The map arrives under the design already, and the building never
  moves: you line up the **map**.
- **Starting:** "Put the design on the map…" is in the File and Show menus, and is a button next to Location… on the
  Export page. It opens a glass bar at the top of the 3D view and looks straight down at the design.
- **Finding the place:** type an address, paste "lat, lon", or paste a Google Maps link.
  - Coordinates and links are read without the network.
  - An address is searched with OpenStreetMap's free search (Nominatim):
    - on Enter, never while typing;
    - at most one search a second;
    - the same app User-Agent;
    - a "Search © OpenStreetMap contributors" credit.
  - The design's centre is put on the place found, and the map appears under it at once.
- **Lining up:** drag the map to slide it, and drag the round handle to turn it. The buildings stay where they are.
  On release the design's place and turn are updated, and tiles are fetched only if new ground came into view.
- **Done:** "Done", or Esc. The whole placing is one undo step.
- *(builder's call)* The turn is stored as a new `Location.rotation` in Anthony's `geo.py`, for lat/lon places only.
  An EPSG place from a scan is already exact, so the map isn't turned there. Old project files load unchanged, and
  exports (KMZ and the rest) follow the turn because they go through `GeoFrame`.

**Your own aerial or drone photo:**

- "Put an aerial photo under the design…" in the Show menu (also File).
- **A photo with a world file** (.jgw/.pgw/.tfw/.wld next to it) in the design's real-world coordinate system is placed
  exactly: world coordinates minus `project.offset`.
- **Any other photo** comes in as a flat, textured ground model at the design's centre, sized to the design's extent.
  It's an ordinary model, so Move, Rotate, Scale, layers and Lock line it up and pin it. It's saved with the project.
- Both are offline.

### 20. Stickers on a real photo

- **Where:** a "Stickers on a photo…" window, from File and from the Present / Export page.
  - The user opens a photo of the real building (JPG, PNG and so on).
  - They pick the building and the wall. The default is the wall chosen in the wall bar.
  - They place four corner handles on that wall in the photo: bottom-left, bottom-right, top-right, top-left. The
    handles start as a rectangle in the middle and are dragged into place.
- **The result:** the app makes a straight-on picture of that wall's stickers, with a clear background, in metres
  across the wall from its base to its roof.
  - It uses an offscreen orthographic VTK render of only the sticker meshes within 10 cm of the wall's plane, so
    stickers wrapped round a corner are cut at the edge.
  - That picture is bent into the photo by the 4-point perspective transform (a homography; PIL `Image.transform`
    PERSPECTIVE), with a slight multiply blend so the photo's light shows through *(builder's call)*.
- **Live preview:** the result updates as the handles move.
- **More walls:** "Add another wall" keeps earlier walls in the result.
- **Saving:** "Save picture…" writes a PNG or JPG.

### Files in and out: GDB, SLPK, KMZ, OBJ and DAE, made easy

The user asked on 2026-12-04: "export and import gdb make it more easier", "add slpk also", then "make it can import
and export gdb, slpk, obj, kmz, dae".

**Today:**

| Format | Import | Export |
|---|---|---|
| OBJ | yes | yes |
| DAE | yes | yes |
| KMZ | no | yes |
| GDB | no | yes |
| SLPK | no | yes |

Exporting KMZ, GDB and SLPK stops first for a Location window, where you type an EPSG code or latitude and longitude.
A GDB is a folder, so the save dialog for it is awkward.

**The user's own files:**
- `D:\GDB FILES` holds Kuching heritage buildings, and there are GDBs made by an older PostTerra tool.
  - They're single 3D models (MultiPatch, stored as TINs) in EPSG:32649 (UTM 49N).
  - GDAL reads them, but pyogrio stops on their "Unknown Z" layer type and shapely can't parse TINs. Both are worked
    around in our own reader.
  - Some come zipped (`.gdb.zip`), or unzipped into a folder that has another `.gdb` inside.
- The `D:\*.slpk` files are photo meshes: IntegratedMesh, WGS84, plain (not Draco) geometry, JPG textures, levels of
  detail in node pages.

**Import, all from the same Open, drag-and-drop and recent files:**
- **GDB:** a `.gdb` folder, a `.gdb.zip`, or a folder with a `.gdb` inside.
  - A small window lists its layers with what's on each, like the DXF window, ticked by default:
    - polygon layers with a height field become buildings;
    - MultiPatch layers become 3D models;
    - our own exports come back as buildings (Footprints), with the duplicate 3D layers unticked.
  - GDAL can't read ArcGIS's MultiPatch textures, so GDB models come in grey, and the window says so.
- **SLPK:** the most detailed level of the mesh comes in as one textured model.
- **KMZ:**
  - the 3D model (the DAE inside) comes in at its place and heading, textured;
  - its outlines (polygons) become buildings.
- **OBJ and DAE:** as today.
- **Easier:**
  - a file that knows its place (GDB, SLPK, KMZ, and DXF in real-world coordinates) sets the design's Location by
    itself, so nobody types an EPSG code;
  - when the design already has a place, the file lands at its true position in it.

**Export, in one window:** "Export…" opens one window.
- Tick any of OBJ, DAE, KMZ, GDB and SLPK. The last ticks are remembered.
- Choose one folder and one name. The last folder is remembered.
- "Also zip the geodatabase, to send" is ticked by default.
- Files that will be replaced are listed in the window, so there's no extra question.
- One click writes them all, then "Show in folder".
- KMZ, GDB and SLPK need the design's place. When it's missing, the window says so in place and offers "Put the
  design on the map…" (the easy placing above) or "Type it instead…" (the old window). OBJ and DAE never need it.
- *(builder's call)* The other formats (glTF, STL, PLY, 3MF, SKP and so on) stay where they are today.

## Order and size

| Item | Size |
|---|---|
| 34 | small |
| 31 | small–medium |
| 33 | small |
| 7 | medium |
| 18 | medium |
| 36 | medium–big |
| 11 (map, photo, and putting the design on the map) | big |
| 20 | big |
| Files in and out (GDB, SLPK, KMZ, OBJ, DAE) | big |

Built in that order. The window is checked with pictures (`win.grab()` only) after each item, and the full test
suite and self-test run at the end.

## Non-goals

- No satellite imagery service, no API keys, no billing.
- No full camera matching of the 3D model to a photo: it's done per wall, with 4 points.
- No new engine: VTK stays.
- No sounds by default.
