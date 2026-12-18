# Five features from the open-source research: design

Date: 2026-12-11. Owner approval: "Yes, go ahead" (12-11), after the summary design in chat.
Background: research on SketchCraft (MIT), IngeTrazo (GPL-3.0) and OpenSKP (MIT). The owner's rule is to prefer our
own code. Permissive open-source code may be used when it helps, with its licence file added. GPL code is never
copied; from IngeTrazo we take ideas only.

**Changed 2026-12-18 by the owner ("Make it open source"):** SketchMapper is now GPL-3.0-or-later (LICENSE). GPL-3.0
code, IngeTrazo's included, may now be copied or ported: keep its `SPDX-License-Identifier` and `Copyright` lines,
add a "Changed for PostTerra SketchMapper" line, and list it in `postterra_sketchmapper/open_source.py`. The
"nothing from IngeTrazo" rule below no longer holds.

## Why

PostTerra is a survey company. SketchMapper is its SketchUp-like modeller that puts designs on the map. The two
open-source modellers showed five things SketchMapper lacks:

1. survey and site data (points, real ground, contours, long profiles);
2. interior rooms and wall dragging;
3. older SketchUp files, and saving `.skp`, without Trimble's SDK;
4. drawings on paper (plan, section, elevation, site plan, profile) as PDF and DXF;
5. speed with big scenes.

The aim is to add all five, finished and tested, without pulling in licences that would expose SketchMapper's code.

## Rules for every feature

- **Licences.** Permissive code (MIT, BSD, ISC, Apache, zlib, PSF) may be copied or ported. Put its licence text in
  `postterra_sketchmapper/LICENSE-<name>.txt` with the original copyright line, and add a line under Help › About ›
  *Open-source parts*. That list is new and also names Python, Qt/PySide6, VTK/PyVista, NumPy, SciPy, shapely,
  trimesh, ezdxf, laspy, pyproj, pyogrio, pillow, contourpy and the Tabler icons, which the app already ships.
  Nothing from IngeTrazo's repository is copied: no code, shaders, icons, hatch patterns, material lists or test
  data.
- **Live update ships only Python and art.** Installed copies update from the public release. An update carries only
  the files on the allow-list (`py svg png json ico html geoid txt`, the built `_core.pyd`, BUILD.txt). So:
  - Vendored libraries go in as plain `.py` under `postterra_sketchmapper/third_party/<name>/`.
  - A compiled dependency (`.pyd`) or a new pip package is not allowed. It would need a new setup, and the
    publisher refuses it.
  - New Rust code goes into the existing crate (`rust/src/`). The publisher rebuilds `_core.pyd`, so it ships.
- **Unfinished work never reaches users.** Every update is published within minutes of the auto-sync commit. Each
  feature therefore sits behind a switch in a new `postterra_sketchmapper/features.py`
  (`enabled(name) -> bool`): off by default, on when `POSTTERRA_FEATURES=all` or the feature's name is listed.
  Menus, tools and keys of an unfinished feature don't appear while it is off. The last step of each feature,
  after its final review, flips its default to on.
- **No windows on the owner's screen.** Tests run offscreen (the tests/conftest.py default), and window checks run
  on a hidden desktop. One heavy job (full suite, package build, big benchmark) at a time on this 16 GB PC.
- **Other sessions edit `gui.py` and shared files live.** Keep new code in new modules. Make small anchored edits in
  `gui.py`, and re-read before each edit. Never commit or push: the 5-minute auto-sync does it.
- **Style.** Plain-English UI text, SketchUp-like behaviour, typed exact values after a drag, one Undo step per
  action, and saved in the project (`.ptsm`) when it is model data.

## 1. Survey and site tools (own code; IngeTrazo ideas only)

What exists today:
- Scans: `.las .laz .xyz .pts`. `loaders.load_xyz_text` reads X Y Z [R G B] only.
- Drone meshes come in with the Pix4D offset (`geodetect.file_geo`).
- GeoTIFFs: `photo_ground.read_geotiff`. A one-band height map is only a grey picture (`_as_grey`).
- Sandbox terrain: `sandbox.py`, `ui/sandbox_tools.py`. A terrain is a `ModelObject` with one `MeshPart` "terrain"
  and a `TERRAIN_SOURCE` marker.
- `geo.Location`, and `GeoFrame` for local and world coordinates.

What to build:
1. **Survey point import.** `.csv` / `.txt` / `.pnts` point lists from total stations or GPS.
   - Columns: point ID, two plan coordinates, height, optional code or description.
   - A preview dialog shows the first 20 rows and guesses separator, header row and column roles. It decides
     E/N or N/E using the design's EPSG (UTM: easting 100k–900k) and the spread of values. The user can change
     every guess.
   - Points use the design's coordinate system and go through `GeoFrame` like other georeferenced data. An empty
     design takes the points' place (offset = rounded mean, as `_recentre_offset` does).
   - The result is a **Survey points** item on a *Survey* layer: small markers with the label "ID height" (and the
     code when shown). It is saved in the project. Drawing tools and Tape snap to the points.
   - Point codes are kept as text, with no code library. Duplicate IDs keep the last one and are listed in the
     import report.
2. **Ground from points.** Select survey points and choose *Make ground*. scipy Delaunay, already shipped,
   triangulates them, with an optional longest-edge limit so the outer hull doesn't bridge gaps. The result is the
   same terrain object the Sandbox tools already make, so Smoove, Stamp and Drape work on it.
3. **Ground from a height map (DEM).**
   - A one-band GeoTIFF (and ESRI ASCII grid `.asc`) opens as real ground, placed by the existing GeoTIFF placement
     rules.
   - No-data cells are left out.
   - The grid is thinned to a triangle budget set by the graphics level (Low 0.5 M, Balanced 1 M, High 2 M). It is
     thinned in blocks, so details survive near the middle of the design, where buildings are.
   - The grey-picture behaviour stays for anyone who picks *Open as picture*.
   - An orthophoto already in the design lies on the new ground (drape) when the user asks.
4. **Contours.** On any terrain: interval (default 1 m) and index every 5th line. Lines come from contourpy (already
   shipped) and become a *Contours* item on the Survey layer. Index lines are thicker and labelled with their
   height. They are saved in the project and drawn on site-plan sheets (feature 4).
5. **Path and long profile.**
   - A *Profile path* tool: click points over the ground, and double-click or Enter to finish.
   - A Profile window shows ground height against distance (chainage), sampled every 1 m or at each triangle
     crossing, with the path's own points marked.
   - Grid, vertical exaggeration (1, 2, 5, 10x), and a table of chainage and height at each path point.
   - Export the profile to CSV, and to PDF or DXF through feature 4's sheet writer (a *Long profile* sheet).

Not in scope: point-code libraries or line work from codes (strings), volumes and cut/fill (CloudMapper does these),
LandXML.

Acceptance:
- A 5,000-point total-station CSV in UTM 49N imports in under 2 s.
- Ground from 5,000 points in under 2 s. A 4000 x 4000 DEM GeoTIFF opens as ground within its budget in under 15 s.
- Contours of a 1 M triangle terrain in under 3 s.
- The profile of a 500 m path matches heights sampled straight from the mesh within 1 mm.

## 2. Rooms and Wall pull (ported from SketchCraft, MIT)

What exists today:
- `outlines.Building`: a shapely polygon, base, eaves and top heights, an optional `Solid`, and a `roof` piece.
  There are no storeys and no wall thickness (`openings.py`: "walls here are one surface thick").
- `Project.push_pull_wall` (project.py ~955) moves a building's outline edge, and stickers follow. Doors and
  windows (components placed with `place == "wall"`) do **not** follow.

What to build. Port the logic of SketchCraft's `core/src/room.rs`, `rectpoly.rs` and `wallpull.rs` to Python, or to
the Rust crate where speed needs it. Add `LICENSE-sketchcraft.txt`, and name the source files in the module
docstrings.

1. **Room item.** A new scene item kind `Room`, saved in the project. It holds:
   - the inside outline (an axis-aligned polygon in the room's own axes, so a room may be turned);
   - wall thickness (default 0.15 m), wall height (default 3.0 m) and floor thickness (default 0.15 m);
   - a base height, a name ("Room 1"...), and its openings.
   The walls are made from the centre-line outline, as in SketchCraft. Rooms are drawn on the ground or at a height
   the user clicks (a building roof or floor) or types. They stand on their own: they don't change Buildings.
2. **Room tool** (key **Shift+M**; it is in the Tools menu and Find a tool, and is checked against the existing
   keys).
   - Press-drag-release, or click-click, on the ground gives a room. Type exact sizes after the drag (`4,3.5`).
   - Over an existing room the default is **combine** (an L or T outline). **Alt** cuts a notch (**subtract**).
     `rectpoly` booleans give the result. Openings on walls that survive are kept, and removed ones are listed in
     the status bar.
   - Rooms that touch share one wall: no double walls, and the shared wall's thickness is used once.
   - A preview while dragging shows the outline and, in red, why a spot is refused.
3. **Labels.** Each room shows its name, its inside area (m², 2 decimals) and L × W for rectangular rooms, as in the
   owner's floor-plan style. Labels follow every change.
4. **Wall pull.**
   - On a room wall: drag it sideways. Walls joined to it stretch or shrink to stay joined, and its doors and
     windows move with it. Typed distance, Esc cancels, one Undo step. A pull that would break a room (cross
     another wall, make a negative size) is refused and changes nothing.
   - On a Building wall, the existing `push_pull_wall` is fixed so the doors and windows in that wall move with it,
     like stickers do today.
5. **Doors and windows in room walls.** The existing door and window designs cut through the room's real wall
   thickness (reveals on both sides).

Not in scope: storeys inside Buildings, stairs between room levels, furniture layout, curved room walls.

Acceptance:
- Every SketchCraft room/wall-pull test case ported where it applies (combine, subtract, shared walls, pull with
  openings, refusals), plus a hidden-desktop picture of an L-shaped flat with a door and two windows.

## 3. Older `.skp` files and saving `.skp` without the SDK (OpenSKP, MIT)

What exists today:
- `skp_native.py` reads SketchUp 2021+ files (zip container) into `MeshPart`s. Textures come in as colours.
- `skp.py` uses the SketchUp C SDK when installed (`load_skp` tries the SDK first). It needs a Trimble sign-in to
  download.
- *Save as SKP* (`ui/save_as.py` → `export._export_skp` → `skp.export_skp`) is SDK-only.

What to build:
1. **Vendor OpenSKP's Python reader and writer** (current release, python-v1.8.0 or later, from
   github.com/iamahsanmehmood/openskp, **not** IngeTrazo's fork) as
   `postterra_sketchmapper/third_party/openskp/`, plus `LICENSE-openskp.txt`.
   - Take only the modules the reader and the SKP 2017 writer need. Leave out the CLI, exports, health, scrub,
     provenance and diff modules unless they're imported.
   - `defusedxml` is replaced by our own small `third_party/openskp/_safe_xml.py` over the standard library: refuse
     DTDs and entities, and cap the size.
   - `mapbox_earcut` is not shipped. Triangulation goes through SketchMapper's own path (`skp_native._Mesher` or
     shapely, already shipped). Fan triangulation must never be used for faces with holes.
   - `trimesh` and `shapely` are already shipped.
2. **Reading order** in `skp.load_skp`:
   1. `skp_native` for 2021+;
   2. OpenSKP for anything `skp_native` can't read (2013–2020, and the classic container);
   3. the SDK only if installed and both failed.
   Textures read by OpenSKP come in as real textures (images to the app's texture cache, planar mapping at the real
   tile size). Groups and components are kept as SketchMapper groups and components where the current loader
   supports it, otherwise flattened as today.
3. **Save as SKP** works without the SDK through OpenSKP's writer, in SketchUp 2017 format. It writes one named group
   per scene item, with materials and textures. The SDK writer stays as the choice when the SDK is installed. The
   SDK setup dialog becomes optional help ("not needed any more").
4. **Test files.** OpenSKP's own test fixtures (MIT) for 2013–2020 and classic files. Copy only what the tests need
   into `tests/data/skp/`, with the licence. Also round trips: save from SketchMapper, read back with OpenSKP and
   with `skp_native`, and compare area and bounding box.

Not in scope: editing `.skp` in place, writing 2021+ format, SketchUp dynamic-component attributes.

Acceptance:
- Every OpenSKP fixture from 2013 to 2020 opens with the bounding box within 1 mm and the surface area within 0.5 %
  of OpenSKP's own reading.
- St Peter (2021+) still opens through `skp_native` with no change in time.
- A design saved as SKP opens again in SketchMapper with the same area and materials.

## 4. Drawing sheets to PDF and DXF (SketchCraft's hidden-line method ported, MIT; the rest own code)

What exists today:
- The Section tool is a viewport clip only (`ui/sketchtools.py` `_apply_section`).
- Dimensions (`dimensions.py`), and the plan geometry in `plan.py` (hatch lines, dimension lines, scale bar, north
  arrow), drawn only into the 3D view.
- DXF writers in `export.py` (outlines), and ezdxf, which is shipped.
- Nothing writes PDF or lays out paper.

What to build:
1. **Linework engine.**
   - Port SketchCraft's hidden-line and linework method (`core/src/draft/hidden.rs`, `linework.rs`, `project.rs`,
     and `dims.rs` where useful) into the Rust crate (`rust/src/draft/...`), with `LICENSE-sketchcraft.txt` and a
     NumPy fallback that may be slow.
   - Input: the scene's world triangles and edges for the chosen view (orthographic: plan from above at a cut
     height, section at a section plane, elevation N/E/S/W).
   - Output, in paper millimetres: visible lines classed as cut / outline / detail / hidden (dashed, optional),
     plus cut polygons for poché fill.
2. **Sheets window** (File › *Drawing sheets…*, saved in the project as a list of sheets):
   - **Paper:** A4–A0, portrait or landscape.
   - **Views:** placed on the paper, each at a scale (1:20, 1:50, 1:100, 1:200, 1:250, 1:500, 1:1000), suggested to
     fit.
   - **View kinds:**
     - *Plan* at a cut height (default 1.2 m above the lowest floor of the selection);
     - *Section* from a section plane;
     - *Elevation* N/E/S/W of the selection;
     - *Site plan* (buildings, rooms, survey points, contours, north arrow);
     - *Long profile* (feature 1).
   - **On every sheet:** a PostTerra title block (project, drawing title, scale, date, drawn by, sheet number,
     revision; logo from the app's icons) and a scale bar.
   - **Dimensions** in the owner's floor-plan style:
     - arrowed chains along each side of a plan, with a total chain outside;
     - room labels with name, area and L × W;
     - level marks on sections and elevations;
     - the model's own dimensions where they lie in the view plane.
   - Three line weights (0.50 cut, 0.25 outline, 0.13 detail, in mm). Cut faces are filled with a solid dark grey or
     a simple hatch; no pattern library is copied.
3. **Export.**
   - PDF: vector, through Qt's `QPdfWriter`/`QPainter`, already shipped with PySide6. One page per sheet, and
     several sheets go into one PDF.
   - DXF: through ezdxf, in paper space at real size. One layer per line class (`PT-CUT`, `PT-OUTLINE`, `PT-DETAIL`,
     `PT-HIDDEN`, `PT-DIM`, `PT-TEXT`, `PT-HATCH`). Text uses a standard font.
   - PNG preview of a sheet for the window and for tests.

Not in scope: LayOut-style live editing of linework, custom title block designer, pattern libraries, model-space
DWG.

Acceptance:
- **Plan:** for a two-building test design and for St Peter, the outer edges match the building outlines within
  0.5 mm at 1:100, with no hidden edge drawn as visible. A tested set covers the typical cases (box, L-shape,
  courtyard, gable roof, wall with windows).
- **PDF:** opens in a PDF reader, checked by rendering the page through Qt's own PDF module in the tests if
  available, else by structure.
- **DXF:** reads back with ezdxf, with the expected layers.
- **Speed:** St Peter's plan sheet in under 20 s.

## 5. Speed for big scenes (IngeTrazo ideas only)

What exists today:
- One VTK actor per `SceneObject` (`gui._render_model_now`). Components and groups are expanded into world-space
  copies (no instancing).
- Small surfaces are merged while the camera moves (`ui/batch.py`). Points thin out while moving (`ui/lod.py`).
- Graphics levels (`ui/graphics.py`), the frame meter (`POSTTERRA_FPS=1`), and Compact models (file-level
  decimation).

What to build, measurement first:
1. **Benchmark harness.**
   - Three scenes: St Peter (.skp, 5 M triangles), a large GDB city from the 12-03 test batch or the Kuching GDB,
     and a scene with 500 copies of one component.
   - It measures open time, first frame, orbit frame times (median and 95th percentile over a scripted orbit),
     memory and actor count.
   - Runs on a hidden desktop with swap interval 0 (the hidden desktop fakes vsync). Writes JSON next to the scene.
2. **Instancing for repeated components.** Copies of one definition share one `vtkPolyData` (and texture), and each
   copy is an actor with its own transform (`SetUserMatrix`), or a `vtkGlyph3DMapper` when copies exceed a
   threshold. Picking and selection still name the right copy.
3. **Chunked static geometry.** Items that haven't changed for a while and are not selected are merged by look into
   spatial chunks (a grid of cells), so VTK culls whole chunks and draws fewer, larger buffers. An edit takes its
   item back out of its chunk.
4. **Prepared-mesh cache on disk.** The welded, normal-computed arrays of imported models are kept in the app data
   cache, keyed by file path, size, time and app build, so reopening a big project skips the slow preparation.
5. Ship each change only if the harness shows it better, and nothing in the full suite regresses.

Targets (Intel UHD 770 on this PC, Balanced):
- St Peter orbit at 30 fps or more (95th percentile frame under 50 ms).
- The 500-copy scene uses 5x less GPU memory than today.
- Reopening St Peter's project is 30 % faster.

Not in scope: a new renderer, dropping VTK, GPU path tracing.

## Order and sessions

One session per feature, at most two running at once on this PC. Each writes its own plan from its section here
(superpowers:writing-plans) and builds it test-first with reviews (superpowers:subagent-driven-development):

1. **First pair:** **3 Older .skp + Save as SKP** and **4 Drawing sheets**.
2. **Then:** **1 Survey tools**. Its *Long profile* sheet uses 4's sheet writer, so that step waits for 4's writer
   interface. The rest of 1 can start at once.
3. **Then:** **2 Rooms and Wall pull**. Its rooms appear on plan sheets once 4 is in.
4. **Last, alone:** **5 Speed**. It touches the drawing code every other feature uses.
5. **Then a new setup.** The owner asked on 12-11 for an updated installer once all five are finished. Use the usual
   recipe: full suite on a copy, `tools/build_package.py`, the install test on a hidden desktop, the previous setup
   kept in `dist\previous`. Then `tools/publish_update.py --setup <exe>` makes it the download on the updates page.
   Then send it to the owner.

`features.py` and `open_source.py` exist already (12-11, with `tests/test_features.py`). The `skp_open` session wires
the *Open-source parts* list into Help › About; every session adds its own entries.

## Decisions after the builder check (12-11)

1. **Sources.** Download them from GitHub into a scratch folder outside the repo, never into it.
   - OpenSKP from its release tag `python-v1.8.0`: `packages/python/src/openskp/`.
   - SketchCraft from the `develop` branch: `core/src/room.rs`, `rectpoly.rs`, `wallpull.rs`, `draft/*.rs`,
     `core/tests/`.
   - Checked 12-11: OpenSKP's reader and writer are pure Python. They import numpy, `defusedxml` (replaced by our
     `_safe_xml.py`), an optional `mapbox_earcut` (not shipped) and Pillow (shipped). Nothing compiled is needed.
   - Port the tests that apply to SketchMapper's model, not literally every one, and list the skipped ones with why.
2. **Layers exist.** They are `Project.layers` (`Layer(name, color, visible, locked)`), and every model has `layer`.
   "Survey layer" means a layer named `Survey`, created when first needed. Contours and survey points go on it.
   Rooms go on the current layer.
3. **Project files.** New item kinds are new top-level keys in `project.json`: `survey_points`, `contours`,
   `profiles`, `rooms`, `sheets`. `PROJECT_VERSION` stays the same.
   - Older builds already ignore unknown keys (`doc.get`).
   - From now on the loader also **keeps** unknown top-level keys and writes them back unchanged, so a project
     saved by a copy that lacks a feature doesn't lose it. The sheets session adds this first; the others rely on
     it.
4. **Floor-plan style.** The owner's rules, from three example plans they sent:
   - **Chains:** arrowed dimension chains (arrowheads, not ticks) outside the plan, room by room along every side,
     wall centre to wall centre, plus total width and length.
   - **Inside each room:** name, area, width × length (arrowed, wall face to wall face) and door widths.
   - **Page:** a title such as "GROUND FLOOR PLAN", the scale, north arrow, scale bar bottom-left, and a note on
     floors and floor heights.
   - **Walls:** thin (inside about 0.12 m, outer at their real thickness). Doors are drawn as an open leaf with a
     swing arc.
   - **Colours and output:** room sizes in red. Deliver PDF and DXF with dimensions on their own layers.
   - Every room always shows its numbers.
5. **What a view includes.** With nothing selected, a view is the whole design. Plan cut height is 1.2 m above the
   lowest `base_z` of the included buildings and rooms. Imported models (St Peter) count as geometry.
   - Terrain is left out of plan, section and elevation linework, except as the ground line on sections and
     elevations.
   - Terrain and contours draw on site plans only.
6. **Which terrain.** Contours use the selected terrain, else the only terrain, else the user is asked to pick one.
   A profile path is sampled on the terrain under it (the first terrain it crosses), straight from the terrain
   mesh's triangles. That mesh is also what the 1 mm acceptance is measured against.
7. **Feature names are fixed** in `postterra_sketchmapper/features.py`, which already exists: `skp_open`, `sheets`,
   `survey`, `rooms`, `speed`. `postterra_sketchmapper/open_source.py` (`PARTS`) also exists.
   - The `skp_open` session wires Help › About › *Open-source parts* to `PARTS`.
   - Each session adds its own entries and flips only its own default.
8. **Benchmarks.**
   - St Peter: the `.ptsm` in `Documents\PostTerra SketchMapper Projects\St Peter Church Kuching`.
   - City: the largest Kuching city GDB the speed session finds among the 12-03 test batch outputs; name it in the
     plan.
   - 500 copies: built by the harness.
   - Targets are measured against today's numbers on this PC (record the baseline first). A change ships when the
     harness shows it faster. A target not reached is reported with numbers, not a failure that blocks the rest.
9. **The SDK dialog** changes only when the OpenSKP read and write round trips pass and `skp_open` is switched on.
10. **Title block.** The *drawn by* and *revision* fields are typed in the Sheets window. *Drawn by* is remembered
    in the app's settings for the next sheet, never taken from the Windows user name. Revision defaults to "A".

## Left to the builder

File and module names beyond those given; dialog layouts within the app's glass style; sampling details;
thresholds not fixed above (instancing threshold, chunk size); test fixture choices; whether a port lands in Python
or Rust, when the acceptance speeds are met either way.
