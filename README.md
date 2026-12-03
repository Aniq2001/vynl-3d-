# PostTerra SketchMapper

A desktop **3D modeller** in the spirit of SketchUp, with **AutoCAD-style drafting**: draw buildings with
push/pull tools or typed commands and exact coordinates, **import and export 3D models** (OBJ, STL, PLY, glTF/GLB,
OFF, 3MF, Collada), keep things on **layers**, and decorate them with **stickers and textures**.
Its tools are made from scratch to work in a familiar way; no code or files come from SketchUp or AutoCAD.

## Install and run

```
python -m pip install -r requirements.txt
python -m vynl3d
```

Or double-click **`PostTerra SketchMapper.bat`** (you can also drop a 3D model or a project file onto it).

### Launcher page

Double-click **`PostTerra SketchMapper Launcher.bat`** (or run `python -m vynl3d.launcher`). Your web browser opens a
page where you can:

* **Start** the app, or **Open a project or model…** (the app opens straight into its Open dialog);
* reopen a **recent file**, or try the **sample buildings** (an OBJ model, made on first use);
* run the **checks**: setup (are all parts installed, with an *Install missing parts* button), the window self-test
  (with its screenshot) and the unit tests. Handy on a tester's PC;
* open the **tester checklist** (`docs/prototype-test.html`) and see the **GitHub sync** state.

If the app crashes on start, the page shows the error so it can be copied and sent.
A web page can't start programs by itself, so a small helper (`vynl3d/launcher.py`) does it for the page. The helper
listens on 127.0.0.1 only, so other computers can't reach it. It only accepts requests from its own page that carry
the page's secret token, and only does the fixed jobs listed above. It stops when you close the page, or with
**Close launcher**.

## Steps

| Step | What you do |
|---|---|
| **Start** | **New empty scene**, **Import 3D model…** (Ctrl+I, as many as you like), **Open project…**, or **Add a sample model**. *Import options*: the up axis and the units the file was drawn in (m, cm, mm, in, ft). |
| **Model** | Draw and edit buildings, move / turn / scale models. The selected building or model shows its name, height, layer and colour. **Layers**: tick = visible, *Locked* stops edits, *New*, *Make current*, *Move selection here*, *Colour…*, *Delete*. |
| **Stickers** | Pick a sticker (or upload a picture, or make a text one), then click a wall or roof. *Surface material* tiles brick, windows, glass, roof tiles or your own picture over buildings. *Paint* gives a model the material's colour. |
| **Export** | The whole scene as **OBJ, GLB, glTF, STL, PLY, OFF, 3MF** or **Collada (DAE)**; footprints as a **DXF** or **GeoJSON** plan; a screenshot; the project (`.ptsm`, older `.vynl` projects still open). |

## Tool rail

| Tool | Key | Use |
|---|---|---|
| **Select** | Esc | Click a building, model or sticker (Ctrl+click adds more). Esc also cancels a drawing or a command. |
| **Rectangle** | R | Click two corners on the ground, or type them: `0,0` then `@12,8`. |
| **Polygon** | L | Click or type the corners (`@10<90` = 10 m at 90°); click the first corner or press Enter to finish. |
| **Push/Pull** | U | Drag a roof up/down to change the height, or a wall out/in. |
| **Move** | M | Drag the selected buildings and models together. Their stickers come along. |
| **Rotate** | Q | Drag around them to turn them (15° steps while Snap is on). |
| **Measure** | T | Click two points for the distance. |
| **Paint** | B | Click a wall or roof (that building gets the material), or a model (it takes the material's colour). |

Mouse: left-drag orbit · wheel/right-drag zoom · middle-drag or Shift+left-drag pan.
Keys: **Ctrl+Z / Ctrl+Y** undo / redo · **Delete** removes the selection · **Ctrl+I** import · **Ctrl+E** export ·
**Home** reset view · **V** top view · **O** edges on/off.

## Command line (AutoCAD style)

Under the 3D view. Type a command and press Enter; **Space** in the 3D view jumps to it, and typing numbers there
goes to it by itself. Enter on an empty line repeats the last command; Esc stops one; ↑ ↓ go through earlier entries.
With something selected, a command works on it straight away; otherwise it asks you to click objects (or type `ALL`)
and press Enter.

| Command | Short | |
|---|---|---|
| MOVE / COPY | M / CO | base point, then the second point (`@dx,dy`, `@d<angle`, or a distance toward the mouse). COPY repeats until Enter. |
| ROTATE | RO | base point, then an angle (or click the new direction) |
| SCALE | SC | base point, then a factor (2 = twice as big) |
| MIRROR | MI | two points of the mirror line, keep the originals? |
| ARRAY | AR | Rectangular (rows, columns, spacing) or Polar (centre, count, angle to fill) |
| OFFSET | O | grow (+) or shrink (−) a building's walls by a distance |
| HEIGHT | H | give the selected buildings an exact height |
| ERASE | E | delete the selection |
| DISTANCE / AREA | DI / AA | measure between two points / inside clicked corners |
| RECTANGLE / POLYGON / PUSHPULL / PAINT / STICKER | REC / POL / PP / B / ST | switch to that tool |
| LAYER, IMPORT, EXPORT, NEW, OPEN, SAVE, ZOOM, UNDO, REDO, HELP | LA, I, EXP, …, Z, U, RE, ? | |

**Points**: `10,5` absolute · `@3,4` from the last point · `@10<30` 10 m at 30° · `d<a` from the origin ·
lengths can have units and sums (`2.5m`, `1200mm`, `3+4.5`).
**Drafting aids** (buttons on the command bar): **SNAP** F9 (grid step and corners) · **GRID** F7 · **ORTHO** F8 (only
along X or Y) · **OSNAP** F3: snaps to the **endpoint**, **midpoint**, **centre** and **intersection** of edges and to the
**perpendicular** from the base point; a green marker shows which.

## Scene tree and split view

* **Scene tree** (right panel): every building with its materials and stickers, and every imported model. Click to
  select, untick to hide, double-click to rename, right-click for *Zoom to*, *Hide/Show*, *Delete*.
* **Split view** (View → Split view, **Ctrl+1 / 2 / 3**): up to three views side by side, each **3D / Top / Front /
  Back / Left / Right**. All tools and commands work in every view, e.g. draw in the Top view.
* **Panels left or right**: drag a panel by its title, or View → Panels.
* **Present** (F5): one big view on a sky, with Before/After, for showing a design to a customer.
* **Sun**: date, time and latitude light the scene; buildings cast shadows on the ground.

## Limits

* Drawn buildings are flat-roofed blocks; imported models can be moved, turned, scaled, mirrored, copied, painted
  and stickered, but not reshaped.
* Running object snaps look at building footprints and the outline of each model's box, on the ground.
* Shadows fall on the ground only. Sun times are local solar time (12:00 = sun highest), north is +Y.
* STL, PLY, OFF and 3MF keep colours but not textures; OBJ, GLB/glTF and Collada keep textures.
* Point clouds (LAS, LAZ, BIN) are no longer opened.

## Development

```
python -m pytest -p no:cacheprovider   # unit tests: commands and snaps, models, layers, import/export, stickers, undo, sync
python -m vynl3d --selftest out.png    # drives the real window with real mouse clicks and typed commands, saves screenshots
```

Code (the Python package is still called `vynl3d`): `cad.py` (typed coordinates, commands, object snaps) ·
`project.py` (scene, models, layers, undo, save/open) · `loaders.py` / `export.py` (3D model formats) ·
`outlines.py` (building blocks) · `modeling.py` (push/pull, picking, sun) · `texturing.py` (stickers, tiling) ·
`gui.py` + `ui/` (the window; `ui/cadtools.py` is the command line, snaps, models and layers) ·
`launcher.py` + `launcher.html` (the launcher page) · `tools/autosync.py` (GitHub auto-sync; extra GitHub copies:
`git config --add autosync.mirror <remote>`).
