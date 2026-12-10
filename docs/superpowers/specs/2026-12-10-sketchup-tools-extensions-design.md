# SketchUp Tools + Extensions batch — design (12-10)

## Why

The user sent two screenshots: SketchUp's **Tools** menu and its **Extensions** menu (many third-party plug-ins).
They want SketchMapper to do what those menus do. A full have / partly / missing map was shown to them (copy in the
side-session notes, `sketchup-tools-extensions-map.md`) and they picked this first batch on 12-10:

1. **Quick wins**: Lasso select, Tag tool, upside-down Flip, Select same material / tag, Show only this material,
   Purge everything unused, Remove all paint, Stretch to area.
2. **Dimensions** that stay in the model.
3. **Pipe Along Path** and **Copy Along Path**.
4. **Curtain wall** and **Lattice** on a face.
5. **Solid Tools** (join, cut, overlap, trim, split, outer shell) + a **hole check** (find and fix holes in a model).
6. **Round Corner** (round off or cut off a building's corners and roof edge).
7. **Menus**: ☰ Tools in SketchUp's order, a new **Extensions** menu, everything in *Find a tool*.

## Goals

- Each tool works in the real window, has tests, is in the menus and in Find a tool, and is in the README.
- Every change a tool makes is **one undo step** (`project.checkpoint()` first) and is saved with the project.
- Typed values go through the command line box like the other tools (SketchUp's VCB): a number, `a,b`, or a length
  with a unit.

## Non-goals

- No plug-in system, extension store or "Developer" menu.
- No links to other programs (D5, Renderiza, VR).
- Not in this batch: Axes tool, angle / radius dimensions, Shape Bender, Unwrap and Flatten, Profile Builder, slicing,
  Interact, sculpting, smooth-animation video, parking bays (the "later" list in the map).

## Anti-goals (a failure even if it "works")

- Third-party code, icons or names (Fredo6, Artisan, 1001bit, TIG, Chris Fullmer, Eneroth, JF, SketchUcation...).
  Everything is re-made with plain names of our own.
- A window popping up on the user's screen during checks.
- Breaking an existing tool, key or menu item (only new keys; nothing removed or renamed).
- The window freezing: anything that can take more than about half a second runs on a helper thread with a busy
  message (the app already does this for long jobs).

## Constraints

- PySide6 + PyVista app; tools are **mixins** on `gui.MainWindow` (see `ui/sketchup_tools.py`: `TOOL_LABELS`,
  `TOOL_HINTS`, `INSTRUCTOR_TEXTS`, the `_su_tools_mode_changed / _su_tools_click / _su_tools_move / _su_typed`
  hooks, `_add_shape_model` for models a tool makes).
- Several other Claude sessions edit the same folder and a 5-minute auto-sync commits everything: new code goes in
  **new modules**; edits to shared files (`gui.py`, `project.py`, `ui/sketchup_extras.py`, `cad.py`, README) are
  small, anchored and complete on their own.
- Tests run off-screen (`tests/conftest.py`); real-window checks only on a hidden desktop; one heavy job at a time
  (no full pytest run while another is going); real-app waits use QEventLoop + QTimer.singleShot, not QTest.qWait.
- The Rust core (`rust/src/lib.rs` → `postterra_sketchmapper/_core.pyd` via `python tools/build_rust.py`, PyO3 0.23,
  numpy 0.23, rayon) is **not in git** (`*.py[cod]` ignores `.pyd`); the setup package carries it. House rule (top
  of `rust/src/lib.rs` and `fast.py`): every Rust function has a **NumPy/Python twin** in Python that gives the same
  answer, used when `_core` is missing or older. Rust 1.100 is installed in `~/.cargo/bin` (not on PATH).
- `_core.pyd` cannot be replaced while a Python that loaded it is running (`build_rust.py` says so): build when no
  app or test run is using it.

## Approaches (Solid Tools engine — the one real how-choice)

| | Approach | Trade-off |
|---|---|---|
| A | Add the Manifold library (`manifold3d`) | Fast and robust, but a new outside library |
| **B** | **Our own code, in Rust** — **the user's choice (12-10)** | No new library; we own the maths and its bugs |
| C | VTK's built-in booleans | Already installed, but known to fail when faces lie on each other (shared walls) |

Inside B, my call: a **BSP-tree polygon CSG** (the classic split-by-planes method) over triangles, rather than a
mesh-arrangement method (intersect every triangle pair, re-triangulate with constrained Delaunay, classify by winding
number). Reasons: BSP handles faces lying on top of each other (shared walls, a roof flush with another roof) by
design, it is a few hundred lines, and its output fits what we already have: the pieces go through
`Solid._cleaned` (which welds points and puts T-junction points into neighbouring edges) and
`Solid.merged_coplanar` (which joins the pieces of one flat face back into one face), so a cut building is again a
normal building you can Push/Pull. Speed guard: triangles outside the other solid's box never enter the tree (they
are wholly in or out), so a small cut in a big model only works on the triangles near the cut.

## Design

### Shared layout

- Geometry (no Qt) in new modules: `csg.py` (Python twin + the call into `_core.csg`), `solid_ops.py` (Solid Tools,
  hole check / fix, Round Corner), `pathtools.py` (pipe mesh, points along a path), `curtain.py` (curtain wall and
  lattice meshes), `dimensions.py` (the dimension record, its drawing geometry, its label text).
- UI in one new mixin `ui/extension_tools.py` (`class ExtensionTools`), put before `SketchUpTools` in
  `MainWindow`'s bases; it registers its tool modes like `SketchUpTools._su_tool_actions` and chains the four
  `_su_tools_*` hooks (handle its own modes, else `super()`), so `gui.py` needs only the base-class line and one
  init call. If it grows past ~1200 lines, Solid Tools UI moves to `ui/solid_tools_ui.py`.
- Command line words (`cad.COMMANDS`) for each new tool, like the existing ones (`_cmd_<name>` on the mixin).

### 1. Quick wins

- **Lasso** (Tools, key Shift+Space if free): press and drag a free loop round things. Things wholly inside are
  selected; a loop drawn anticlockwise on screen takes whatever it touches (like box select's right-to-left).
  Ctrl adds, Shift toggles, as box select. Uses the same "is it inside on screen" test as box select, with a
  point-in-polygon test instead of a rectangle.
- **Tag** tool: click a building, model, group or sticker to put it on the current tag (Tags panel's current
  tag, `project.current_layer`); Alt+click takes a thing's tag as the current one. Locked tags refuse.
- **Flip upside down**: Flip Along gets **Blue Direction** (mirror in Z about the selection's middle height).
  Models and shaped buildings flip; a plain block looks the same and stays a block. Flip Along (all three) also
  goes in the Tools menu.
- **Select same**: Edit > Select > *Same material*, *Same tag*, *All buildings*, *All models*; also in the
  right-click menu. "Material" = a building's wall / roof material (its own override, else the project's) and a
  model's paint colour (or "its own colours").
- **Show only this material**: hides everything that does not use the clicked / selected thing's material; Unhide
  All brings it back (it is an ordinary Hide).
- **Purge unused**: one command that removes unused components (existing `purge_definitions`), tags with nothing on
  them (never tag "0" or the current tag) and any other unused list the app keeps; says what went. One undo step.
- **Remove all paint**: buildings back to the project's default materials (clears `building_textures` overrides),
  models back to their own colours (`color = None`). Asks first (a plain Yes/No box); one undo step.
- **Stretch to area**: select one building, type the floor area in m²; its footprint is scaled evenly about its
  middle so the area matches (shaped buildings: their solid scaled in X and Y the same way). `120,x` / `120,y`
  stretch along red or green only.

### 2. Dimensions

- Record (in `project.dimensions`, part of undo state and the project file; old files without it still open):
  `{"a": [x,y,z], "b": [x,y,z], "offset": [dx,dy,dz], "owner": ["b", id] | ["m", id] | None, "text": ""}`.
- **Dimension** tool: click the first point, the second point (both snap like Measure: corners, edge middles,
  edges, guide points), move the mouse out and click where the line sits. The label is the length in the model's
  units (Model Info), or the typed text (type over it right after placing, `<>` stands for the length).
- Drawn as the dimension line with short end ticks, two extension lines back to the points, and the label in the
  middle facing the screen; one thin dark line style matching Measure's look; shown in every view and in
  screenshots, not in 3D exports.
- **Owner**: when both points are on one building or model, the dimension moves, turns, scales and mirrors with it
  (the project's transform functions transform owned dimensions the way `_apply_pose` already does stickers; for
  models the points are kept in the model's own frame). Deleting the owner deletes its dimensions.
- Select (click near the line or label) and Eraser and Delete work on them; View > *Dimensions* shows / hides all.

### 3. Pipe Along Path / Copy Along Path

- **Pipe**: click points (snapping like Line, on faces, the ground or in the air at the last height), Enter or
  double-click finishes, clicking the first point closes it; Alt+click a building takes its roof edge as the path.
  Type the radius (default 0.05 m) before or after. Joints are mitred, like Follow Me; 16 sides. The result is a
  new model "Pipe" (grey metal colour), one undo step.
- **Copy Along Path**: with something selected, click the path's points, Enter; then type how many copies (`10`)
  or the spacing with a unit (`2.5m`). Copies go at equal steps along the path, the first at its start; they turn
  to follow the path (Tab: keep facing the same way). Copies are made with the existing copy machinery
  (`project.copy_items` / component copies keep being copies of the same component).

### 4. Curtain wall / Lattice

- **Curtain wall**: click a wall (a block's wall or a shaped building's face). Type columns and rows (`4,3`) or
  panel sizes with units (`1.5m,3.6m`); Tab changes the frame size (0.06 / 0.1 / 0.15 m). Result: one model on
  that face, 1 cm out from it: frames (mullions and transoms as boxes, 0.12 m deep) and glass panes (the app's
  existing glass look if one fits, else a light blue-grey). The grid is clipped to the face's outline, so a gable
  wall or a face with a hole works.
- **Lattice**: the same on any face (roofs too), with no glass; Tab picks square or diagonal.

### 5. Solid Tools + hole check

- Operations (SketchUp's meanings): **Union** (join), **Subtract** (the first one cuts the second and is
  removed), **Intersect** (keep only the overlap), **Trim** (the first cuts the second and stays), **Split**
  (three pieces: A-only, overlap, B-only), **Outer Shell** (join everything selected, inside faces gone).
- Use: Tools > Solid Tools > *the operation*: click the first thing, then the second (with two or more selected
  already, it runs at once on them; Outer Shell needs a selection).
- Works on buildings (blocks become solids first) and models. All buildings in → a building out (faces merged back
  so it is editable); any model in → a model out. A model's part colours are kept; photo textures stay on the
  triangles they had (texture coordinates are carried through every split), new cut faces take the part's plain
  colour.
- An open model (holes) is refused: "This model has holes — Tools > Check solid can fix it." No overlap: "They
  don't overlap" and nothing changes. Long runs go on a helper thread.
- **Engine**: Rust `_core.csg(op, Va, Fa, UVa, tagA, Vb, Fb, UVb, tagB) -> (V, F, UV, tag)` over triangles
  (float64, epsilon 1e-6 m, f64 throughout), the same algorithm as the Python twin `csg.csg(...)`; `csg.py` uses
  Rust when `_core` has it, else the twin. Tests run both on the same cases and compare volumes and areas.
- **Check solid** (hole check): select a model or building: it reports open edges, edges shared by more than two
  faces, inside-out faces and tiny faces, and shows the bad edges in red in the view. **Fix** welds near points,
  drops tiny and duplicate faces, turns all faces outward consistently, and fills simple holes; then checks again
  and says what is left. Our own numpy code (`compact.weld` already welds).

### 6. Round Corner

- Select one or more buildings, then type the radius (`0.5`); Tab cycles **Round / Cut off**, and **Corners /
  Roof edge / Both**.
- Corners (seen from above): a plain block gets a new footprint (shapely buffer in and out with round or bevel
  joins) and stays a block; a shaped building gets the same through Subtract with a corner cutter at each vertical
  corner.
- Roof edge: Subtract a cutter swept round the roof edge (the Follow Me sweep with a quarter-round or a 45° profile).
- Built after Solid Tools, because it uses them.

### 7. Menus

- **Tools** menu put in SketchUp's order, after all mixins have added their items (one `arrange_tools_menu()` at
  the end of init): Select, Lasso, Eraser, Paint, Tag | Move, Rotate, Scale, Flip | Push/Pull, Follow Me, Offset |
  Outer Shell, Solid Tools | Measure, Protractor | Dimension, Text, 3D Text | Section | then the drawing tools
  (Rectangle, Rotated Rectangle, Polygon, Circle, Curve, Line, Cut), Sandbox, the sticker tools, then the app's own
  items (Auto 3D model, Facade from photos...) as now. Nothing removed or renamed.
- New **Extensions** menu after Tools, with our own plain names, grouped like the picture: *Check solid*, *Pipe
  Along Path*, *Copy Along Path*, *Curtain wall*, *Lattice*, *Round Corner*, *Stretch to area* | *Purge unused*,
  *Remove all paint*, *Show only this material*, *Select same...* | shortcuts to what already exists (Stairs and
  Doors → Designs, Mirror, Rotated Rectangle, Unhide All, Units → Model Info, North angle → Location on Earth).
- Find a tool reads the menus, so every new item is found there with its tooltip.

## Calls made after the builder check (12-10, mine — the user can overrule)

1. **Groups and component copies.** A group counts as one thing: its members are joined first. A component copy
   is made unique first (`make_unique`), so the other copies never change; the result replaces it as a plain
   item. Results made while editing inside a group stay in that group. The same rule for Round Corner, Stretch to
   area and Check solid > Fix.
2. **Which is first.** Union, Intersect, Split and Outer Shell run on the selection (order does not matter; with
   3+ selected, Union / Intersect go pairwise, Split needs exactly two). **Subtract and Trim always ask for two
   clicks** — the first click is the cutter — so a wrong order can't happen; a selection is ignored by them.
3. **Copy Along Path.** The selection's bottom-centre goes on the path; the original stays and is not counted;
   `10` = 10 copies from the path's start to its end (both ends included). Copies only **turn about the
   vertical** to follow the path seen from above (buildings can't tilt; models don't either, for the same look).
4. **Tag tool.** Works on buildings and models; clicking a group tags all its members; a sticker is skipped with a
   message (it follows its wall). No new tag fields on stickers or groups.
5. **Size and speed.** The Python twin is used in the app when `_core` is missing (house rule), not only in tests.
   Target with Rust: buildings at once; a 100k-triangle model cut in a few seconds (helper thread, busy message),
   thanks to the box guard (only triangles near the other solid enter the tree). The twin refuses when more than
   20 000 triangles would enter the tree: "This model is too big without the fast part (tools/build_rust.py)".
6. **What carries over.** The result keeps the **first** input's id, name, tag and paint (first click; for a
   selection, the lowest id). Stickers whose centre is still on the result's surface stay, the others are dropped
   (Ctrl+Z brings them back). Owned dimensions whose two points are still on the surface stay. A building joined
   with a model becomes a model with the building's wall / roof **colours**; its tiled photo textures are not
   carried (said in the status message).
7. **Curtain walls, lattices, pipes made on a building belong to it.** The project keeps an `attached` link
   (model id → building id; saved, part of undo): they move, turn, scale, mirror and delete with the building,
   like stickers. Moving the model alone just moves it. A pipe drawn in the air or on the ground belongs to nothing.

Also corrected: Hide is view state, not an undo step — *Show only this material* is brought back by Unhide like
any Hide.

## Order of work

Quick wins → Dimensions → Pipe / Copy Along Path → Curtain wall / Lattice → Solid Tools + Check solid → Round
Corner → menus → README → hidden-desktop check of the whole batch.

## Left to the builder

Icons (simple ones of our own, in the rail's style), default sizes not named here, exact snapping details, glass
look, how the red bad-edge display is drawn, test case choice, splitting the mixin if it gets long.
