# Who is working on what (Claude and Antigravity share this folder)

Read this first, and write your line here before you edit. One writer per file at a time.
Auto-sync commits every 5 minutes and live update ships each commit to installed copies, so every save must leave the app working.

## Done, 2026-12-29, by Claude (floor plan session): Floor plan from a picture, reviewed and fixed
- The whole feature had its final review; the fixes are in `planpic/` and `ui/floorplan_dialog.py`. New: `planpic/edits.py`
  (snapping hand-drawn walls, room names that stay, carrying a measured length over) and `planpic/plausible.py` (is it a plan?).
- The first size guess comes from door widths (`Scale.from_doors`, 0.85 m), else walls of 0.20 m. `Settings.wall_m = None`
  means "guess"; a number means the user said so.
- `gui.closeEvent` asks `floorplan_dialog.may_close(self)` before the app closes, only when the window was used.
- Door flips don't reach the 3D doors: the door designs have no hinge or swing option.

## Done, 2026-12-19, by Claude (tape measure session): the pencil shows parallel lines of the same length, and the angle
- New `ui/line_refs.py` (mixin `LineRefs`, in `ui/more_tools.PARTS`) and `tests/test_line_refs.py`. `_lr_point` moves the
  end of a piece to where it matches (hooks in `ui/inge_line.py`; walls: `_line_point`), `_lr_show` draws the dashes and the
  angle. `lineups` / `line_up` / `in_line`: in line with a corner of the shape under way. Corners, middles and held directions win. Preview actors: `preview_refs`, `preview_angle`, `preview_angle_label`.

## Done, 2026-12-19, by Claude (tape measure session): a picked guide looks picked
- A click did pick a guide, but it got duller than under the mouse. `tests/test_guide_select.py`. The actor `guides` holds
  only the guides that are neither picked nor under the mouse (`_guides_plain`); it is gone when there are none of those,
  so look in `project.guides`, not for the actor. `_guide_shown_ends(i)` says where guide i is drawn.
- Ctrl / Shift + click works on guides too; the view's hint says what is picked (`_label_chip_text`).

## Done, 2026-12-18, by Claude (tape measure session): the Tape Measure's lines look like SketchUp's
- New `ui/guide_look.py` (mixin `GuideLook`, a base of `SketchUpExtras`) and `tests/test_guide_look.py`. Guides are drawn
  in ONE place now, `SketchUpExtras.render_guides`; the Protractor's second copy (`_pg_render_3d_guides`) is gone.
- `_guide_dashes_show(name, lines, colour)` draws lines in dashes of 5 px on the screen; every view lays them out again
  at the start of a frame that looks from somewhere else (`_guide_dashes_follow`, in `gui.py`). The dragged guide is the
  actor `preview_guide`: a list that names the previews must name it too.
- `_show_preview` takes `line_width`, `label_text` and `label_size`; the other tools' previews are as before.
- View > Guide thickness (`set_guide_thickness`, setting `guides/thickness`): a line drawn with the guides takes its width
  from `_guide_wide(pixels)`, so it grows with them.
- `tools/build_package.py --no-updates` makes a setup of changes that are not pushed yet: its copy takes no live updates.
  Never use it for the setup that `publish_update.py --setup` uploads.

## Done, 2026-12-19, by Claude (map piece session): two walls in the same place no longer flicker
- `depth_order.py` (no Qt): a plain building surface is drawn a hair behind a painted one in the same place; of two
  paints the later wins. `Project._mesh_objects` sets `SceneObject.back`; whoever makes an actor from it calls
  `depth_order.place(actor, o.back)` (gui, live drag, Cut / Push/Pull preview, sheets' 3D picture; `ui/batch.py` keeps
  it). `MainWindow._pick` finds the wall that is seen. Keep the ground further back than `PLAIN` steps.
  Tests: `tests/test_shared_wall_paint.py`.

## Done, 2026-12-19, by Claude (line pins session): a wall under Push/Pull follows the mouse smoothly
- Same behaviour and picture, only faster. `push_path.py` (no Qt) keeps the shapes of one drag and places the corners
  between two of them; `ui/smooth_push.py` (mixin `SmoothPush`, a base of `FaceTools`) looks ahead between frames. Where the
  mouse rests, at level snaps and for the change itself the shape is worked out in full. `win.synchronous` = always in full.
- `ui/cuttools._live_actor` and `gui._move_live_lines` give the live surfaces and lines a new mesh instead of making the
  actors again. **If you make the drawn lines depend on something new, add it to `gui._live_lines_key`.**
  Tests: `tests/test_smooth_push.py`.

## Done, 2026-12-19, by Claude (line pins session): object snap is always on
- The owner had the OSNAP button removed; F3 and the typed `osnap` / `os` went with it, so nothing in the window turns it
  off. Don't add a switch again. `win.osnap_on` stays, for tests only. F3 is free.
- Models snap at their own corners, never at the box round them (`model_snap.py`, no Qt). On the ground: the edges of
  the foot, or of a flat face (`CadTools._model_plan_snap`; Move's drag uses it too). In 3D: models of over 2,000 points
  are in `_pp_scene_snap()` only as their boxes (Push/Pull's level snap still reads those); for a point of the view use
  `_pp_scene_near(x, y)`, which has the real sharp edges of the models under the mouse. A flat face's Center is its own
  middle. Tests: `tests/test_osnap_always_on.py`, `tests/test_model_snap.py`.

## Done, 2026-12-18, by Claude (line pins session): every new line shows a start pin and a finish pin
- New `ui/line_pins.py` (mixin `LinePins`, in `ui/more_tools.PARTS`) and `tests/test_line_pins.py`. One-line hooks in
  `ui/inge_line.py` (`_il_add`, `_il_show`), `ui/more_drawing.py` (`_md_finish_line`, `_md_show_line`), `gui.py`
  (`_cancel_drawing` drops `preview_pins`) and `line_erase.erase_piece` (keeps the source). Lines the Line / 3D Line
  tools make get `source = lines3d.DRAWN` ("lines:drawn"); their points show as round dots inside the line's own
  actor (so they move, hide, fade and undo with it). A new tool that draws lines: set `m.source = lines3d.DRAWN` and
  call `self._lp_preview(points)` while drawing. A command that remakes a drawn line with `swap_models` should pass
  `source=m.source` to keep the pins. Lines from other commands (cuts, edges, DXF, curves) get no pins on purpose.

## Done, 2026-12-18, by Claude (map piece session): copy a piece of the map, paste it on faces, it stays when moved
- `map_piece.py` (no Qt) and `ui/map_piece_tool.py` (tool Copy Map Piece, mode `mappiece`, MAPPIECE). Paint Bucket
  Alt+click on the map now copies the piece clicked (a roof: the patch of one colour); clicking a face pastes it.
- A pasted piece is `SurfaceTexture.pinned`; `Building.tex_frame` follows the building's moves, turns, scales, mirrors
  and copies (`_transform_building`, `_apply_pose`). Only buildings given a piece get a frame. Both are saved.
- A function that moves a building some new way must compose its frame (`map_piece.composed`), or a pasted piece slides.
- As IngeTrazo's Paint (the owner, 12-18): copying a face with a piece takes the piece; Ctrl / Ctrl+Shift / Shift
  and a closed group paste it on the matching faces (`MapPiecePart.paste_map_piece_on`). `inge_paint._ig_tex_key`: pieces
  match by name. Position Texture (4 pins) on a pasted piece starts the pins where it lies and keeps it glued
  (`TexturePositionTools._texpos_glue`, `map_piece.frame_to_face`).
- 12-18 later: the whole map copied (a click on the map) now pastes on walls too: a wall takes the photo of its
  building's place (`map_piece.piece_for_face` / `_place_triangles`). The Textures box (`ui/paint_textures.py`) has
  No texture first: `use_no_texture` turns on IngePaint's Default, so faces clicked lose their paint.
  On a 3D model Default brings back the part's own texture from its file (Ctrl the whole model, Shift every copy;
  a group: its models too) — `IngePaint._ig_default_on_model`, `_paint_group`. Maps and photos are left alone.
  `MeshPart.orig` = the part before it was first painted: set by `design_materials.painted(..., remember=True)` /
  `remembered` in the user's paint paths, read by `unpainted`; saved as part row `orig` + arrays `vr<i>`/`fr<i>`/
  `uvr<i>` (projectzip, presets check them). A new way of painting a model should pass remember=True.
  No texture is a button to the right of the Textures grid, "No texture (Default)" (the owner's drawing).
  Tests: `tests/test_map_piece.py`.

## Done, 2026-12-18, by Claude (icon styles session): the tool icons redrawn to look like SketchUp's
- The owner chose full SketchUp colour (option C of three): blue-grey faces, red for what moves, yellow pencil, pink
  eraser, red/green/blue axes; outlines stay the theme colour (currentColor) so light and dark both read.
- `tools/draw_tool_icons.py` draws all 56 tool icons (with fillet, guide-point, geopath, terrain-platform) from parts with a role (face, act, pencil...) and one colour table
  (ROLES). New icon: add it to TOOLS there and run `python tools/draw_tool_icons.py`. File names did not change.
- The tool bar's Sun (`gui.py`, sun_act) and the Large Tool Set's Make Component use their own `su-sun` and
  `su-make-component`; the side panel buttons (`ui/tray.py` PANELS and scene_act) use `panel-*` (73 icons in all).
  The old plain Tabler files (list-tree, palette, sun, components...) stay for the menus and other places using them.
- Colours in the Textures box (owner's sketch, 18 Dec): `ui/paint_textures.py` COLOURS (20 plain colours) + More…
  under the pictures, in a wrapping `_FlowLayout`; `use_paint_colour(rgb)` paints via `_set_colour_material`; the
  colour painting stays pressed (`_ptx_sync_none` / `_ptx_colour_now`). Tests in `tests/test_paint_textures.py`.
- Paste on a roof that is not selected (owner, 19 Dec): B with a texture already held still opens in copy mode, but a
  click on a face with no paint pastes (`IngePaint._ig_pastes_instead`, used by `gui._paint_click`); before, it took
  Default and the next click took paint off. Choosing any material ends No texture. Ctrl+Shift+V with nothing selected
  uses the thing under the mouse (`MapPiecePart._paste_targets`). Tests: `tests/test_paint_paste_unselected.py`.

## Done, 2026-12-17, by Claude (second session): IngeTrazo's tools first, and batch 5
The owner finds the app hard to use because it shows too much. Keep the everyday tools short; new extras go under More.
- Short menu and tool bar: `ui/simple_menu.py` (LAYOUT says what shows where; what isn't named goes under "More" by
  itself) and `ui/simple_tools.py` (RAIL). The window's real menus are not changed. Rename a command: rename it in
  LAYOUT too (`tests/test_batch5_window.py` tells). Window > Short menu and tool bar switches it off.
- Section Box (`ui/section_box_part.py`), Split with Plane, Split at the Section Plane, Split into Pieces, Edit 3D Text,
  North, Oblique Projection, templates, New window, Save the selection as a design, Show only this tag (`batch5.py`, `ui/batch5_part.py`).
- Tool icons are drawn by `tools/draw_tool_icons.py` (theme colour plus orange): change them there, not in the SVG files.

## Being built now, 2026-12-17, by Claude: what is still missing from SketchUp, SketchCraft and IngeTrazo
Taken over from Antigravity's audits (they stopped at the monthly spending limit). Please do not start these again:
- Files: IFC export, FBX export, a web page of the model, the section cut as SVG/DXF, SVG import.
- Editing: Cut, Paste in Place, repeat the last command, swap a component, ellipse, smooth curve, round or cut one corner.
- Measuring: report to CSV, radius / diameter / angle dimensions, volume, cut list and cutting plan, 3D-print check.
- Looks and control: ambient occlusion, watermark, saved styles, colour by tag, sun study, own shortcut keys, scripts.
They come in as new files; the layout of the window stays as it is.

## Done, 2026-12-17, by Aniq's session: Explode works on buildings
- Ctrl+Shift+G on a building: walls and roof become one solid with loose faces and edges (`Building.exploded`,
  `loose_faces.py`); Make Whole puts it back. Tests: `tests/test_explode_building.py`.
- The Eraser has two rules in `ui/erase_edges.py`, keep both: a building that is not exploded loses only the line
  (`line_erase.py`); an exploded one loses the edge with its faces (`face_pick.without`).

## Done, 2026-12-16, by Claude: the new SketchUp tools are wired into the window
Freehand, Arc, Pie, Outliner, Two-Point Perspective, Hidden Objects and the Fog panel are connected in `gui.py`,
`ui/su_keys.py` and `ui/sketchup_extras.py`. Tests: `tests/test_su_new_tools.py`. Do not wire them in again.
- Hide / Unhide from the Outliner and from the Edit menu share one history (`_su_hidden_stack` is `_hide_history`).
- `_shift_held` was defined twice; the copy in `ui/mappaint.py` is gone. `tests/test_window_parts.py` catches such
  clashes: run it after adding any window method.

## Done, 2026-12-16, by Claude: Follow Me with your own shape, and three fixes
- `followme.py` (geometry) and `ui/followme_own.py` (the tool). Tests: `tests/test_followme_own.py`.
- Manual Framing Builder: Array never worked from the window (it asked for the selection through a method that does not
  exist). Use `win._selection()` for what is selected.
- `test_mainwindow_manual_framing_e2e` froze the whole test run: it closed a changed design, and the question "save?"
  waited for ever. A test that closes a window sets `win._may_close = lambda: True` first.

## Done, 2026-12-16, by Claude: equal-sided Polygon and dashed Back Edges
- `ui/ngon.py` (tool mode `ngon`; it shares the Circle's clicks) and `ui/back_edges.py` (K; no longer the X-ray style).
  Tests: `tests/test_ngon_back_edges.py`.
- `tests/test_su_panels.py` belongs to Aniq's session today: leave it alone.

## Done, 2026-12-16, by Claude: Add Detail, Flip Edge and Toggle Terrain
- `terrain_edit.py` + `ui/terrain_tools.py` (modes `adddetail`, `flipedge`); `mapheights.py` + `ui/maplayer.py`
  (`project.map_terrain`, action `terrain_act`). Tests: `tests/test_terrain_edit.py`.

## Done, 2026-12-16, by Claude: faster clicks and edits in big designs (for Antigravity to know)
- 2,000 buildings: a click 0.29 -> 0.10 s, an edit with its undo 0.86 -> 0.38 s. Tests: `tests/test_edge_blocks.py`.
- `ui/edge_blocks.py` (edges) and `outlines.extrude_buildings(..., kept)` (walls and roofs) keep one piece for each
  building and know a change by the OBJECT: never change a polygon, Solid or RoofPiece in place, always put a new one
  on the building (as all the code does now), or the old shape stays on the screen.
- The Outliner is made again only when it shows (`_outliner_follow`). After a change call `_tree_timer.start()` or
  `_outliner_follow()`, not `refresh_outliner()`.
- Your protractor dial (Protractor, Rotate, Rotated Rectangle): a mouse move takes 14 to 17 ms at 2,000 buildings, fine.
  The 4-pin texture and image-on-a-face tools were not timed.

## Pictures of the pieces ship with the app (Aniq's session, 2026-12-16)
- `postterra_sketchmapper/icons/design_pictures/` holds a picture of every piece, so the Designs panel and the 3D
  Warehouse open at once. Each is stamped with the code it was drawn from.
- After adding a piece or changing how one looks, run `python tools/draw_design_pictures.py` (about 30 s) and commit
  what it wrote. If you forget, the app draws that piece itself as before (slower) and a test says so.
- Building a piece's shape for a tile goes to a second process (`ui/tile_worker.py`), so the window never waits.

## Done, 2026-12-16, by Claude: six faults and safe saving
- `ui/safe_save.py` (mixin `SafeSave`): Ctrl+S goes to `project.file_path`, `save_project_as()` (Ctrl+Shift+S) asks;
  `name.backup.ptsm`; `Autosaver`, started only by `gui.main`. Tests: `tests/test_safe_save.py`.
- What replaces the design must ask first: `if not self._may_close(name): return`.
- A new list kept in the file but not in an undo step that counts (as scenes and guides are) goes in
  `Project._side_state()`, or closing gives no warning. A new top-level key still goes in `KNOWN_KEYS`.
- `dims_follow.py`: dimensions follow a building that changes shape, from `checkpoint()` and `_rebuild()`.
- `ui/tag_dashes.py`: the dash style of a tag in the 3D view.

## Pushing: to `origin` only (asked for by Aniq's session, 2026-12-16)
- Push to `origin` (Anthony03s/postterra-sketchmapper) only. Aniq's auto-sync copies it to Aniq's own copy.
- Do not push the same work to Aniq's copy separately: it arrives there as a second commit and that sync gets stuck.

## Open, for Antigravity: make Fog fade with distance
File: `ui/sketchup_pro_panels.py`, `_supro_apply_fog`. Today it only recolours the sky and the ambient light: far
buildings look the same with Fog on and off.
Done means:
- things before Start are clear, things past End are the fog colour, and it changes smoothly between them;
- the buildings, the ground, models with pictures on them and scan points all fade;
- turning Fog off gives back exactly the old picture;
- a test compares the pixels of a near and a far building with Fog on and off;
- orbiting stays as fast with Fog off.
Edit only that file and its test. Write here when you start and when you finish.

## Claude keeps: full test run, checking what the other sessions changed, merging Aniq's branches, the setup installer
