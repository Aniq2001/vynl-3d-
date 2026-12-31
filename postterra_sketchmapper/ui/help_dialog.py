"""Searchable User Manual & Keyboard Shortcuts Help Page (100% offline, PySide6).

Provides:
- ``MANUAL_SECTIONS``: structured manual content for all 7 guide sections.
- ``SHORTCUT_GROUPS``: structured keyboard & mouse shortcut groups.
- ``CAD_COMMANDS_GUIDE``: structured quick reference for CAD Command Bar commands.
- ``HelpDialog``: resizable, theme-aware (Light / Dark / High Contrast) manual &
  keyboard shortcuts dialog with instant live search across all sections,
  shortcuts, and CAD commands.
- ``open_help_dialog(win=None, *, tab="manual", query="")``: opens/raises a single
  reusable ``HelpDialog`` instance on *win* (``win._help_dialog``), switches to
  *tab*, and optionally applies *query*.
"""
from __future__ import annotations

from html import escape
import re
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import theme as th

# ---------------------------------------------------------------------------
# Structured Manual Data (exported for UI rendering & automated QA tests)
# ---------------------------------------------------------------------------

MANUAL_SECTIONS: list[tuple[str, str, str, list[dict[str, Any]]]] = [
    (
        "quickstart",
        "Quick Start & Interface",
        "Opening scans, 4-step workflow, viewport camera, views, scenes, groups & themes",
        [
            {
                "title": "4-Step Guided Workflow",
                "badge": "WORKFLOW",
                "intro": (
                    "The step bar along the top guides every project from raw data to final delivery. "
                    "Switch steps anytime with Alt+1 through Alt+4."
                ),
                "items": [
                    "<b>1 · Open file</b> ([[Alt+1]]): Open LAS/LAZ point clouds, KITTI / CloudCompare .bin scans, "
                    "OBJ/PLY/GLB/STL 3D meshes, DXF/DWG drawings, GeoTIFF aerial photos, or floor plan images. "
                    "Large survey coordinates are automatically recentered cleanly.",
                    "<b>2 · Buildings</b> ([[Alt+2]]): Detect building outlines from a scan or mesh, clean up heights, "
                    "build 3D solid blocks, or start from an empty scene ([[Ctrl+N]]) and draw buildings directly.",
                    "<b>3 · Stickers &amp; Materials</b> ([[Alt+3]]): Apply tiled wall/roof materials, copy projected "
                    "map textures ([[B]] + [[Alt+Click]]), or place photo/text stickers onto any wall or roof.",
                    "<b>4 · Export</b> ([[Alt+4]]): Export 3D models (GLB, OBJ), CAD/GIS outlines (DXF, GeoJSON, KMZ), "
                    "drawing sheets, screenshots, or save the complete SketchMapper project ([[Ctrl+S]]).",
                ],
                "tip": (
                    "Drag-and-drop any scan, 3D model, image, or project file straight onto the 3D viewport to open "
                    "or import it immediately."
                ),
            },
            {
                "title": "Viewport Camera & Split Views",
                "badge": "CAMERA",
                "intro": "SketchUp-familiar mouse navigation works inside every tool without losing your active tool.",
                "items": [
                    "<b>Zoom</b>: Scroll the [[Mouse Wheel]] toward the cursor with unlimited travel (passes cleanly "
                    "through walls and faces), or use Zoom tool ([[Z]]), Zoom Extents ([[Shift+Z]]), Zoom Selection "
                    "([[Shift+W]]), and Zoom Window ([[Ctrl+Shift+W]]).",
                    "<b>Orbit</b>: [[Middle-drag]] orbits smoothly around the exact 3D point under the cursor. "
                    "Left-drag on empty background orbits too. Hold [[Alt]] in Orbit ([[O]]) for free gravity-free tilt.",
                    "<b>Pan</b>: [[Shift+Middle-drag]] or [[Right-drag]] slides the camera in any tool (or press [[H]]). "
                    "[[Double-click Middle]] centers the view on the point under the cursor.",
                    "<b>Multi-View Layouts &amp; Two-Point Perspective</b>: Switch instantly between <b>3D</b> ([[Ctrl+1]]), "
                    "<b>Plan + 3D</b> ([[Ctrl+2]]), and <b>3 Views</b> ([[Ctrl+3]]). Use <b>View › Camera › Two-Point "
                    "Perspective</b> (<code>TWOPOINT</code> / <code>2PP</code>) to level the horizon so all vertical edges "
                    "stay razor-straight. Press [[V]] for Top / Plan view, [[K]] for Back Edges (dashed), [[Shift+P]] for "
                    "points, and [[Shift+O]] for edges.",
                ],
                "tip": (
                    "Need maximum canvas space? Toggle the left panels with [[Ctrl+B]] and right panels with "
                    "[[Ctrl+Alt+B]], or enter Present Mode with [[F5]]."
                ),
            },
            {
                "title": "Scene List, Layers, Groups, Locking & Themes",
                "badge": "ORGANIZE",
                "intro": "Keep complex architectural models organized with SketchUp-style hierarchy and non-destructive controls.",
                "items": [
                    "<b>Scene List</b>: Select items, click checkboxes to hide/show, double-click to rename, or right-click "
                    "to Zoom To, Lock/Unlock, Duplicate ([[Ctrl+D]]), or Delete ([[Delete]]).",
                    "<b>Groups &amp; Components</b>: Bundle items into a Group ([[Ctrl+G]]) or reusable Component ([[G]]), "
                    "Explode ([[Ctrl+Shift+G]]), or Merge solids into one ([[Ctrl+J]]). Lock ground photos or reference "
                    "layers so you never accidentally move them.",
                    "<b>Themes &amp; Glass Studio</b>: Switch between Light, Dark, High Contrast, and custom Liquid Glass "
                    "presets from the top bar theme button or <b>View › Theme studio…</b>.",
                    "<b>Customize Icons &amp; Size (px)</b>: Resize Drawing Tools and Panel Icons live from "
                    "<code>12 px</code> to <code>36 px</code>, drag-and-drop or pin favorite icons to the top, show or "
                    "hide individual tools and panels, or add extra SketchUp tools to the bar. Open anytime by "
                    "<b>Right-clicking any icons bar</b> (Drawing Tools or Panel Icons), choosing "
                    "<b>☰ View › Tool bar › Customize icons &amp; size…</b>, searching <i>Customize icons</i> in "
                    "<b>Find a tool…</b> ([[Ctrl+K]]), or opening <b>Theme studio › Layout</b>.",
                    "<b>Full Undo / Redo</b>: Every modeling, roof, texture, and transform action supports single-step "
                    "Undo ([[Ctrl+Z]]) and Redo ([[Ctrl+Y]]).",
                ],
                "tip": (
                    "Press [[Ctrl+K]] or [[Shift+S]] to search all tools &amp; actions from the top bar, or "
                    "[[Ctrl+Space]] to jump straight to the CAD Command Bar."
                ),
            },
            {
                "title": "SketchUp Pro Workspace, Outliner, Fog & Tag Folders",
                "badge": "SKETCHUP PRO",
                "intro": (
                    "Full SketchUp Pro workspace parity with all 38/38 Large Tool Set tools enabled, collapsible "
                    "Default Tray panels, hierarchical Outliner, atmospheric Fog, Tag Folders, and Hide/Unhide controls."
                ),
                "items": [
                    "<b>One-Click SketchUp Workspace Layout</b>: Choose <b>View › Toolbars › SketchUp layout</b> or type "
                    "<code>SKETCHUP</code> (<code>SKETCHUPMODE</code>) to display SketchUp's complete <b>38/38 Large Tool Set</b> "
                    "and collapsible <b>Default Tray</b> together.",
                    "<b>Outliner Panel</b> (<code>OUTLINER</code>): Inspect and navigate a live hierarchical tree of every "
                    "<b>Group, Component, Building, and 3D Model</b>. Filter instantly with the search box, expand or collapse "
                    "branches, double-click to edit groups or zoom, and right-click for Edit Group, Hide/Unhide, Lock/Unlock, "
                    "Explode, Zoom To, or Delete.",
                    "<b>Fog Panel</b> (<code>FOG</code>): Add atmospheric distance fog to the 3D viewport. Toggle "
                    "<b>Display Fog</b>, tune Start and End distance sliders, match the viewport background or pick a custom "
                    "fog color—all saved automatically in your project.",
                    "<b>Tag Folders &amp; Dashes</b> (<code>TAGFOLDER</code>): Organize Tags into collapsible <b>Tag Folders</b> "
                    "with a one-click folder eye icon to show/hide entire tag groups together, and assign per-tag <b>Dashes</b> "
                    "line styles (<code>Default</code>, <code>Dashed</code>, <code>Dotted</code>, <code>Dash-Dot</code>, "
                    "<code>Long Dash</code>).",
                    "<b>Hide / Unhide &amp; View Hidden Objects</b>: Hide selected items via <b>Edit › Hide</b> (<code>HIDE</code>), "
                    "restore them via <b>Edit › Unhide › Selected / Last / All</b> (<code>UNHIDE</code> / <code>UNHIDEALL</code>), "
                    "and toggle <b>View › Hidden Objects</b> to preview hidden geometry as translucent ghosts.",
                ],
                "tip": (
                    "Combine <b>Two-Point Perspective</b> (<code>TWOPOINT</code> / <code>2PP</code>), <b>Shadows</b>, "
                    "and <b>Fog</b> for crisp architectural elevation presentations."
                ),
            },
            {
                "title": "Extensions, Plugin Manager & Python Console",
                "badge": "EXTENSIONS",
                "intro": (
                    "Extend PostTerra SketchMapper 100% offline with built-in SketchUp-equivalent extensions, "
                    "custom Python plugins (<code>.ptx</code>, <code>.zip</code>, <code>.py</code>), and an "
                    "interactive Python Console (SketchUp Ruby Console equivalent)."
                ),
                "items": [
                    "<b>Extension Manager</b> (<b>☰ Extensions › Extension Manager…</b>): Search, filter by category, "
                    "and hot-enable or disable built-in and user plugins live—changes immediately update the "
                    "<b>☰ Extensions</b> menu and CAD command autocomplete.",
                    "<b>Install Custom Python Plugins</b> (<b>☰ Extensions › Install Extension…</b>): Install packaged "
                    "<code>.ptx</code> or <code>.zip</code> plugin archives (<code>manifest.json</code> + "
                    "<code>plugin.py</code>) or standalone <code>.py</code> scripts. SketchUp <code>.rbz</code> Ruby "
                    "archives are detected safely with guidance on built-in Python equivalents.",
                    "<b>Built-in SketchUp-Equivalent Extension Pack</b>: Ships ready out of the box with "
                    "<b>Check and Fix Solids</b> (Check Solid / Fix Solid), <b>Round Corners</b>, "
                    "<b>Pipe &amp; Copy Along Path</b>, <b>Curtain Wall &amp; Lattice</b>, "
                    "<b>Building Parts</b> (<code>ARRAYGRID</code>, <code>DIVIDEEDGE</code>, "
                    "<code>LOUVRES</code>, <code>DROPGC</code>), <b>Tidy the Model</b> (<code>CLEANUP3</code>), "
                    "<b>Selection Helpers</b> (<code>INVERTSEL</code>), and <b>Material Takeoff</b> "
                    "(<code>TAKEOFF</code> — exact m² / m³ areas &amp; volumes with CSV export).",
                    "<b>Developer Tools &amp; Python Console</b> (<b>☰ Extensions › Developer › Python Console…</b>): "
                    "Run Python scripts live against pre-bound <code>win</code>, <code>project</code>, "
                    "<code>api</code>, and <code>np</code> (press [[Ctrl+Return]] to execute and auto-refresh the 3D "
                    "view), or click <b>Create Sample Plugin…</b> to scaffold a working starter extension.",
                ],
                "tip": (
                    "Search <i>Extension Manager</i>, <i>Install Extension</i>, or <i>Python Console</i> anytime in "
                    "<b>Find a tool…</b> ([[Ctrl+K]])."
                ),
            },
        ],
    ),
    (
        "modeling",
        "Drawing & SketchUp 3D Modeling",
        "All 38/38 SketchUp Large Tool Set tools: Freehand, Arc, Pie, Push/Pull, Offset, Move/Rotate/Scale, Guides & VCB",
        [
            {
                "title": "Drawing Shapes & Faces",
                "badge": "DRAW",
                "intro": "Draw buildings on the ground plane or sketch directly on any existing wall or roof face.",
                "items": [
                    "<b>Select</b> ([[Space]]): Click to select; [[Ctrl+Click]] adds, [[Shift+Click]] toggles, "
                    "[[Ctrl+Shift+Click]] removes. Drag left-to-right for Window Select (fully inside) or "
                    "right-to-left for Crossing Select (anything touched).",
                    "<b>Line</b> ([[L]]): Split any wall or roof face edge-to-edge, or draw a closed ground outline. "
                    "Press [[R]] while drawing on a wall to run a level band around every wall.",
                    "<b>Rectangle</b> ([[R]]): Click two corners or type exact <code>width,height</code> (e.g. "
                    "<code>8,12</code>). Hold [[Alt]] at the first click to draw from center; press [[Tab]] for a rotated rectangle.",
                    "<b>Circle</b> ([[C]]), <b>Curve / 2-Point Arc</b> ([[A]]), <b>3-Point Arc</b>, <b>Polygon</b> "
                    "([[Shift+L]]): Type <code>24s</code> for segments or <code>5r</code> for arc radius. While drawing a "
                    "Polygon, press [[A]] for curved sides and [[L]] for straight sides; press [[Enter]] to finish.",
                    "<b>Freehand</b> (<code>FREEHAND</code>), <b>Arc (Center-Point)</b> (<code>ARC</code> / "
                    "<code>ARCCENTER</code>), <b>Pie</b> (<code>PIE</code>): All <b>38/38 SketchUp Large Tool Set</b> tools "
                    "are live! Drag-draw organic outlines on the ground or faces with <b>Freehand</b> (or click points + "
                    "[[Enter]]); click center, start radius, and sweep angle (e.g. <code>90</code>, <code>180</code>, "
                    "<code>-45</code>, <code>24s</code>) with <b>Arc (Center-Point)</b> or close a wedge solid instantly "
                    "with <b>Pie</b>.",
                ],
                "tip": (
                    "Just start typing numbers while drawing or right after any drag—values flow directly into the "
                    "Measurements / Command box (VCB) just like SketchUp."
                ),
            },
            {
                "title": "3D Sculpting: Push/Pull, Offset, Transform, Cut & Eraser",
                "badge": "3D EDIT",
                "intro": "Turn 2D footprints and split faces into detailed 3D architecture with exact precision.",
                "items": [
                    "<b>Push/Pull</b> ([[P]]): Drag walls in/out (the roof stays; select a roof first to push or pull it), then type an exact distance (e.g. "
                    "<code>3.2</code>). Tap or hold [[Ctrl]] to Copy-Pull a fresh segment leaving the original edge line.",
                    "<b>Offset</b> ([[F]]): Click a face, move inward/outward, and click or type the exact offset distance.",
                    "<b>Move</b> ([[M]]), <b>Rotate</b> ([[Q]]), <b>Scale</b> ([[S]]): Tap [[Ctrl]] in Move/Rotate to "
                    "create a copy, then type <code>x5</code> or <code>/5</code> for instant linear or radial arrays. "
                    "In Scale, type a factor (<code>1.5</code>) or exact target length with unit (<code>10m</code>). "
                    "In Rotate, type degrees (<code>30</code>) or roof slope (<code>3:12</code>).",
                    "<b>Follow Me, Cut/Slice &amp; Eraser</b>: Use <b>Cut</b> ([[U]], [[Tab]] cycles shape) to punch "
                    "openings through walls; <b>Follow Me</b> to sweep profiles along edges; <b>Eraser</b> ([[E]]) to "
                    "delete ([[Ctrl+Click]] softens edges, [[Alt+Click]] hardens/shows edges, [[Shift+Click]] hides).",
                ],
                "tip": (
                    "Use <b>Text</b> ([[X]]) to place 3D callout labels and <b>Section</b> ([[Y]]) to slice open "
                    "buildings and inspect interior rooms."
                ),
            },
            {
                "title": "Tape Measure, Guidelines & Axis Inference Locks",
                "badge": "PRECISION",
                "intro": "Lay out exact structural reference lines and lock any tool cleanly to X, Y, or Z axes.",
                "items": [
                    "<b>Tape Measure &amp; Guidelines</b> ([[T]]): Click two points to measure distances with exact "
                    "3D corner, midpoint, edge, and face snapping. Tap [[Ctrl]] to toggle <b>Guide Mode</b>—drag "
                    "parallel from any wall, roof edge, or corner (upward [[+Z]] or sideways into open air), then "
                    "type the exact offset distance (e.g. <code>2.5</code> or <code>120cm</code>) and press [[Enter]].",
                    "<b>Live 3D Inference Pinpoint Dots</b>: Hovering with Tape Measure, Dimension, Line, Rectangle, "
                    "Polygon, Circle, Arc, Protractor, Move, Rotate, Push/Pull, Cut, Text, or Import Image on Face "
                    "displays a live color-coded SketchUp pinpoint dot &amp; badge—<b>Endpoint</b> (green), "
                    "<b>Midpoint</b> (cyan), <b>On Edge</b> (red), <b>On Face</b> (blue), <b>Intersection</b> (dark), "
                    "and <b>Center</b> (sky blue)—snapping clicks to the exact 3D coordinate. It is always on.",
                    "<b>Fine Snap Increments</b>: The <b>Drawing › Snap</b> dropdown offers fine precision steps from "
                    "<code>0.01 m</code> to <code>1 m</code> (default <code>0.05 m</code> / 5 cm) plus <code>Off</code>, "
                    "so Push/Pull walls, roofs, and drawn outlines step smoothly in 5 cm increments (or down to 1 cm) "
                    "without coarse jumps. Toggle anytime with [[F9]] (SNAP).",
                    "<b>Live 3D &ldquo;On Face&rdquo; Protractor &amp; Rotate Gizmo</b>: Hovering with <b>Protractor</b>, "
                    "<b>Rotate</b> ([[Q]]), or <b>Rotated Rectangle</b> shows a live color-coded 3D compass dial that "
                    "auto-aligns to any face—<b>Blue</b> (horizontal), <b>Green</b> (Y wall), <b>Red</b> (X wall), or "
                    "<b>Black</b> (sloped roof). Hold [[Shift]] to lock the current plane, press arrow keys for "
                    "Red/Green/Blue/Auto, and type angles (<code>30</code>) or slopes (<code>4:12</code>) to place "
                    "true 3D angled guidelines directly on vertical walls and sloped roofs.",
                    "<b>Arrow Key Axis Locks</b>: Press [[Right Arrow]] to lock Red (X), [[Left Arrow]] to lock Green "
                    "(Y), [[Up Arrow]] to lock Blue (Z / vertical), and [[Down Arrow]] to release the lock.",
                    "<b>Held Inference Locks</b>: Hold [[Shift]] during a Move drag or [[Shift]]/[[Alt]] while drawing "
                    "a Line/Polygon to lock to the dominant axis until released.",
                    "<b>CAD Drafting Toggles</b>: Toggle Grid ([[F7]] GRID), Ortho "
                    "([[F8]] ORTHO), and Snap ([[F9]] SNAP), or type exact coordinates like <code>10,5</code>, "
                    "<code>@3,4</code>, or <code>@10&lt;30</code>.",
                ],
                "tip": (
                    "Clear all construction guidelines anytime via <b>Edit › Delete Guides</b>."
                ),
            },
        ],
    ),
    (
        "roofs",
        "Manual & Complex Roof Design (SketchUp Guide)",
        "Automatic Straight-Skeleton Hip, Dutch Gable, Multi-Tier, Draw Wing, Extrude Profile, Split Face & Dormers",
        [
            {
                "title": "Automatic Complex Roofs (1-Click Presets)",
                "badge": "AUTO ROOFS",
                "intro": (
                    "Press [[Shift+R]] to open the Roof tool bar. Choose any roof chip (or press [[Tab]] to cycle "
                    "presets) and click any building—complex footprints are solved automatically."
                ),
                "items": [
                    "<b>Hip (Straight-Skeleton)</b>: Automatically computes true geometric Straight-Skeleton ridges, "
                    "hips, and valleys on complex <b>L, T, U, H, cross, and courtyard</b> footprints!",
                    "<b>Dutch Gable</b>: Combines a lower hipped skirt with a recessed upper gable and triangular gablets.",
                    "<b>Multi-Tier (Double Roof)</b> (<code>MULTITIER</code>): Builds an overhanging lower hip skirt, "
                    "vertical clerestory band, and overhanging upper hip cap in one click.",
                    "<b>All Parametric Presets</b>: Gable, Hip, Dutch Gable, Multi-Tier, Shed, Mansard, Gambrel, "
                    "Butterfly, Saw-tooth, and Flat—all cleanly editable with live orange handles.",
                    "<b>Match the photo on the roof</b>: click a roof in <b>Select</b> and it shows a dot on every "
                    "corner. Drag a dot, or a line such as the ridge, onto the ridge you see in the photo: the photo "
                    "stays where it is. Hold [[Alt]] for straight up or down, or type the distance.",
                ],
                "tip": (
                    "After placing any automatic roof, drag the orange ridge handle up/down or sideways, drag any eave "
                    "edge outward for overhang, or type an exact pitch (<code>30°</code>) or rise (<code>2.5</code>) "
                    "in the Measurement box."
                ),
            },
            {
                "title": "Manual SketchUp Roof Sculpting (Real-Life Complicated Roofs)",
                "badge": "MANUAL SCULPT",
                "intro": (
                    "Construct multi-wing, multi-height, cross-gable, mixed hip+gable, porch-shed, and cantilevered "
                    "modern roofs piece by piece—just like real SketchUp!"
                ),
                "items": [
                    "<b>1. Draw Wing</b> (<code>ROOFWING</code> / <code>MANUALROOF</code>): Pick the <b>Draw Wing</b> "
                    "chip, click polygon corners anywhere on top of a building, porch, garage, bay window, or upper "
                    "story (snaps to corners, eaves &amp; guides), then press [[Enter]] or double-click. Choose wing "
                    "type (<b>Gable, Hip, Shed, Half-Hip, Flat</b>), Pitch, Overhang, Eave Z, and click <b>Flip / Turn</b> "
                    "to aim the slope edge. Stack unlimited mixed-height wings freely!",
                    "<b>2. Extrude Profile</b> (<code>ROOFEXTRUDE</code>): Pick <b>Extrude Profile</b> to draw a real "
                    "3D vertical roof cross-section and Push/Pull it horizontally: (a) click two span endpoints across "
                    "a gable wall or porch width, (b) move up (or type rise) and click to set roof height (choose "
                    "<b>Gable</b>, <b>Cantilever Shed</b>, or <b>Butterfly</b>), (c) drag along the building length "
                    "(or type exact depth + [[Enter]]) to extrude!",
                    "<b>3. Split Face + Fold / Pull (Autofold)</b> (<code>ROOFSPLIT</code>): Pick <b>Split Face</b> "
                    "and click two points across any roof face to cut a ridge, valley, or fold line. Then switch to "
                    "<b>Fold / Pull</b> (Autofold) and drag any roof vertex or ridge edge upward ([[+Z]]) or sideways "
                    "(or type an exact distance) to sculpt custom pitches!",
                    "<b>4. Manual Wall-Triangle Push/Pull Roof Carving</b>: Draw [[L]] (<b>Line</b>) diagonals on a "
                    "gable wall using live <b>Endpoint / Midpoint / On Edge</b> snapping, then use [[P]] "
                    "(<b>Push/Pull</b>) to push each upper triangle cleanly back to the opposite wall—inward pushes "
                    "auto-clamp cleanly to carve watertight gable or shed roofs, and you can Push/Pull the resulting "
                    "sloped roof faces and eaves outward.",
                ],
                "tip": (
                    "Each Draw Wing or Extrude Profile creates an independent 3D Roof object that you can Move ([[M]]), "
                    "Rotate ([[Q]]), Duplicate ([[Ctrl+D]]), paint with Projected Map Textures, and walk on in Present Explore."
                ),
            },
            {
                "title": "Dormers, Hip Dormers, Cupolas & Eaves Control",
                "badge": "ADD-ONS",
                "intro": "Add architectural roof details with automatic surface snapping and live translucent previews.",
                "items": [
                    "<b>Gable Dormer &amp; Hip Dormer</b> (<code>DORMER</code> / <code>DORMER HIP</code>): Pick "
                    "<b>Dormer</b> or <b>Hip Dormer</b>, adjust Width, Depth, and Height in the Roof bar (or type "
                    "<code>width,height</code> / <code>width,depth,height</code>), and click any roof slope to snap "
                    "perpendicular to the eave.",
                    "<b>Roof Cupola</b> (<code>CUPOLA</code>): Pick <b>Cupola</b> and click any roof ridge or peak to "
                    "snap a lantern cupola directly onto the crest.",
                    "<b>Reset &amp; Undo</b>: Click <b>Clear Dormers</b> on the Roof bar to remove add-ons in one step, "
                    "or press [[Ctrl+Z]] to undo any individual dormer, wing, extrusion, or autofold edit.",
                ],
                "tip": (
                    "You can even click Dormer or Cupola onto a flat-roofed block—SketchMapper creates a flush roof "
                    "base automatically."
                ),
            },
        ],
    ),
    (
        "textures",
        "Textures, Map Copy/Paste & GeoTIFF Studio",
        "SketchUp Copy/Paste Projected Map Textures, Alt+Click Eyedropper, Wall Stickers & Location-Locked GeoTIFF Studio",
        [
            {
                "title": "SketchUp Copy/Paste Projected Map Texture",
                "badge": "MAP TEXTURES",
                "intro": (
                    "Project real aerial photography from any imported GeoTIFF, ground photo, or online map plate "
                    "directly onto building roofs, walls and 3D models—100% offline for local imagery!"
                ),
                "items": [
                    "<b>Step 1 — Sample Map or Face</b>: Press [[B]] (Paint Bucket) and [[Alt+Click]] on ANY GeoTIFF "
                    "ground photo, aerial plate, or building/model face (works even when the ground photo is locked!). "
                    "Or click <b>Copy from Map / Face</b> in the Materials panel to toggle Eyedropper pick mode.",
                    "<b>Step 2 — Paint Roofs, Walls &amp; 3D Models</b>: Click ANY building roof OR ANY 3D model to "
                    "project exact world-aligned map pixels straight onto it. A wall you click takes the photo of its "
                    "building's place: move and scale it there with <b>Texture › Position (4 Pins)</b>. Hold "
                    "[[Shift]] on multi-part 3D models to paint the whole model at once.",
                    "<b>Instant Keyboard Shortcuts</b>: Press [[Ctrl+Shift+C]] (<code>COPYTEX</code>) to copy texture "
                    "from the selected map/face, and [[Ctrl+Shift+V]] (<code>PASTETEX</code>) to paste it onto all "
                    "selected buildings &amp; 3D models in one undo step: on their walls when you point at a wall, "
                    "else on their roofs. With nothing selected, the wall or roof you point at takes it.",
                    "<b>1-Click Auto Retexture</b>: Click <b>Retexture from Map</b> (<code>MAPTEX</code>) to "
                    "automatically find the underlying GeoTIFF/map plate and project it onto your selection, or run "
                    "<code>MAPROOFS</code> to paint every building roof from the map.",
                ],
                "tip": (
                    "Copied texture previews appear live in the Materials panel with a thumbnail and source label so "
                    "you always know which map plate or material is loaded."
                ),
            },
            {
                "title": "4-Pin Texture Positioner & Interactive On-Face Image Import",
                "badge": "POSITION & IMAGE",
                "intro": (
                    "Fine-tune any texture directly on a building wall, roof, or 3D model with SketchUp's 4 color pins, "
                    "or import and scale reference images flat onto any 3D surface in 2 clicks."
                ),
                "items": [
                    "<b>4-Pin Texture Positioner</b> (<code>POSTEX</code> / <code>TEXPOS</code> or <b>Right-click › "
                    "Texture › Position (4 Pins)</b>): Adjust any textured face live with 4 Fixed Pins—<b>Red</b> "
                    "(Move), <b>Green</b> (Scale / Rotate), <b>Blue</b> (Shear / V-Scale), and <b>Yellow</b> "
                    "(Distort / Perspective). Press [[Shift]] to toggle <b>Free Pins</b> (4 independent corner pins), "
                    "[[R]] to reset (or <b>Right-click › Texture › Reset Position</b>), [[Enter]] to apply in one "
                    "undo step, and [[Esc]] to cancel.",
                    "<b>Interactive 2-Click On-Face Image Import</b> (<code>IMPORTIMG</code> / <code>PLACEIMG</code> "
                    "or <b>File › Import Image on Face…</b>): Hover over the ground, a GeoTIFF map plate, a wall, or a "
                    "sloped roof (snaps flat with <b>On Face in Image</b>), click the first corner (or double-click to "
                    "drop at natural size), then move and click the second corner to scale. Hold [[Ctrl]] for "
                    "<b>By Center</b> scaling, [[Shift]] for <b>Non-Uniform</b> stretch, or type exact dimensions "
                    "(<code>12</code> or <code>12,8</code>) in the Measurement box.",
                ],
                "tip": (
                    "Horizontally placed images via <b>Import Image on Face…</b> work immediately with [[B]] + "
                    "[[Alt+Click]] (Copy Projected Map Texture) to project imagery straight onto roofs!"
                ),
            },
            {
                "title": "Wall Stickers & Photo Decals",
                "badge": "STICKERS",
                "intro": "Decorate storefronts, facades, signs, and billboards directly on 3D surfaces.",
                "items": [
                    "<b>Place Sticker</b> ([[D]]): Select a sticker in the library (or Upload Image / Add Text), then "
                    "click any wall or roof—or drag-and-drop it straight onto the 3D view.",
                    "<b>Paste from Clipboard</b>: Copy any image from another app or browser, switch to the Stickers "
                    "step ([[Alt+3]]), and press [[Ctrl+V]] to paste it straight into your sticker library.",
                    "<b>Resize, Rotate &amp; Move</b>: Use Select ([[Space]]) to drag corners (resize), top handle "
                    "(rotate), or center (move), or press [[J]] (Move Sticker) to slide decals smoothly along walls.",
                ],
                "tip": (
                    "Use <b>Tools › Facade from photos…</b> to project full architectural elevation photos across an "
                    "entire wall, or <b>Ornament from a photo…</b> to extrude grilles and carved panels in 3D."
                ),
            },
            {
                "title": "Location-Locked TIFF / GeoTIFF Photo Studio",
                "badge": "GEOTIFF STUDIO",
                "intro": (
                    "Edit, crop, cut out, enhance, and upscale massive GeoTIFF imagery 100% offline without ever "
                    "losing its real-world GPS coordinates or locked 3D scene alignment."
                ),
                "items": [
                    "<b>Open Studio</b>: Choose <b>File › TIFF / GeoTIFF Photo Studio…</b> or type "
                    "<code>TIFFSTUDIO</code> (or <code>PHOTOSHOP</code>) in the Command Bar.",
                    "<b>Crop &amp; Polygon Cutouts</b>: Drag the 8 glowing crop handles, draw <b>Keep-Inside</b> (green) "
                    "or <b>Cut-Out / Erase</b> (coral) polygon masks to remove unwanted surroundings with clean alpha transparency.",
                    "<b>Enhance, Upscale &amp; Wipe Preview</b>: Adjust exposure, contrast, sharpness, or run "
                    "<b>Auto Enhance</b> and <b>Pixel Upscale</b> while comparing live with the draggable Before/After wipe.",
                    "<b>Location-Locked Update</b>: Apply back to the 3D scene or export full-resolution GeoTIFF—your "
                    "CRS, affine transform, and exact world footprint stay mathematically locked!",
                ],
                "tip": (
                    "Crop a GeoTIFF around your site in TIFF Studio first, then press [[B]] + [[Alt+Click]] on it to "
                    "project crisp enhanced roof textures onto every building."
                ),
            },
        ],
    ),
    (
        "floorplan",
        "Floor Plans, 3D Designs & Escalator Animation",
        "Auto Floor Plan detection, 3D Designs & Warehouse library, live 3D Escalator Animation, Framing & BOM",
        [
            {
                "title": "Auto Floor Plan Detection & 3D Generation",
                "badge": "FLOOR PLANS",
                "intro": "Turn 2D floor plan images and blueprints into clean 3D walls, rooms, doors, and CAD outlines.",
                "items": [
                    "<b>Floor Plan from Picture &amp; Flip Door</b>: Open <b>File › Floor plan from a picture… "
                    "(to DXF)</b> to trace and vectorize floor plan images with scale calibration. Select any door "
                    "and press [[F]] (<b>Flip Door</b>) to flip its swing In/Out, or [[Shift+F]] (<b>Flip Hinge</b>) "
                    "to flip its hinge Left/Right along the wall (also in the right-click menu; synced 1:1 with DXF).",
                    "<b>Auto Floor Plan Generator</b>: Open <b>Smart Automations</b> ([[Ctrl+Shift+A]]) or "
                    "<b>File › Auto Floor Plan Generator…</b> to automatically detect walls, rooms, doors, and windows "
                    "and convert them into editable 3D models in one click.",
                    "<b>DXF / DWG Import</b>: Import existing AutoCAD 2D outlines via <b>File › Import DXF / DWG "
                    "drawing…</b> and Push/Pull ([[P]]) them straight into 3D volumes.",
                ],
                "tip": (
                    "Use <b>Plan + 3D</b> view ([[Ctrl+2]]) while editing floor plans so you see exact 2D dimensions "
                    "and 3D heights side by side."
                ),
            },
            {
                "title": "3D Designs, Warehouse Library & Community Presets",
                "badge": "3D LIBRARY",
                "intro": "Drop ready-made architectural components directly onto ground, floors, or walls.",
                "items": [
                    "<b>Designs Panel</b>: Open <b>Tools › Designs…</b> for parametric buildings, stairs, escalators, "
                    "travelators, doors, windows, balconies, roofs, walls, and trees. [[Ctrl+Click]] places multiple copies.",
                    "<b>3D Warehouse &amp; Model Import</b>: Browse the <b>3D Warehouse</b> menu or press [[Ctrl+I]] "
                    "to import OBJ, GLB, PLY, STL, or SketchUp (.skp) models.",
                    "<b>Community Presets</b>: Browse, share, import, and export custom reusable doors, buildings, "
                    "materials, and themes from the <b>Community</b> menu.",
                ],
                "tip": (
                    "Add <b>Khubaib</b> (a 1.77 m scale figure) from the Tools menu anytime to instantly judge "
                    "architectural proportions."
                ),
            },
            {
                "title": "Live 3D Escalator & Travelator Animation",
                "badge": "ANIMATION",
                "intro": "Bring malls, stations, and airports to life with synchronized 30 fps moving escalators.",
                "items": [
                    "<b>Pre-Placement &amp; Live Controls</b>: When placing an <b>Escalator</b>, <b>Escalator Pair</b>, "
                    "or <b>Travelator</b> from Designs, choose initial direction and speed—or select any placed escalator "
                    "and adjust <b>Up / Down / Off</b> and speed (<code>m/s</code>) live in <b>Entity Info</b>.",
                    "<b>Command Bar Toggle</b>: Type <code>ESCANIM</code> (or <code>ESCALATORANIM</code>) in the "
                    "Command Bar to quickly toggle or control escalator animation.",
                    "<b>Synchronized Motion &amp; Riding</b>: Individual steps and handrails animate smoothly together. "
                    "In Present Mode Explore with <b>Solid</b> mode active, step onto any running escalator to ride it!",
                ],
                "tip": (
                    "Animation timers only run while at least one escalator is active and visible, keeping idle GPU "
                    "usage near zero."
                ),
            },
            {
                "title": "Manual 3D Framing, BOM Calculator & Build Stages",
                "badge": "CONSTRUCTION",
                "intro": "Generate structural framing, material takeoffs, and phased construction guides offline.",
                "items": [
                    "<b>Manual 3D Framing Builder</b> ([[Ctrl+Shift+F]]): Construct wall studs, headers, plates, "
                    "joists, and roof rafters directly in 3D.",
                    "<b>Framing &amp; BOM Calculator</b>: Open <b>File › Framing &amp; BOM Calculator…</b> for "
                    "instant Bill of Materials counts, areas, volumes, and cost estimates.",
                    "<b>Build Stages &amp; Guide</b>: Open <b>File › Build Stages &amp; Guide…</b> to organize and "
                    "present phased construction milestones.",
                ],
                "tip": (
                    "Press [[Ctrl+Shift+A]] to open the <b>Smart Automations</b> hub for 1-click offline site, roof, "
                    "floor plan, and framing workflows."
                ),
            },
        ],
    ),
    (
        "present",
        "Present Mode, Walk/Fly Explore & Export",
        "Customer presentations (F5), Sun & Sky timeline, Walk/Fly WASD Explore with Solid collision & Export formats",
        [
            {
                "title": "Present Mode (Customer Showcase)",
                "badge": "PRESENT",
                "intro": "Press [[F5]] anytime to hide all editing chrome and showcase your 3D design full-bleed.",
                "items": [
                    "<b>Clean Presentation HUD</b>: Displays a sleek floating title card and compact control bar over "
                    "the 3D canvas. Press [[Esc]] once to exit full screen, and [[Esc]] again to return to editing.",
                    "<b>Sun &amp; Sky Timeline</b>: Scrub smoothly through <b>Morning, Noon, Sunset, and Night</b> "
                    "lighting with real-time directional shadows.",
                    "<b>Before/After Compare, Turntable &amp; Tour</b>: Compare original scan vs. finished design, "
                    "spin a smooth turntable orbit, play a camera tour, or click <b>Save picture</b> for a crisp render.",
                ],
                "tip": (
                    "Set your project's real-world coordinates via <b>Map › Location on Earth…</b> so solar angles "
                    "and shadows match the exact latitude and date."
                ),
            },
            {
                "title": "Walk & Fly First-Person Explore (Game Controls)",
                "badge": "EXPLORE",
                "intro": (
                    "Click <b>Walk / Fly</b> inside Present Mode ([[F5]]) to explore streets, interiors, rooftops, "
                    "stairs, and moving escalators in first person."
                ),
                "items": [
                    "<b>Move (WASD)</b>: Press [[WASD]] ([[W]], [[A]], [[S]], [[D]]) or [[Arrow Keys]] to move forward, backward, and strafe. "
                    "<b>Mouse Drag</b> looks around smoothly in 360°.",
                    "<b>Sprint &amp; Speed</b>: Hold [[Shift]] to sprint; scroll the [[Mouse Wheel]] (or pick HUD speed "
                    "presets) to dial in walking or fast aerial fly speed.",
                    "<b>Vertical Movement &amp; Mode Switch</b>: Press [[Space]] or [[E]] to rise / jump, [[Q]] or [[C]] "
                    "to descend / crouch, and press [[F]] to toggle between <b>Walk</b> (ground-following eye height) "
                    "and <b>Fly</b> (free 3D flight).",
                    "<b>Solid Walkable Buildings &amp; Escalators</b>: Toggle <b>Solid</b> on the Explore HUD to enable "
                    "real 3D collision—walk up stairs, stand on pitched or flat rooftops, and ride running escalators!",
                ],
                "tip": (
                    "Press [[Esc]] to exit Walk/Fly Explore cleanly back to Present Mode."
                ),
            },
            {
                "title": "Exporting Models, CAD, GIS & Screenshots",
                "badge": "EXPORT",
                "intro": "Deliver clean files ready for clients, CAD engineers, GIS teams, and 3D renderers.",
                "items": [
                    "<b>Export Dialog</b> ([[Ctrl+E]]): Export building outlines to <b>DXF</b> or <b>GeoJSON</b>, "
                    "decorated textured models to <b>GLB</b> or <b>OBJ</b>, high-resolution screenshots, or complete projects.",
                    "<b>Export 3D Model</b> ([[Ctrl+Alt+E]]): Export selected or combined 3D meshes directly with UVs "
                    "and projected map textures preserved.",
                    "<b>Map &amp; Drawing Outputs</b>: Export georeferenced formats via <b>Map › Export for maps</b> "
                    "(KMZ/KML, GeoJSON) or create scaled print layouts in <b>File › Drawing sheets…</b>.",
                ],
                "tip": (
                    "Use <b>Save Project</b> ([[Ctrl+S]]) to keep all buildings, custom manual roofs, projected map "
                    "textures, stickers, escalator animations, and GeoTIFF layers together in one file. "
                    "After the first time it saves straight to that file and keeps the version before as "
                    "<b>name.backup.ptsm</b>; [[Ctrl+Shift+S]] saves under another name. Unsaved work is also copied "
                    "about every 2 minutes and offered again after a crash."
                ),
            },
        ],
    ),
    (
        "shortcuts",
        "Keyboard Shortcuts, Mouse & CAD Commands",
        "Complete visual keycap cheat-sheet for SketchUp tools, camera controls, inference locks, textures, Explore & CAD bar",
        [],  # Rendered dynamically from SHORTCUT_GROUPS + CAD_COMMANDS_GUIDE
    ),
]

SHORTCUT_GROUPS: list[tuple[str, list[tuple[str, str, str]]]] = [
    (
        "Core SketchUp Tools",
        [
            ("Space", "Select", "Click to select (Ctrl+Click adds, Shift toggles, Ctrl+Shift removes); drag box left/right"),
            ("L", "Line", "Split wall/roof faces edge-to-edge or draw ground outlines (R on wall = level band)"),
            ("R", "Rectangle", "Click two corners or type width,height (Alt = from center, Tab = rotated)"),
            ("C", "Circle", "Click center + radius; type 24s to change circle segment count"),
            ("A", "Curve / 2-Point Arc", "Bend a wall into an arc; type bulge, 5r (radius), or 12s (segments)"),
            ("Shift+L", "Polygon", "Click corners to draw a custom footprint (A curved, L straight, Enter finishes)"),
            ("FREEHAND", "Freehand (Command / LTS)", "Drag-draw freeform shapes on ground or faces; simplifies cleanly into a solid"),
            ("ARC / ARCCENTER", "Arc (Center-Point)", "Click center, radius start, and sweep angle (type degrees like 90 or 24s segments)"),
            ("PIE", "Pie (Sector / Wedge)", "Click center, radius start, and sweep angle to build a closed pie wedge solid"),
            ("P", "Push/Pull", "Drag roofs up/down or walls in/out; tap/hold Ctrl for Copy-Pull; type exact distance"),
            ("F", "Offset", "Inset or outset a face's boundary cleanly; type exact offset distance"),
            ("M", "Move", "Move buildings, models, faces, edges, or vertices; Ctrl copies; x5 or /5 arrays"),
            ("Q", "Rotate", "Rotate selection (15° snap); Ctrl copies; supports angles & slopes like 3:12"),
            ("S", "Scale", "Resize about center or grip; type factor (1.5) or exact unit length (10m)"),
            ("U", "Cut / Slice", "Draw square, circle, curve, or free shape on a wall to punch through (Tab cycles)"),
            ("E", "Eraser", "Click or drag over edges, lines and labels; Ctrl softens edges, Alt hardens, Shift hides"),
            ("B", "Paint Bucket", "Apply active material or projected map texture; Alt+Click samples any map/face"),
            ("T", "Tape Measure & Guides", "Measure two points; tap Ctrl to create parallel guidelines & guide points"),
            ("X", "Text Label", "Place a 3D annotation label on any wall, roof, or ground point"),
            ("Y", "Section Plane", "Slice the 3D model open along any wall or roof plane; drag to move cut"),
            ("G", "Make Component", "Turn selection into a reusable Component instance"),
            ("Shift+R", "Roof Tool", "Open Roof chips (Hip, Dutch Gable, Multi-Tier, Draw Wing, Extrude, Split, Dormers)"),
            ("D", "Place Sticker", "Click any wall or roof to place the selected image/text sticker"),
            ("J", "Move Sticker", "Slide or reposition stickers smoothly across walls and roofs"),
        ],
    ),
    (
        "Mouse & Camera Controls",
        [
            ("Mouse Wheel", "Zoom at Cursor", "Zoom in/out smoothly toward pointer with no limit (passes through faces)"),
            ("Middle-drag", "Orbit Camera", "Orbit around the exact 3D point under the cursor inside any tool"),
            ("Shift+Middle-drag", "Pan Camera", "Slide the camera left, right, up, and down inside any tool"),
            ("Double-click Middle", "Center View", "Center the camera smoothly on the point under the cursor"),
            ("Right-drag", "Pan Camera", "Alternative quick pan across the 3D view"),
            ("O", "Orbit Tool", "Left-drag orbits (Shift+drag pans, Alt+drag orbits freely without gravity)"),
            ("H", "Pan Tool", "Left-drag pans the viewport"),
            ("Z", "Zoom Tool", "Drag up/down to zoom (Shift+drag changes Field of View; type degrees like 35)"),
            ("Shift+Z", "Zoom Extents", "Fit the entire scene cleanly into the view (also Home / Ctrl+Shift+E)"),
            ("Shift+W", "Zoom Selection", "Fill the viewport with the currently selected object(s)"),
            ("Ctrl+Shift+W", "Zoom Window", "Drag a zoom box around the exact region to inspect"),
            ("V", "Top / Plan View", "Snap the main view straight to overhead Top / Plan perspective"),
            ("TWOPOINT / 2PP", "Two-Point Perspective", "Level the camera horizon (View › Camera › Two-Point Perspective) so verticals stay straight"),
            ("Shift+P", "Toggle Points", "Show or hide point cloud points"),
            ("Shift+O", "Toggle Edges", "Show or hide building edge outlines"),
        ],
    ),
    (
        "Drawing Inference & Axis Locks",
        [
            ("Right Arrow", "Lock Red (X) Axis", "Constrain drawing, Move, or Tape Measure strictly along X"),
            ("Left Arrow", "Lock Green (Y) Axis", "Constrain drawing, Move, or Tape Measure strictly along Y"),
            ("Up Arrow", "Lock Blue (Z) Axis", "Constrain Move or Tape Measure guidelines strictly vertical (+Z / -Z)"),
            ("Down Arrow", "Release Axis Lock", "Clear the active arrow-key axis lock"),
            ("Shift (hold)", "Inference Lock", "Hold dominant axis during Move or Line/Polygon drawing"),
            ("Alt (hold)", "Ground Axis / Center", "Lock Line axis on ground, draw Rectangle from center, or soften-undo in Eraser"),
            ("Ctrl (tap)", "Mode Toggle / Copy", "Toggle Tape Guide Mode, Move/Rotate/Push-Pull Copy, or Protractor measure-only"),
            ("Tab", "Cycle Tool Variant", "Cycle Roof presets, Cut shapes, or rotated Rectangle mode"),
            ("Enter", "Finish / Apply", "Finish Polygon / Roof Wing drawing or submit typed VCB measurement"),
            ("Esc", "Cancel / Back", "Cancel current drag or drawing; press again to return to Select"),
            ("F7 / F8 / F9", "CAD Drafting Toggles", "Toggle GRID (F7: the ground and its grid, off at the start), ORTHO (F8), and Fine SNAP (F9, 0.01 m–1 m, default 0.05 m)"),
        ],
    ),
    (
        "Edit, Selection & Groups",
        [
            ("Ctrl+Z", "Undo", "Undo the last modeling, roof, texture, or scene action"),
            ("Ctrl+Y", "Redo", "Redo the last undone action"),
            ("Ctrl+C", "Copy Selection", "Copy selected buildings, 3D models, designs, or groups to clipboard"),
            ("Ctrl+V", "Paste Selection / Sticker", "Paste copied 3D objects (or paste clipboard image as Sticker on Step 3)"),
            ("Ctrl+D", "Duplicate", "Duplicate selected buildings, roof wings, models, or groups in one undo step"),
            ("Ctrl+A", "Select All", "Select all unlocked visible objects in the scene"),
            ("Ctrl+T", "Select None", "Clear the current selection"),
            ("Delete", "Erase Selection", "Delete selected buildings, models, stickers, or annotations"),
            ("Ctrl+G", "Make Group", "Group selected objects so they move and lock together"),
            ("G", "Make Component", "Create a reusable linked Component from the selection"),
            ("Ctrl+Shift+G", "Explode", "Explode a Group or Component back into individual editable objects"),
            ("Ctrl+J", "Merge into One", "Merge selected solids into a single unified building solid"),
            ("K", "Back Edges", "Toggle SketchUp-style dashed back edges to see hidden geometry"),
            ("HIDE / UNHIDE", "Hide & Unhide Stack", "Edit › Hide, Unhide (Selected / Last / All), and View › Hidden Objects ghost preview"),
        ],
    ),
    (
        "Textures & Map Copy/Paste",
        [
            ("B", "Paint Bucket", "Activate Paint tool to apply materials or projected map textures"),
            ("Alt+Click", "Sample / Eyedropper", "Sample ANY GeoTIFF ground photo, map plate (even locked), or face material"),
            ("Ctrl+Shift+C", "Copy Texture", "Copy projected map texture or material from selection (or toggle Eyedropper)"),
            ("Ctrl+Shift+V", "Paste Texture", "Paste the copied texture on what you point at: a wall (all walls of the "
             "selected buildings), else the roofs · selected 3D models take it too"),
            ("Shift+Click (Paint)", "Paint Whole Model", "Apply sampled texture/material to all parts of a 3D model at once"),
            ("POSTEX / TEXPOS", "4-Pin Texture Positioner", "Right-click › Texture › Position (4 Pins): Red Move, Green Scale/Rotate, Blue Shear, Yellow Distort (Shift = Free Pins, R = Reset, Enter = Done)"),
            ("IMPORTIMG / PLACEIMG", "Import Image on Face", "File › Import Image on Face…: 2-click on-face image placement (Ctrl = By Center, Shift = Non-Uniform, Double-click = Drop)"),
        ],
    ),
    (
        "Floor Plan Editor (Picture to DXF)",
        [
            ("F", "Flip Door Swing", "Flip the selected door's swing inward / outward (synced 1:1 with DXF export)"),
            ("Shift+F", "Flip Door Hinge", "Flip the selected door's hinge left / right along its wall"),
        ],
    ),
    (
        "Present Mode & Walk/Fly Explore",
        [
            ("F5", "Present Mode", "Enter or exit clean full-bleed Customer Present Mode"),
            ("WASD / Arrows", "Walk / Fly Move", "Move forward, strafe left, backward, and strafe right (W, A, S, D or Arrow keys)"),
            ("Mouse Drag", "Look Around", "Smooth first-person 360° camera look while exploring"),
            ("Shift", "Sprint", "Hold while walking or flying to move faster"),
            ("Space / E", "Move Up / Jump", "Ascend in Fly mode or step/jump upward in Walk mode"),
            ("Q / C", "Move Down / Crouch", "Descend in Fly mode or crouch downward in Walk mode"),
            ("F", "Toggle Walk / Fly", "Switch live between ground-following Walk mode and free 3D Fly mode"),
            ("Mouse Wheel", "Adjust Explore Speed", "Smoothly increase or decrease walking/flying speed on the fly"),
            ("Esc", "Exit Explore / Present", "Leave Walk/Fly Explore, exit full screen, or exit Present Mode"),
        ],
    ),
    (
        "Views, Search, Workflow & Files",
        [
            ("Ctrl+1 / 2 / 3", "Split View Layouts", "Switch between 1 View (3D), 2 Views (Plan + 3D), and 3 Views"),
            ("Alt+1 / 2 / 3 / 4", "Workflow Steps", "Jump between Open file (1), Buildings (2), Stickers (3), and Export (4)"),
            ("Ctrl+B / Ctrl+Alt+B", "Toggle Side Panels", "Show/hide Left panels (Ctrl+B) or Right panels (Ctrl+Alt+B)"),
            ("Ctrl+K / Shift+S", "Search Tools", "Focus the top-bar Find a tool… search box"),
            ("Ctrl+Space", "Command Bar", "Focus the bottom CAD Command & Measurements bar"),
            ("F1", "User Manual", "Open this searchable User Manual & Keyboard Shortcuts window"),
            ("Ctrl+/", "Keyboard Shortcuts", "Jump directly to the Keyboard Shortcuts & CAD Commands reference"),
            ("Ctrl+N / Ctrl+O / Ctrl+S", "New / Open / Save", "Start a new model, open a project, or save the active project"),
            ("Ctrl+Shift+S", "Save as", "Save under another name, or as GDB, SLPK, OBJ, KMZ, DAE, SKP or 3DML"),
            ("Ctrl+Shift+O / Ctrl+I", "Open Scan / Import 3D", "Open LAS/LAZ/BIN/OBJ scan (Ctrl+Shift+O) or import 3D model (Ctrl+I)"),
            ("Ctrl+E / Ctrl+Alt+E", "Export / Export 3D", "Open Export dialog (Ctrl+E) or Export 3D Model directly (Ctrl+Alt+E)"),
            ("Ctrl+Shift+A", "Smart Automations", "Open the 1-click offline Smart Automations hub (Floor Plans, Roofs, Site)"),
            ("Ctrl+Shift+F", "Manual 3D Framing", "Open the Manual 3D Framing Builder"),
        ],
    ),
]

CAD_COMMANDS_GUIDE: list[tuple[str, str, str]] = [
    ("FREEHAND", "Draw", "Activate Freehand tool — drag-draw organic footprints on ground or curves on faces (38/38 Large Tool Set)"),
    ("ARC", "ARCCENTER", "Activate Center-Point Arc tool — click center, start (radius), and sweep angle (supports degrees & 24s)"),
    ("PIE", "Draw", "Activate Pie tool — click center, start (radius), and sweep angle to create a closed wedge/sector 3D solid"),
    ("OUTLINER", "Panels", "Open the Outliner hierarchical tree panel for all Groups, Components, Buildings, and 3D Models"),
    ("FOG", "FOG ON / OFF", "Open the Fog atmospheric distance panel, or switch fog on/off directly via 'FOG ON' / 'FOG OFF'"),
    ("TAGFOLDER", "Tags", "Create a Tag Folder (e.g. 'TAGFOLDER Structure') to organize Tags with folder visibility & Dash styles"),
    ("TWOPOINT", "2PP", "Switch camera to SketchUp Two-Point Perspective so vertical architectural edges stay razor-straight"),
    ("HIDE", "Visibility", "Hide selected buildings or 3D models (recorded on SketchUp's LIFO Unhide Last stack)"),
    ("UNHIDE", "Visibility", "Restore the most recently hidden batch of objects (see also Edit › Unhide › Selected / Last / All)"),
    ("UNHIDEALL", "Visibility", "Unhide all hidden buildings and 3D models in the scene at once"),
    ("SKETCHUP", "SKETCHUPMODE", "Activate one-click SketchUp Workspace Layout (View › Toolbars › SketchUp layout): Large Tool Set + Default Tray"),
    ("ROOFWING", "MANUALROOF", "Enter Roof mode on Draw Wing — draw independent multi-height Gable/Hip/Shed/Half-Hip/Flat roof wings"),
    ("ROOFEXTRUDE", "Roof", "Enter Roof mode on Extrude Profile — draw a vertical 3D roof cross-section and Push/Pull extrude it"),
    ("ROOFSPLIT", "Roof", "Enter Roof mode on Split Face — draw a ridge/valley cut line across any roof face for Fold / Pull Autofold"),
    ("DORMER", "DORMER HIP", "Snap a Gable Pediment Dormer (or Hip Dormer with 'DORMER HIP') onto any roof slope"),
    ("CUPOLA", "Roof", "Snap an architectural roof cupola directly onto any roof ridge or peak"),
    ("MULTITIER", "Roof", "Apply a Multi-Tier (double-tiered clerestory) hip roof preset"),
    ("COPYTEX", "SAMPLETEX", "Copy/sample projected map texture from a GeoTIFF/map plate or face (same as Ctrl+Shift+C)"),
    ("PASTETEX", "Textures", "Paste copied projected map texture onto all selected buildings & 3D models (same as Ctrl+Shift+V)"),
    ("MAPTEX", "Textures", "One-click Retexture Selected from Map — auto-finds GeoTIFF/ground photo and projects onto selection"),
    ("POSTEX", "TEXPOS", "Start SketchUp 4-Pin Texture Positioner on selected/clicked face (Red Move, Green Scale/Rotate, Blue Shear, Yellow Distort; Shift = Free Pins)"),
    ("IMPORTIMG", "PLACEIMG", "Import Image on Face — 2-click interactive on-face image placement (Ctrl = By Center, Shift = Non-Uniform)"),
    ("MAPROOFS", "Textures", "Paint every building roof in the scene from the underlying map / aerial photo"),
    ("TIFFSTUDIO", "PHOTOSHOP", "Open the Location-Locked TIFF / GeoTIFF Photo Studio (Crop, Polygon Cutout, Enhance, Upscale)"),
    ("ESCANIM", "ESCALATORANIM", "Toggle or configure live 30 fps 3D Escalator & Travelator Animation"),
    ("ARRAYGRID", "Building Parts", "Copy selected buildings/models in a rectangular rows × cols grid: ARRAYGRID [rows cols dx dy]"),
    ("DIVIDEEDGE", "Building Parts", "Place equal-spaced division guide points along selected building edges: DIVIDEEDGE [segments]"),
    ("LOUVRES", "Building Parts", "Build 3D vertical or horizontal shading louvre fins on a building wall: LOUVRES [wall count depth thick orient]"),
    ("DROPGC", "Building Parts", "Drop selected buildings and 3D models straight down onto terrain/ground elevation"),
    ("CLEANUP3", "Tidy the Model", "Purge unused tags/components, simplify collinear building vertices, and remove tiny degenerate footprints"),
    ("INVERTSEL", "Selection Helpers", "Invert the current building and 3D model selection across all visible scene items"),
    ("TAKEOFF", "Material Takeoff", "Compute Material Area & Volume Calculator (m² walls/roof/floor, m³ volume) with CSV export"),
    ("LOCATE", "Map", "Search and jump to a real-world address or latitude/longitude on the map"),
    ("AROUND", "Modeling", "Draw a level band line around all walls of the selected building for Push/Pull sculpting"),
    ("MANUAL", "USERMANUAL", "Open this searchable User Manual window"),
    ("SHORTCUTS", "KEYS", "Open this window directly on the Keyboard Shortcuts & CAD Commands cheat-sheet"),
    ("HELP", "System", "Print the full list of supported CAD commands in the command bar history log"),
]

# Tab/section friendly aliases so open_help_dialog(win, tab=...) accepts intuitive names
_SECTION_ALIASES: dict[str, str] = {
    "manual": "quickstart",
    "start": "quickstart",
    "quick": "quickstart",
    "quickstart": "quickstart",
    "interface": "quickstart",
    "outliner": "quickstart",
    "fog": "quickstart",
    "tagfolder": "quickstart",
    "tags": "quickstart",
    "twopoint": "quickstart",
    "2pp": "quickstart",
    "extensions": "quickstart",
    "extension": "quickstart",
    "plugins": "quickstart",
    "plugin": "quickstart",
    "console": "quickstart",
    "python": "quickstart",
    "building parts": "quickstart",
    "cleanup3": "quickstart",
    "takeoff": "quickstart",
    "modeling": "modeling",
    "model": "modeling",
    "draw": "modeling",
    "drawing": "modeling",
    "freehand": "modeling",
    "arc": "modeling",
    "pie": "modeling",
    "sketchup": "modeling",
    "tools": "modeling",
    "tape": "modeling",
    "guides": "modeling",
    "roof": "roofs",
    "roofs": "roofs",
    "manual_roofs": "roofs",
    "texture": "textures",
    "textures": "textures",
    "map": "textures",
    "geotiff": "textures",
    "tiff": "textures",
    "stickers": "textures",
    "floor": "floorplan",
    "floorplan": "floorplan",
    "designs": "floorplan",
    "escalator": "floorplan",
    "animation": "floorplan",
    "framing": "floorplan",
    "bom": "floorplan",
    "present": "present",
    "explore": "present",
    "walk": "present",
    "fly": "present",
    "export": "present",
    "shortcuts": "shortcuts",
    "shortcut": "shortcuts",
    "keys": "shortcuts",
    "keyboard": "shortcuts",
    "commands": "shortcuts",
    "cad": "shortcuts",
}

_SECTION_ICONS: dict[str, str] = {
    "quickstart": "sparkles",
    "modeling": "pencil",
    "roofs": "roof",
    "textures": "palette",
    "floorplan": "stairs",
    "present": "presentation",
    "shortcuts": "terminal",
}

_SECTION_BY_KEY: dict[str, tuple[str, str, str, list[dict[str, Any]]]] = {
    s[0]: s for s in MANUAL_SECTIONS
}

_KBD_RE = re.compile(r"\[\[([^\]]+)\]\]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _strip_markup(text: str) -> str:
    """Return plain searchable text with ``[[Key]]`` markers and HTML tags removed."""
    plain = _KBD_RE.sub(r"\1", text or "")
    plain = _HTML_TAG_RE.sub("", plain)
    return (
        plain.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
    )


def _resolve_section_key(tab: str | None) -> str:
    if not tab:
        return "quickstart"
    clean = str(tab).strip().lower().replace("-", "_").replace(" ", "_")
    if clean in _SECTION_BY_KEY:
        return clean
    return _SECTION_ALIASES.get(clean, "quickstart")


def _detect_theme_name(win: Any = None, explicit: str | None = None) -> str:
    if explicit:
        name = str(explicit).strip().lower()
        if name in th.THEMES:
            return name
    for attr in ("theme_name", "_theme_name"):
        val = getattr(win, attr, None)
        if isinstance(val, str) and val.strip():
            low = val.strip().lower()
            if low in th.THEMES:
                return low
    try:
        return th.current_theme()
    except Exception:
        return "light"


def _theme_tokens(theme_name: str) -> dict[str, str | bool]:
    """Compute crisp high-contrast color tokens for Light, Dark, and High Contrast themes."""
    p = dict(th.palette(theme_name))
    contrast = theme_name == "contrast"
    dark = contrast or theme_name == "dark" or th.qcolor(p.get("panel", "#ffffff")).lightness() < 128

    if contrast:
        return {
            "dark": True,
            "contrast": True,
            "window_bg": "#000000",
            "header_bg": "#000000",
            "nav_bg": "#000000",
            "content_bg": "#000000",
            "card_bg": "#0a0a0a",
            "card_alt": "#141414",
            "border": "#ffffff",
            "border_soft": "#a0a0a0",
            "text": "#ffffff",
            "muted": "#e0e0e0",
            "accent": "#ffd400",
            "accent_soft": "#2e2600",
            "accent_text": "#ffd400",
            "on_accent": "#000000",
            "kbd_bg": "#1f1f1f",
            "kbd_border": "#ffd400",
            "kbd_text": "#ffd400",
            "code_bg": "#1a1a1a",
            "code_text": "#7dff7d",
            "tip_bg": "#002600",
            "tip_border": "#7dff7d",
            "tip_text": "#d4ffd4",
            "mark_bg": "#ffd400",
            "mark_text": "#000000",
            "field_bg": "#000000",
            "hover_bg": "#1f1f1f",
        }

    if dark:
        return {
            "dark": True,
            "contrast": False,
            "window_bg": p.get("bg", "#14171e"),
            "header_bg": p.get("panel", "#1b1f29"),
            "nav_bg": p.get("panel", "#181c24"),
            "content_bg": p.get("bg", "#14171e"),
            "card_bg": "#1e232e",
            "card_alt": "#242a37",
            "border": p.get("line", "#2f3644"),
            "border_soft": "#282e3b",
            "text": p.get("text", "#e8ebf0"),
            "muted": p.get("muted", "#9ba3b0"),
            "accent": p.get("accent", "#4a97e6"),
            "accent_soft": p.get("accent_soft", "#22344d"),
            "accent_text": p.get("accent_text", "#9cc6f0"),
            "on_accent": p.get("on_accent", "#ffffff"),
            "kbd_bg": "#2b3242",
            "kbd_border": "#48546d",
            "kbd_text": "#f1f5f9",
            "code_bg": "#252c3b",
            "code_text": "#7dd3fc",
            "tip_bg": "#1b2e26",
            "tip_border": "#34d399",
            "tip_text": "#c7f5df",
            "mark_bg": "#f59e0b",
            "mark_text": "#111827",
            "field_bg": p.get("field", "#222733"),
            "hover_bg": "#262d3b",
        }

    return {
        "dark": False,
        "contrast": False,
        "window_bg": p.get("panel", "#f6f7f9"),
        "header_bg": p.get("bg", "#ffffff"),
        "nav_bg": p.get("panel", "#f3f5f8"),
        "content_bg": p.get("bg", "#ffffff"),
        "card_bg": "#fafbfd",
        "card_alt": "#f1f5f9",
        "border": p.get("line", "#d7dce3"),
        "border_soft": "#e5e9f0",
        "text": p.get("text", "#1e242b"),
        "muted": p.get("muted", "#5b6472"),
        "accent": p.get("accent", "#185fa5"),
        "accent_soft": p.get("accent_soft", "#e6f1fb"),
        "accent_text": p.get("accent_text", "#0c447c"),
        "on_accent": p.get("on_accent", "#ffffff"),
        "kbd_bg": "#edf1f7",
        "kbd_border": "#bfc8d6",
        "kbd_text": "#18212c",
        "code_bg": "#eef2f8",
        "code_text": "#0f4c81",
        "tip_bg": "#ecf7ef",
        "tip_border": "#2e8b57",
        "tip_text": "#1c4a2e",
        "mark_bg": "#fde047",
        "mark_text": "#111827",
        "field_bg": p.get("field", "#ffffff"),
        "hover_bg": "#e9eef5",
    }


def _highlight_text(escaped_text: str, terms: list[str], tok: dict[str, Any]) -> str:
    """Highlight search *terms* inside already-HTML-escaped text without touching tags."""
    if not terms or not escaped_text:
        return escaped_text
    pattern = "|".join(re.escape(t) for t in sorted({t for t in terms if t}, key=len, reverse=True))
    if not pattern:
        return escaped_text
    rx = re.compile(f"({pattern})", re.IGNORECASE)
    style = f"background-color:{tok['mark_bg']}; color:{tok['mark_text']}; font-weight:700;"
    # Split on HTML tags so we never alter tag attributes
    parts = re.split(r"(<[^>]+>)", escaped_text)
    for i in range(0, len(parts), 2):
        parts[i] = rx.sub(rf'<span style="{style}">\1</span>', parts[i])
    return "".join(parts)


def _render_keycap(label: str, tok: dict[str, Any], terms: list[str] | None = None) -> str:
    """Render a crisp keyboard keycap pill compatible with Qt QTextBrowser."""
    inner = escape(label.strip())
    if terms:
        inner = _highlight_text(inner, terms, tok)
    return (
        f'<span style="background-color:{tok["kbd_bg"]}; color:{tok["kbd_text"]}; '
        f'font-family:\'Consolas\',\'Courier New\',monospace; font-size:9.5pt; font-weight:700;">'
        f'&nbsp;{inner}&nbsp;</span>'
    )


def _render_key_combo(keys: str, tok: dict[str, Any], terms: list[str] | None = None) -> str:
    """Render a key combo like ``Ctrl+Shift+C`` or ``W / A / S / D`` as crisp keycaps."""
    text = keys.strip()
    if " / " in text:
        chunks = [c.strip() for c in text.split(" / ") if c.strip()]
        sep = f' <span style="color:{tok["muted"]}; font-size:8.5pt;">/</span> '
        return sep.join(_render_keycap(c, tok, terms) for c in chunks)
    return _render_keycap(text, tok, terms)


def _format_inline(html_text: str, tok: dict[str, Any], terms: list[str] | None = None) -> str:
    """Replace ``[[Key]]`` markers and style ``<code>`` inline elements."""
    code_style = (
        f'background-color:{tok["code_bg"]}; color:{tok["code_text"]}; '
        f'font-family:\'Consolas\',\'Courier New\',monospace; font-size:9.5pt; font-weight:600;'
    )
    out = _KBD_RE.sub(lambda m: _render_key_combo(m.group(1), tok, terms), html_text)
    out = out.replace("<code>", f'<span style="{code_style}">&nbsp;').replace("</code>", "&nbsp;</span>")
    if terms:
        out = _highlight_text(out, terms, tok)
    return out


def _render_document_shell(body_html: str, tok: dict[str, Any]) -> str:
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{
    background-color: {tok["content_bg"]};
    color: {tok["text"]};
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10pt;
    line-height: 1.48;
    margin: 0;
    padding: 0;
  }}
  a {{
    color: {tok["accent_text"]};
    text-decoration: none;
    font-weight: 600;
  }}
  h1 {{
    font-size: 17pt;
    font-weight: 700;
    margin: 0 0 4px 0;
    color: {tok["text"]};
  }}
  h2 {{
    font-size: 12.5pt;
    font-weight: 700;
    margin: 0 0 6px 0;
    color: {tok["text"]};
  }}
  p {{
    margin: 0 0 8px 0;
  }}
  ul {{
    margin: 4px 0 8px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 6px;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>"""


def _render_hero(title: str, subtitle: str, badge: str, tok: dict[str, Any], extra_html: str = "") -> str:
    return (
        f'<table width="100%" cellspacing="0" cellpadding="14" '
        f'style="background-color:{tok["accent_soft"]}; border:1px solid {tok["border"]}; margin-bottom:14px;">'
        f'<tr><td>'
        f'<div style="color:{tok["accent_text"]}; font-size:8pt; font-weight:700; letter-spacing:1px;">'
        f'{escape(badge.upper())}</div>'
        f'<h1 style="margin-top:3px; margin-bottom:4px; color:{tok["text"]};">{escape(title)}</h1>'
        f'<p style="margin:0; color:{tok["muted"]}; font-size:9.8pt;">{escape(subtitle)}</p>'
        f'{extra_html}'
        f'</td></tr></table>'
    )


def _render_topic_card(
    block: dict[str, Any],
    tok: dict[str, Any],
    *,
    terms: list[str] | None = None,
    section_link: tuple[str, str] | None = None,
) -> str:
    title_html = escape(block["title"])
    if terms:
        title_html = _highlight_text(title_html, terms, tok)
    badge = block.get("badge", "")
    badge_html = (
        f'<span style="background-color:{tok["accent_soft"]}; color:{tok["accent_text"]}; '
        f'font-size:7.8pt; font-weight:700;">&nbsp;&nbsp;{escape(badge)}&nbsp;&nbsp;</span>'
        if badge
        else ""
    )
    link_html = ""
    if section_link is not None:
        sec_key, sec_title = section_link
        link_html = (
            f' &nbsp; <a href="section:{escape(sec_key)}" '
            f'style="color:{tok["accent_text"]}; font-size:8.8pt;">'
            f'Open {escape(sec_title)} &rarr;</a>'
        )
    intro_html = (
        f'<p style="color:{tok["muted"]}; margin-top:4px; margin-bottom:8px;">'
        f'{_format_inline(block["intro"], tok, terms)}</p>'
        if block.get("intro")
        else ""
    )
    items_html = ""
    if block.get("items"):
        lis = "".join(f'<li>{_format_inline(item, tok, terms)}</li>' for item in block["items"])
        items_html = f"<ul>{lis}</ul>"
    tip_html = ""
    if block.get("tip"):
        tip_html = (
            f'<table width="100%" cellspacing="0" cellpadding="9" '
            f'style="background-color:{tok["tip_bg"]}; border-left:4px solid {tok["tip_border"]}; margin-top:6px;">'
            f'<tr><td style="color:{tok["tip_text"]}; font-size:9.4pt;">'
            f'<b>Tip:</b> {_format_inline(block["tip"], tok, terms)}'
            f'</td></tr></table>'
        )
    return (
        f'<table width="100%" cellspacing="0" cellpadding="14" '
        f'style="background-color:{tok["card_bg"]}; border:1px solid {tok["border"]}; margin-bottom:12px;">'
        f'<tr><td>'
        f'<div>{badge_html}{link_html}</div>'
        f'<h2 style="margin-top:6px;">{title_html}</h2>'
        f'{intro_html}'
        f'{items_html}'
        f'{tip_html}'
        f'</td></tr></table>'
    )


def _render_shortcut_group_table(
    category: str,
    rows: list[tuple[str, str, str]],
    tok: dict[str, Any],
    *,
    terms: list[str] | None = None,
) -> str:
    cat_html = escape(category)
    if terms:
        cat_html = _highlight_text(cat_html, terms, tok)
    row_html_parts: list[str] = []
    for idx, (keys, action, details) in enumerate(rows):
        bg = tok["card_bg"] if idx % 2 == 0 else tok["card_alt"]
        action_h = escape(action)
        details_h = escape(details)
        if terms:
            action_h = _highlight_text(action_h, terms, tok)
            details_h = _highlight_text(details_h, terms, tok)
        row_html_parts.append(
            f'<tr style="background-color:{bg};">'
            f'<td width="26%" valign="top" style="border-top:1px solid {tok["border_soft"]};">'
            f'{_render_key_combo(keys, tok, terms)}</td>'
            f'<td width="25%" valign="top" style="border-top:1px solid {tok["border_soft"]}; font-weight:600; '
            f'color:{tok["text"]};">{action_h}</td>'
            f'<td width="49%" valign="top" style="border-top:1px solid {tok["border_soft"]}; '
            f'color:{tok["muted"]};">{details_h}</td>'
            f'</tr>'
        )
    return (
        f'<table width="100%" cellspacing="0" cellpadding="8" '
        f'style="background-color:{tok["card_bg"]}; border:1px solid {tok["border"]}; margin-bottom:12px;">'
        f'<tr style="background-color:{tok["accent_soft"]};">'
        f'<td colspan="3" style="font-weight:700; font-size:10.5pt; color:{tok["accent_text"]};">'
        f'{cat_html} <span style="font-weight:500; font-size:8.8pt; color:{tok["muted"]};">({len(rows)})</span>'
        f'</td></tr>'
        f'{"".join(row_html_parts)}'
        f'</table>'
    )


def _render_cad_commands_table(
    commands: list[tuple[str, str, str]],
    tok: dict[str, Any],
    *,
    terms: list[str] | None = None,
    title: str = "CAD Command Bar Quick Reference (Ctrl+Space)",
) -> str:
    code_style = (
        f'background-color:{tok["code_bg"]}; color:{tok["code_text"]}; '
        f'font-family:\'Consolas\',\'Courier New\',monospace; font-size:9.5pt; font-weight:700;'
    )
    row_parts: list[str] = []
    for idx, (cmd, alias, desc) in enumerate(commands):
        bg = tok["card_bg"] if idx % 2 == 0 else tok["card_alt"]
        cmd_h = escape(cmd)
        alias_h = escape(alias)
        desc_h = escape(desc)
        if terms:
            cmd_h = _highlight_text(cmd_h, terms, tok)
            alias_h = _highlight_text(alias_h, terms, tok)
            desc_h = _highlight_text(desc_h, terms, tok)
        row_parts.append(
            f'<tr style="background-color:{bg};">'
            f'<td width="22%" valign="top" style="border-top:1px solid {tok["border_soft"]};">'
            f'<span style="{code_style}">&nbsp;{cmd_h}&nbsp;</span></td>'
            f'<td width="20%" valign="top" style="border-top:1px solid {tok["border_soft"]}; '
            f'color:{tok["accent_text"]}; font-size:9pt; font-weight:600;">{alias_h}</td>'
            f'<td width="58%" valign="top" style="border-top:1px solid {tok["border_soft"]}; '
            f'color:{tok["muted"]};">{desc_h}</td>'
            f'</tr>'
        )
    return (
        f'<table width="100%" cellspacing="0" cellpadding="8" '
        f'style="background-color:{tok["card_bg"]}; border:1px solid {tok["border"]}; margin-bottom:12px;">'
        f'<tr style="background-color:{tok["accent_soft"]};">'
        f'<td colspan="3" style="font-weight:700; font-size:10.5pt; color:{tok["accent_text"]};">'
        f'{escape(title)} <span style="font-weight:500; font-size:8.8pt; color:{tok["muted"]};">({len(commands)})</span>'
        f'</td></tr>'
        f'{"".join(row_parts)}'
        f'</table>'
    )


def render_section_html(section_key: str, theme_name: str = "light") -> str:
    """Render one complete manual section (or the shortcuts cheat-sheet) as themed offline HTML."""
    tok = _theme_tokens(theme_name)
    key = _resolve_section_key(section_key)
    sec_key, title, subtitle, blocks = _SECTION_BY_KEY[key]
    parts: list[str] = []

    if sec_key == "shortcuts":
        quick_pills = (
            f'<div style="margin-top:8px; font-size:9pt; color:{tok["muted"]};">'
            f'Quick jump: '
            f'<a href="section:roofs">Manual Roofs Guide</a> &middot; '
            f'<a href="section:textures">Map Copy/Paste</a> &middot; '
            f'<a href="section:present">Walk/Fly Explore</a> &middot; '
            f'<a href="section:quickstart">Quick Start</a>'
            f'</div>'
        )
        parts.append(_render_hero(title, subtitle, "KEYBOARD & COMMAND REFERENCE", tok, extra_html=quick_pills))
        for cat, rows in SHORTCUT_GROUPS:
            parts.append(_render_shortcut_group_table(cat, rows, tok))
        parts.append(_render_cad_commands_table(CAD_COMMANDS_GUIDE, tok))
    else:
        quick_jump = ""
        if sec_key == "quickstart":
            quick_jump = (
                f'<div style="margin-top:8px; font-size:9pt; color:{tok["muted"]};">'
                f'Popular guides: '
                f'<a href="section:roofs">Complex &amp; Manual Roofs</a> &middot; '
                f'<a href="section:textures">Copy/Paste Map Textures</a> &middot; '
                f'<a href="section:present">Present &amp; Walk/Fly</a> &middot; '
                f'<a href="section:shortcuts">All Keyboard Shortcuts</a>'
                f'</div>'
            )
        elif sec_key == "roofs":
            quick_jump = (
                f'<div style="margin-top:8px; font-size:9pt; color:{tok["muted"]};">'
                f'Quick commands: '
                f'{_format_inline("[[Shift+R]] <code>ROOFWING</code> <code>ROOFEXTRUDE</code> <code>ROOFSPLIT</code> <code>DORMER</code> <code>CUPOLA</code> <code>MULTITIER</code>", tok)}'
                f'</div>'
            )
        elif sec_key == "textures":
            quick_jump = (
                f'<div style="margin-top:8px; font-size:9pt; color:{tok["muted"]};">'
                f'Quick keys: '
                f'{_format_inline("[[B]] [[Alt+Click]] [[Ctrl+Shift+C]] [[Ctrl+Shift+V]] <code>MAPTEX</code> <code>TIFFSTUDIO</code>", tok)}'
                f'</div>'
            )
        parts.append(_render_hero(title, subtitle, "USER MANUAL", tok, extra_html=quick_jump))
        for block in blocks:
            parts.append(_render_topic_card(block, tok))

    return _render_document_shell("\n".join(parts), tok)


def search_manual(query: str) -> dict[str, Any]:
    """Search across all manual topics, keyboard shortcuts, and CAD commands.

    Multi-word queries match when *all* whitespace-separated terms appear
    (case-insensitively) in a candidate item.
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return {"query": "", "terms": [], "shortcuts": [], "commands": [], "topics": [], "total": 0}
    terms = [t.lower() for t in cleaned.split() if t.strip()]

    def _matches(haystack: str) -> bool:
        low = haystack.lower()
        return all(t in low for t in terms)

    matched_shortcuts: list[tuple[str, list[tuple[str, str, str]]]] = []
    shortcut_count = 0
    for cat, rows in SHORTCUT_GROUPS:
        hits = [
            row
            for row in rows
            if _matches(f"{cat} {row[0]} {row[1]} {row[2]}")
        ]
        if hits:
            matched_shortcuts.append((cat, hits))
            shortcut_count += len(hits)

    matched_commands = [
        cmd
        for cmd in CAD_COMMANDS_GUIDE
        if _matches(f"{cmd[0]} {cmd[1]} {cmd[2]}")
    ]

    matched_topics: list[tuple[str, str, dict[str, Any]]] = []
    for sec_key, sec_title, sec_sub, blocks in MANUAL_SECTIONS:
        for block in blocks:
            blob = " ".join([
                sec_key,
                sec_title,
                sec_sub,
                block.get("title", ""),
                block.get("badge", ""),
                _strip_markup(block.get("intro", "")),
                " ".join(_strip_markup(it) for it in block.get("items", ())),
                _strip_markup(block.get("tip", "")),
            ])
            if _matches(blob):
                matched_topics.append((sec_key, sec_title, block))

    total = shortcut_count + len(matched_commands) + len(matched_topics)
    return {
        "query": cleaned,
        "terms": terms,
        "shortcuts": matched_shortcuts,
        "commands": matched_commands,
        "topics": matched_topics,
        "total": total,
    }


def render_search_results_html(query: str, theme_name: str = "light") -> tuple[str, int]:
    """Render live search results HTML across shortcuts, CAD commands, and manual guides."""
    tok = _theme_tokens(theme_name)
    res = search_manual(query)
    terms = res["terms"]
    total = res["total"]
    parts: list[str] = []

    if total == 0:
        parts.append(
            _render_hero(
                f'No matches for "{res["query"]}"',
                "Try searching for a tool name, roof mode, shortcut key, or CAD command.",
                "SEARCH RESULTS",
                tok,
            )
        )
        suggestions = (
            "roof", "Draw Wing", "Extrude Profile", "Ctrl+Shift+C",
            "Alt+Click", "TIFFSTUDIO", "ESCANIM", "WASD", "F5", "Shift+R",
        )
        links = " &nbsp;&middot;&nbsp; ".join(
            f'<a href="search:{escape(s, quote=True)}">{escape(s)}</a>' for s in suggestions
        )
        parts.append(
            f'<table width="100%" cellspacing="0" cellpadding="14" '
            f'style="background-color:{tok["card_bg"]}; border:1px solid {tok["border"]};">'
            f'<tr><td>'
            f'<h2>Try a popular search</h2>'
            f'<p style="color:{tok["muted"]}; margin-top:6px;">{links}</p>'
            f'</td></tr></table>'
        )
        return _render_document_shell("\n".join(parts), tok), 0

    sc_total = sum(len(rows) for _, rows in res["shortcuts"])
    summary_bits: list[str] = []
    if sc_total:
        summary_bits.append(f"{sc_total} shortcut{'s' if sc_total != 1 else ''}")
    if res["commands"]:
        n = len(res["commands"])
        summary_bits.append(f"{n} CAD command{'s' if n != 1 else ''}")
    if res["topics"]:
        n = len(res["topics"])
        summary_bits.append(f"{n} manual guide{'s' if n != 1 else ''}")

    parts.append(
        _render_hero(
            f'Search Results for "{res["query"]}"',
            f'Found {total} match{"es" if total != 1 else ""}: {", ".join(summary_bits)}.',
            "LIVE SEARCH",
            tok,
        )
    )

    if res["shortcuts"]:
        for cat, rows in res["shortcuts"]:
            parts.append(_render_shortcut_group_table(cat, rows, tok, terms=terms))

    if res["commands"]:
        parts.append(
            _render_cad_commands_table(
                res["commands"],
                tok,
                terms=terms,
                title="Matching CAD Commands",
            )
        )

    if res["topics"]:
        for sec_key, sec_title, block in res["topics"]:
            parts.append(
                _render_topic_card(
                    block,
                    tok,
                    terms=terms,
                    section_link=(sec_key, sec_title),
                )
            )

    return _render_document_shell("\n".join(parts), tok), total


# ---------------------------------------------------------------------------
# PySide6 Dialog
# ---------------------------------------------------------------------------

class HelpDialog(QtWidgets.QDialog):
    """Searchable User Manual & Keyboard Shortcuts Help Page (100% offline)."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        tab: str = "manual",
        query: str = "",
        theme_name: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._win = parent
        self._theme_name = _detect_theme_name(parent, theme_name)
        self._current_section = _resolve_section_key(tab)
        self._last_match_count = 0
        self._nav_syncing = False

        self.setObjectName("HelpManualDialog")
        self.setWindowTitle("PostTerra SketchMapper — User Manual & Keyboard Shortcuts")
        self.setMinimumSize(720, 480)
        self.resize(980, 680)
        self.setSizeGripEnabled(True)

        self._build_ui()
        self._wire_shortcuts()
        self.apply_theme(self._theme_name)
        self.select_section(self._current_section)
        if query:
            self.set_search(query)

    # ------------------------------------------------------------------ UI construction
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top header bar
        self.header_frame = QtWidgets.QFrame(self)
        self.header_frame.setObjectName("HelpHeader")
        header_v = QtWidgets.QVBoxLayout(self.header_frame)
        header_v.setContentsMargins(18, 14, 18, 12)
        header_v.setSpacing(10)

        top_row = QtWidgets.QHBoxLayout()
        top_row.setSpacing(12)

        self.header_icon = QtWidgets.QLabel(self.header_frame)
        self.header_icon.setObjectName("HelpHeaderIcon")
        self.header_icon.setFixedSize(28, 28)
        top_row.addWidget(self.header_icon, 0, Qt.AlignVCenter)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(1)
        self.title_label = QtWidgets.QLabel("PostTerra SketchMapper — User Manual & Keyboard Shortcuts")
        self.title_label.setObjectName("HelpTitleLabel")
        self.subtitle_label = QtWidgets.QLabel(
            "Offline architectural modeling manual, complex & manual roof guides, map textures, and keycap cheat-sheet"
        )
        self.subtitle_label.setObjectName("HelpSubtitleLabel")
        title_col.addWidget(self.title_label)
        title_col.addWidget(self.subtitle_label)
        top_row.addLayout(title_col, 1)

        # Quick mode toggle buttons (Manual vs Shortcuts)
        self.manual_tab_btn = QtWidgets.QPushButton("User Manual")
        self.manual_tab_btn.setObjectName("HelpManualTabBtn")
        self.manual_tab_btn.setCheckable(True)
        self.manual_tab_btn.setCursor(Qt.PointingHandCursor)
        self.manual_tab_btn.clicked.connect(self._on_manual_tab_clicked)

        self.shortcuts_tab_btn = QtWidgets.QPushButton("Keyboard Shortcuts")
        self.shortcuts_tab_btn.setObjectName("HelpShortcutsTabBtn")
        self.shortcuts_tab_btn.setCheckable(True)
        self.shortcuts_tab_btn.setCursor(Qt.PointingHandCursor)
        self.shortcuts_tab_btn.clicked.connect(lambda: self.select_section("shortcuts"))

        top_row.addWidget(self.manual_tab_btn)
        top_row.addWidget(self.shortcuts_tab_btn)
        header_v.addLayout(top_row)

        # Live Instant Search Bar row
        search_row = QtWidgets.QHBoxLayout()
        search_row.setSpacing(8)

        self.search_edit = QtWidgets.QLineEdit(self.header_frame)
        self.search_edit.setObjectName("HelpSearchEdit")
        self.search_edit.setPlaceholderText(
            "Search manual, tools, roof guides, or shortcuts (e.g. roof, Alt+Click, WASD, Ctrl+Shift+C)…"
        )
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setMinimumHeight(34)
        self.search_edit.textChanged.connect(self._on_search_changed)

        self.search_count = QtWidgets.QLabel(f"{len(MANUAL_SECTIONS)} sections")
        self.search_count.setObjectName("HelpSearchCount")
        self.search_count.setAlignment(Qt.AlignCenter)
        self.search_count.setMinimumWidth(92)

        search_row.addWidget(self.search_edit, 1)
        search_row.addWidget(self.search_count, 0)
        header_v.addLayout(search_row)
        root.addWidget(self.header_frame, 0)

        # Body: Left navigation rail + Right rich content browser
        body = QtWidgets.QSplitter(Qt.Horizontal, self)
        body.setObjectName("HelpSplitter")
        body.setChildrenCollapsible(False)
        body.setHandleWidth(1)

        nav_panel = QtWidgets.QFrame(body)
        nav_panel.setObjectName("HelpNavPanel")
        nav_panel.setMinimumWidth(220)
        nav_panel.setMaximumWidth(320)
        nav_v = QtWidgets.QVBoxLayout(nav_panel)
        nav_v.setContentsMargins(10, 12, 10, 10)
        nav_v.setSpacing(8)

        nav_heading = QtWidgets.QLabel("MANUAL SECTIONS")
        nav_heading.setObjectName("HelpNavHeading")
        nav_v.addWidget(nav_heading)

        self.nav_list = QtWidgets.QListWidget(nav_panel)
        self.nav_list.setObjectName("HelpNavList")
        self.nav_list.setSpacing(3)
        self.nav_list.setWordWrap(True)
        self.nav_list.setIconSize(QtCore.QSize(18, 18))
        self.nav_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.nav_list.setUniformItemSizes(False)

        for key, title, subtitle, _blocks in MANUAL_SECTIONS:
            item = QtWidgets.QListWidgetItem(title)
            item.setData(Qt.UserRole, key)
            item.setToolTip(subtitle)
            item.setSizeHint(QtCore.QSize(200, 38))
            self.nav_list.addItem(item)

        self.nav_list.currentItemChanged.connect(self._on_nav_item_changed)
        self.nav_list.itemClicked.connect(self._on_nav_item_clicked)
        nav_v.addWidget(self.nav_list, 1)

        nav_hint = QtWidgets.QLabel("F1 Manual · Ctrl+/ Shortcuts · Ctrl+F Search")
        nav_hint.setObjectName("HelpNavHint")
        nav_hint.setWordWrap(True)
        nav_v.addWidget(nav_hint)

        content_panel = QtWidgets.QFrame(body)
        content_panel.setObjectName("HelpContentPanel")
        content_v = QtWidgets.QVBoxLayout(content_panel)
        content_v.setContentsMargins(14, 14, 14, 10)
        content_v.setSpacing(8)

        self.content_browser = QtWidgets.QTextBrowser(content_panel)
        self.content_browser.setObjectName("HelpContentBrowser")
        self.content_browser.setOpenExternalLinks(False)
        self.content_browser.setOpenLinks(False)
        self.content_browser.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.content_browser.anchorClicked.connect(self._on_anchor_clicked)
        content_v.addWidget(self.content_browser, 1)

        body.addWidget(nav_panel)
        body.addWidget(content_panel)
        body.setSizes([255, 725])
        root.addWidget(body, 1)

        # Compact Footer Bar
        self.footer_frame = QtWidgets.QFrame(self)
        self.footer_frame.setObjectName("HelpFooter")
        footer_h = QtWidgets.QHBoxLayout(self.footer_frame)
        footer_h.setContentsMargins(16, 8, 16, 10)
        footer_h.setSpacing(10)

        self.footer_status = QtWidgets.QLabel("")
        self.footer_status.setObjectName("HelpFooterStatus")
        footer_h.addWidget(self.footer_status, 1)

        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.setObjectName("HelpCloseBtn")
        self.close_btn.setCursor(Qt.PointingHandCursor)
        self.close_btn.setMinimumWidth(88)
        self.close_btn.clicked.connect(self.close)
        footer_h.addWidget(self.close_btn, 0)

        root.addWidget(self.footer_frame, 0)

    def _wire_shortcuts(self) -> None:
        find_sc = QtGui.QShortcut(QtGui.QKeySequence.Find, self)
        find_sc.activated.connect(self._focus_search)

    def _focus_search(self) -> None:
        self.search_edit.setFocus()
        self.search_edit.selectAll()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == Qt.Key_Escape and self.search_edit.text().strip():
            self.set_search("")
            event.accept()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------ Theme handling
    def is_dark_theme(self) -> bool:
        return bool(_theme_tokens(self._theme_name)["dark"])

    def apply_theme(self, theme_name: str | None = None) -> None:
        """Apply Light, Dark, or High Contrast palette & QSS, and re-render content."""
        self._theme_name = _detect_theme_name(self._win, theme_name)
        tok = _theme_tokens(self._theme_name)
        bw = "2px" if tok["contrast"] else "1px"

        self.setStyleSheet(f"""
            QDialog#HelpManualDialog {{
                background-color: {tok["window_bg"]};
                color: {tok["text"]};
            }}
            QFrame#HelpHeader {{
                background-color: {tok["header_bg"]};
                border-bottom: {bw} solid {tok["border"]};
            }}
            QLabel#HelpTitleLabel {{
                font-size: 13pt;
                font-weight: 700;
                color: {tok["text"]};
            }}
            QLabel#HelpSubtitleLabel {{
                font-size: 8.8pt;
                color: {tok["muted"]};
            }}
            QPushButton#HelpManualTabBtn, QPushButton#HelpShortcutsTabBtn {{
                background-color: {tok["field_bg"]};
                color: {tok["text"]};
                border: {bw} solid {tok["border"]};
                border-radius: 8px;
                padding: 6px 14px;
                font-weight: 600;
            }}
            QPushButton#HelpManualTabBtn:hover, QPushButton#HelpShortcutsTabBtn:hover {{
                border-color: {tok["accent"]};
                background-color: {tok["hover_bg"]};
            }}
            QPushButton#HelpManualTabBtn:checked, QPushButton#HelpShortcutsTabBtn:checked {{
                background-color: {tok["accent"]};
                color: {tok["on_accent"]};
                border-color: {tok["accent"]};
            }}
            QLineEdit#HelpSearchEdit {{
                background-color: {tok["field_bg"]};
                color: {tok["text"]};
                border: {bw} solid {tok["border"]};
                border-radius: 10px;
                padding: 5px 12px;
                font-size: 9.8pt;
                selection-background-color: {tok["accent"]};
                selection-color: {tok["on_accent"]};
            }}
            QLineEdit#HelpSearchEdit:focus {{
                border-color: {tok["accent"]};
            }}
            QLabel#HelpSearchCount {{
                background-color: {tok["accent_soft"]};
                color: {tok["accent_text"]};
                border: {bw} solid {tok["border"]};
                border-radius: 10px;
                padding: 5px 10px;
                font-size: 8.8pt;
                font-weight: 700;
            }}
            QFrame#HelpNavPanel {{
                background-color: {tok["nav_bg"]};
                border-right: {bw} solid {tok["border"]};
            }}
            QLabel#HelpNavHeading {{
                color: {tok["muted"]};
                font-size: 8pt;
                font-weight: 700;
                letter-spacing: 0.8px;
                padding-left: 6px;
            }}
            QListWidget#HelpNavList {{
                background-color: transparent;
                border: none;
                outline: 0;
            }}
            QListWidget#HelpNavList::item {{
                color: {tok["text"]};
                padding: 7px 10px;
                border-radius: 8px;
                font-weight: 500;
            }}
            QListWidget#HelpNavList::item:hover {{
                background-color: {tok["hover_bg"]};
            }}
            QListWidget#HelpNavList::item:selected {{
                background-color: {tok["accent_soft"]};
                color: {tok["accent_text"]};
                font-weight: 700;
            }}
            QLabel#HelpNavHint {{
                color: {tok["muted"]};
                font-size: 8.2pt;
                padding: 4px 6px 0px 6px;
            }}
            QFrame#HelpContentPanel {{
                background-color: {tok["content_bg"]};
            }}
            QTextBrowser#HelpContentBrowser {{
                background-color: {tok["content_bg"]};
                color: {tok["text"]};
                border: none;
                selection-background-color: {tok["accent"]};
                selection-color: {tok["on_accent"]};
            }}
            QFrame#HelpFooter {{
                background-color: {tok["header_bg"]};
                border-top: {bw} solid {tok["border"]};
            }}
            QLabel#HelpFooterStatus {{
                color: {tok["muted"]};
                font-size: 8.8pt;
            }}
            QPushButton#HelpCloseBtn {{
                background-color: {tok["field_bg"]};
                color: {tok["text"]};
                border: {bw} solid {tok["border"]};
                border-radius: 8px;
                padding: 5px 16px;
                font-weight: 600;
            }}
            QPushButton#HelpCloseBtn:hover {{
                border-color: {tok["accent"]};
                background-color: {tok["hover_bg"]};
            }}
        """)

        # Refresh themed Tabler icons
        self._apply_icons(tok)
        self._refresh_view()

    def _apply_icons(self, tok: dict[str, Any]) -> None:
        accent_color = str(tok["accent_text"])
        icon_color = str(tok["text"])
        hdr_ico = th.icon("help-circle", accent_color, 24)
        if not hdr_ico.isNull():
            self.header_icon.setPixmap(hdr_ico.pixmap(24, 24))
        for row in range(self.nav_list.count()):
            item = self.nav_list.item(row)
            key = item.data(Qt.UserRole)
            icon_name = _SECTION_ICONS.get(key, "info-circle")
            ico = th.icon(icon_name, accent_color if key == self._current_section else icon_color, 18)
            if not ico.isNull():
                item.setIcon(ico)

    # ------------------------------------------------------------------ Navigation & Search API
    def current_section(self) -> str:
        return self._current_section

    def search_text(self) -> str:
        return self.search_edit.text()

    def last_match_count(self) -> int:
        return self._last_match_count

    def content_html(self) -> str:
        return self.content_browser.toHtml()

    def content_plain_text(self) -> str:
        return self.content_browser.toPlainText()

    def select_section(self, key: str, *, clear_search: bool = True) -> bool:
        """Switch to section *key* (supports aliases like ``'manual'``, ``'shortcuts'``, ``'roofs'``)."""
        resolved = _resolve_section_key(key)
        if resolved not in _SECTION_BY_KEY:
            return False
        self._current_section = resolved

        if clear_search and self.search_edit.text():
            self.search_edit.blockSignals(True)
            self.search_edit.clear()
            self.search_edit.blockSignals(False)

        self._sync_nav_selection()
        self._sync_mode_buttons()
        self._apply_icons(_theme_tokens(self._theme_name))
        self._refresh_view()
        return True

    def set_search(self, query: str) -> int:
        """Set live search *query*, filter all manual sections & shortcuts, and return match count."""
        text = "" if query is None else str(query)
        if self.search_edit.text() != text:
            self.search_edit.blockSignals(True)
            self.search_edit.setText(text)
            self.search_edit.blockSignals(False)
        return self._refresh_view()

    # ------------------------------------------------------------------ Internal slots
    def _sync_nav_selection(self) -> None:
        self._nav_syncing = True
        try:
            for row in range(self.nav_list.count()):
                item = self.nav_list.item(row)
                if item.data(Qt.UserRole) == self._current_section:
                    self.nav_list.setCurrentRow(row)
                    break
        finally:
            self._nav_syncing = False

    def _sync_mode_buttons(self) -> None:
        is_shortcuts = self._current_section == "shortcuts"
        self.manual_tab_btn.setChecked(not is_shortcuts)
        self.shortcuts_tab_btn.setChecked(is_shortcuts)

    def _on_manual_tab_clicked(self) -> None:
        target = "quickstart" if self._current_section == "shortcuts" else self._current_section
        self.select_section(target)

    def _on_nav_item_changed(
        self,
        current: QtWidgets.QListWidgetItem | None,
        _previous: QtWidgets.QListWidgetItem | None,
    ) -> None:
        if self._nav_syncing or current is None:
            return
        key = current.data(Qt.UserRole)
        if key:
            self.select_section(str(key), clear_search=True)

    def _on_nav_item_clicked(self, item: QtWidgets.QListWidgetItem | None) -> None:
        if item is None:
            return
        key = item.data(Qt.UserRole)
        if key and (self.search_edit.text().strip() or key != self._current_section):
            self.select_section(str(key), clear_search=True)

    def _on_search_changed(self, _text: str) -> None:
        self._refresh_view()

    def _on_anchor_clicked(self, url: QtCore.QUrl) -> None:
        raw = url.toString()
        if raw.startswith("section:"):
            self.select_section(raw[len("section:"):], clear_search=True)
        elif raw.startswith("search:"):
            self.set_search(raw[len("search:"):])

    def _refresh_view(self) -> int:
        query = self.search_edit.text().strip()
        if query:
            html, count = render_search_results_html(query, self._theme_name)
            self._last_match_count = count
            self.search_count.setText(f"{count} match{'es' if count != 1 else ''}" if count else "No matches")
            self.footer_status.setText(f'Live search: "{query}" · {count} match{"es" if count != 1 else ""}')
            self.content_browser.setHtml(html)
            self.content_browser.verticalScrollBar().setValue(0)
            return count

        html = render_section_html(self._current_section, self._theme_name)
        self._last_match_count = 0
        _, title, subtitle, _ = _SECTION_BY_KEY[self._current_section]
        self.search_count.setText(f"{len(MANUAL_SECTIONS)} sections")
        self.footer_status.setText(f"{title} — {subtitle}")
        self.content_browser.setHtml(html)
        self.content_browser.verticalScrollBar().setValue(0)
        return 0


def _is_dialog_alive(dlg: Any) -> bool:
    if not isinstance(dlg, HelpDialog):
        return False
    try:
        import shiboken6

        return bool(shiboken6.isValid(dlg))
    except Exception:
        try:
            dlg.objectName()
            return True
        except RuntimeError:
            return False


def open_help_dialog(win=None, *, tab: str = "manual", query: str = "") -> HelpDialog:
    """Open or raise a single reusable ``HelpDialog`` on *win*, switching to *tab* and *query*."""
    dlg = getattr(win, "_help_dialog", None) if win is not None else None
    if not _is_dialog_alive(dlg):
        parent = win if isinstance(win, QtWidgets.QWidget) else None
        dlg = HelpDialog(parent, tab=tab, query=query)
        if win is not None:
            win._help_dialog = dlg
    else:
        dlg.apply_theme(_detect_theme_name(win))
        dlg.select_section(tab, clear_search=not bool(query))
        if query:
            dlg.set_search(query)
        else:
            dlg.set_search("")

    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg
