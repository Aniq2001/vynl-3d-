# PostTerra SketchMapper

A desktop **3D modeller** in the spirit of SketchUp, with **AutoCAD-style drafting**: open **scans** (LAS/LAZ point
clouds, `.bin` scans, CloudCompare / Cloud Mapper outline files, OBJ meshes) and find their **building outlines**, or
turn a scan into a whole **3D model in one click** (roofs, colours, ground and trees; fixed rules, no AI), draw
buildings with push/pull tools or typed commands and exact coordinates, **shape any face** like SketchUp (draw on it,
split it with a line, offset it, push/pull it, raise an edge into a gable), **import and export 3D models** (OBJ, STL,
PLY, glTF/GLB, OFF, 3MF, Collada, and SketchUp `.skp`: 2021 and newer built in), put the design **on the map** (Google
Earth KMZ, Esri File Geodatabase, Scene Layer Package), keep things on **layers**, and decorate them with **stickers
and textures** that wrap round the buildings like vinyl.
Its tools are made from scratch to work in a familiar way; no code or files come from SketchUp or AutoCAD.

## Licence

PostTerra SketchMapper is free software: you can redistribute it and/or modify it under the terms of the GNU General
Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE) (GPL-3.0-or-later).

Copyright (C) 2026 PostTerra. Parts taken from other projects keep their own copyright and licence lines; Help ›
About lists them (postterra_sketchmapper/open_source.py). GPL-3.0 code, such as IngeTrazo's, may be used from
2026-12-18: keep its `SPDX-License-Identifier` and `Copyright` lines and say what was changed.

The installed app is compiled, so its source code goes with it: every setup build (tools/build_package.py) and every
live update (tools/publish_update.py) puts `app\postterra_sketchmapper\SOURCE-CODE.zip` in the app folder — the app's
Python code, the Rust engine, the build and setup scripts, LICENSE and this README, as they were for that version
(pictures and icons ship as they are). Help › About links to it.

## Install and run

```
python -m pip install -r requirements.txt
python -m postterra_sketchmapper
```

Or double-click **`PostTerra SketchMapper.bat`** (you can also drop a 3D model, a DXF drawing or a project file onto it).
A model you downloaded (from SketchUp's 3D Warehouse or anywhere: `.skp`, `.glb`, `.obj`, `.dae`, a `.zip` or `.kmz` with
a model in it, up to 100 MB) dropped on the `.bat` or on the window lands **on the mouse in the open design**, ready to
place, and is kept under *Downloaded* in the 3D Warehouse. If PostTerra is already open, the open one takes it and comes
to the front: no second copy starts. Bigger files, scans, drawings and projects open as before.

### On a PC without Python

Build it once on a PC with Python and Visual Studio's C++ tools (Inno Setup 7 too, for the setup):

```
python tools/build_package.py
```

It makes, in `dist/`: the folder **`PostTerra SketchMapper`** (about 830 MB, Python and every library inside), a
**zip** of it and a **setup** (installs for the user without admin rights). Unzip and double-click
**`PostTerra SketchMapper.exe`**, nothing else to install. **`PostTerra SketchMapper (safe graphics).exe`** starts
without glass and animations, for old laptops, virtual machines and Remote Desktop. The very first start after
unpacking a zip takes longer while Windows' virus check reads the new files; the setup gets that done while it
installs (`postterra_sketchmapper/warmup.py`), so the first start is as quick as any. `python tools/build_package.py --check`
checks a build: every DLL it needs is in it, and it starts with a bare PATH and no Python settings.
`--no-updates` makes a setup of changes that are only on your PC: the copy it installs never takes live updates, which
would put the published app in their place.

### Live updates

Copies installed with a setup update themselves. Every five minutes they look at the `live` release of the public
repository **Anthony03s/postterra-sketchmapper-updates**. When there is a newer version they download it in the
background and show **Update ready · Restart** at the bottom of the window. It goes in at the next start.
**Help > Check for updates** looks straight away, and a small box says so when you have the latest version;
**Help > Get updates automatically** turns the automatic check off. If a new version fails to start twice,
the third start goes back to the old one and never takes that version again. When an update needs a newer Python or
new libraries, the window says **New setup needed · Download** instead. Copies installed before
11 December 2026 need the new setup once, by hand.

On the owner's PC, `tools/autosync.py` starts `tools/publish_update.py` after each sync. The publisher builds the
compiled app (no source code), checks that it starts, saves and opens a project and can still take later updates,
signs it and uploads it. It waits while tests, builds or other heavy jobs run, or while memory is short. Its log is
`.git/live-update.log`. It works in `%USERPROFILE%\.postterra-live-update\` (about 1.7 GB: the last setup's Python,
the check copy and the Rust build); deleting that folder is safe, but then nothing publishes until the next `--setup`.

- **The signing key** is `update-signing.key` in `%APPDATA%\PostTerra SketchMapper\`. With the Microsoft Store
  Python, Windows keeps that file in
  `%LOCALAPPDATA%\Packages\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\LocalCache\Roaming\PostTerra SketchMapper\`.
  Keep a copy offline (a USB stick). Without it no update can ever be signed again, and installed copies would
  need a new setup. Never share it or put it in a repository.
- **A new setup:** build it with `python tools/build_package.py`, then run
  `python tools/publish_update.py --setup dist\PostTerra-SketchMapper-Setup-0.1.0.exe`. That uploads it and makes
  its Python the one updates are checked with.
- **Turn publishing off:** `git config autosync.publishUpdates false` (on again with `true`). Only this PC
  publishes; Aniq's copy never does.
- Anyone who can push to the code repository can ship code to every installed copy. Keep two-step sign-in on for
  both GitHub accounts.

### Graphics quality (old and weak PCs)

**View > Graphics quality**: **Automatic** (the default) looks at the graphics chip, the memory and whether it runs
over Remote Desktop or in a virtual machine, and picks **Low** (no glass, no animations, no see-through sorting,
textures up to 2048 pixels, up to 1 million points drawn) on weak PCs, **Balanced** (glass read only once the view
is still, textures up to 4096) on built-in graphics or under 10 GB of memory, and **High** otherwise. Pick a level
to override it; `--graphics=low` (or the environment variable `POSTTERRA_GRAPHICS=low`) does it for one start.
Graphics without OpenGL 3.2 get a message instead of a crash.

### Launcher page

Double-click **`PostTerra SketchMapper Launcher.bat`** (or run `python -m postterra_sketchmapper.launcher`). Your web browser opens a
page where you can:

* **Start** the app, or **Open a project or model…** (the app opens straight into its Open dialog);
* reopen a **recent file**, or try the **sample buildings** (an OBJ model, made on first use);
* run the **checks**: setup (are all parts installed, with an *Install missing parts* button), the window self-test
  (with its screenshot) and the unit tests. Handy on a tester's PC;
* open the **tester checklist** (`docs/prototype-test.html`) and see the **GitHub sync** state.

If the app crashes on start, the page shows the error so it can be copied and sent.
A web page can't start programs by itself, so a small helper (`postterra_sketchmapper/launcher.py`) does it for the page. The helper
listens on 127.0.0.1 only, so other computers can't reach it. It only accepts requests from its own page that carry
the page's secret token, and only does the fixed jobs listed above. It stops when you close the page, or with
**Close launcher**.

## The window

```
☰  PostTerra SketchMapper  file   3D | Plan + 3D | 3 views  Scenes +  Find a tool…  ◧ ◨  ↶ ↷  Design|Present  ☾  Export
tool │                                                       3D ▾  Fit  Show ▾ │ tray
rail │ ┌ the 3D view, the whole width ──────────────────────────────────────┐ │ icons
     │ │ ╭ Workflow ───╮                                    ╭ Scene ─────╮ │ │ (Scene,
     │ │ │ step page    │   (panels float over the view    │ selected … │ │ │ Materials,
     │ │ │ ← Back Next →│    as cards of liquid glass)     │            │ │ │ Tags …)
     │ │ ╰──────────────╯  status chip               axes  ╰────────────╯ │ │
 Sun │ └────────────────────────────────────────────────────────────────────┘ │
Memory 12.4 / 15.7 GB  ▴ Command: [            ]  SNAP GRID ORTHO         messages   pet
```

* **Compact, so the 3D view is big** (2026-12-11): the **3D | Plan + 3D | 3 views** switch and **Scenes** sit in the top
  bar; each view's picker (**3D ▾**: what it looks at and, with more views, ◀ ▶ moving and fitting it), **Fit** and
  **Show ▾** end the tool row (with the tools on the top they share its row; when it is full, or the tools stand on a
  side, they have a thin row of their own). The **command line** is in the status row, one line: **▴** opens its
  messages above it (HELP opens them itself), and each answer also shows as the status message. The 3D view has the same
  strip of backdrop at the left and the right edge. A narrow window drops the file name, then the app's name, then
  Scenes from the top bar rather than squeezing it.

* **The window opens filling the screen** (maximized: the title bar and the Windows taskbar stay). **F5** (Present)
  takes it to true full screen; **Esc** comes back to the maximized window.
* **Find a tool…**: the search box on the top bar, just left of the panel buttons (**Ctrl+K** or **Shift+S** jumps
  into it). Type a few words, in any order: every tool, camera tool, side panel and menu command that has them is listed
  under the box with its icon, where it lives and its key; words in a tool's description count too, so "door" finds
  Designs…. **Enter** runs the first one (↑ ↓ choose another), a click runs any row, **Esc** clears the box.
* **Top bar**: **New**, **Open**, **Save**, **Save as**, **Import 3D model**, the
  **TIFF / GeoTIFF Photo Studio** and **Put an aerial photo or GeoTIFF map under the design** have buttons after the
  file's name.
  **☰** opens the **menu panel**: a search box across the top, the sections (File, Edit,
  Workflow, Tools, View, Help) down the left, and the chosen section's commands on the right with their icons and
  shortcuts; on/off settings are switches, one-of-several choices have a dot, and File starts with big **New, Open,
  Save, Import** tiles. Type to search every command, ↑ ↓ and **Enter** to run one, **Esc** to close. Every shortcut
  works without opening it. Then the two **panel buttons** (fold the left / right panels away), **Undo / Redo**,
  the **Design | Present** switch, the **theme** button and **Export** (jumps to step 4).
* **The 3D view always takes the whole width** between the tool rail and the tray icons. The **Workflow** panel (the
  step pages) and the **Scene** panel (with the properties of whatever is selected) float over it as cards of
  **liquid glass**: you see the model through them, blurred and with livelier colours; at the rounded edge the view
  bends as through thick glass, a bright rim catches the light, and the tint grows stronger over a bright view so the
  text stays readable. The status chip and the orientation axes move to the free part of the view between the cards.
* **More room for the 3D view**: the two panel buttons left of Undo (or **Ctrl+B** for the left side,
  **Ctrl+Alt+B** for the right) fold that side's cards away; click again to bring back exactly what was there. A
  card's **×** folds it too. **Drag a card's inner edge** to make it wider or narrower. The right side never shows two
  cards: a tray panel (Materials, Tags…) takes the Scene's place, and closing it brings the Scene back. The Workflow
  card is as narrow as its pages allow. Which sides are open, and how wide they are, is kept for the next start.
* The glass reads the 3D picture behind it after a redraw: all the glass together, at most 20 times a second while
  the view moves, and the last frame once more when it stops. The cards' rounded corners show the live view. When
  nothing changed, nothing is redrawn or read again, so an idle window costs nothing. The ground grid is drawn with
  the solid things (a see-through grid made VTK draw the whole scene in layers every frame), and edges are smoothed
  4× (8× looked the same on sharp screens at about half again the graphics time).
* **Every other window is glass too.** Dialogs and message boxes (and Qt's own input and colour boxes) are a sheet of
  liquid glass over the same soft colour field as the main window. Menus, the ☰ panel, drop-down lists and tooltips
  are see-through: what lies under them shows blurred, as under the cards. In the **Location on Earth** window the map
  fills the window and its controls float over it on glass. On Windows the title bars follow the theme (dark in the
  dark theme). Only the file Open / Save boxes are Windows' own.
* The rail is compact: small icons only, close together, with each tool's name and key in its tooltip. ☰ View → **Tool
  names on the rail** puts the words back under the icons (remembered for the next start).
* **Move the tool bar** anywhere: drag its dotted grip to the left, top, right or bottom edge of the window, or drop it
  away from the edges to float it over the window (it keeps its shape). On the top or bottom it lies in a row (two rows
  on a narrow window); on the top it has its own row under the top bar, and on the side of the panel icons a column of
  its own beside them. Right-click it, or ☰ View → **Tool bar**, to send it to an edge without
  dragging. It opens on the same edge next time (a floating bar comes back on the edge it last sat on).
* **Move the panel icons** the same way (the column of panel buttons on the right): drag their dotted grip, right-click
  them, or ☰ View → **Panel icons**. On the top they sit in the tool bar's row, right after the tools (in a row of
  their own when the tool bar is elsewhere); on the bottom they share the tool bar's row; on a side they keep a column of
  their own. The panels still open where they did, and the place is kept for the next start.
* **Themes.** The **theme** button (the palette, top bar) opens a picker with every ready theme as a small swatch:
  **Light** (the default), **Dark**, **Ocean**, **Forest**, **Sunset**, **Lavender** and **Graphite** (plain, solid and
  the fastest), then the **Festive themes**, then your own. A theme dresses the window only: the bars, rails, panel cards, command
  bar, menus and dialogs. The 3D view and the buildings never change; the 3D background, the plan, the labels and the
  outline colours follow the theme's light or dark base, as before. **Christmas** has falling snow (on the bars, cards,
  command bar and dialogs, never on the 3D view), twinkling lights under the top bar, snow caps on the cards and a gold
  star before the app name. ☰ View → Theme also has **High contrast**. The choice is kept for the next start.
* **Festive themes**, after the user's Khubaib character sheet: **Chinese New Year** (red lanterns hanging in the free
  space of the top band, oranges and a red packet in the status row, and a red-and-gold **dragon** that flies along a
  wave over the top bar and the tab row when the theme is picked, then every 15 s), **Hari Raya** (a gold moon and star
  before the app name, three ketupat of different sizes that spin on their strings when clicked, a gold songket trim
  under the top bar, warm pelita lights floating up, pelita lamps), **Gawai** (a band of beadwork under the top bar
  with beaded tassels hanging from it, a hornbill gliding across, hornbill feathers drifting down, rice stalks, a sape
  whose strings ring when it wobbles, and a tajau), **Halloween** (hanging jack-o'-lanterns, bats crossing the free
  space, ghosts fading in and out, jack-o'-lanterns in the status row), **Christmas** (snow, lights, snow caps, the
  star, a tree and gifts), **Sakura** (cherry-blossom petals, all of April) and **Autumn** (maple leaves, all of
  November). The decorations are lively: falling things swirl round the pointer and drift in the wind, decorations
  swing when the pointer comes onto them, a click on one sets off its festival's effect (sparks, sparkles, a glow and
  bats, a gust of petals or leaves, the lights' chase and a snow flurry), and a festive theme coming on gets a
  2-second welcome. The decorations sit only in free space: never on a button, a field or the 3D view; only a
  decoration's own box takes a click, so the controls beside them work as always. Each festive theme also dresses **Khubaib** in
  the 3D view in that festival's outfit, and he greets you for it (Gong Xi Fa Cai! ...). Pictures (Save picture,
  Present) show what is on screen; saved designs and 3D files (GLB, KMZ, SKP ...) keep his PostTerra polo. With
  animations off the decorations stand still and the dragon rests. Any theme can have them: Theme studio › Extras ›
  Decorations, Khubaib wears, The Chinese New Year dragon.
* **A pet** in the status row (off unless you switch it on): Theme studio › Extras › **A pet in the status row**, and
  pick a **Cat**, a **Dog** or a **Penguin**. It has the free stretch at the bottom right to itself (never the memory
  reading, a message or the festive props; the row grows a little taller while it shows): it walks left and right
  along it, sits and looks round, plays with its toy (a ball of yarn, a tennis ball, a snowball: a play bow, a pat and a
  chase; the penguin slides after it on its belly) and naps now and then; it looks at the pointer when it comes near
  and hops with a heart when clicked. It belongs to the app, not to a theme, is hidden in Present and sits still with
  animations off, on Balanced or Low graphics (View › Graphics quality › High brings it to life), or with the app in
  the background.
* **Theme studio** (*Customize theme…* in the picker, or ☰ View → **Theme studio…**): change the colours, the glass
  (see-through, blur, Liquid / Frosted / Solid), the roundness of every corner, the font and its size, and the extras
  (snow, petals, leaves, ghosts, rising lights, feathers, lights, snow caps, star). Every change shows on the app at once and saves itself; the first change to a ready
  theme makes "*name* (my copy)", so the ready ones stay as they are. Colours › **Blocks** sets the colour of plain walls
  and roofs (white to start with) in the open design and in new ones: painted faces keep their paint, and a design saved
  before keeps its own colours. **Undo changes** puts back the theme, block colours and layout
  that showed when the studio opened and removes the copies made since. A warning shows when text would be hard to
  read on the panels. **Export… / Import…** pass a theme to another PC as a `.pttheme` file. The **Layout** section
  mirrors left and right (tool rail on the right, panels on the left), sets the card spacing and the rail icon size,
  and puts the tool names under the icons; the layout stays when you pick another theme.

## Steps

The steps choose what the step panel shows. Each page ends with a hint card, a **← back** button to the step before
and a **Next: … →** button; ☰ **Workflow** (or **Alt+1 … Alt+4**) goes straight to any step, in any order.

| Step | What you do |
|---|---|
| **Start** | **New empty scene**, **Open a scan…** (Ctrl+Shift+O: LAS, LAZ, BIN, XYZ, PTS, or a mesh), **Import 3D model…** (Ctrl+I, as many as you like), **Import a DXF drawing…** (AutoCAD: the closed outlines on the layers you tick become buildings, on layers named after the drawing's; outlines inside another are courtyards, a thickness or a roof-over-base pair gives the height, and real-world coordinates are kept for exports), **Floor plan from a picture…** (File menu: traces walls, doors, windows and rooms from a floor-plan photo or scan offline, lets you set the scale and fix items, and saves a clean layered AutoCAD DXF or adds the rooms straight to the 3D model), **Open project…**, **Add a sample model**, **Try the demo scan**, or a **recent file**. *Import options ▸*: the up axis and the units the file was drawn in. *Scan options ▸*: the `.bin` layout and how points are drawn (RGB, elevation or LAS class; point size; P shows / hides them). |
| **Model** | With a scan open: **Auto 3D model (one click)** (see below), or step by step: **Find outlines** (its settings under *Advanced ▸*), then **Build 3D blocks**. The selected building (name, height, hide, delete) or model (name, layer, colour, hide, delete). **Layers**: tick = visible, *Locked* stops edits, *New*, *Zoom to layer* (the view fits everything on it), *Make current*, *Move here* (moves the selection onto it), *Colour…*, *Delete*; right-click a layer for the same and *Select everything on it*. In the Scene list, right-click any row (group, component, building, model or sticker) → *Zoom to*. |
| **Stickers** | The **sticker library** (below): click a sticker, then a wall or roof. On a building wall it **wraps round corners and over the roof edge** like vinyl (untick *Wrap round corners* in the sticker's panel to stop it at the edge). **Facade from photos…** puts a real building's facade from a photo onto a wall (below). *Surface material ▸* tiles brick, windows, glass, roof tiles, concrete or your own picture over all buildings or the selected ones. |
| **Export** | The whole scene as **OBJ, GLB, glTF, STL, PLY, OFF, 3MF**, **Collada (DAE)** or **SketchUp (SKP)**; building **footprints** or **3D outlines** (roof and base rings plus every corner edge from roof to bottom) as **DXF** or **GeoJSON**, in real-world coordinates; **maps and GIS**: Google Earth (**KMZ**), File Geodatabase (**GDB**), Scene Layer Package (**SLPK**), Skyline TerraExplorer (**3DML**, needs TerraExplorer Pro); a screenshot; the project (`.ptsm`; older `.vynl` projects still open). |

## Short menu and tool bar

The tool bar and the ☰ menu show the everyday tools first: File, Edit, Camera, Draw, Tools, View, Map and scan,
Ready-made, Window, Help. Every other command is under **More tools**, **More files** and **More views**, and the search
box at the top finds them all. ☰ Window → **Short menu and tool bar** (or `SHORTMENU OFF`) brings back the long menus and
the long tool bar described below. A tool bar you arranged yourself stays as you arranged it.

* **Section Box** (`SECTIONBOX`): a box round the selection, or round the whole model, cuts away what is outside. Drag an
  orange grip, or click it, move and click again; type a distance to be exact. Enter: done, the cut stays. ☰ View →
  Sections switches it on and off or takes it away. It is saved with the design.
* **Split with Plane** (`SPLITPLANE`): point at a wall and click to cut the building or model in two, straight through
  there. Shift: a level cut. Type how far from the end. **Split at the Section Plane** cuts at any slope.
* **Split into Pieces** (`PIECES`): every loose part of the selection becomes a thing of its own.
* **Edit 3D Text…** (`EDITTEXT`): change the words, font or size of 3D Text you placed, where it stands now.
* **North** (`NORTH`, `NORTH 30`): click a point, then where north is. The sun follows; the model doesn't move.
* **Ground photos don't flicker**: photos lying on each other at the same height (a city GeoTIFF under a 2 km orthophoto) each get a depth layer (ui/photo_layers.py): the biggest at the back, smaller ones in front, all behind faces drawn on them and in front of the online map.
* **Short tool tips**: a tool button's tooltip is only its name and key, e.g. "Roof (Shift+R)" (ui/inge_tools.py); the long text stays in the bottom status line.
* **Paint Bucket as IngeTrazo's** (ui/inge_paint.py): picking the tool turns **Copy from Map / Face** on (the first click copies a map or a face, the next ones paint; a swatch chosen in the Materials panel paints at once); the face under the mouse is marked orange; a click paints that face, a **closed group** as a whole (a face with its own material keeps it); **pictures** (ground photos, maps) are not painted; a **tap of Alt** switches the eyedropper on or off (Alt+click samples once); sampling a face with no paint gives **Default**, which takes paint off; **Ctrl** = the joined faces of the same material, **Ctrl+Shift** = this object, **Shift** = the whole model ("Material replaced on N faces"); the same material means the same name and tile size.
* **Line as IngeTrazo's** (ui/inge_line.py): on open ground the tool stays **Line** (no switch to Polygon); each click keeps one piece at once (one undo step each); a click on the start, or a piece that closes a loop with lines already there (an arc, say), makes the face; Ctrl+Z takes the last piece back; Esc or Enter ends the line and keeps it; Right / Left / Up hold red / green / blue, Down runs parallel then square to the edge under the mouse; typed: a length (minus goes back) or dx;dy;dz.
* **Rectangle, Circle and arcs as IngeTrazo's** (ui/inge_rect.py, ui/inge_round.py): sides within 4 % make a **square** ("Square" and a diagonal); a lone typed number sets the side the mouse was stretching; a circle's corner points at the mouse, its label is "R 3.00 m (24 sides)", 3 sides or more, and a number typed before the centre is the sides; 2 Point and 3 Point Arcs have **16 pieces**; the 3 Point Arc on the ground leaves an arc.
* **Move, Rotate, Push/Pull and Tape as IngeTrazo's** (ui/inge_move.py, ui/inge_tape.py): Move is **two clicks** (letting go of a drag keeps it on the mouse until the next click); in Rotate a click on the thing sets the centre there; a tap of **Ctrl copies for one move, turn or push** ("Move a copy: on", "Keep the base: on"); the Tape starts in **guide lines**, Ctrl cycles guide lines, guide points, measure only; started on open space it only measures.
* **Eraser and Select as IngeTrazo's** (ui/inge_eraser.py, ui/inge_select.py): an Eraser sweep marks what it crosses in **red** and erases it all when the button is let go (one undo step; Esc keeps everything); the edge under the mouse lights **blue**; a Lasso drawn **anticlockwise** takes what it touches (dashed green), **clockwise** only what is wholly inside (solid blue), and a crossing box is dashed green; **Backspace** in Select deletes the selection; in an opened group a click on empty space first clears the selection, the next one leaves the group.
* **Offset and Follow Me as IngeTrazo's** (ui/inge_offset.py, ui/inge_followme.py): before the Offset click the face's edge nearest the mouse shows thick blue with a red square; the click fixes that edge and the distance is from **that edge's line** (across it goes outwards), with no grid rounding, a red dashed line and a white dot; no double-click repeat; a number typed goes the way the mouse is (inwards before it moves), minus turns it round, and a number typed straight after an offset makes it again at that size in the same undo step. **Follow Me** starts with the profile and path way: click the profile face, then **move over edges** — the path joins up along them in red with the sweep shown (back over an edge takes it off, back to the start closes it) — and a click finishes; with the path selected first, one click on the profile sweeps and the selection is used up. The ready-made mouldings stay in the Follow Me menu.
* **Protractor, Dimension, Text and Section as IngeTrazo's** (ui/inge_protractor.py, ui/inge_annotate.py, ui/inge_section.py): the **Protractor** snaps to 15° only near the vertex (within 75 px), farther out it is free to 0.1°; a typed angle goes the way the mouse is, and a number typed straight after turns that guide (minus: the other side) in one undo step; picking it always starts with guides on, Ctrl says "Create guides: on / off - measure only". **Dimension**: a first click on the body of an edge takes both its ends, the next click places it. **Text** is always two clicks (the point, then where the label goes) and asks in a multi-line "Text" box, filled with the edge length, face area or the point's (x, y, z). **Section Plane**: a glyph follows the mouse; the click puts the plane exactly there as the one active cut, then the tool goes back to Select.
* **Angle Dimension, 3D Text and Section Box as IngeTrazo's** (ui/inge_angledim.py, ui/inge_text3d.py, ui/section_box_part.py): the **Angle Dimension** has the key Shift+D; a first click on the body of an edge takes it as one side and a click on a second edge finds the corner (where the lines meet), or click the corner and a point on each side; a last click places the arc, and the mouse picks which of the four angles and how far out. **3D Text**: one line, Bold, 25 cm high, 5 cm deep (0 = flat); the letters follow the mouse, stand with their back on a wall or stand up on open ground; right-click › Edit 3D Text… (unchanged does nothing). **Section Box**: with things selected it makes a new box round them (5 %, at least 1 cm), else it takes up the box there is; grips have double arrows, the face under the mouse lights up and can be dragged itself, a face is pulled level with a corner within 8 px, its distance shows at the face, a typed number goes the way of the drag (out before any move, minus turns it), Enter or Tab ends.
* **Solid Tools as IngeTrazo's** (ui/inge_solid.py, ported from IngeTrazo, GPL-3.0-or-later): with solids selected, Outer Shell, Union and Intersect run at once on all of them (Split on two), then Select; Subtract and Trim ask for the clicks (the first one cuts). Otherwise click solid 1, then solid 2; Union and Outer Shell keep adding each further click to the result. The pointer shows 1, 2 or a grey cross (not a solid); the first pick is selected, Esc drops it; refusals use IngeTrazo's words. **Split with Plane** takes no clicks: with solids selected it puts an orange see-through cut plane through their middle (level, a fifth wider) and switches to Move; place it with Move or Rotate, then Enter or right-click › Split with This Plane cuts every solid it goes through, all the way across, and the plane goes (one undo step). Any model that is one flat face works as a cut plane too. Split at the Section Plane stays as an extra. **Live Union / Live Subtract / Live Intersect** (ui/inge_live.py, live_bool.py): click the piece, then the building or model it acts on; the piece leaves the view but keeps acting (kept in the design's file), and the result follows it: while a Live tool is in hand the pieces show as blue ghosts, a click on one (or on the hole it made) opens it as a model for Move, Rotate, Scale or Push/Pull, Esc puts it back. Moving the result takes its pieces along. Right-click a live result: Live Pieces (Edit Piece, Live Operation, Take Out), Apply Live Boolean, Remove Live Boolean. A piece taken out comes back as a model; textures on a live result are not kept.
* **As IngeTrazo does**: in Circle a tap of **Ctrl** makes a **guide circle** (a grey ring to snap to; Edit › Delete
  Guides takes it away); in Rectangle a tap of **Ctrl** switches between drawing from a corner and **from the
  centre**, before or after the first click; **double-click** a dimension to change its text (`<>` is the length), a
  text label to change its words, or a section plane to switch its cut on or off; **Alt** held while moving a door or
  window glued to a wall moves it off the wall (and onto another building's wall that faces the same way); in **Follow Me** select the path's 3D lines first, then click the face
  that is the shape; Push/Pull says when several selected faces move together.
* **Oblique Projection** (☰ Camera, or `OBLIQUE CABINET 45`): Cavalier, Cabinet (30°, 45°, 60°) and Military (45°,
  30°/60°) drawing views. Pan and zoom keep the slant; turning the view ends it.
* **New from template…**, **Save as template…**, **New window** and **Save the selection as a design…** (☰ File).
* **Show only this tag** (right-click a tag, or `ONLYTAG name`), and **Show the tags as before** (`ALLTAGS`).

## Tool rail

On a short screen (1366 x 768, or a laptop scaled to 125 % or more) the rail's buttons go two by two, like SketchUp's large tool set, so the whole window fits; on a taller window they stand in one column again.

| Tool | Key | Use |
|---|---|---|
| **Select** | Space | Click a building, model or sticker (Ctrl+click adds more). Drag any sticker to move it; a selected sticker gets grips to resize, stretch and turn it. |
| **Rectangle** | R | Click two corners on the ground, or type them: `0,0` then `@12,8`. As in SketchUp it is a **flat face** until you pull it up with **Push/Pull** (P); so is everything else drawn on the ground. (Set *New height* in the Drawing section to get a block of that height at once.) Faces that overlap are cut where they cross, and a line from edge to edge of a face cuts it in two. Started on a building's face (a roof, a wall) it draws on that face instead: click the opposite corner or type `width,height`; the rectangle becomes a face of its own. An arrow key first (**→**, **←** or **↑**, also for Circle, Equal-sided Polygon and the arcs) stands it on an upright or level plane: a flat face that stands alone. |
| **Polygon** | Shift+L | Click or type the corners (`@10<90` = 10 m at 90°); click the first corner or press Enter to finish. Press **A** and the next side is **curved**: an arc that carries on smoothly from the side before (the first side becomes a half circle); **L** makes the sides straight again (typing `a` / `l` in the command line does the same, as in AutoCAD's PLINE). |
| **Circle** | C | Click the centre, then click or type the radius: a round flat face for Push/Pull, drawn with *Circle sides* straight sides (Drawing section). |
| **Equal-sided Polygon** | | SketchUp's Polygon: click the centre, then click a corner or type the radius. Type `8s` for 8 sides (3 to 96), before or right after. The **Polygon** tool (Shift+L) still draws any outline, corner by corner. |
| **Curve** | A | Press on a wall (or near a roof edge) and drag out or in: the wall bends into an arc. Type the exact bulge after the drag (`2`, or `-1.5` to bend it in); the status bar shows the arc's radius. The building keeps its colours and textures, and a bend so deep that walls would cross is refused. Works on plain blocks (a shaped roof first needs *Make block*). |
| **Shapes** | | Opens the **Shapes** panel (below): ready building shapes to drop in, like Canva's shapes. |
| **Line** | L | Click an edge of a face, then another edge of the same face: the line splits the face in two (corners and edge middles snap). Clicked on open ground it draws the outline of a new face instead, as SketchUp's Line does (it carries on as Polygon). **↑** draws straight up (the 3D Line takes over where it must); **↓** with the mouse on an edge keeps the line parallel to it, again: square to it. |
| **Cut** | U | Doors, windows and openings on any wall (or roof): pick **Square**, **Circle**, **Curve** or **Free draw** in the chips at the top of the view (Tab goes to the next), draw the shape on the face, then move the mouse to push it in or pull it out and click, or type a depth (`0.3`) or `t` for a hole right through. Round shapes stay round. Each cut is one Undo step. |
| **Roof** | Shift+R | A roof of its own on any building, apart from its walls: pick **Flat**, **Shed**, **Gable**, **Hip**, **Pyramid**, **Mansard**, **Gambrel**, **Butterfly**, **Saw-tooth** or **Draw** in the chips, then click a building. The bar under the chips sets the pitch, ridge height, eaves overhang, thickness (a flat roof's parapet) and turns the ridge; drag the ridge up, down or across, or an eaves edge out, and type `30°` or a length to make it exact. Tab changes the roof being edited; Delete takes it off. Each change is one Undo step. |
| **Offset** | F | Click a face, move inwards and click, or type the distance: a copy of the face's outline inside it (a parapet, a frame, a roof light). Outside the face it goes outwards: on the wall round a window, or as a flat face that stands alone. With 3D lines selected (or a click on one) it makes parallel lines. |
| **Push/Pull** | P | Drag a flat top up/down to change the height, or a wall out/in: only that wall moves, with the gable's triangle on it and the doors, windows, lamps and stickers that hang on it, and the roof stays where it is (one **locked** to its walls is fitted to them again). To push or pull a roof itself (its slopes, or the strip along a gable end, which moves on its own), click the roof with Select first, then press P. On a shaped building (one with its own faces) it pushes or pulls the face you grab: the faces at right angles to it stretch, the others get new side faces; type the distance after the drag to make it exact (it goes the way you dragged: drag into a wall and type `0.3` for a 0.3 m recess; a minus sign turns it round). Move, Rotate and Push/Pull also work by clicks: click, move the mouse, click again (Esc puts it back). |
| **Move** | M | Drag the selected buildings and models together. Their stickers come along, and so do the doors, windows and lamps on a building's walls and roof (also when you copy, turn or delete it). A building and what is drawn flat on the ground slide along the ground; with **Free 3D** on, 3D models also go up and down with the mouse. Grab an edge of a building instead (of a plain block: one that is not selected) and it moves that edge, up, down or sideways (arrow keys lock it; a shape that would cross itself is refused): a line across a flat roof raised 2 m makes a gable roof. The upright edge at a corner of a house turns the two walls that meet there, with the doors, windows, lamps and stickers on them. Grab a point (a corner, or where lines meet on the roof) and just that point goes. What stands on the ground stays on it. |
| **Rotate** | Q | Drag around them to turn them (15° steps while Snap is on). Everything turns: press **→** or **←** to tilt models round the red or green axis (↑, ↓ or the same arrow again: back to blue; buildings stay upright); press a dimension, a guide line, the selected sticker or the section plane's edge to turn just that. Text labels put on a building or model turn with it. To turn round a point, click it (a corner, or a place beside the things), click the direction to start from, then click again or type the angle. |
| **Scale** | S | Drag away from or towards the middle to resize (0.1 steps while Snap is on). |
| **Eraser** | E | Click an edge, a line, a sticker or a text label to erase it, or drag over several (one undo step). Only the line goes, never the block: two blocks that meet flush at the line become one, any other line of a block is just not drawn any more. A side of a flat face opens the face and its other sides stay as lines; a side two faces share makes them one. Of an **exploded** building (Ctrl+Shift+G) the line goes with the faces it bounds, as in SketchUp. An edge of an imported model or a closed group takes all of it. The middle of a face erases nothing: select the thing and press Delete. |
| **Measure** | T | Click two points for the distance (Show ▾ → *Clear measurements*). |
| **Text** | X | Click a wall, roof or the ground and type a label; it stays in the project. |
| **Section** | Y | Click a wall or roof to cut the model open there (the cut faces into the building); drag to move the cut. ☰ View → *Section plane* shows or hides the cut and the plane, or removes it. |
| **Paint** | B | Click a wall or roof (that building gets the material), or a model (the part you click takes the material; **Shift+click**: on every copy). **Alt+click** takes the material of what you click, copying a real photo texture (SketchUp's Sample Paint). With the **Satellite photo** or **Street map** material a roof or a wall takes the map's picture of its place (see *Roofs from the map*). |
| **Place sticker** | D | Click a wall or roof to place the sticker chosen in the library. |
| **Move sticker** | J | Drag a sticker along the walls, or click where the selected sticker should go. |
| **Sun** | | At the bottom of the rail: sunlight and shadows, with date, time and latitude in the right panel. |

**Moving what is selected without changing tool**: in Select, press on a building or model that is already
highlighted and drag it: it moves over the ground (Right / Left / Up arrows lock it to red / green / up while
dragging; type a distance after to make it exact). A press on something not selected still draws a selection box.
With the 3D view clicked, the arrow keys nudge the selection one Snap step (0.1 m with Snap off) left, right, away or
nearer; Shift moves ten steps, Ctrl+Up / Ctrl+Down raise and lower it. Presses one after another are one Undo step.

**Snap** and **New height** are in the right panel's *Drawing* section while a drawing or drag tool is on. A drag
tool only takes the mouse when you press on a building or model; dragging anywhere else still orbits the view.

**Like SketchUp:**
* **Type after a drag** to make it exact: after Push/Pull type the height or distance (`14`), after Move the distance
  along the same direction, after Rotate the angle, after Scale the factor (`2`). Press Enter; Ctrl+Z undoes it.
* **Axis lock** while drawing: a line close to the X or Y direction snaps onto it, shown by a dashed red or green guide
  and *On Red Axis* / *On Green Axis*.
* **Face styles** (☰ View → Face style): *Textured*, *Shaded*, *Monochrome*, *Hidden line*, *Wireframe* and *X-ray*.
* **Scenes**: the **+** next to *Scenes* above the views saves the current view as a tab; click a tab to glide back to
  it, right-click to update, rename or delete it. **PgUp / PgDown** go through them; they are saved in the project.

### Moving round and keys, like SketchUp

* **Wheel**: zooms towards what is under the mouse, which stays under the mouse, **with no limit**. Each notch goes a
  fifth of the way to the surface there, so it slows near a face but never sticks: at the face it goes on through to
  what is behind (or on into the sky), and zooming out has no end either. Plans and elevations zoom about the mouse
  too. A touchpad zooms smoothly (part notches).
* **Middle button**: drag to **orbit** about the point you press on; the horizon stays level and the view stops just
  short of straight down. **Shift+middle-drag pans** (what you press on follows the mouse). **Double-click** the middle
  button to centre the view there. **Right-drag** moves the view right, left, up and down (a pan, in any tool).
* **Left-drag** on empty space orbits too (Shift: pan), in any tool but Select (there it draws a selection box, as
  in SketchUp); in a plan or elevation it pans.
* **Camera tools** (☰ View → Camera): **Orbit** (O), **Pan** (H), **Zoom** (Z, drag up to zoom in), **Zoom Window**
  (Ctrl+Shift+W, drag a box) and **Zoom Extents** (Shift+Z or Ctrl+Shift+E; Home still works).
* **Esc** stops what the tool is in the middle of and stays in the tool, as in SketchUp; Esc again goes back to Select
  (in Select it closes the group being edited).

SketchUp's default keys: **Space** Select · **L** Line · **R** Rectangle · **C** Circle · **A** Arc (Curve) ·
**P** Push/Pull · **F** Offset · **M** Move · **Q** Rotate · **S** Scale · **E** Eraser · **B** Paint · **T** Tape
measure · **G** Make Component · **O / H / Z** Orbit / Pan / Zoom · **Shift+Z** Zoom Extents · **K** Back edges
(the edges behind the faces, dashed) · **Shift+S** search the commands · **Ctrl+A / Ctrl+T** select all / nothing.
Tools SketchUp has no key for keep this app's own: **Shift+L** Polygon · **X** Text · **Y** Section · **D** Place
sticker · **J** Move sticker. SketchUp's Shift+Space (Lasso) and I (Image Igloo) have no tool here.

Other keys: **Ctrl+Z / Ctrl+Y** undo / redo · **Delete** removes the selection · **Enter** finishes a polygon ·
**Ctrl+I** import · **Ctrl+E** export · **V** top view · **Shift+P** points on/off · **Shift+O** edges on/off ·
**Ctrl+1 / 2 / 3** views · **F2** rename in the Scene list · **F5** Present · **Ctrl+N** new · **Ctrl+O** open ·
**Ctrl+S** save · **Ctrl+Shift+S** save as · **F1** quick guide · **F7 / F8 / F9** grid, ortho, snap · **Ctrl+B / Ctrl+Alt+B**
fold the left / right panels · **Ctrl+Space** command line.

### More of SketchUp's ways (what its tutorials teach first)

* **Copies and arrays**: hold **Ctrl** as you press with Move or Rotate (or tap Ctrl first: the tool says *Copy*) and
  the drag moves or turns a copy, the original stays (a tap stays on until Ctrl is tapped again or the tool changes).
  Then type **`5x`** (or `*5`, `x5`) for 5 in a row spaced the
  same, or **`/5`** for copies evenly between the original and the copy; another `8x` or `/3` replaces it. Rotate a
  copy 30° and type `11x` for a ring of 12 round the middle.
* **Selection box** (Select): drag **left to right** for a *window* (a solid box: what is wholly inside), **right to
  left** for a *crossing* (a dashed box: whatever it touches). Ctrl adds, Shift adds or takes out, Ctrl+Shift takes
  out; a group counts as one thing.
* **Arrow keys lock an axis**: **→** red (X), **←** green (Y), **↑** blue (straight up, in Move and Measure); the same
  arrow again or **↓** lets go. In Move press it before or during the drag (then a typed distance or `4x` goes that
  way: `↑`, drag a Ctrl copy up, type `3` and `4x` for four storeys 3 m apart); while drawing a Line or Polygon, or
  measuring, it holds the next point.
* **Right-click** in the 3D view (a click; a right drag still pans): Erase, Hide, Hide Others, Unhide, Make Group /
  Component, Explode, **Flip Along** red or green, **Zoom Selection** (Shift+W), Delete Guides, Select All / None, Zoom
  Extents, Standard Views and the projection. What is under the mouse is selected first.
* **Hide / Unhide** (Edit menu): Hide, Hide Others, Unhide › Last / All. **Shift with the Eraser** (a click or a drag)
  hides instead of erasing.
* **Camera** (☰ View → Camera): **Standard Views** (Top, Bottom, Front, Back, Left, Right, Iso), **Parallel
  Projection** or Perspective (Zoom Extents keeps it), **Previous / Next** view, **Field of View…**.
* **Double click repeats**: with Push/Pull a double click on another face pushes or pulls it the last distance; with
  Offset a double click on a face or a line offsets it the last distance.
* **Paint Bucket keys**: **Shift**+click paints every surface in the model that has the clicked surface's material,
  **Ctrl**+click those of the buildings connected to it (touching), **Ctrl+Shift**+click those of that building;
  **Alt**+click samples.
* **Line references**: while you draw with the pencil, a piece that gets parallel to an earlier line and as long as it
  snaps exactly there, with a pink dashed line from that line's end to the mouse (the fourth side, when you draw the
  third side of a rectangle). The dashes also show, for any shape and length, as long as the mouse is in line with an
  earlier corner of it: straight along one of its sides, square to the side there, or along an axis. Each corner shows
  its angle, with a small square at 90°. On the ground and on walls.
* **Tape Measure guides**: in Measure tap **Ctrl** (or hold it on the first click). Click by a building's edge, then
  where the guide goes or type its distance: a dashed guide line parallel to the edge. Click by a corner for a guide
  point (an arrow key holds its direction). Drawing snaps to guides, to where they cross walls and each other, and to
  guide points; Edit › Delete Guides removes them. Guides are saved with the design. They look as SketchUp's: thin black
  dashes of one size on the screen at any zoom (grey in the dark themes). With Select a click picks one: it turns bold and
  bright blue (**Ctrl**+click adds or takes out more, guides and measurements alike; **Delete** removes them). While you
  drag, the thin measuring line with its arrow is red, green or blue when it runs along that axis, else black. Off a
  roof's edge the guide goes where the mouse is on the roof, and exactly onto a corner or midpoint that the dot shows.
  ☰ View › **Guide thickness** (or type `GUIDETHICKNESS medium`) makes them thicker: Thin, Medium or Thick.

### Follow Me, 3D Text, Walk, Sandbox and more SketchUp tools

* **Follow Me** (☰ Tools › Follow Me, or type `FM`): pick a profile, then click a building. A **cornice**, **eaves**,
  **gutter** or **parapet** runs all the way round its roof edge, a **plinth** round its foot, a **band** or **round
  moulding** round it at the height you click on a wall (**Shift**+click puts any profile at the clicked height);
  courtyards get it too, on their own side. The lathe profiles (**dome**, **onion dome**, **spire**, **column**,
  **drum**, **finial**) spin round where you click a roof or the ground; on a roof a dome grows to fit it
  (**Shift**+click: the middle of the roof). Then type a size: `1.5` makes a moulding half as big again, `3` gives a
  dome a 3 m radius, `3,5` a 3 m radius and 5 m height. **Tab** picks the next profile. Each is a model: Move,
  Rotate, Paint or erase it like any other.
* **Follow Me with your own shape** (☰ Tools › Follow Me › **Your own shape and path**): draw the shape, on the ground
  or on a wall, and click its face by the corner (or the middle) that should ride on the path. Then click the path's
  points and press **Enter**, or click the first point again to close it; type a length to place the next point
  exactly. Or **Alt**+click a face to run the shape all the way round its edge: a roof for your own cornice, a door
  drawn on a wall for its frame. Afterwards type `2` for twice as big, or press **Tab** for the other side of the
  path. A shape drawn on the ground is stood up: its right goes to the right of the path, its top goes up. The shape
  stays in hand for another path; **Esc** lets you pick another.
* **3D Text** (☰ Tools › 3D Text…, or `T3D`): type the text (more lines too), choose the font, Bold / Italic, the
  alignment, the height of a capital letter and the depth (or flat), press Place, then click: on a wall the letters
  stand on it, reading along it and coming out of it; on a roof or the ground they lie flat, reading across the
  screen.
* **Position Camera** (☰ View › Camera, or `PC`): click where to stand; your eye goes 1.68 m (SketchUp's 5′ 6″)
  above that floor or the ground (a click on a wall: a step in front of it), looking the way the view looked. Type
  another eye height. Then you are in **Look Around**: drag to turn your head.
* **Walk** (☰ View › Camera, or `WALK`): hold the left button and move the mouse up to walk forward, down to walk
  back, left or right to turn; the further from where you pressed, the faster. **Ctrl** runs, **Shift** moves you up
  and down and sideways, the **arrow keys** step 0.5 m and turn 5°. A building's wall stops you (**Alt** walks
  through). Type an eye height any time.
* **Protractor** (☰ Tools, or `PROTRACTOR`): click the centre, then a point on the base line, then click or type the
  angle (`30`, `-45`, or a slope like `1:2`); typed straight after the centre, the angle is from the red axis. A
  dashed guide line goes through the centre at that angle (15° steps while snapping is on); drawing snaps to it.
* **Rotated Rectangle** (☰ Tools, the *Any angle* chip over the view while the Rectangle is on, or `ROTRECT`):
  click two corners for one side at any angle (or type its length, `length,angle`, `length<angle` or
  `length,width,angle`), then click or type the width (on the side the mouse is): a flat face for Push/Pull.
  The first side snaps to the red and green axes and to lines parallel or at right angles to a nearby edge; a
  dashed red / green / magenta guide and the lit edge show which. It is pulled there only from close by on the screen
  (15 pixels), so zoomed in it goes freely, however long it is; so does the Line. On a photo of the ground the axes
  are those of the building on it, and the label says so. **AXIS** (F6) off: no pull at all.
* **Turn axes** (the *Turn axes* chip, or `AXES`): click the new origin and a point along the new red axis, or type
  `AXES 30`. The Rectangle, the grid and Ortho follow the turned axes (saved with the project); `AXES 0` puts them
  back. A Rectangle started on a building edge that is not square to the axes lines up with that edge.
* **Sandbox** (☰ Tools › Sandbox): **From Scratch** (`TERRAIN`): type the grid spacing (1 m to start), click two
  corners on the ground (or type the size like `40,30` after the first): a level terrain of triangles, on the
  Ground layer. **From Contours** (`CONTOURS`): select outlines at their heights (contour lines from a DXF, say) for
  a terrain through them. **Smoove** (`SM`): press on a terrain and drag up for a hill or down for a hollow; type the
  radius first (5 m to start, or `r8` any time) and a height afterwards to make it exact. **Stamp** (`STP`): click a
  building standing on a terrain: the ground under it becomes a level pad at its foot, sloping smoothly to the old
  ground within the offset (type it first, 2 m to start). **Drape** (`DP`): the selected buildings and models sit
  down (or come up) onto the terrain under them. **Add Detail** (`ADDDETAIL`): click a terrain and the triangles shown
  within the radius are cut in four, so Smoove can shape that spot finer (type the radius first; `all` cuts the whole
  terrain). **Flip Edge** (`FLIPEDGE`): click near the edge between two triangles to turn it; the dashed line shows
  where it goes.
* **Toggle Terrain** (Map menu or the view's Show list, or `TOGGLETERRAIN`): the satellite map flat, or with the
  place's real hills and valleys, level with the design at its Location. The heights are free ones (Terrain Tiles on
  AWS, about one every 30 m): hills show, kerbs and drains do not. The choice is saved with the design.
* **Scale grips**: the box and its grips lie along the building's own walls, also when it stands turned on the map. With Scale, press near a corner of what is selected and the opposite corner stays still (as when
  you drag SketchUp's corner grip); press elsewhere, or hold **Ctrl**, and it scales about the middle.
* **Resize the model with the Tape**: measure something whose real length you know, then type that length (with
  Measure still on): the app asks, then makes the whole model that much bigger or smaller (one Ctrl+Z undoes it).

### Solid Tools, Dimension, Lasso and the Extensions menu

☰ **Tools** is in SketchUp's order: Select, Lasso, Eraser, Paint, Tag · Move, Rotate, Scale, Flip Along · Push/Pull,
Follow Me, Offset · Outer Shell, Solid Tools · Measure, Protractor · Dimension, Text, 3D Text · Section · the drawing
tools · Sandbox · stickers, then the rest as before. ☰ **Extensions** (next to Tools) holds the extra tools below and
quick ways to some others (Designs, Mirror, Tilt, Turn the scan, Rotated Rectangle, Unhide All, Units, North angle). All of them are in
**Find a tool…** and have a typed command. They are our own tools, made for this app.

* **Lasso** (☰ Tools, **Shift+Space**, or `LASSO`): draw a loop round things: drawn clockwise it takes whatever
  it touches, anticlockwise only what is wholly inside. **Ctrl** adds, **Shift** adds or takes out, a click selects as Select does.
* **Tag** (☰ Tools, or `TAG`): click a building, model or group to put it on the current tag (Tags panel);
  **Alt+click** takes a thing's tag as the current one.
* **Flip Along** (☰ Tools, or right-click): Red, Green, or **Blue Direction** (upside down). **Flip with Planes** (or
  `FLIPPLANES`) shows three planes through the middle: click one; Ctrl+click flips a copy.
* **2 Point Arc** (☰ Tools, or `ARC2P`): click both ends, then pull the middle out; magenta: it runs on smoothly from a
  line. Type how far out, `5r` for the radius, `12s` for the pieces; a double click at a corner of a line rounds it.
* **Dimension** (☰ Tools, or `DIM`): click the two points, then where the line goes. A click near a corner or the
  middle of an edge goes exactly onto it. It stays in the model, is saved with it, and moves with its building (and
  goes when it is deleted); type a text right after to replace the label (`<>` stands for the length).
  ☰ View › **Dimensions** shows or hides them all; the Eraser takes one away.
* **Pipe Along Path** (☰ Extensions, or `PIPE`): click the path's points (they snap like Dimension's), Enter ends it
  (a click on the first point closes it); type the radius (`5cm`) any time. **Alt+click** a building: a pipe round
  its roof edge.
* **Copy Along Path** (☰ Extensions, or `CPATH`): select what to copy, click the path's points, Enter, then type how
  many copies (`10`) or the spacing (`2.5m`); round a closed path they go evenly, never two on the start. **Tab**:
  the copies turn with the path or keep facing the same way.
* **Curtain wall** (☰ Extensions, or `CW`): click a building's wall for glass in frames; type the panes (`4,3`) or
  their size (`1.5m,1.2m`) before or right after; **Tab**: thinner or thicker frames. It moves with the building.
* **Lattice** (☰ Extensions, or `LATTICE`): the same on a wall or roof, with bars only; **Tab**: square or diagonal.
* **Solid Tools** (☰ Tools › Solid Tools, or `UNION`, `SUBTRACT`, `INTERSECT`, `TRIM`, `SPLIT`): with two things
  selected, Union, Intersect and Split run at once; otherwise click the first thing, then the second. **Subtract** and
  **Trim**: click the cutter first, then what it cuts (Trim keeps the cutter). **Outer Shell** (☰ Tools, or `SHELL`)
  joins everything selected into one shape. Buildings stay buildings made of faces you can keep editing; anything with
  a model gives a model in the pieces' colours; the result keeps the first one's name, tag and paint. A group counts as
  one thing; a component copy is made unique first. Stickers and dimensions still on the result's surface stay; a
  building cut right through becomes one building per piece; a result that wouldn't be closed is refused and
  nothing changes. One Ctrl+Z undoes it. The engine is our own, written in Rust (with a Python twin that gives the
  same answer when Rust isn't built); big jobs run without freezing the window.
* **Check solid** / **Fix solid** (☰ Extensions, or `CS` / `FIXSOLID`): is the selected model a closed solid? Its open
  edges show in red. Fix closes the holes, turns faces the same way, drops specks and doubled faces (one undo step).
  Solid Tools ask for a closed model first. Big models are checked and mended without freezing the window.
* **Round Corner** (☰ Extensions, or `ROUND`): select buildings, type the radius (`0.5`); **Tab**: Round or Cut off ·
  Corners, Roof edge or Both. A block rounded at its corners stays a block. Round Corner, Stretch to area, Flip upside
  down and Fix solid make a component copy unique first, so the other copies stay as they are.
* **Stretch to area** (☰ Extensions, or `STRETCH`): one building selected, type its new floor area (`120`, or
  `120,x` / `120,y` to stretch one way only).
* **Purge unused** (`PURGE`) takes away the components and tags nothing uses; **Remove all paint** (`NOPAINT`) takes
  every texture and colour off. **Select same material / same tag** (☰ Edit › Select, right-click) and **Show only
  this material** (right-click, ☰ Extensions).

### Files, editing and measuring added from SketchUp, SketchCraft and IngeTrazo
Every function is in a menu and has a typed command (in brackets). HELP lists them all.
- **Files › Export other formats:** IFC for Revit, ArchiCAD and other BIM programs (IFC; Edit › Element type says what a
  thing is, IFCTYPE), FBX (FBX), one web page a client opens in any browser (WEBPAGE), the section cut as an SVG or DXF
  drawing (SECTIONCUT), a 3D DXF with faces (DXFFACES), SKP with groups, components and tags (SKPOUT) and only what is
  selected, in any format (EXPORTSELECTION). File › Import SVG drawing… (SVGIN) makes footprints of an SVG's shapes.
- **File, ways in:** Import DXF asks for *Buildings from outlines* or *Everything as drawn* (lines, curves, faces, blocks,
  texts and layers); Walls from a plan drawing (PLANWALLS) raises the double wall lines with their doors and windows;
  Import SKP with its groups and tags (SKPGROUPS).
- **File:** Earlier versions… (VERSIONS) opens one of the last 10 saves as a copy; Keep a live file for other programs
  (LIVEFILE) writes a GLB or OBJ again a few seconds after each change. **Edit:** Save Component as a File
  (SAVECOMPONENT) and Reload Component (RELOADCOMPONENT), which changes every copy.
- **Edit:** Cut (Ctrl+X), Paste (Ctrl+V: it hangs on the mouse until a click, Esc leaves it out), Paste in Place (Ctrl+Alt+V), Repeat the last command (REPEAT), Swap with Another Component
  (SWAP), Select › Same shape, Everything touching and Invert selection, Reset Scale and Make This Its Own Size.
- **Tools › More Drawing and Corners:** Ellipse (ELLIPSE 6,4), Smooth Closed Curve (CLOSEDCURVE), Round One Corner
  (FILLET 0.5), Cut Off One Corner (CHAMFER 0.5), Divide an Edge (DIVIDE 4 or DIVIDE 2.5m).
- **Tools › Measure and make:** Generate Report with prices, saved as CSV (REPORT), Measure Selection with its volume
  (MEASURESELECTION), Face Area, Radius, Diameter and Angle Dimension, Cut List with a cutting plan (CUTLIST) and
  3D Print Check (PRINTCHECK).
- **View › Camera:** Look Straight at a Face (FACEVIEW).
- **Tools › Lines, Faces and Curves:** lines anywhere in space, also straight up (LINE3D; arrow keys keep to an axis); a
  closed flat loop becomes a face (MAKEFACE), which THICKNESS makes solid; join, break, divide and round lines
  (WELDLINES, BREAKCURVE, DIVIDECURVE, MEETLINES, ROUNDLINES), the centre of an arc (ARCCENTRE), lines where things cross
  (CROSSLINES), RING, LOFT between outlines, smooth or simplify a model (SMOOTHMODEL, SIMPLIFYMODEL) and SOFTEDGES.
  Free lines are exported with the 3D outlines as DXF (or LINESDXF).
- **Tools › Faces and Edges:** models become shapes whose faces can be edited, and back (EDITMODEL, TOMODEL; Push/Pull
  does it by itself on a model of up to 3,000 faces). In Select a double click takes one face, a triple click the whole
  object; Select Faces and Edges (PICKFACES) makes one click do it. What is chosen can be moved, pushed, painted, copied,
  deleted and grown (MOVEFACES, PUSHFACES, PAINTFACES, COPYFACES, DELETEFACES, GROWFACES, CLOSEHOLES). Follow or carve
  along lines and edges (FOLLOWPATH, CARVEPATH); bend, taper and twist (BENDMODEL, TAPERMODEL, TWISTMODEL); lines onto a
  terrain and the terrain cut along them (DRAPELINES, CUTTERRAIN); a section cut as a group (SECTIONLINES); a door or
  window stretched to the opening you click (FITOPENING); UNGLUE and GLUEAGAIN.
- **Tools › Materials and pictures:** Materials in the model (MATERIALS: change one and every face that has it changes,
  areas, replace, save the list), RAL Classic colours (RAL, approximate), one picture over the whole selection
  (SPREADPICTURE), a texture round the walls (WRAPWALLS) and Paint on a surface with a brush (SURFACEPAINT).
- **Edit › Component options…** (COMPOPTIONS, COMPSETUP): a component with its own sizes, choices, copies and formulas.
- **Dimensions** (View › Dimension Style…, DIMSTYLE arrow mm 0 above 16): arrows, ticks, dots or nothing at the ends, text
  size, unit, decimals, place and colour, for all, for new ones or for the selected ones; also on sheets and in DXF.
- **Edit › Change Axes…** (COMPONENTAXES): another origin and other directions for a component; its copies stay in place.
- **Edit › Edit This Copy Row…** (EDITCOPIES 12, EDITCOPIES 2.5m): the number, distance or path of the copies Copy Along
  Path and Array made, also later. Stairs, railings and other designs are changed by their sizes in Entity Info.
- **View › Live Quantities…** (LIVEQUANTITIES): counts, areas and volumes in a small window that follows the design;
  **Edit › Type of new buildings (IFC)…** (IFCNEW wall): what the buildings you draw from now on are in an IFC file.
- **Edit › Purge unused, materials too** (PURGEALL), one material in place of another (REPLACEMATERIAL Brick > Paint).
- **File › Import building model (IFC)…** (IFCIN); FBX, 3DS, USDZ and USDA open as other 3D models do; export USDZ (USDZ).
- **Tools › Scan:** several scans in one design (SCANS, SCANADD), snap to scan points (SCANSNAP), a box or a thin slice of
  the points (SCANBOX, SCANSLICE, SCANALL), check the model against the scan in colours (CHECKSCAN), cut and fill volumes
  (CUTFILL) and ground with break lines from survey points (BREAKLINES).
- **Drawing sheets** (SHEETS): a 3D view or saved view on a sheet (SHEET3D), pictures, your own title block with logo,
  tables of areas, doors, windows and points (SHEETTABLE), notes with arrows (SHEETNOTE), hatches, any scale and paper
  size, metres to feet and inches, a whole set in one click (SHEETSET), real dimensions in DXF and printing (SHEETPRINT).
  Work on the sheet itself with its right-click menus or More: choose (Shift for several), drag, line up, group and lock;
  sizes by clicks that follow the model; section marks, details, a coordinate grid; lines, shapes and text on the paper;
  guides; hatches by material, tag or group and from .pat files. Duplicate, rename and drag sheets in their list.
- **View › Looks:** Soft shading in corners (OCCLUSION 60; not at Low graphics quality), Watermark with a text or your
  logo (WATERMARK), Colour by tag (COLORTAG) and Saved looks: keep the styles you like under a name (SAVEDLOOK).
- **Edit › See-through…** (SEETHROUGH): glass or any opacity for walls, a roof, one face or a model, also in exported files.
- **View › Lifelike view:** shadows that fall on walls and roofs (SUNSHADOW), a computed sky or your own sky picture (SKY),
  and how the lines look: thick, pencil, past the corners, coloured by tag (EDGELOOK; kept in Saved looks).
- **View › Matched photos** (MATCHPHOTO): line the model up with a site photo, and put the photo on the faces you see.
- **File:** a large picture up to 8000 pixels, also with a clear background (BIGPICTURE), and a line drawing without hidden
  lines as SVG or PDF (LINEDRAWING). Fog now grows with the distance.
- **View › Sun study…** (SUNSTUDY): pictures of the shadows hour by hour on one page, in clock time, as PNG or PDF.
- **Edit › Shortcut keys…** (MYKEYS): change any key, with a warning when it is taken; share the list as a file.
- **Tools › Command scripts** (SCRIPT, RECORDSCRIPT): record what you do and play it again; a script is plain text.
- **File › Scan and import settings…** (SCANSETTINGS): which way is up and the unit of imported models, how the points
  look, and the settings for Find outlines. Tools has Find outlines in the scan, Build and Remove 3D blocks.

## Command line (AutoCAD style)

In the status row, one line (**▴** beside it opens the messages above it; HELP opens them by itself). Type a command
and press Enter; **Ctrl+Space** jumps to it (Space is the Select tool, as in
SketchUp), and typing numbers over the 3D view goes to it by itself, like SketchUp's Measurements box. Enter on an empty line repeats the last command; Esc stops one; ↑ ↓ go through earlier entries.
With something selected, a command works on it straight away; otherwise it asks you to click objects (or type `ALL`)
and press Enter.

| Command | Short | |
|---|---|---|
| MOVE / COPY | M / CO | base point, then the second point (`@dx,dy`, `@d<angle`, or a distance toward the mouse). COPY repeats until Enter. |
| ROTATE | RO | base point, then an angle (or click the new direction) |
| TILT | | the selected models round red, green or blue, then an angle (buildings stay upright) |
| TURNSCAN | | turn the scan itself round its middle by an angle (Ctrl+Z puts it back; the saved design keeps it) |
| SCALE | SC | base point, then a factor (2 = twice as big) |
| MIRROR | MI | two points of the mirror line, keep the originals? |
| ARRAY | AR | Rectangular (rows, columns, spacing) or Polar (centre, count, angle to fill) |
| OFFSET | O | grow (+) or shrink (−) a building's walls by a distance |
| LINE / INSET | LN / IN, F | split a face with a line / offset a face's outline inwards (the Line and Offset tools) |
| AROUND | BAND | a level line round the walls at a typed height (minus: down from the top), then the band above it pulled out (+) or pushed in (−) all the way round |
| AUTO | AUTO3D | the scan → a 3D model in one click (below) |
| FACADE | FAC | a real facade from photos onto the selected building's walls (below) |
| BLOCK | BLK | turn the selected shaped buildings back into plain blocks (footprint and height) |
| GROUP / COMPONENT / EXPLODE | GRP / COMP / XP | name and group the selection / the Create Component box / take groups, buildings and many-part models apart |
| COMPACT | CPT | make the model smaller to save and lighter to open, textures locked (below) |
| HEIGHT | H | give the selected buildings an exact height |
| ERASE | E | delete the selection |
| CIRCLE / TEXT / SECTION | C / TX / SEC | draw a round building (centre, radius) / add a label / cut the model at a point and direction |
| CURVE / SHAPES | CV, ARC / SHP | the Curve tool (bend a wall) / open the Shapes panel |
| FOLLOWME / 3DTEXT | FM, FOLLOW / T3D | Follow Me (a profile round a building, a dome on a roof) / the 3D Text box |
| WALK / LOOKAROUND / CAMERA | WK / LOOK, LK / POSCAM, PC | walk through the model / turn your head / stand where you click |
| ANGLE / BOX | PROTRACTOR, PROT / ROTRECT, RR | a guide line at an angle (Protractor) / a rectangle at any angle |
| ADDDETAIL / FLIPEDGE / TOGGLETERRAIN | | cut a terrain finer, turn an edge, the map flat or with real hills |
| TERRAIN / CONTOURS / SMOOVE / STAMP / DRAPE | FROMSCRATCH / FROMCONTOURS / SM / STP / DP | the Sandbox tools (terrain) |
| SCENE / STYLE | SCN / STY | add, go to or step through scenes / pick a face style |
| DISTANCE / AREA | DI / AA | measure between two points / inside clicked corners |
| RECTANGLE / POLYGON / PUSHPULL / PAINT / STICKER | REC / POL / PP / B / ST | switch to that tool |
| LASSO / TAG / DIMENSION | – / – / DIM | the Lasso, Tag and Dimension tools |
| PIPE / COPYPATH / CURTAIN / LATTICE | – / CPATH / CW / – | Pipe Along Path, Copy Along Path, Curtain wall, Lattice |
| UNION / SUBTRACT / INTERSECT / TRIM / SPLIT / SHELL | | the Solid Tools and Outer Shell |
| CHECKSOLID / FIXSOLID | CS / – | Check solid / Fix solid on the selected model |
| ROUND / STRETCH / PURGE / NOPAINT | | Round Corner / Stretch to area / Purge unused / Remove all paint |
| LAYER, IMPORT, EXPORT, NEW, OPEN, SAVE, ZOOM, UNDO, REDO, HELP | LA, I, EXP, …, Z, U, RE, ? | NEW asks for the new model's name first |

**Points**: `10,5` absolute · `@3,4` from the last point · `@10<30` 10 m at 30° · `d<a` from the origin ·
lengths can have units and sums (`2.5m`, `1200mm`, `3+4.5`).
**Drafting aids** (buttons on the command bar): **SNAP** F9 (grid step and corners) · **GRID** F7 · **ORTHO** F8 (only
along X or Y). **Object snap** is always on: it snaps to the **endpoint**, **midpoint**, **centre** and **intersection** of edges and to the
**perpendicular** from the base point; a green marker shows which.

## Auto 3D model (one click, no AI)

With a scan open (LAS, LAZ, XYZ, PTS, BIN), **Auto 3D model (one click)** on the Model page (or ☰ Tools, or `AUTO`)
makes the whole model. It uses fixed rules and measurements, so the same scan always gives the same model:

1. **Settings from the scan**: the spacing between points sets the raster cell, the gap filling and how much the
   outlines are simplified.
2. **Building outlines**, found as in *Find outlines* with those settings.
3. **Roofs from the planes in the scan.** Each building is looked at from above, turned to its own main direction. The
   flat and sloping planes in its roof are found (RANSAC, then least squares), each part of the roof goes to the plane
   it lies on, and parts too rough for a plane (balustrades, plant rooms) become flat parts at their own height. The
   parts are outlined together, and where two sloping parts meet the line between them is moved to where their planes
   cross, so ridges, hips and valleys are straight and meet exactly. Parts at different heights (a tower on a podium,
   lower aisles beside a nave) get a wall between them, and each building stays one closed model.
4. **Colours**: each roof gets a picture of its scan points seen from above, the walls the colour of their points.
5. **Ground and trees**: the terrain as a coloured surface on the *Ground* layer, and a simple tree at every treetop
   in the vegetation on the *Trees* layer.

The status bar reports what came out (e.g. *1 gable, 1 hip, 2 flat*). The scan points are hidden so the model shows;
P brings them back. One Ctrl+Z takes the whole model back out, and running it again replaces the ground and trees.

## Shaping faces, like SketchUp

Drawn and automatic buildings can be reshaped face by face. A building gets its own faces as soon as you draw on one
(a plain block stays a simple footprint-and-height block until then):

* **Rectangle on a face**: start the Rectangle on a roof or a wall; the rectangle becomes a face of its own. Pull it
  up with Push/Pull for a tower or a chimney, push it in for a recess or a doorway. Its outline and size follow the
  mouse on walls and roof slopes, as on the ground.
* **Line** (L): from one edge of a face to another, it splits the face. Then **Move** (M) the line up for a pitched
  roof, or Push/Pull one part.
* **Lines on walls, pushed in or out**: clicks inside the face between the two edges bend the line (a door outline
  from the floor edge and back, a stepped band); back to the first point closes a shape of its own. A line within 4°
  of level or upright is made exactly so. On a wall, **R** (or typed `R 9.5`, `R -0.6`) runs a level line round
  every wall of the building; **AROUND** (☰ Tools › Line round the walls) does it at a typed height and then pulls
  the band above it out (`0.3`) or pushes it in (`-0.3`) all the way round, corners mitred. Push/Pull moves the
  facets of a curved or many-sided wall (or its band) together when they fold by less than the Soften angle. Shaped
  buildings now show their lines (folds and drawn lines, not soft folds); the underside of a band takes the wall's
  colour, every face stays facing out, and Undo, Redo and saving keep it all.
* **A flat roof's side pulled out or pushed in**: with Push/Pull, press on a flat roof near one of its sides and drag
  *sideways* (out past the wall, or back in): that side of the roof moves, with the top 0.3 m of the wall under it
  (or the band you drew there with Line or R), and the walls below stay put. Dragged out towards the next block it
  stops at that block's wall and the status bar says the gap is closed; type a distance to make it exact (`1.2`, or
  `-1` for the other way). Dragged *up* instead, the press raises the roof as before.
* **Roofs by hand**: the **Roof** tool's **Draw** chip draws one: click the ridge's points on top of the walls
  (a point near a wall makes a gable end there; one point is a peak), press Enter, move the mouse up for the height
  and click, or type it. Or draw the roof's lines on a flat roof with Line, then lift them with Move (type the height).
  Move near a line lifts the line (a ridge: a gable roof); near a point (a corner, or where lines meet) it lifts just
  that point. A pyramid roof: lines from the corners to the middle, then the middle lifted. A gable with eaves: pull
  the two long sides of the roof out first, then draw the ridge line and lift it. Ready-made shapes stay in
  Designs › Roofs.
* **Roof** (Shift+R): a building's roof is a piece of its own, on top of its walls. Pick a type in the chips at
  the top of the 3D view and click a building: it gets that roof (its walls, colours, textures, doors, windows and
  cuts stay). In a building made of many blocks (wings pulled out, towers pulled up) the roof goes on the block
  clicked; when another block has a roof already, the clicked one becomes a building of its own, so both keep their
  roofs (Ctrl+Z puts it back). That roof is then the one being edited: handles show on its ridge and eaves, and the bar under the
  chips shows its **Pitch**, **Ridge** height, **Eaves** overhang and **Thick**ness (a flat roof: its **Parapet**)
  and **Turn ridge**. Drag the ridge up or down for its height or across to move it over, or an eaves edge out or
  in for the overhang; the roof follows the mouse and changes once, at the release. Then type `30°` (or `30d`) for
  the pitch or a length for what you dragged. A chip lights the type the next click puts on; **Tab** changes the
  roof being edited; **Delete** takes it off (the walls keep a flat top); **Esc** stops editing. A roof edited face
  by face with Push/Pull or Move becomes hand-made and keeps its shape when the walls change; pick a type and click
  it again to start again from settings.
  * In **Select**, a click on a roof selects just the roof: its lines are highlighted with its type, pitch, ridge
    height and eaves, the same bar shows its settings, and Delete (or the right-click menu's **Delete roof**) takes
    only the roof off. The right-click menu's **Roof tool…** opens the Roof tool on it. A click on a wall selects
    the whole building as before.
  * **Put a roof's lines where the photo has them** (every type of roof): a selected roof shows a dot on each corner,
    in **Select** and in **Move**. Drag a dot to move that corner, or a line (a ridge, a hip, an eave) to move the
    line; the slopes beside it follow. Looked at from above it slides level under the mouse; from the side, up the
    screen raises it. **Alt** or the **Up** key: only up and down; **Right** / **Left**: along red or green; then type a number to make it exact. A photo on the roof (a TIF, the map) stays in its place while the
    lines move over it, also on a slope that grows. A gable's ridge end pulled in makes a hip there, and pulled out
    again a gable. The roof is hand-made after that (Ctrl+Z puts the type and its pitch back). A drag anywhere else on
    the roof moves it whole, as before; a roof that is small on the screen has no dots, so zoom in first. For a *new* corner, use **Fold / Pull** in the Roof tool.
  * Roofs from **Designs › Roofs** and on ready buildings are roof pieces too.
* **Cut** (U): openings of any shape, pushed in, pulled out or right through, in one go. Choose the shape in the
  chips at the top of the 3D view (or press Tab):
  * **Square**: two corners (Shift: a true square), or the first corner and a typed `1.2,2.1` (width,height).
  * **Circle**: the middle, then a point on the edge or a typed radius. Circles and curves are drawn with enough
    sides to look round close up, and their sides are smooth, without facet lines.
  * **Curve**: click points; the outline runs smoothly through them. Press **L** before a side to make it
    straight (an arched door: straight bottom and sides, curved top), **A** to curve it again. Click the first
    point or press Enter to close.
  * **Free draw**: hold the mouse down and draw; letting go closes the shape back to where it started. Or click
    corners and click the first one again (or press Enter).

  Once the shape is closed, move the mouse: the building is drawn live as the shape goes in (a recess, a doorway) or
  comes out (a bump, a frame), and the status bar shows the depth. Click to finish, or type the depth (`0.3`; it
  goes the way the mouse went, a minus sign turns it) or `t` for a hole right through the wall (when the mouse
  reaches the back of the wall it snaps through). A click without moving keeps the shape as a face of its own.
  A double click on the last point of a curve or free shape cuts it at the last depth again. Esc cancels and
  changes nothing. A shape drawn from the foot of a wall stops 2 cm above it, so the footprint stays whole; a hole
  through needs 2 cm of wall round it, and goes through walls only. The cut's sides, sill and back look like the
  wall it was cut from (its colour or texture), every face stays facing out, and a new roof keeps the cuts that
  still fit (the status bar says how many didn't).
* **Offset** (F): a copy of a face's outline inside it; push the ring down or the middle up for a parapet or a frame.
* **Push/Pull** (P) any face; **Move** (M) any edge. Type a number after the drag to make it exact: it goes the
  way you dragged, so a rectangle drawn on a wall, dragged in and `0.25` typed is a 0.25 m deep doorway or window
  recess. The **Designs** panel does all of this in one click for ready doors and windows.
* Edits that can't work (pushing a face through the one opposite, a line that doesn't cross the face) say why and
  change nothing. Shaped buildings move, turn, mirror, copy, change height, save and export (OBJ, GLB, SKP, GDB, …)
  with their faces; their plans and 3D outlines follow the real roof. `BLOCK` turns them back into plain blocks.

## Groups and components, like SketchUp

* **New model…** (Ctrl+N, File menu or the Start page) asks for the model's name and a description first.
* **Make Group** (Ctrl+G, Edit menu or `GRP`) asks for a name (*Group#1*, …). **Make Component** (G or `COMP`) opens
  the **Create Component** box: Definition name, Description, **Glue to** (None, Any, Horizontal, Vertical, Sloped),
  **Set Component Axes** (click the origin, then a point along red), **Cut opening**, **Always face camera**, **Shadows
  face sun**, **Advanced Attributes** (Price, Size, URL, Type) and **Replace selection with component**.
* A click selects the whole group or component. **Double-click** it (or select it and press Enter) to open it: the rest
  of the model fades, and you can select, draw, push/pull and paint inside; what you draw there joins it. Click empty
  space or press Esc (or Edit › Close Group / Component) to close it. Groups can sit inside groups.
* **Copies of a component are the same component**: change one (inside its edit context) and every copy changes. Make
  Unique gives a copy its own definition. Explode (Ctrl+Shift+G or `XP`) takes a group apart; Lock stops it being
  moved, edited or exploded; Select Instances selects every copy.
* **Explode a building** (select it, then Ctrl+Shift+G, right-click › Explode, or the button in Entity Info): its walls
  and roof become one shape of loose faces and edges, as raw geometry in SketchUp. Nothing moves and the paint stays.
  Now **one click takes one face or edge**, a double click the face with its edges, three clicks the whole building;
  Delete takes just what is chosen, and the Eraser takes an edge with the faces it bounds. Erase the line where a pulled
  out or pushed in shape meets its wall and the shape goes and the wall closes. Push/Pull, Move and Paint work as
  before. **Make Whole** (same places) makes it one thing to click again; so does a group round it (Ctrl+G).
* **Glue**: a component glued to vertical faces is placed on walls with its green axis into the wall; one glued to
  horizontal faces sits on floors and roofs. **Cut opening** cuts a hole the shape of the component in the wall it
  sits on (windows, doors). **Always face camera** turns the copy (e.g. a person or a tree) towards the view as it
  moves; with **Shadows face sun** its shadow is drawn from the sun's side.
* A group or component copy has a **tag of its own** (Entity Info, the Tag tool, *Move here*): it hides and locks all that
  is in it, and the things inside keep their own tags. What is Untagged in it is exported with the group's tag.
* The **Scene** list shows groups and components with what is in them; right-click for Zoom to, Edit, Explode, Make
  Unique, Lock, Rename.
* **Merge into one** (Ctrl+J, Edit menu, the 3D view's right-click, or pick several Scene rows and right-click → *Merge
  N into one*) makes the selected models, groups and component copies ONE model, like Blender's Join: nothing moves,
  parts with the same picture or colour are joined (fifty one-part copies draw as one part), stickers stay on it, and
  buildings among them go into one group with it. A group row with several models offers *Merge into one model*.
  Ctrl+Z undoes it in one step.

## Panel tray (right side, like SketchUp's)

The icon column on the right opens one panel at a time (click it again to close; View › *Panel tray* lists them).
Its first icon is the **Scene**: a tray panel is a glass card that takes the Scene's place on the right (never a
second card beside it), closing the panel brings the Scene back, and clicking the Scene icon while the Scene shows
folds it away. The card widens by itself when a page needs more room (Components).

| Panel | |
|---|---|
| **Entity Info** | what is selected: name, tag, size, locked, hidden; its surface, volume, whether it is closed (and why not), materials and the length of lines; for a component its definition, glue, cut opening, face camera, and Edit / Explode / Make Unique |
| **Shapes** | 23 ready building shapes in three groups: *Basic* (square, rectangle, rounded box, triangle, pentagon, hexagon, octagon, star, plus), *Round and curved* (circle, oval, pill, half and quarter circle, round front, bowed front, round courtyard) and *Building plans* (L, U, T, H, courtyard, stepped). Click a tile and the shape follows the mouse as an outline of the block (Ctrl+click places more), then click the ground; or drag the tile onto the 3D view. *Size* (across the longer side), *Turn* and *Height* (the same value as New height) are set at the top; a search box finds a shape by name. The new building is selected, ready for Scale, Move, Push/Pull or Curve. Every shape's walls face outwards (courtyards too). |
| **Designs** | the design library: ready buildings, stairs, lifts, pillars, doors, windows, balconies, roofs, wall designs and outdoor things (see *Designs* below) |
| **Components** | every definition in the model with how many copies; *Place a copy* (glued to faces as it is set), *Select instances*, edit name and settings, *Purge unused* |
| **Stickers in scene** | every placed sticker with its picture, name, building and wall (and its size); a search box; click one to select it and turn the 3D view to it; *Name* renames it, *Zoom to*, *Delete* (or the Delete key, F2 renames); right-click for *Select its building*. It follows Undo, Redo and opening a file |
| **Instructor** | how to use the current tool |
| **3D Warehouse** | ready-made models: a search box with pictures (free Poly Haven models, My warehouse, Downloaded, the Model library folder and Designs); a click puts one on the mouse. *Open 3D Warehouse…*, *SketchUp 3D Warehouse…*, *Save to My warehouse…*, *Bring in a file…*, *Import…*, *Open folder* (see *3D Warehouse* below) |
| **Materials** | colour and texture swatches, and the two map materials (Satellite photo, Street map); picking one switches to Paint. *Roofs from the map* paints every roof from the map in one click |
| **Styles** | face style, edges, dark background |
| **Tags** | the layers list (moved here from the Buildings page; a *Tags (layers)…* button is left there) |
| **Shadows** | sun on/off, time, date, latitude, location |
| **Scenes** | add, go to, update, rename, reorder, delete |
| **Display** | axes, ground, edges, points, section cut and plane, rail labels, animations, show everything hidden |
| **Soften / Smooth** | the angle under which edges are softened, smooth shading and *Soften coplanar* (no lines between faces in one plane), for what is selected, or for the whole view when nothing is; the short sides of a curved wall meet at less than it, so a curve gets no corner line at every side and one size label (*curve 15.15 m*) |
| **Model Info** | name, description, units, location, statistics, purge unused |

## Large Tool Set and Default Tray (SketchUp's layout)

Two panels laid out like SketchUp 2024's (the reference picture is
`docs/reference/sketchup_2024_large_toolset_default_tray.webp`). Both are off on a new install; **View › Toolbars ›
SketchUp layout** turns them on in one click and **PostTerra layout (as it was)** goes back.

**Large Tool Set** (View › Toolbars › *Large Tool Set*): a tall bar with two icons per row, in groups split by lines:

| Group | Tools |
|---|---|
| Select | Select, Lasso, Paint Bucket, Eraser, Tag, Make Component |
| Draw | Line, Freehand, Rectangle, Rotated Rectangle, Circle, Polygon, Arc, 2 Point Arc, 3 Point Arc, Pie |
| Edit | Move, Push/Pull, Rotate, Follow Me, Scale, Offset, Flip, Mirror |
| Measure | Tape Measure, Dimension, Protractor, Text, Axes, 3D Text |
| Camera | Orbit, Pan, Zoom, Zoom Window, Zoom Extents, Previous |
| Walk | Position Camera, Walk, Look Around, Section Plane |
| More | Sandbox, Solid Tools (each opens its list beside the button) |

Each button is the same tool as on the rail or in the menus (the same check mark and key). A SketchUp tool that
SketchMapper does not have yet (Freehand, Arc from the centre, Pie) is shown greyed, and its tooltip says so and
what to use instead. Right-click the bar to put it on the left, right, top or bottom edge or to hide it; the edge is
remembered. View › Toolbars also turns the *Drawing tools* rail and the *Panel icons* column on and off.

**Default Tray** (Window › *Default Tray*): one column of folding sections, each with its own close ×. SketchUp's
sections come first: Components, Styles, Tags, Shadows, Scenes, Instructor, Materials. Window › Default Tray:

* *Show Default Tray* shows or hides it.
* one tick per panel (Entity Info, Shapes, Designs, Stickers, 3D Warehouse, Display, Soften, Model Info too) adds or
  closes that section; a closed section comes back at the bottom.
* *Dock on the left*, *Dock on the right* or *Float* (its own small window you can move anywhere).
* *Reset to SketchUp's sections*.

Click a section's title to fold or open it; right-click it for *Move up*, *Move down*, *Close* and *Fold*. The
sections are the panels' own pages, so they work the same as in the icon column; clicking a panel icon while the
tray shows scrolls to its section. The tray takes the Scene's place on its side (the Scene comes back when the tray
is hidden; showing the Scene hides the tray).

* **Tags** has SketchUp's head: *Add tag* (a new tag ready to name), a search box, *Details* (the tag menu), and
  columns *Name* (with an eye to show or hide), *Locked* and *Dashes* (the edges of everything on the tag are drawn
  that way in the 3D view; drawing sheets keep whole lines).
* **Materials** has a swatch and the material's name at the top, *Select* / *Edit* tabs (Edit holds the size and
  sharing), back / forward / home arrows and a library box (*In this app*, Brick, Stone, Concrete, Wood, Tiles,
  Roofing, Glass, Metal, Ground, Map pictures) that filters the list and searches the free textures.
* **Your own pictures as textures**: with the Paint Bucket, **Own picture…** in the *Textures* box takes one or more
  picture files (a photo of brick, tiles, a front…), and you paint walls, roofs and 3D models with them. They stay in
  that box and in Materials for the next time, whichever design is open, even if you move or delete the file. A new one
  is 3 m wide: right-click it › **Size…** sets how wide it is for real, and everything that shows it in the open design
  takes the new size too, whatever size it had (Ctrl+Z takes that back; a picture you placed by hand, or fitted to the
  faces of a 3D model, stays as it is). *Remove* leaves what is painted as it is. **Image…** in *Materials* keeps your
  pictures there as well, but paints with the tile width and height that are set in that panel.

**Status bar**: with View › Toolbars › *Tool instruction in the status bar* ticked (the default), the status bar says
what the current tool does, e.g. *Click or drag to select. Shift = add or take out. Ctrl = add. Shift + Ctrl = take
out.* A passing message takes its place for a moment.

Every choice (bars shown, edges, the tray's sections, folds, order, side, width and floating place) is remembered
between runs.

## Scene and properties (right panel)

* **Scene**: every building with its materials and stickers, and every imported model. Click to select, untick to
  hide, double-click (or F2) to rename, right-click for *Zoom to*, *Hide/Show*, *Delete*.
* Under it, sections appear for what is selected or switched on: **Selected sticker** (where it is, size, rotation,
  opacity), **Selected building** (area, height, walls, materials), **Drawing** (New height, Snap) and **Sun and
  shadows**.
* **Panels left or right**: ☰ View → Panels puts the Workflow or the Scene card on the left or the right (both on
  one side lie side by side), or *Swap left and right*.

## Views, plan and wall bar

* **Views**: **3D**, **Plan + 3D** or **3 views** (Plan, 3D, Front) in the top bar. **Fit** fits every view; **Show ▾**
  turns edges, ground and grid and measurements on or off (both at the end of the tool row). Each view's **▾** button
  there makes it **3D / Plan (top) / Front / Back / Left / Right**, moves it left or right, or fits it. All tools and
  commands work in every view, e.g. draw in the plan.
* The **plan** is a flat drawing seen from above: footprints, the selection in the accent colour, a mark under each
  sticker, wall lengths, a north arrow and a scale bar. Click a footprint to select it, or near a wall to pick that wall.
* The **wall bar** lists the selected building's walls by the way they face ("South wall · 1 sticker"), then **Roof**;
  click one to turn the 3D view towards it.

## Sticker library and handles

* Search by name, pick a category (**All, Logos, Text, Signs, Patterns**) and click a thumbnail: one click on a wall
  places it. You can also drag a thumbnail onto the 3D view. **Upload image** (PNG with transparency works) and
  **Add text** add stickers; right-click a thumbnail to *Rename*, *Move to category* or *Remove from library*. The
  library is kept between sessions (in the app's data folder) and starts with a few starter stickers.
* While a sticker is being placed every click puts one more on; **Done placing stickers** (on the Stickers page, or
  Esc) stops. Any sticker can be selected again at any time: in **Select**, click it (two copies of one logo are two
  stickers, each can be picked), or click its row in the **Stickers in scene** panel. Selecting a sticker lets go of
  its building, so Delete deletes the sticker; a click anywhere else lets the sticker go.
* **Move it freely:** press on any sticker and drag. It slides along its wall or roof with the point you pressed under
  the mouse, and round a corner onto the next wall (or onto the roof) of the same building or model. Then type a
  distance to make the move exact.
* **Scale it freely:** the selected sticker shows grips. A **corner** resizes it and keeps its shape (hold **Shift** to
  stretch it, or untick *Keep proportions*), a **side grip** stretches it one way; the opposite corner or side stays
  where it was (hold **Ctrl**: the middle stays). The **top handle** turns it. Then type a size: `2` (metres: the side
  you pulled, or the width), `2,1` (width, height), `2x` or `/2`. Each drag (with the numbers typed after it) is one
  undo step. Stickers on a model move with it.

## Facade from photos

Take a photo of the real building from the street, and its facade goes onto a wall of your 3D building: the windows,
doors, signboards and balconies at their real place and size.

1. Select the building (pick a wall in the wall bar to choose which one), then **Facade from photos…** on the
   Stickers page, ☰ Tools, or type `FACADE`. Choose one or more photos: one photo for each wall. The first goes on
   the wall you picked (or the one the 3D view looks at), the next ones on the longest walls still bare; change it
   under *3 · On the model*.
2. **Corners**: the window finds the facade in the photo from its longest straight edges (the roof line, the ground
   line and the building's corners) and marks its four corners with round handles. Drag a handle where it is off;
   *Find the corners* looks again, *Whole photo* uses the whole picture.
3. **Details**: the facade is straightened (the perspective taken out) and stretched to the wall's real size. The
   boxes that stand out from the wall's own colour become **windows**, **doors** (on the ground, at least 1.7 m
   high), **signboards** (long, low and colourful) and **balconies** (long and low, higher up). Drag a box to move
   it, drag its corner to resize it, drag on the bare wall to draw a new one (of the *Kind* chosen), *Delete box* or
   the Delete key removes one, untick it in the list to leave it out, or choose another *Kind*.
4. Choose how it goes on, then **Put on the wall**:
   * **Each detail as its own sticker** (the default): the wall keeps its own colour or texture;
   * **The whole facade as one picture** on the wall (drawn behind any other stickers there);
   * **Both**: the picture, with the details as stickers on top (each can be moved or deleted on its own).

Nothing changes until *Put on the wall*, and everything it adds is **one undo step**. The facade is made of stickers
named *Facade …* (for example *Facade window 3: South wall*), so it moves, turns and goes away with its building, is
saved in the project and exported like any sticker; the building's own colours and textures are never changed.
Putting a new facade on a wall takes off the facade stickers put there before (untick *Take off the facade stickers I
put on this wall before* to keep them); your other stickers stay. *Sample photo* in the window adds a street photo of
a shophouse to try it with.

## Khubaib says hi

A new design (the app opening, or **New model…**) starts like SketchUp's: **Khubaib**, a 1.77 m cartoon person in
glasses, a navy PostTerra polo and khaki chinos, holding a ruler, stands front-left of the origin, and a **speech bubble** pops up over his head to
greet you (good morning / afternoon / evening, and how to start). The view comes in close so you see him; zoom out to
draw.

* The bubble follows his head as the view moves, and goes after 20 seconds, when you click it, or when he is deleted.
* He is a copy of the component *Khubaib* with **Always face camera** on, so he turns to face you, casts a person's
  shadow and can be selected, moved, copied and deleted like any component. Putting him in a new design is not an undo
  step; Delete takes him out (Ctrl+Z brings him back).
* He is the PostTerra drawing in `postterra_sketchmapper/figures/khubaib.png`, cut out of its white paper (a grey
  ground shadow drawn under his feet goes too: in the view he casts his own; soft edges are cleaned). His mesh
  follows his outline exactly, so nothing see-through is drawn (the view stays fast), and the gaps between his arm and
  side and between his legs stay open. To change his look, replace that picture with a new drawing on white paper:
  he is measured from it (1.77 m from the top of his hair to his soles, standing between his feet).
* His festive outfits are `figures/khubaib_<outfit>.png` (cny, raya, gawai, halloween, christmas), cut from the
  user's character sheet by `tools/festive_assets.py`, with each costume's height (a hat or headdress makes him taller)
  in `figures/khubaib_outfits.json`. A sharper copy of the same drawing drops straight in; a different drawing needs
  its height changed in that file.
* **☰ Tools › Add Khubaib** puts him (back) into any design, front-left of everything in it (one undo step), and
  **☰ Tools › Khubaib says hi in new designs** turns him off and on (remembered).

## Welcome tour (new users)

A **new user's first start** opens Khubaib's welcome tour: a small card in a top corner of the 3D view, with his own
drawing on it (in the theme's festive outfit), that walks through the basics in a few steps: moving the view, drawing
a building, opening a scan or a model, Push/Pull and the main tools, materials, stickers and ready designs, putting the
design on the map, and saving (PTSM, GDB, SLPK, OBJ, KMZ, DAE, SKP). A thin ring shows the button each step talks
about, a button on the card can do the step for you, and a "Try it" line ticks itself when you do it.

* It never gets in the way: no dialog, nothing darkened, its buttons never take the keyboard, clicks go through the
  ring, the card can be dragged anywhere, and Present hides it. **Skip tour** (or ✕) closes it.
* **Help › Welcome tour…** opens it again, for anyone, at any time.
* Who is new is decided once (`ui/welcome_tour.py`, setting `welcome/state`): a profile with any earlier setting
  (recent files, panel layout, theme …), the old Vynl 3D settings or app data counts as an existing user, who never
  sees it pop up, not even after an update. A new user sees it once: closing the app half way does not bring it back.

## Designs (ready buildings, stairs, doors, windows, balconies, roofs, walls, outdoor)

The **Designs** panel (☰ Tools › Designs, or its stairs icon in the panel tray) is a design library of 92 designs,
like SketchUp's architecture extensions. Pick a kind or type in **Search** (it looks through every kind: *house*,
*glass door*, *balcony*, *tree*), click a tile (each tile is a small drawing of the real design), set its sizes
under the tiles, then click where it goes. A cyan ghost shows it first; **Ctrl+click** places more, **Esc**
cancels, and every placement is one undo step.

| Kind | Designs | Click |
|---|---|---|
| **Buildings** | house (gable roof), two-storey house, bungalow, modern villa, terrace houses, shophouse, apartment block, office tower, warehouse, factory (saw-tooth roof), kiosk | the ground: the middle of its front wall (*Turn* sets its way) |
| **Stairs** | straight (with handrails), L-shaped, U-shaped, spiral, entrance steps, wheelchair ramp, open stairs (treads on stringers), ladder | the ground or a floor (*Turn* sets its way) |
| **Escalators** | escalator, escalator pair (up and down), travelator | the ground or a floor |
| **Lifts** | glass lift, lift core (landing doors on every floor) | the ground or a floor |
| **Pillars** | round, square, octagonal, classical column, colonnade, arcade (round arches on piers), pinnacle, spire, flying buttress | the ground or a floor |
| **Doors** | panel, double, glass, roller shutter, sliding glass, arched, garage, pointed | a wall: pushed in, standing on the floor |
| **Windows** | casement, sliding, louvre, arched, shop window, round, picture, awning, breeze-block screen, lancet, twin lancets, rose | a wall: pushed in, centred where you click |
| **Balconies** | glass balcony, railed balcony, glass canopy, striped awning, sun shade, air-conditioner unit | a wall: hung on it where you click |
| **Roofs** | gable, hip, shed, pyramid, flat with a parapet, mansard, gambrel, butterfly, saw-tooth, spire | a building |
| **Walls** | stone, timber, metal panels, tiles, louvres, plaster, green wall, brick, fair-faced concrete, glass curtain wall, marble, bamboo, corrugated zinc | a building |
| **Outdoor** | tree, palm tree, shrub, picket fence, boundary wall, gate, street lamp, bench, planter, pergola, car, water tank | the ground or a floor |

* **Ready buildings** are the quickest way to start a new model: one click puts down a real building with its roof,
  doors and windows pushed into the walls, a wall design, and its balconies, canopies or awnings, all one undo step.
  Everything in it can then be changed like any building: Push/Pull its faces, give it another roof or wall
  design, push more windows in, or move and turn it.
* **Doors and windows are pushed into the wall**: the opening is drawn on the wall and pushed in by *Push in* (a
  real recess in the building's faces, as Push/Pull would make), and the frame, leaves, glass and sill are put in it.
  An opening that doesn't fit where you click slides along the wall to the nearest place it fits (10 cm of wall kept
  round it), or says it's too big. A door stands on a 2 cm threshold, so the floor stays whole.
* **Balconies** hang on the wall at the height you click (a balcony's floor, a canopy's underside, an awning's
  top), slid along the wall until they fit on it; the wall itself is not changed.
* **Roofs** rebuild the building's top over its footprint at the eaves; the walls keep their colours and textures,
  and doors and windows already pushed into them are cut again. A window sill is never taken for the eaves.
* **Wall designs** are textures tiled over that one building's walls (its roof keeps its look).
* **Gothic pieces**: lancet, twin lancets and rose windows, a pointed door with stone orders, pinnacle, spire,
  flying buttress and spire roof, for churches and their kin; searching *gothic* finds them all. The **Spire** goes
  in the middle of a tower top when you click the top (Ctrl+click it for one on each tower); the **Spire roof** is
  the tower's own roof instead, an eight-sided spire whose corners stay flat for pinnacles on a square tower. Steep
  faces that start above the ground count as roof: a spire gets the roof colour, the building keeps its eaves as its
  roof height, and the Paint Bucket paints it as roof (a map photo on it is laid from above). Each Gothic window's
  glass is one stained-glass part, so a photo of a real window can be fitted to it.
* Models are copies of a component named after the design (its sizes are in its attributes); placements with the
  same sizes share one component, so changing one changes them all, as in SketchUp. They select, move, turn, copy,
  delete, save and export like any component. Every mesh is closed and faces outwards.
* **Scale and the preview card**: under the sizes, **Scale** (a slider, a % box and **1:1**) makes the whole design
  bigger or smaller on top of its sizes. Stairs, pillars, outdoor things and balconies go from 10 % to 400 % and are
  drawn that many times bigger, rails and frames too (the copy is scaled; it still shares its component). Doors,
  windows and ready buildings get their metre sizes multiplied, as far as every size can go, so they stay in
  proportion (a door keeps its depth in the wall; a ready building's doors and windows keep their real size). Roofs
  and wall designs follow the building and have no Scale. Stairs also have **Step height** (a ladder: **Rung
  spacing**), each step's height as a % of the design's own (100 % = 167 mm for straight stairs): the climb stays,
  so the number of steps follows (150 % = 12 steps of 250 mm up 3 m); a click or a key goes one whole step up or
  down, **1:1** brings the design's own steps back, and typing the Riser or the Climb moves it too. Clicking a tile
  opens a small **preview** card of glass
  beside the panel: the design in 3D, as it will go in, with Khubaib (1.77 m) on a 1 m grid for scale; it is drawn
  again at once when a size, the Scale or Real textures changes. Drag it to turn it round, the wheel zooms, a
  double-click gives the front view back; its × (or closing the panel) closes it. The sizes set for a design still
  count while you look at another kind, and a size field takes the mouse wheel only once you click it.
* **Stair and ladder sizes**: stairs and ladders have Step width, Climb, Steps (Rungs), Riser (Rung spacing), Tread depth, Overall width (with the side walls or stringers), and handrail height and rail size. The sizes stay in step with each other: typing a climb and a riser gives the number of steps (3 m with a 180 mm riser = 17 steps), and the riser shown is always the climb over whole steps. A spiral's diameter, its width, its turn and its tread on the walk line follow each other too. A line under the sizes gives the steps, the pitch, the 2 × riser + tread rule (comfortable, or too long or short a stride) and the footprint. Select a placed copy and **Entity Info** shows **Sizes**: change them and press **Apply sizes** (or Enter) to rebuild it at the new sizes in one undo step, its paint and textures kept. **All N copies** changes every copy; otherwise only this copy gets its own component. A scaled copy shows the sizes as drawn.
* **Edit placed stairs in the Designs panel**: with the Designs panel open, select a placed stairs (a ladder, a tree, a balcony ...) and the panel shows that copy's own sizes, its **Step height** and its **Scale**, with *Editing the selected stairs* under them. Change them and press **Apply to the selected** (or Enter in a size box): it is drawn again in one undo step, its foot and its paint kept. The Scale is this copy's own; **All N copies** gives every copy the new sizes. Click a tile to place a new one instead.

### Real textures and painting a part

* Designs come in **real textures**: timber with its grain, glass that reflects, brushed metal, painted frames,
  concrete, stone, plaster, leaves and soil, each in the design's own colour. Ready buildings get a tiled roof
  (a flat roof with a parapet gets concrete). Untick **Real textures** in the Designs panel for plain colours.
* The **Paint Bucket** paints the **part you click**: a door's leaf, its frame, a window's glass, a sill, a
  balcony's slab, with the material's real picture tiled at the material's size. **Shift+click** paints that part
  on every copy of the design at the same sizes (a copy painted on its own keeps its other parts' paint), and copies
  placed later have it too. Each paint is one undo step.
* **Alt+click** (Sample Paint) **copies the real texture** under the click: a 2 m piece of a photo-textured model
  (a GLB, SketchUp or SLPK building) or of a textured scan, seen straight on; a facade photo stuck on a wall (a real
  door or window comes back whole and is fitted to the part you paint next); or a design part's own timber, glass or
  metal. Then click a door, window or any part to give it that building's real texture.

## 3D Warehouse (ready-made models)

**File > 3D Warehouse…** (also **View > 3D Warehouse…**, the **3D Warehouse** panel in the tray and **Get models
(3D Warehouse)…** in the Components panel) opens a window to search ready-made models and put one in your design.

* **Search** with pictures: type *chair*, *tree*, *lamp*, *car*… The tiles change as you type (a moment after the
  last key; Enter searches at once), and scrolling to the end of the tiles shows the next ones. Every word must match
  the name, tags or category. On the left pick where models come from:
  * **Free models (Poly Haven)**: about 500 free CC0 models from [polyhaven.com](https://polyhaven.com)
    (furniture, plants, props, lights…) with real textures. A model downloads once when you place it (1k
    textures, checked against Poly Haven's checksums) and then works without the internet. Credit:
    *Free models from Poly Haven (CC0)*, shown at the bottom of the window and the panel.
  * **My warehouse**: models you keep yourself. Select something (buildings, models, groups, stickers) and pick
    **Save to My warehouse…** (File menu, window or panel); it can then be placed in any design.
  * **Downloaded**: model files brought in by **Bring in a file…** or from SketchUp's 3D Warehouse (below).
  * **Model library**: model files you put in the Model library folder (**Open folder** in the panel).
  * **Designs**: the app's own ready buildings, doors, windows, stairs and outdoor things.
* **Place**: double-click a tile or pick **Place in model**. The model follows the mouse as a box with its name;
  click the ground, a floor or a roof to stand it there, Ctrl+click to place more, Esc to stop. Each model is a
  **component** (the Components panel shows it with its source, web page and licence), and each placing is **one
  undo step**. The details on the right show the size, triangles, author, licence and
  **Web page**; **Remove from this PC** deletes a downloaded copy.
* **SketchUp 3D Warehouse ↗** (last place on the left): Trimble's 3D Warehouse has millions of SketchUp models but
  no way in for other apps, and its downloads need your own Trimble ID. Type a search and pick **Search in my
  browser**, or **Show it here** to browse it inside the window (when the web view is installed). Pick
  **Download** on a model's page (SketchUp .skp, Collada .dae, Google Earth .kmz or .zip) and it comes in under
  **Downloaded**, ready to place: the window watches your Downloads folder for 30 minutes after you open the site
  (tick **Watch my Downloads folder** to keep watching while the app runs). Downloads made inside the window go
  straight in.
* Everything is kept in the app's data folder (`warehouse`): the Poly Haven list (fetched again once a day, or
  with **Refresh**), pictures, downloaded models, My warehouse and Downloaded files.
* **Speed**: the window never waits for slow work. Pictures are read, scaled to the tile and (for designs) drawn on
  two background threads, the newest search first, and put on the tiles together; a model file is read in the
  background too (the pointer shows it is busy, and you can keep working; if you take another tool meanwhile, the
  model is kept ready instead of jumping onto the cursor). The 3D file reader is loaded in the background two
  seconds after the warehouse opens, so the first model placed doesn't wait for it. Measured in the real window
  (12-09): picking the first model went from a 12 s freeze to pauses under 0.15 s, opening from 0.65 s to 0.13 s
  (0.01 s the next time), a search from 0.13 s to 0.02 s, and drawing the Designs pictures from pauses of up to
  1.8 s to about 0.2 s at worst.

## Preset community (share designs, models, materials and themes)

* The **Designs** panel has a **Community** button: buildings, models, materials and themes other people shared,
  each with its picture, name and author. A click on a design or model shows it under the mouse, glued to walls
  like the panel's own designs; click to place it (one undo step). It stays **editable**: a shared building is a
  real building you can push, paint and change. A material becomes the current paint; a theme is used at once.
  Each tile's **⋯** menu shows **About** (description, tags, author, CC0) and **Remove download**. The list is kept
  on this PC, so presets you used before still work without the internet.
* **Share**: right-click a selection > **Share to the community…**, the **Share…** button in the Materials panel,
  or **Share** in the Theme studio. Give it a name, category, description and tags, tick **This is my own work and
  I share it under CC0**, then **Send for review** (or **Save as file…**). Every preset is **checked by a person
  before it is shown** to anyone. **Community > My shared presets…** shows what you sent and whether it is
  approved or still waiting.
* **File > Export preset file…** and **Import preset file…** (also **Community** menu) save and open a `.ptpreset`
  file to pass on by hand; dropping one on the window or opening it from **File > Open** works too.
  A preset file is a small zip: at most 8 MB, 256 files inside, 200,000 triangles, pictures up to 2048 px.
* The **Theme studio** has a **Community** tab: click a theme to try it on the whole window, **Use this theme** to
  keep it (it is saved under its own name), or close the studio to go back to yours.
* **Free materials (ambientCG)** in the Materials panel: search ambientCG.com's free CC0 materials (wood, brick,
  tiles, plaster…), then click one to paint with its real picture at its **real size**. It downloads once (about
  8 MB, only the colour picture is kept), so the next click needs no internet. Credit: *Materials from
  ambientCG.com (CC0)*.
* Sharing needs the community service set up once (two GitHub repositories, a free Cloudflare relay and the
  relay's address in the app): see [community_service/SETUP.md](community_service/SETUP.md). Until then the
  Community list still opens what is published, and **Save as file…** still works.

## Compact models (small files for slower PCs)

**File › Make the model compact…** (also Model Info and `COMPACT`) makes a project smaller to save and a model
light enough to open and turn on slower PCs, while its **textures stay locked**: every texture picture is kept pixel
for pixel.

* **Level**: Light, Medium or Strong (about 75 %, 50 % or 25 % of each big model's triangles, the shape kept within
  1, 2 or 5 cm), or your own numbers. Points are only taken away, never moved, so every point left keeps its exact
  place on the texture, and the edges of the model and of its texture pieces stay as they are (no cracks). The shape
  limit wins over the share: a SketchUp-style building with no spare triangles keeps them. Parts under 5,000
  triangles are left alone.
* **Lock textures** is on by default. Unlocked, textures larger than 1024, 2048 or 4096 px are scaled down and
  saved as JPEG.
* Components with no copy in the model are left out, and a copy can leave out the link to the scan, so it opens
  without loading the scan's points.
* Points are always stored to half a millimetre (you can't see it), which alone makes most files several times
  smaller: St Peter's church from SketchUp 62 → 8 MB; a textured CloudMapper scan model (1.5 million triangles,
  2048 px texture) 21 → 17 MB packed only, 11 MB at Medium, 7.5 MB at Strong, its texture unchanged.
* **Save compact copy…** writes a compact copy and leaves the open model as it is; **Compact this model** changes
  the open model (one Ctrl+Z undoes it), and its later saves stay compact. After a model of more than 2 million
  triangles comes in, the status bar says so and points here.

## Saving safely

* **Ctrl+S** saves straight to the project file that is open; only a design without a file asks for a name. **Save as…**
  (Ctrl+Shift+S, or type `SAVEAS`) writes it under another name, or as GDB, SLPK, OBJ, KMZ, DAE, SKP or 3DML.
* **The version before** stays beside the file: saving `house.ptsm` keeps the last one as `house.backup.ptsm`. Open it like
  any project; Ctrl+S there asks for a name, so the backup is never saved over by hand. Older ones, up to 10 for each
  project and 2 GB in all, are kept in the app's own folder: File › Earlier versions….
* **Automatic copy**: while there is unsaved work, a copy is written about every 2 minutes (less often for a design that
  takes long to write), in the app's own folder, never over your file. After a crash or a power cut the next start offers
  it: *Open it*, *Not now* (it asks again next time) or *Delete the copy*.
* Closing, *New*, *Open* and *Open a scan* ask first when work isn't saved. Scenes, fog and guides count as work too.

## Present mode

For showing a design to a customer: **Design | Present** in the top bar, ☰ View → *Present to a customer*, or **F5**.
One 3D view against a sky, with a title card, **Turn around**, **Before | After** (Before hides the stickers and the
materials you added), a **sun** slider and **Save picture**. **Esc** leaves full screen, then Present mode; the
panels, views, camera and sun come back as they were.

## Maps and GIS

Export page → **Maps and GIS**, or ☰ File → *Export for maps*. The design first needs a place on Earth, chosen on a
map in **Location on Earth…** (an export asks for it only when there is none yet):

* The map fills the window, with rounded corners. The search, the place and *Advanced* are on a glass card down the
  left side (with OK / Cancel at its foot); Streets / Satellite and *Show the design* are on a glass bar at the top
  right. The zoom buttons, compass, scale and hints are small glass chips, and the map's middle is the part right of
  the card.
* **Find the place**: type a place or address and press Enter (OpenStreetMap's search; the best match is used and the
  others are listed), or paste coordinates (`1.5583, 110.3441`, `1°33'30"N 110°20'39"E`) or a Google Maps link,
  which need no internet.
* **Put the design there**: the map (Streets from OpenStreetMap, or Satellite pictures from Esri) shows the plan at its
  true size. Click the map to put the design there, drag it to move it, and drag its round handle to turn it (Shift:
  15° steps) so it lines up with the streets. Latitude, longitude and **Turn** can also be typed.
* **Ground**: the ground height above sea level; *Look up* asks a public terrain service (OpenTopoData) for it.
* **Advanced: coordinate system (EPSG)**: a scan with real-world coordinates in metres keeps its own system (UTM
  zone etc.), and the map shows it where those coordinates are; it can't be dragged. LAS/LAZ files that name their
  system fill this in by themselves, and *Use the UTM zone of the map's middle* helps when the code isn't known.
* A **SketchUp 2021+ file placed with *Add Location*** puts an unplaced design on Earth when it is imported: SketchUp's
  origin goes to its latitude and longitude, with its ground height.
* The **sun's latitude** (shadows) and its north follow the place by themselves.

**Find location on the map** (the button under a selected model, ☰ File → *Find location on the map…*, or type
`LOCATE`) opens the same window already at work:

* **On the map already** (its file named the place, or it was placed before): the map shows the model with its
  latitude, longitude and street address (also written to the command log). Its name is looked up too: a file can put
  a model where an export left it (the 100 Testing geodatabases sit in a grid in central Kuching, "Flat Bintulu"
  included), so when the name is found somewhere else the window says how far, and **Move it there** moves the design
  (OK keeps it, Cancel leaves the file's place). When the two agree it just says so.
* **Not placed yet**: the model's name, its file's name and folder, and the design's name are looked up, near where
  you last worked ("101_Segi_College_With_LAS.gdb" searches *Segi College*, then *Segi*; "postterra_city_jalan_rumbia"
  searches *Jalan Rumbia*). Words that say nothing about a place (file kinds, "model", "final", numbers) are left out,
  and a shorter name is tried when the whole one isn't on the map. The model (not the drawing's origin) goes to the
  best match, for you to check and OK; a town or other wide area asks you to click the exact spot.
* **Typed**: `LOCATE Jalan Padungan` (any building, road or place name) finds that place.
* Real-world coordinates with no system named: the name's place is where the systems that fit are looked for.
* The searches and street address go to OpenStreetMap only when you press the button or type the command.

### Your own maps: GeoTIFF orthophotos and aerial photos

☰ File → **Put an aerial photo or GeoTIFF map under the design…** (or open / drop a `.tif`) lays your own map flat on
the ground as a model. A **GeoTIFF** (an orthophoto from drone software, GIS or PostTerra CloudMapper) goes exactly
where its own tags say, in true metres; a world file beside a photo (`.tfw`, `.jgw`, `.pgw`, `.wld`) does the same for
JPG and PNG. The coordinate system comes from the GeoTIFF's keys or a `.prj` beside it, and is turned into the design's
place: an empty design takes the map's place (UTM and other metric systems as its EPSG, degrees by latitude and
longitude); real-world numbers with no system named open *Location on Earth* to confirm. **Pick several at once**
(Ctrl+A picks all, e.g. every tile of a big map): they come in one after another and meet edge to edge, each made
smaller so they all fit the graphics card. No-data areas show soft grey, height maps (one band of numbers) show as
grey. A photo with no place lies under the middle of the design to move, turn and scale into line.

Every **Import…** window (3D models, DXF drawings, Google Earth, SLPK, 3DML, presets) and **Open project…** take several
files at once too (Ctrl+A picks all, Ctrl / Shift+click picks some); files dropped together do the same. Each opens
after the one before is done; only the first project or scan opens, since each starts a new design.

### Roofs from the map (Paint Bucket)

Once the design is on the map, its roofs can wear the map's picture of the place: the **Satellite photo** (Esri World
Imagery) or the **Street map** (OpenStreetMap). The picture stays where it is on Earth and each roof shows the piece of
it that lies under it, seen from straight above (SketchUp's projected texture), so the roofs line up with the photo
around them, in a drawing turned on the map too.

* **Paint Bucket**: pick *Satellite photo* or *Street map* in the Materials panel (or the Surface material list) and
  click a building's roof: it takes the photo under it. A wall you click takes the photo of its building's place,
  laid over that wall (right-click › Texture › *Position (4 Pins)* moves, scales and turns it there), and a 3D model
  shows it on top and on its sides. A group takes it on every roof, or on every wall when you click a wall. Ctrl+Z
  takes it back. In *Surface material*, *Surface: Walls* (or *Walls + roof*) and *Apply* does it for whole buildings.
* **Paste Texture** (Ctrl+Shift+V) puts what you copied (the map, a brick, a colour) on what you point at: a wall, or
  the roof. With buildings selected, all their walls take it when you point at a wall of one of them, else all their
  roofs.
* **Alt+click** (Sample Paint, as in SketchUp) takes the material of what you click: a wall's brick, a roof's
  picture, a model's colour. Alt+click the map on the ground to take the map photo, then click roofs
  and walls.
* **Roofs from the map** (Materials panel → *Paint roofs*, ☰ Tools → *Roofs from the map*, or type `MAPROOFS`,
  `MR`) does it all at once: every roof (the selected buildings, else all) gets the photo, and with *Lay the map on
  the ground too* a flat picture of the map is laid under the site (25 m round it, on its own *Map photo* layer, 1 cm
  over the lowest floor so it shows above the view's ground and grid), like SketchUp's Add Location snapshot. One
  undo step; doing it again replaces the old map. A roof outside the new map keeps the photo it has, and so does a
  roof whose map or TIF is deleted or hidden.
* **Smart about the tiles**: the most detailed map zoom (to 19, about 0.3 m a pixel) whose tiles over the site
  number at most 160, so a big site takes a less detailed zoom instead of thousands of tiles. Tiles come through the
  map's disk cache (a place seen once works offline) and only when you ask. The photo fetched last is kept, and the
  ground plate keeps it in the project, so more roofs inside it (also after opening the project again) need no
  internet. A roof outside it fetches its own piece. A tile that stalls is asked for once more; where the map still
  has too little (offline, or no pictures there), it says so and changes nothing.
* The roof pictures are saved in the project and go out with the exports like any material. The map's credit
  (*Powered by Esri*, or *© OpenStreetMap contributors*) is shown in the status bar and command log: keep it with
  pictures you publish, and check the map's terms before using its pictures in work you sell.

**Files that know their place are put on the map by themselves.** When a scan, model or drawing is opened or imported,
the app looks for where it is on Earth, and the status bar and command log say what it found and where that is (for
example *Placed on the map from site.prj beside it: EPSG:32649 (WGS 84 / UTM zone 49N) · 1.5579° N, 110.3469° E*):

* **LAS/LAZ** files that name their system, and SketchUp files placed with *Add Location* (above).
* **A file beside it that names the system**: `<name>.prj` or `<name>.wkt` (the files ArcGIS, Global Mapper and most
  survey software write next to an export), or a Pix4D `<name>_offset.xyz` shift. This works for OBJ, PLY, STL, glTF,
  XYZ/PTS, CloudCompare `.bin` and DXF drawings.
* **ContextCapture / iTwin Capture** tiles: the `metadata.xml` of the production (up to three folders above) gives the
  system and origin, or a latitude / longitude for *ENU* productions.
* **Real-world numbers with no system named** (an OBJ in UTM metres, say) are never placed silently: the Location
  dialog opens with the coordinate systems that put the file near where you last worked, best first. The map shows
  where the one picked puts it; pick another if it's wrong, and OK keeps it. If nothing fits, find roughly where it is
  on the map and press *Find the system here*.
* **An imported model with real-world coordinates goes to its real spot**: beside a scan in the same coordinates it
  lines up with it, and in a design placed on the map (by latitude / longitude, turned or not) a model whose system is
  known goes where it belongs. A model more than 20 km away, or an ordinary one, is placed beside the design as usual.
* OBJ exports in real-world coordinates are Z up (Y is the northing), so they come in standing without setting
  *Up axis*.
* **Google Earth files (KMZ, KML)**: open them, drop them on the window, or ☰ File → *Import Google Earth (KMZ,
  KML)…*. They are added to the design:
  * **3D models** (the COLLADA models in a KMZ from SketchUp, Google Earth, ArcGIS, CityEngine or this app) stand
    where the file's placemark says, turned to its heading, at its height (on the ground, so many metres above it, or
    above sea level), with their textures and the file's scale and unit (SketchUp's inches too).
  * **Outlines** (polygons, with their holes) become buildings, as tall as the file's extruded height, else the
    drawing height. When the file also has 3D models its outlines are left out: they are usually the same buildings.
  * **A placemark pin** with nothing else in the file says where the design is: its middle goes on the pin.

  A design with no place yet takes the file's place (beside what is already drawn); in a design already on the map
  the models and outlines go to their spots, and one more than 20 km away is put beside the design. A pin never moves
  a placed design by itself: the map opens with the design on the pin, and OK moves it. What is left out (lines,
  network links, pictures laid on the map, tilt and roll) is listed in the command log. A KMZ saved by this app comes
  back where it was, turn and all.
* **Esri File Geodatabases (GDB)**: ☰ File → *Import File Geodatabase (GDB)…* and choose the `.gdb` folder; or open
  or drop the folder, any file in it, or a `.zip` that holds one. They are added to the design:
  * **Outlines** (polygon layers: footprints, plots) become buildings, with their holes and true curves (round
    buildings drawn in ArcGIS). Height: this app's own *BaseZ* / *RoofZ*, else a height field (HEIGHT, BLDG_HEIGHT …),
    else floors × 3 m (FLOORS, NUM_FLOORS, STOREYS …), else the drawing height. The base is the file's base height or
    the outline's own height, else the ground. Names (NAME, BLDG_NAME …) and a *Layer* field come along.
  * **3D shapes** (MultiPatch: what ArcGIS's *Import 3D Files*, CityEngine, PostTerra CloudMapper and this app write)
    become 3D models, one per feature; features of one name (PostTerra CloudMapper writes big models in pieces) make
    one model. A layer of more than 200 comes in as one model.
  * **Textures and colours come along**: a 3D shape's pictures (the JPEGs ArcGIS Pro and PostTerra CloudMapper store
    with a MultiPatch) and its materials' colours. A model gets one part for each picture (a picture shared by many
    pieces is kept once) and one for its plain colours; tiled pictures repeat as in ArcGIS. GDAL does not read these
    (they are in Esri's own encoding), so `gdb_textures.py` reads them from the table files; a shape whose pictures
    can't be read comes in plain, and the command log says so. Checked on the 100 Testing geodatabases (each the same
    as its source GLB: triangles, picture and the colour on every triangle) and on ArcGIS Pro's own (packages
    opened in the app; every shape of a church with 31 tiled materials read to its last byte).
  * A geodatabase saved by this app comes back as it went out: the plain blocks as buildings you can edit (their 3D
    copies are left out), shaped roofs as 3D models, the models as models, on their layers.
  * Lines, points and tables are left out, and listed in the command log.

  Each layer's coordinate system is used. A design with no place yet takes the file's: a projected system in metres
  (UTM, BRSO / RSO Borneo, British National Grid …) becomes the design's, so the numbers come back the same on export;
  degrees, feet and Web Mercator (whose metres grow away from the equator) place it by latitude and longitude instead,
  in true metres. In a design already on the map everything goes where the file says. With no system in the file,
  real-world numbers are kept and the map asks which system they are in; next to a scan with real-world numbers they
  line up with it (more than 20 km away they go beside it). One Ctrl+Z takes it all out again.
- **glTF in Earth-centred coordinates** (Cesium's `CESIUM_RTC` centre, or the Earth-centred node position that 3D
  Tiles 1.1 exports write) is turned to stand up, its sides east and north, and goes to its place on the map, whether
  you import it or open it. Its heights are above the WGS 84 ellipsoid, not sea level: in a design that is already on
  the map the first such tile stands on the design's ground, and the next tiles keep the same shift so they meet it.
  Opened into an empty design, the file's place and height become the design's. Old glTF 1.0 files (3D Tiles 1.0)
  have to be upgraded to glTF 2.0 first, for example with Cesium's gltf-pipeline; `.b3dm` tiles are not read.

Not read yet: the `GEODATA` object of DXF drawings, the location of SketchUp 2020 and older files, and SketchUp's north
angle.

The place (and the turn) is saved with the project and used by every map export. Map pictures stay in a cache, so a
place seen once shows again offline; without the internet the place can still be typed. The app asks the web only
when the map is open or you search or look up, with its own name and nothing about you.

| Format | What is in it | Opens in |
|---|---|---|
| **KMZ** | The whole design as one textured Collada model standing on the ground, plus the footprints as extruded outlines in a folder (off at first). | Google Earth, ArcGIS Earth, QGIS |
| **GDB** (a folder) | `Footprints` (polygons), `Buildings3D` (one MultiPatch per building), `Outlines3D` (roof, base and corner lines), `Models3D` (imported models), with name, height, base, roof, area and layer; in the EPSG system, or the UTM zone for latitude / longitude. No textures. Writing over an existing geodatabase asks first, and a folder that isn't one is never deleted. Opens again in this app (above). | ArcGIS Pro, QGIS |
| **SLPK** | An I3S 1.8 3D object scene layer: each building, model and sticker its own object with its texture, name and ID. | ArcGIS Pro, ArcGIS Earth, ArcGIS Online / Enterprise scenes |
| **3DML** | Skyline's 3D mesh layer: the whole design, textured, in longitude / latitude with heights above sea level. Made by Skyline's own converter (below). | Skyline TerraExplorer |

Written with pyproj and pyogrio (GDAL); ArcGIS does not need to be installed. Checked in ArcGIS Pro 3.5: the
geodatabase opens with its MultiPatch buildings, the KMZ converts with *KML To Layer*, and the SLPK passes *Validate
Scene Layer Package* with no warnings. A geodatabase ArcGIS Pro wrote (outlines in Web Mercator with a true circle, a
MultiPatch from *Import 3D Files*, a line layer and a table) and the ones PostTerra CloudMapper writes come in here.

### Skyline 3DML (TerraExplorer)

3DML is Skyline's own closed format, so this app never reads or writes it itself: **Skyline's converter**
(`SLMeshConverter.exe`, part of **TerraExplorer Pro**) does. TerraExplorer Pro has to be installed on this computer,
with a licence that is still valid. It is found in `Program Files\Skyline\TerraExplorer Pro`; set
`POSTTERRA_SLMESHCONVERTER` to use one somewhere else. Without it, or when Skyline's licence has run out, the app
says so in plain words and changes nothing (SLPK and KMZ need nothing extra).

* **Save / export**: ☰ File → *Save project…* and pick *Skyline 3D mesh layer (\*.3dml)*, or Map → *Export for maps*
  → *Skyline 3DML…*, the Export page's *Skyline 3DML…* button, or tick **3DML** in the Export window. Like the other
  map formats it needs the design's place on Earth first. Buildings, models and stickers go in with their textures;
  plain colours are painted into small pictures, because Skyline's converter drops colours that are not pictures.
  Heights are above sea level (EGM96), as Skyline PhotoMesh's models are. A design in a projected grid (an EPSG code)
  also gets `<name>.prj` beside the 3DML, so opening it puts it back in that grid; PostTerra CloudMapper reads and
  writes the same file.
* **Open / import**: Open, a dropped `.3dml`, or Map → *Import Skyline 3DML…*. The model comes in at its real place,
  as one undo step; a design with no place yet takes the file's. The grid is the `.prj` beside it, else the one the
  3DML names (PhotoMesh's UTM zone, for example), else longitude / latitude.
* **Big files**: Skyline's converter turns the whole model first, about 25 seconds a GB (11 minutes for a 22 GB
  PhotoMesh model), and needs about 1.25 times the file's size free on the drive of the temporary folder. It runs in
  the background, so the window stays free. The model then comes in at the most detailed level that fits (about
  4 million triangles), and the command log says when that is a coarser one.
* Skyline rounds positions to about 1/40,000 of the model's size (1 mm on a 40 m building, 6 cm on a 2.4 km city
  model). A converter still running when the app quits is stopped.

How it works: the design is written as 3D Tiles (one tile per surface, placed on the Earth by the root tile alone,
heights on the ellipsoid), and the converter turns those into the 3DML; opening goes the other way, through a scene
layer package in a temporary folder that is deleted afterwards (`postterra_sketchmapper/skyline3dml.py`). Tests:
`tests/test_skyline_3dml.py`, with a stand-in for the converter (`tests/fake_slmeshconverter.py`).

## SketchUp files (.skp)

**Files from SketchUp 2021 and newer open straight away**: *Import 3D model…* (or drag the file in) reads them with the
built-in reader (`skp_native.py`): every face, holes too, inside groups and components with their placement (moved,
turned, scaled or mirrored), hidden ones left out, coloured by their material (a textured material comes in as its
colour); inches become metres. A large model takes a while: a 244 MB church with 5 million triangles opens in about
15 seconds.

Files from SketchUp 2020 or older, and **saving** `.skp` files, need Trimble's free **SketchUp C SDK**, which can't be
shipped with this app (with it set up, it also reads the newer files, textures included). ☰ File → **SketchUp files
(.skp)…** shows how to set it up:

1. *Open the SDK page* (https://extensions.sketchup.com/sketchup-sdk) and sign in with a Trimble ID.
2. Download the **SketchUp C API SDK for Windows**.
3. Click **Install the downloaded SDK…**: it finds the zip in Downloads and unpacks only its 64-bit DLLs into the
   SketchUp SDK folder. Or unzip it there yourself (*Open the SketchUp SDK folder*), or *Choose the SDK folder…* where
   you unzipped it (or set `POSTTERRA_SKETCHUP_SDK`).

Then *Import 3D model…* opens every `.skp` file (with textures) and *Export 3D model…* saves them (one group per
surface, its material and texture, the edges between flat neighbouring triangles softened so walls and roofs look like
single faces). Opening an older `.skp` file before the SDK is there opens the same set-up window.

## Limits

* Buildings are 2.5D: every face is on the building's own footprint, no overhangs or bridges. Imported models can be
  moved, turned, scaled, mirrored, copied, painted and stickered, but not reshaped.
* Auto 3D model follows the roof as the scan sees it from above; curved roofs (domes, apses) come out as flat faces,
  and very fine detail (statues, railings) is left out or becomes a simple block.
* Running object snaps look at building footprints and the outline of each model's box, on the ground.
* Shadows fall on the ground only. Sun times are local solar time (12:00 = sun highest). North is +Y until the
  design has a place on Earth; then it is the Location's, with its Turn.
* STL, PLY, OFF and 3MF keep colours but not textures; OBJ, GLB/glTF and Collada keep textures. SketchUp files read
  without the SDK come in with colours, not textures.
* Groups and components: a copy glued to a wall slides along it when it is dragged or nudged (MOVE with typed points is free); cut opening
  cuts building walls only, the shape of the component seen from the face, without reveal faces; components that hold
  buildings stay upright; a change to one copy reaches the other copies when the edit ends, not during a drag. A
  SketchUp file's group tags come in on the things in the groups. *Always face camera* follows the main 3D view; models cast shadows only as face-camera
  copies (up to 20,000 triangles). *Import 3D model…* joins a SketchUp file into one model;
  *Import SKP with its groups and tags…* keeps them apart.
* SketchUp's 3D Warehouse is Trimble's online service with no way in for other apps: SketchMapper opens it (in your
  browser or the window's own view) and takes in what you download; it can't search it by itself. Poly Haven
  models over 1 million triangles are left out of the list, and a model file over 3 million triangles is refused.
  A .gltf with separate files must come zipped; .skp files from SketchUp 2020 and older need the SketchUp SDK
  (or download the model as .dae or .kmz).
* Compact models simplify imported models only (drawn buildings are already light); the shape limit can stop a
  level short of its share of triangles. A simplified model can't be made detailed again except with Ctrl+Z, so
  **Save compact copy…** is the safe way to make a light version for another PC.
* Opening a scan starts a new design (Import 3D model adds to the current one). Wrapping works on building walls;
  stickers on a roof or on an imported model are projected flat.
* Facade from photos finds details by colour and shape, without AI: a busy facade (trees, cars, strong shadows, glass
  that looks like the wall) needs boxes added or moved by hand. A facade picture covers the wall from the ground to
  the roof edge, not the gable above it; photos are read up to 3200 pixels across.

## Scans

* **`.las` / `.laz`**: uses class 6 (building) and class 2 (ground) when the file is classified; otherwise finds ground
  itself and keeps things that stand above it. Trees are removed using multi-return info and a "flat surfaces" test.
* **`.bin` from CloudCompare / Cloud Mapper** (recognised automatically): saved building outlines open as 3D blocks you
  can sticker right away (Cloud Mapper Base Z / Eave Z metadata, PostTerra ground outline and roof edge, or any closed
  level polylines); a scan or mesh saved in the same file is shown too.
* **`.bin`** (other): raw binary points, float32 X Y Z I (KITTI/Velodyne), float32 X Y Z, float64 X Y Z or X Y Z I.
* **`.xyz` / `.pts`**: text point clouds (X Y Z, with R G B or an intensity and R G B when they are there). The line with
  the number of points at the start of a `.pts` file is fine, also when it holds several scans.
* **Meshes** (OBJ, PLY, STL, GLB/glTF, OFF, 3MF, DAE) opened with *Open a scan…* are used to find outlines in
  (footprint or a section through the walls); with *Import 3D model…* they become movable models instead.
* Large projected coordinates (UTM etc.) are moved near 0,0 for display; outline exports put them back.

## Development

```
python -m pytest -p no:cacheprovider   # unit tests: commands and snaps, models, layers, import/export, stickers, undo, sync
python -m postterra_sketchmapper --selftest out.png    # drives the real window with real mouse clicks and typed commands, saves screenshots
```

### Rust speed-ups

The number-crunching parts of finding outlines (gridding millions of points, and the "flat surfaces" test that
drops trees) are also written in Rust, in `rust/`. `postterra_sketchmapper/fast.py` uses the Rust module when it is
built and the NumPy versions otherwise: same results (the tests check this), only slower. With Rust, finding
outlines in a 2.4 million point scan takes about 0.9 s.

```
python tools/build_rust.py    # needs Rust (https://rustup.rs); writes postterra_sketchmapper/_core.pyd
```

The built `_core.pyd` is kept in the repository (one file for Python 3.10 and later on Windows), so the app is fast
without Rust installed. Set `POSTTERRA_NO_RUST=1` to compare with the NumPy versions.

The Solid Tools engine (`rust/src/csg.rs`, a BSP-tree mesh Boolean) is in the same module; `csg.py` is its Python
twin and the tests run both. Joining two 49 000-triangle shapes takes about 0.07 s with Rust.

Code (in the `postterra_sketchmapper` package): `cad.py` (typed coordinates, commands, object snaps) ·
`project.py` (scene, models, layers, undo, save/open) · `loaders.py` / `export.py` (3D model formats) ·
`skp_native.py` (SketchUp 2021+ reader) · `outlines.py` (building blocks) · `solid.py` (buildings made of faces: push/pull, draw on, split, offset) ·
`gis_export.py` / `gdb_import.py` (File Geodatabases out / in; `gdb_textures.py` reads their MultiPatch pictures) ·
`mapphoto.py` (the map's photo cut to each roof, and the ground plate; `ui/mappaint.py` fetches the tiles and is the
Paint Bucket's map materials, Sample Paint and Roofs from the map) · `automodel.py` (scan → 3D model) · `modeling.py` (push/pull, arcs and bent walls, ready shapes, picking, sun) · `texturing.py` (stickers, tiling) ·
`handles.py` (sticker handles) · `gui.py` + `ui/` (the window; `ui/cadtools.py` is the command line, snaps, models
and layers; `ui/facetools.py` the face tools and Auto 3D model; `ui/menupanel.py` the ☰ menu panel;
`ui/floatpanel.py` the glass cards over the view; `ui/shapes.py` the Shapes panel; `ui/navigation.py` the wheel zoom, orbit, pan and SketchUp's camera keys; `ui/glass.py` the frosted and liquid glass;
`ui/appearance.py` the themes (ready ones, your own, `.pttheme` files); `ui/theme_picker.py` the theme picker; `ui/theme_studio.py` the Theme studio; `ui/festive.py` the snow, lights and snow caps; `ui/festive_art.py` the festive decorations drawn in code; `ui/dragon.py` the Chinese New Year dragon; `ui/festive_stage.py` the decorations over the top band and in the status row; `ui/pet.py` + `ui/pet_art.py` the pet in the status row; `tools/festive_assets.py` Khubaib's outfits and the dragon's wave from the character sheet;
`ui/windowglass.py` dialogs, menus, drop-down lists and tooltips as glass; `ui/mappicker.py` the map, with glass cards) · `launcher.py`
+ `launcher.html` (the launcher page) · `tools/autosync.py` (GitHub auto-sync; extra GitHub
copies: `git config --add autosync.mirror <remote>`).

**Every PC stays up to date (Anthony's, Aniq's, ...):** double-click `Set up GitHub auto-sync.bat` once on
each PC. It shows what the first sync will upload, checks GitHub can be reached, and then that folder
commits, pulls and pushes every 5 minutes and at sign-in, also on battery. Check it with
`python tools\autosync.py --status`; switch it off with `python tools\autosync.py --uninstall`.
