# Welcome tour for new users (design, 2026-12-09)

## Why

The user: "can you make an tutorial about how to use this sketchmapper for new user only not include old user. this is
as welcome to new user". A first-time user should be shown the basics once, in a friendly way; people who already use
the app must never be bothered by it after they update.

## Goals

- A short step-by-step tour led by Khubaib (the user's own drawing, `figures/khubaib.png`), shown on a new user's first
  start only.
- It covers: moving the view (orbit, pan, zoom, keys), drawing a building or opening a scan or model, Push/Pull and the
  main tools, materials and stickers (plus Designs and the 3D Warehouse), putting the design on the map, and Save as
  (PTSM, GDB, SLPK, OBJ, KMZ, DAE, SKP).
- Skippable at any step; Help › Welcome tour opens it again at any time, for anyone.
- It never covers the user's work: it never blocks the window, and it sits in a corner of the free part of the 3D view.

## Non-goals / anti-goals

- No pop-up for existing users, ever (not after an update, not after the Vynl 3D → PostTerra rename copy).
- No modal dialog, no darkened screen, nothing that stops a click reaching the window.
- No screenshots baked into the tour (they would go out of date with the themes and the layout).

## Approaches considered

1. **Coach card + highlight ring (chosen).** A small themed card in the free part of the 3D view, Khubaib drawn at its
   left, with Back / Next / Skip tour, a "Try it" line that ticks itself when the user does the thing, and a button that
   does the step for them (pick Rectangle, open Materials, open the map, Save as…). A thin ring, which clicks pass
   through, shows the button being talked about. Points at the real controls and lets people try as they read.
2. Modal slideshow with pictures: simple, but it covers the work, does not point at the real controls, and the pictures
   go stale with every theme and layout change.
3. Khubaib's 3D speech bubble only: lovely for "hi", but it hangs off his head in 3D, vanishes when the view turns away,
   and cannot point at the UI. Used for the first hello only.

## Who is new (decided once, remembered)

`ui/welcome_tour.py: judge()` runs first thing in `gui.main()` (after `--selftest`, before the theme or the window can
write any setting). Setting `welcome/state`:

- not set yet → judge: the profile is **existing** when any of these holds, else **new**:
  - the settings hold any key other than `migrated_from_old_name` (the key `store.settings()` writes on its first call,
    the start card calls it) and `welcome/*` (closing the window always writes `panels/*`; recent files, theme …);
  - the old "Vynl 3D" settings (`QSettings("Vynl3D", "Vynl 3D")`) hold any key (real profile only);
  - the app data folder holds anything other than `.migrated`, or the old `%APPDATA%\Vynl 3D` folder holds anything.
- `new` → the tour pops up once the window is up; the state becomes `shown` at once (closing the app mid-tour does not
  bring it back), `done` on Finish, `skipped` on Skip tour.
- `existing`, `shown`, `done`, `skipped` → it never pops up again; Help › Welcome tour still opens it.

Errs towards "existing": a doubtful profile only loses the pop-up, and the Help entry is always there.

## Steps (Khubaib speaks)

1. Hi, I'm Khubaib! — welcome; what the tour covers; Skip any time, Help › Welcome tour brings it back. (His 3D bubble
   says a short hello too.)
2. Move around — wheel zoom, middle-drag / left-drag on empty ground orbit, right-drag pan, Shift+Z. Try: turn the view.
3. Draw a building — Rectangle (R), two clicks; Line, Polygon, Circle. Button: Pick Rectangle. Try: draw one. Ring: the
   Rectangle button.
4. Or start from a scan or model — the Workflow card: Open a scan, Import 3D model, DXF, or drop a file. Ring: the
   Workflow card's "Open a scan" button.
5. Push/Pull and the main tools — P, drag a roof up / a wall out, type a size + Enter; Select, Move, Rotate, Eraser;
   Ctrl+Z. Button: Pick Push/Pull. Try: change a building. Ring: Push/Pull.
6. Materials, stickers and ready designs — Paint (B), Materials, stickers (D), Designs, 3D Warehouse. Button: Open
   Materials. Ring: the Materials button on the right.
7. Put it on the map — Location on Earth; street map / satellite under it; the sun follows. Button: Choose the place….
   Try: set a location. Ring: ☰.
8. Save your work — Ctrl+S, the types (PTSM keeps everything; GDB/SLPK ArcGIS; KMZ Google Earth; OBJ/DAE; SKP);
   Export for more. Button: Save as…. Ring: ☰.
9. You're ready! — Help › Quick guide lists every key; Help › Welcome tour shows this again; the palette button changes
   the theme. Finish. Ring: the theme button.

## Builder's calls (mine)

- Module `ui/welcome_tour.py` (judge, steps, `CoachCard`, `Ring`, `WelcomeTour` controller); gui.py gets three small
  edits (judge + pop-up in `main()`, the Help menu entry, `resizeEvent` relayout). No mixin (the MainWindow class line
  is edited by many sessions).
- The card is a child of the 3D view's parent, like Khubaib's bubble: placed in the top-right of `free_view_rect()`,
  can be dragged, clamped inside the window; on narrow views it may cover a side card but never the view's middle.
- The ring is a small click-through widget around the target only (never a full-window overlay over the GL view).
- Colours from the theme palette (light, dark, high contrast, own and festive themes); Khubaib in the card wears the
  theme's outfit.
- "Try it" checks poll every 0.4 s while the card is up (camera moved, buildings count, project changed, location set).
- Started with a file (double-clicked .ptsm): still the first start, the tour still shows (it does not cover the work).
- Tests: `tests/test_welcome_tour.py` (judge, steps, card and ring on a light stand-in window, start in a subprocess for
  new vs existing); self-test check on the real window; pictures at 1366×768, 150 % and 200 %, light, dark, festive.
