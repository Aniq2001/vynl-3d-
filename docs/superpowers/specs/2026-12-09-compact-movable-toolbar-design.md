# Compact, movable tool bar and a "Find a tool" box: design

Approved by the user on 12-09. They chose A, smaller icons, and raised no objection to the rest of the design as proposed.

## Why

Three things, in the user's words: "a compact design for icons", "move freely to the top", and "a search box beside
the left panel show/hide for easy user to find any tools". The tool rail is one tall column of 21 buttons, 48 px wide
and about 800 px tall, fixed to the left edge. The only search is hidden inside the ☰ menu (Ctrl+K).

## Goals

1. **Compact icons (the user chose A: smaller icons).** The rail keeps all 21 tools, each one click away, but its
   icons and buttons are smaller and closer together. The right-hand panel rail (tray rail) uses the same `ToolRail`
   class and becomes compact with it.
   - **Icons-only sizes:** small 14 px, normal (the default) 16 px, large 24 px. Before, small was 16 and normal was
     20; large stays 24 so the self-test's Large check holds.
   - **Button box:** the icon + 12 wide and the icon + 10 tall, so normal is 28 × 26 (was 40 × 34).
   - **Grid:** spacing 1 (was 2), margins 3/5 (was 4/6).
   - **Corners:** the rail's glass radius goes from 18 to 12, the buttons' from 10 to 7.
   - **Result:** the rail is about 36 px wide and about 600 px tall.
   - **Tool names under icons** (View › Tool names on the rail) stays as it is today.
2. **A movable tool bar.**
   - **Docking and floating:** the tool rail's holder becomes movable and floatable. The user drags it by a small
     dotted grip to the left, top, right or bottom edge, or drops it anywhere to float as a small palette.
   - **On the top or bottom edge** the buttons lie in one row, or in two rows if the window is too narrow. The group
     lines turn vertical and the Sun sits at the far end.
   - **On the top edge** it has its own row under the top bar, never squeezed beside it.
   - **Right-click** on the rail (outside the buttons) offers Left, Top, Right and Bottom, so moving it needs no drag.
   - **Next start:** the edge is remembered and the bar opens there. A floating bar comes back at the edge it last
     docked on, because Qt has no public way to float a tool bar from code.
   - **Mirror** (Theme studio › Layout) still swaps the sides: a tool bar on the left or right goes to the other side,
     while one on the top or bottom stays put.
3. **A "Find a tool" box** on the top bar, just left of the left-panel show/hide button, labelled "Find a tool…" with
   a search icon.
   - **Results:** typing lists up to 8 matches under the box. Each match shows its icon, its name, where it lives in
     muted text (Tool, Camera, Panel, File, View…) and its shortcut key.
   - **What it searches:** the rail tools, Shapes, Sun, the camera tools, the side-panel buttons and every ☰ menu
     command. Each command appears once.
   - **Matching:** every word typed must appear, in any order. Words in the name rank above words found only in the
     tooltip, so "door" still finds Designs….
   - **Keys:** ↑ and ↓ choose, Enter runs the chosen match (the first by default), a click runs one, and Esc clears
     the box and leaves it. Running a match clears the box and gives the keys back to the 3D view.
   - **Disabled commands** show greyed and cannot be run.
   - **Ctrl+K and Shift+S** now jump into this box. The ☰ panel keeps its own search box.
   - **Present mode** hides the box, like the panel buttons.

## Non-goals and anti-goals

- No grouped or fly-out tool buttons (option B was not chosen): no tool may become two clicks away.
- The box does not change what any tool or command does.
- The top bar's other items keep their places. On a 1366 px wide window the box shrinks to 140 px rather than
  crowding them out.

## Constraints

- PySide6 widgets. `gui.py`, `toolrail.py`, `topbar.py`, `store.py`, `theme.py` and `menupanel.py` are CRLF files:
  keep them CRLF.
- Don't touch `solid.py`, `project.py`, `wallcut.py` or `ui/cuttools.py`.
- GUI checks run only on the hidden desktop; no visible windows.
- The existing self-test and welcome tour must still find the rail buttons. The tour searches for visible buttons,
  so it follows the bar wherever it is.

## Approaches considered

- **Compact:** A, smaller and closer icons with every tool one click away (chosen by the user), versus B, grouped
  tools with fly-outs (about 10 buttons, but most tools two clicks away).
- **Moving:** Qt's own movable `QToolBar` (chosen: it gives drag-to-edge, the drop preview and floating for free)
  versus a hand-made drag-to-edge grip (more code, and floating would also have to be built). Qt only starts a drag
  from the tool bar's handle, so the grip sits just outside the rail's glass: above it on a side, left of it on the
  top or bottom.
- **Search:** our own results popup that keeps the keys in the box (chosen) versus `QCompleter`. `QCompleter` cannot
  match words in any order or rank name matches above tooltip matches.

## Left to the builder

- How the popup is drawn, as long as it follows the theme (glass card, theme colours) and never takes the keyboard
  from the box.
- The exact grip drawing (six dots in the theme's muted colour).
- Where in `store.py` the bar's edge is kept: a `layout/rail_place` key holding left, top, right or bottom.
