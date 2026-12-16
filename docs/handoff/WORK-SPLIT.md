# Who is working on what (Claude and Antigravity share this folder)

Read this first, and write your line here before you edit. One writer per file at a time.
Auto-sync commits every 5 minutes and live update ships each commit to installed copies, so every save must leave the app working.

## 2026-12-16 08:55, taken by Claude
Wiring the new SketchUp tools into the window, then testing them:
- `ui/sketchup_draw_tools.py` (Freehand, Arc, Pie) and `ui/sketchup_pro_panels.py` (Outliner, Fog, Two-Point
  Perspective, Hidden Objects) into `gui.py`, `ui/su_keys.py`, `ui/sketchup_extras.py`
- tests for them

Antigravity: please do not wire these in as well, and leave those five files alone until this says DONE.
