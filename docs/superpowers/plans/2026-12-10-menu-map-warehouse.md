# ☰ menu: File, Map and 3D Warehouse sections — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The ☰ menu gets Map and 3D Warehouse sections next to File, and File keeps only file commands.

**Architecture:** Two new submenus of `MainWindow.main_menu`, made in `gui._build_menu` straight after File; the ☰
panel (`menupanel.read_menu`) turns every submenu into a section, so it needs only two icons. `_init_warehouse` puts
its actions in the new 3D Warehouse menu instead of File and View.

**Tech Stack:** PySide6, pytest (offscreen, POSTTERRA_HOME per test).

**Spec:** docs/superpowers/specs/2026-12-10-menu-map-warehouse-design.md

## Global Constraints

- Menu titles: `&Map` and `3D Wa&rehouse` (shown as "Map" and "3D Warehouse"); order File, Map, 3D Warehouse, Edit…
- Command texts, actions and shortcuts unchanged.
- Section icons: `"map": "map"`, `"3d warehouse": "building-warehouse"` in `menupanel.SECTION_ICONS`.

## Review Focus

- Ctrl+E / Ctrl+Alt+E / Ctrl+I still run from anywhere: the File actions keep their shortcuts (test: File still holds
  "Export…", "Export 3D model…", "Import 3D model…" with their shortcuts).
- A host built without a "3D Warehouse" menu (older test hosts) must not crash `_init_warehouse`: it then adds nothing.
- The self-test checks that looked in File (SLPK) look in Map.

---

### Task 1: Map and 3D Warehouse menus

**Files:**
- Modify: `postterra_sketchmapper/gui.py` (`_build_menu`), `postterra_sketchmapper/ui/warehousetools.py`
  (`_init_warehouse`), `postterra_sketchmapper/ui/menupanel.py` (`SECTION_ICONS`),
  `postterra_sketchmapper/selftest_more.py` (the SLPK check)
- Test: `tests/test_ui_menu_sections.py` (new, real `MainWindow`), `tests/test_ui_warehouse.py`
  (`test_the_menus_get_3d_warehouse`)

- [ ] **Step 1: Write the failing tests** in `tests/test_ui_menu_sections.py`:
  `test_map_and_3d_warehouse_come_straight_after_file` (menu titles start File, Map, 3D Warehouse, Edit);
  `test_file_keeps_only_file_commands` (none of the Map / 3D Warehouse texts in File, no submenu in File; Export…,
  Export 3D model…, Import 3D model… keep Ctrl+E, Ctrl+Alt+E, Ctrl+I);
  `test_map_holds_the_place_the_map_pictures_and_the_map_files` (Location on Earth…, Find location on the map…
  (LOCATE), `win.map_act`, `win.photo_act`, the three imports, an "Export for maps" submenu with the MAP_FORMATS texts);
  `test_3d_warehouse_holds_the_warehouse_commands` (`win.warehouse_act`, "SketchUp 3D Warehouse…",
  `win.save_warehouse_act`, "Add a sample model"; View has no "3D Warehouse…"; the SketchUp item opens the warehouse
  at `SKETCHUP_PAGE`);
  `test_the_menu_panel_shows_map_and_3d_warehouse_with_their_icons` (`read_menu(win.main_menu)`).
  Update `test_the_menus_get_3d_warehouse` to a host with a "3D Wa&rehouse" menu.
- [ ] **Step 2: Run them:** `python -m pytest -p no:anyio -q tests/test_ui_menu_sections.py tests/test_ui_warehouse.py`
  Expected: FAIL (no Map menu).
- [ ] **Step 3: Implement** the two menus in `_build_menu`, `_init_warehouse` filling 3D Warehouse (before "Add a
  sample model"), the icons, and the self-test's SLPK check reading Map.
- [ ] **Step 4: Run** the same tests, then `tests/test_ui_*.py`. Expected: PASS.
- [ ] **Step 5: Check** a fresh window off-screen (☰ panel picture), full suite, commit and push.
