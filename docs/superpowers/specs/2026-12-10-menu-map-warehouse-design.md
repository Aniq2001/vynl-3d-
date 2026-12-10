# ☰ menu: File, Map and 3D Warehouse as separate sections

**Asked (2026-12-10, with a screen recording of the ☰ menu's File page):** "make a separate: map only map, the file only
file, and 3D Warehouse only 3D Warehouse". The File page mixed three kinds of command, so finding one meant scrolling
through all of them.

## What changes

The ☰ panel (ui/menupanel.py) makes its left column from the window's menu (`MainWindow.main_menu`), so two new menus
become two new sections, placed straight after File (they came out of it):

| Section | Commands |
|---|---|
| File | New model, Open project, Save project, Make the model compact · Open a scan, Import 3D model, Import DXF drawing, Import preset file · Export…, Export 3D model, Export preset file · SketchUp files (.skp), Try the demo scan · Save screenshot, Stickers on a photo · Quit |
| Map | Location on Earth…, Find location on the map (LOCATE) · Map under the design (on/off), Put an aerial photo or GeoTIFF map under the design… · Import from maps: Google Earth (KMZ, KML), File Geodatabase (GDB), ArcGIS scene layer package (SLPK) · Export for maps: Google Earth KMZ, File Geodatabase GDB, Scene Layer Package SLPK |
| 3D Warehouse | 3D Warehouse… (ready-made models), SketchUp 3D Warehouse…, Save to My warehouse… (the selection), Add a sample model |

- Section icons: Map `map`, 3D Warehouse `building-warehouse`.
- **The user chose** to put the KMZ, GDB and SLPK imports and exports in Map: they carry a place on Earth and come from
  or go to map programs. File's one Export… window still writes those formats too.
- Each command lives in one section only: View's extra "3D Warehouse…" goes (it is in 3D Warehouse now). The 3D
  Warehouse panel in the panel tray, the Start page buttons and the shortcuts stay as they are.
- Command texts, actions and shortcuts don't change, so search in the ☰ panel and the command line still find them.

## Approaches

1. **New menus in `main_menu` (chosen):** the panel, its search and the shortcuts already follow the menus, so the
   split is a matter of where each action is added.
2. A grouping only inside the ☰ panel (sections re-cut from File by name): leaves the menu and the panel out of
   step, and every new File item would need a rule. Dropped.

## Not in this change

Tools › "Roofs from the map" stays in Tools (it is a modelling tool that uses the map). No new commands.
