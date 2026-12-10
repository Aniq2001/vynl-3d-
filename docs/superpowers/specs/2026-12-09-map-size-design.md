# Map size: choose how much ground the satellite map covers (design)

2026-12-09 · small change

## Why

Before modelling, the satellite map under the design is only an 80 m × 80 m patch: it covers the design's box
plus 40 m (or 30 % of its size), and an empty design has no box. The user wants to set the map's size first,
for example 2.5 km across, so the whole site and its surroundings are there to model from.

## What the user picked

"Resize the map" means how much ground the map covers. The real-world scale stays as it is: the map is placed by
latitude and longitude and is never stretched.

## Approaches

- **A. A Map size box in the "Where is the design?" window, saved with the design.** Picked (the user chose it from
  a sketch). The map's size is set at the same step as its place, before modelling.
- B. A Show > Map size… menu item. It can be changed at any time, but it is split from choosing the place, the step
  where the user asked for it.
- C. One size for the whole app. Simpler, but every small design would then get a 2.5 km map: a slow first load and
  a blurrier map close up.

## Design

- **The box.** "Map size" goes under Ground in the window's form: a number box in km, 0 to 10, in steps of 0.5,
  one decimal. At 0 it reads "Round the design" (as now). It stays usable in coordinate-system (EPSG) mode.
- **What it covers.** A square that wide, centred on the design's middle (the clicked spot when nothing is
  modelled yet). If the model grows past the square, the map still grows, as it does now; it is never smaller
  than today's "round the design" area. In code: `osm.map_area(design_xy, size)`. (On 2026-12-10 it was
  briefly centred on the drawing's 0,0 instead; that was undone because files whose numbers start at their
  corner got a much bigger, blurrier map, and dragging a corner jumped.)
- **On the small map.** While a size is set, a dashed square shows the ground the map will cover. It is drawn
  through the same placing and turning as the design. When the size changes, the view zooms out so the square fits.
- **Saved with the design.** `Project.map_size` (metres, 0 = round the design) is written to project.json as
  `"map_size"` and is not an undo step, like the Location. It goes back to 0 for a new scene or a newly opened file.
- **The map follows.** The map key in `ui/maplayer.py` includes the size, so OK in the window fetches the new map at
  once.
- **Sharpness.** `osm.MAX_TILES` goes up from 64 to 144. At 2.5 km near the equator (Kuching) the map is zoom 17,
  about 1.2 m a pixel and about 100 tiles (first load takes a while, then the tiles are cached). Larger sizes get
  less sharp (5 km is about 2.4 m a pixel). While a big map loads, the status bar says so until it is in.

## Not in this change

- The "Roofs from the map" ground plate (`mapphoto.GROUND_MARGIN`, 25 m) keeps its own size.
- Navigation's smallest zoom step scales with everything shown, so a 2.5 km map makes close-up zoom steps a little
  coarser (never under 0.2 m). Left as it is.

## Files

`osm.py` and `ui/maplayer.py` (the user's), `project.py` (save, load, reset), and in Anthony's files small additions:
`ui/maptools.py` (the box) and `ui/mappicker.py` (the dashed square).

## Addendum (2026-12-10): drag the square to resize

The user asked to set the size by hand on the map, as well as by typing it (approved from a sketch).

- **The square always shows** the ground the map will cover, including at "Round the design" (then it is the
  small area round the design), so there is always something to drag. (The user picked this over showing it only
  once a size is set.)
- **Four corner handles.** Small white squares with the orange edge. Hovering one shows a diagonal resize cursor
  and "Drag to change the Map size".
- **Dragging a corner** resizes the square about its middle: it stays centred on the design. The size is twice
  the farther of the mouse's two distances from the middle, measured along the square's own sides, so a turned
  design and a scan placed by its coordinate system work too. The size is converted to metres at the map's zoom,
  rounded to 0.1 km and kept between 0.1 and 10 km. The Map size box follows as you drag, and the view does not
  move while dragging.
- The turn handle and the design itself still come first when they are under the mouse.

## Review leftovers fixed (2026-12-10)

- Where the map is: the 3D map stays put while you model inside it, so the design's middle can move away from the
  map's. While the Map size box is unchanged, the Location window's square shows the map that is really there
  (`MapLayer.map_area_shown`); changing the size shows the new square round the design.
- A design turned on the map keeps its sharpness: only the tiles under the turned area (and 32 pixels past it, so
  no grey rim shows from far away) are counted and fetched (`osm.tiles_under`, `pick_zoom_for`). The area's outline
  follows its real edges (16 points a side), which bend on the map when it is huge. The picture's box is at most
  twice the tile limit, so a thin turned strip doesn't need too much memory. For example, 2.5 km at 45° gets zoom
  17 again, not 16.
- A map still on its way stops at its next tile when its size or place changes, when the map is turned off or
  when the Location is removed. If it fails while a newer one is wanted, the newer one still starts.
- Resizing the window after a size change keeps the view on the square.
- A Map size over 10 km in a hand-edited file opens as 10 km (`project.MAX_MAP_SIZE`).
- A design box that isn't a number (a broken model) draws no square instead of breaking the window's map.
- Closing the app while a big map is on its way no longer waits for it: Qt waits for background work before
  the app is gone (a 10 km map on a slow network kept it running 49 s after the window closed), so the map
  stops at its next tile when the app is about to quit (QCoreApplication.aboutToQuit). Now about 0.5 s.
