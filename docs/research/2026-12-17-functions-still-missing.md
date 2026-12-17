# What SketchUp, SketchCraft and IngeTrazo have that SketchMapper does not (17 December 2026)

Checked against `main` at `050b756`, by searching the code for each function. It replaces the "missing" lists of
`2026-12-16-sketchup-feature-compare.md`. IngeTrazo is GPL: only what it does is listed, its code is never read or copied.

## Closed by the 18 pull requests merged on 16 and 17 December
Paint one face, eraser that joins split faces, guides on walls, axes and Align View, Intersect Faces, Reverse and Orient
Faces, scenes that remember everything, several named section planes with a filled cut, text with an arrow, hide the
rest of the model, drag in the Outliner, turn round any axis, Scale -1, feet and inches, storeys, lights, shiny and
rough materials, walkthrough video, own texture folder.

## Batch 1 (done 17 December)
| Group | Functions |
|---|---|
| Files | IFC, FBX, a web page of the model, section cut as SVG / DXF, SVG import |
| Editing | Cut, Paste in Place, repeat last command, swap a component, select connected, ellipse, smooth curve, round or cut one corner, divide an edge |
| Measuring | report with prices to CSV, volume, radius / diameter / angle dimensions, cut list and cutting plan, 3D-print check |
| Looks and control | soft corner shading, logo on the view, saved styles, colour by tag, sun study, own shortcut keys, command scripts |

## Batch 2 (done 17 December)
| Group | Functions |
|---|---|
| Drawing sheets | 3D or scene view on a sheet, company logo and pictures, tables (areas, doors and windows), ready sets, more scales |
| Scans | several scans shown and hidden one by one, snapping on scan points, a box round part of the scan, model checked against the scan, thin slices |
| Drawing | lines and faces that stand alone in space, lines going up, terrain from survey points, cut and fill volumes |
| Looks | see-through glass, shadows that fall on walls, matching the view to a photo, sky pictures that light the model |

## Batch 3 (done 17 December)
Named materials, RAL colours, IFC / FBX / 3DS / USD import, USDZ export, a picture over many faces, painting on a surface,
components with options and formulas, rings, loft, smooth and simplify, soft edges per model.

## Batch 4 (second comparison, 17 December: done 17 December)
| Group | Functions |
|---|---|
| A. Tools that act as SketchUp's | Click, move, click for Move, Rotate and Push/Pull; Rotate round a clicked centre; an edge or corner moved sideways; the Eraser no longer takes a whole building by a near miss; Ctrl copy stays on; Lasso direction; Line straight up; arrow keys that choose the drawing plane; true 2 Point Arc; Offset outwards and of open lines; Flip with three planes; paste that hangs on the mouse |
| B. Faces and edges | Select faces and edges (double and triple click) and delete, move, copy or paint several; Push/Pull, Line and Offset on imported models and free faces; Follow Me that carves or runs along selected lines; bend, taper, twist; lines draped on terrain; group from a section cut; doors that fit their opening |
| C. Files | SKP import with groups, components, tags and scenes; SKP export with components and tags; DXF import of open lines, blocks, layers, text and 3D faces; 3D DXF with faces; walls from a DXF plan; export only the selection; earlier versions to restore; a file that stays current for other programs |
| D. Sheets | Dimensions by hand, section marks, detail callouts, coordinate grid, duplicate / rename / reorder sheets, turn, align and lock views, lines on a sheet, hatch per material, .pat files |
| E. Panels | Soften only the selection, more in Entity Info, dimension style, tags on groups and components, component axes changed later, purge and replace materials, live quantities, copies that stay editable |

## Batch 5 (done 17 December)
Section Box, Split with Plane, Split at the Section Plane, Split into Pieces, Edit 3D Text, North, Oblique Projection,
templates, New window, Save the selection as a design, Show only this tag, IngeTrazo's tools first in a short menu and
tool bar, tool icons redrawn. Merge Groups was there already.

## Not planned
- AI pictures and AI textures (the owner asked for no AI), V-Ray, phone AR / VR, Trimble cloud services, Ruby extensions.
- DWG is read and written through DXF; a direct DWG file needs a paid library.
- SpaceMouse support needs the device to test with.
