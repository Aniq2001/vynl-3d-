# SketchUp today, and what SketchMapper should build next

16 December 2026. Sources are linked. What SketchMapper has was checked by searching its code today, not by trying every feature.

## The short answer

SketchMapper already covers SketchUp's drawing tools. The gap is in newer things: putting a scan's real colours on walls, shapes that stay editable after they are made, and doors and windows that size themselves.

Build these first:

1. **Scan colours onto walls.** SketchUp only sells this in its scan plans, from about US$499 a year, and it suits our scan work best.
2. **Auto-fit doors and windows.** It builds on the Scale stretch and the designs we already have.
3. **Sun study pages.** The sun and shadows are already there; only the ready-made study is missing.

## What SketchUp costs

Yearly prices per person in US dollars, worked out from the monthly prices on the [official price page](https://sketchup.trimble.com/plans-pricing):

| Plan | Per year | What it gives |
|---|---|---|
| Go | $129 | iPad and web only |
| Pro | $399 | The desktop app and LayOut drawings |
| Pro Scan | $499 | Pro, plus modelling on point clouds (Windows) |
| Pro Advanced Workflows | $599 | Point cloud to 3D, plus Revit files (Windows) |
| Studio | $859 | Pro, point clouds, Revit files, realistic pictures (Windows) |

Other websites still show $819 for Studio, so check the page before quoting it to anyone.

## What is new in SketchUp

**2027 (21 October 2026)**, from the [release notes](https://help.sketchup.com/en/current-release-notes):
- **Procedures:** Copy Along, Follow Me and Solid Tools now stay editable. Change the path or the shape and the result updates.
- **AutoFit:** drop a Live Component (a door, say) on a face and it resizes to fit.
- **Hatch patterns** for cut walls in sections.
- **Tabs:** several models open in one window, and the same layout on Windows and Mac.
- **Files:** USD in and out, better DWG and IFC, and map coordinate systems in Add Location.
- **Scans:** sorting points into classes, clipping boxes that turn and are kept per scene, and more file types.

**2026** ([2026.0](https://help.sketchup.com/en/release-notes/sketchup-desktop-20260), [2026.1](https://help.sketchup.com/en/sketchup-desktop-20261), [2026.2](https://help.sketchup.com/en/sketchup-desktop-20262)):
- Scan colours projected onto walls, and surfaces made from scan points.
- Sharing by link, with comments pinned in the 3D model.
- AI Render (a realistic picture from the view) and AI Assistant (objects from text or a picture), paid with credits.
- Shadow studies for solstices and equinoxes.

## What users say

A few forum threads and two reviews, so treat these as examples, not a survey.

- **Price against progress:** one [April 2026 thread](https://forums.sketchup.com/t/sketchup-and-lack-of-innovation/346405) says the fees are high for how slowly it improves. Others in it defend SketchUp.
- **AI tools:** some in the same thread call them a trinket. One tester asked for a cube and got tens of thousands of faces.
- **LayOut (drawing sheets):** [three users](https://forums.sketchup.com/t/layout-2023-is-better-than-2024-2025-and-2026/344867) prefer the 2023 version. They dislike snapping that grabs scan points and can't easily be turned off, and the missing small text sizes.
- **Scans:** [forum topics](https://forums.sketchup.com/tag/scan-essentials) include slowdowns, scans that moved by themselves and scans that don't show.
- **2027 itself:** [one reviewer](https://focusedsketchup.com/blog/sketchup-2027-whats-new-for-designers/) calls it a light version. They like the hatches and tabs, and expect to use Copy Along most. [Another](https://digitalproduction.com/2026/11/02/sketchup-2027-modeling-for-postproduction/) likes the editable tools and USD.

## SketchUp against SketchMapper

| Feature | SketchUp | SketchMapper now |
|---|---|---|
| Large Tool Set | Yes | Yes; Freehand, Arc and Pie were connected today |
| Scan to buildings in one click | Paid plan, area by area | **Yes, with roofs, ground and trees** |
| Save to ArcGIS (GDB, SLPK) and Skyline | Not in the release notes read | **Yes** |
| Roof tools, Sarawak pieces, floor plan from a picture | Not in the release notes read | **Yes** |
| Drawing sheets to PDF and DXF | Yes (LayOut) | Yes |
| Scan colours on walls | Yes, paid plan | No: each wall gets one colour from the scan; photos can be put on by hand |
| Copy Along and Follow Me that stay editable | Yes, new | No: the result is fixed once made |
| Doors and windows that fit themselves | Yes, new | Partly: they are placed on the wall, then stretched by hand |
| Sun study | Yes | Partly: sun and shadows for any date and time, no ready-made study |
| Hatches by material in sections | Yes, new | Partly: thick parts are hatched, walls are solid |
| E57 scans | Yes | No: LAS, LAZ, BIN, XYZ and PTS |
| IFC and USD files | Yes | No |
| Several models in tabs | Yes, new | No |
| Share by link, comments in 3D | Yes | No; the community sharing setup is still to do |
| AI pictures and AI objects | Yes, with credits | No |
| Fog that fades with distance | Yes | Not yet: only the sky changes (left for Antigravity) |

## What to build, in order

| # | Build | Why | Size |
|---|---|---|---|
| 1 | Scan colours onto walls | Our customers have scans; SketchUp charges extra for it | Large |
| 2 | Auto-fit doors and windows | Saves a step on every opening; the parts exist | Medium |
| 3 | Sun study: solstice and equinox shadows on one sheet | Useful for planning papers; the sun and sheets exist | Small |
| 4 | Copy Along and Follow Me that stay editable | The main new idea in 2027 | Large |
| 5 | Open E57 scans | Many scanners save it | Medium |
| 6 | Hatches by material in sheets | A reviewer's favourite for drawings | Small |
| 7 | Save as IFC | Needed when a client asks for BIM files | Medium |

**Leave for now:**
- **AI pictures and objects:** they cost money per use, and users are lukewarm.
- **Tabs:** a lot of work for a small gain.
- **USD:** mostly for film work.

**Check soon:** open a file saved by SketchUp 2027. Our reader handles 2021 and newer, but we have not tried a file from 2027 itself.

**Keep in mind:** LayOut's users complain most about slowness and snapping they can't switch off. Sheets should stay fast and make snapping easy to turn off.

## What this research did not cover

- The updates 2027.0.1 to 2027.0.3, and SketchUp's rating site pages, which could not be opened.
- The last parts of the long release notes were read as summaries, including the 2027 scan features.
- Nobody here has tried SketchUp 2027 itself.
