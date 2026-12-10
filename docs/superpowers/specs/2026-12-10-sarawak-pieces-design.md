# Sarawak pieces: ready-made models of the hardest parts of Sarawak buildings

Date: 2026-12-10. Status: design, waiting for the owner's OK.

## Why

The user: "i want a pieces of model that hard to find or hard to do manually or take an hour to do ... IN ALL SARAWAK
BUILDING", and earlier "so the user just can choose what cross or flower model window how its looks cus i dont want
the user do it manually but they can edit the model". Asked which kinds of Sarawak building to start with, the
answer was "EVERY BUILDING".

So: people modelling Sarawak buildings (longhouses, Malay houses and mosques, Chinese temples and shophouses,
colonial buildings, churches) pick the hard parts from a gallery by how they look, set their sizes with sliders, and
place them. They never model a curved temple roof, an onion dome, a carved roof board or a rose window by hand. Once
placed, a piece can be exploded (Ctrl+Shift+G) into ordinary shapes and edited by hand.

## Goals

* A new **Sarawak** kind in the Designs panel (3D Warehouse › Designs), the last kind in the list, after Church.
* About 30 new pieces covering all five building traditions (the catalogue below), each with:
  * a tile picture in the panel, drawn from its own code like every other design;
  * sliders for its main sizes (numeric `Param`s, metres unless said), sensible defaults and ranges;
  * named parts by material ("Onion dome copper", "Onion dome finial"), so the Paint Bucket paints each on its own;
  * closed meshes facing outwards (the rule every design keeps), so explode, export and the solid tools work.
* More looks to choose from for crosses and flower (rose) windows: these go into the existing **Church** kind (and
  so also show in search for "cross" / "window").
* Wall pieces (moon gate, lattice window, louvre shutters, fretwork panel, flower windows) push their own opening
  into the wall, like the Gothic windows.

## Non-goals

* Whole named landmarks copied exactly (the DUN building, the Astana, a particular church). The pieces are generic
  forms common to the tradition, sized by sliders; a landmark is built from them.
* Faces, people, animals drawn realistically. Motifs (the hornbill, the Orang Ulu aso curl, Iban patterns) are
  stylised outlines given depth, as craftsmen cut them in timber.
* New placing tools. Pieces use the existing places: `ground` (a model), `wall` (pushed into a wall), `facade` (hung
  on a wall face).
* Textures from the internet. Colours only (with the existing stained-glass texture where a window has glass).

## Anti-goals (a failure even if it works)

* An open or inside-out mesh (explode, export or Push/Pull breaks on it).
* A piece that freezes the panel: every tile draws in under about 1 s, and no piece is over about 40,000 triangles
  at its defaults.
* Half-finished code reaching GitHub `main` (auto-sync pushes the main checkout every 5 minutes): the work happens
  outside the main checkout and is pushed only when tested.
* Breaking the import order rule (test_design_import_order.py): the library is the same whichever design module is
  imported first.

## The catalogue (Sarawak kind unless marked Church)

Each line: key, name, place, what it is, its sliders.

**Longhouses (Iban, Orang Ulu, Bidayuh)**
1. `longhouse_section` Longhouse section, ground: a run of family rooms (bilik) on round stilts with a covered
   gallery (ruai), an open drying deck (tanju) and a steep palm-thatch (atap) roof. Length, rooms, depth, stilt
   height, roof pitch.
2. `ladder_notched` Notched log ladder, ground: one log with steps cut into it and a carved head. Height, log width.
3. `roof_atap` Atap thatch roof, ground: steep gable with thick layered thatch edges and a ridge cap. Length, width,
   pitch, eaves overhang.
4. `baruk` Bidayuh round head house, ground: a round house on stilts, a tall cone roof with a ridge finial, a
   walkway and ladder. Diameter, stilt height, roof height.
5. `kelirieng` Kelirieng carved pole, ground: a tall pole with carved bands of figures (stylised) and a stone slab
   on top. Height, pole width, slab width.
6. `panel_aso` Orang Ulu painted panel, facade: a board with raised aso (dog-dragon) curls, in black, white, yellow
   and red. Width, height.
7. `kenyalang` Hornbill (kenyalang) carving, ground: a stylised hornbill on a carved post. Height, wingspan.

**Malay houses and mosques**
8. `fascia_carved` Carved roof-edge board, facade: a long board with cut-out drops (lebah bergantung) along its
   lower edge. Length, board height, drop count per metre.
9. `panel_kerawang` Fretwork air panel, wall: a pierced timber panel with a flower-and-leaf pattern, open behind.
   Width, height.
10. `house_malay` Sarawak Malay house, ground: a timber house on stilts with a front verandah (serambi), steep
    roof with carved gable boards, louvre windows and front steps. Width, depth, stilt height, roof pitch.
11. `dome_onion` Onion dome, ground: a drum, an onion dome and a crescent finial (sits on a roof or a minaret
    top). Diameter, dome height, drum height.
12. `minaret` Minaret, ground: an eight-sided shaft with one to three balconies (galleries) on brackets and an
    onion dome top. Height, width, balconies.
13. `roof_tiered` Tiered mosque roof, ground: three stacked pyramid roofs with gaps between (the old Malay mosque
    form). Width, tiers, height.
14. `finial_crescent` Crescent and star finial, ground. Height.

**Chinese temples and shophouses**
15. `roof_temple` Chinese temple roof, ground: a curved roof with upswept swallowtail ridge ends, a decorated
    ridge with a pearl, and curved eaves. Length, width, height, curve.
16. `gate_temple` Temple gateway (paifang), ground: two or four pillars with stacked curved roofs over the
    beams. Width, height, bays.
17. `moon_gate` Moon gate, wall: a round opening in a wall with a moulded ring. Diameter, push in.
18. `window_lattice` Lattice window, wall: a window with a geometric timber lattice. Width, height, push in.
19. `shophouse_front` Shophouse front, ground: one bay of a Kuching shophouse front: a five-foot-way arch on
    pilasters below, timber shuttered windows and a decorated parapet above. Width, floor height, floors.

**Colonial (Fort Margherita, the Old Court House, the Round Tower)**
20. `battlement` Battlement parapet, facade: a crenellated wall top along a wall. Length, height, tooth width.
21. `clock_tower` Clock tower, ground: a square tower with clock faces on four sides and a pyramid roof with a
    small lantern on top. Width, height.
22. `window_louvre_shutter` Louvre shutter window, wall: a window with two timber louvred shutter leaves opened
    out and a fanlight. Width, height, push in.
23. `bracket_timber` Carved timber bracket, facade: a curved bracket that holds up eaves. Height, reach.
24. `verandah_valance` Verandah with fretwork, ground: a row of timber posts with a cut fretwork valance between
    them under a lean-to roof. Length, depth, height, posts.

**Church (added to the Church kind, so the crosses and windows sit with the existing ones)**
25. `cross_latin` Latin cross, ground: a plain cross with chamfered arms on a stepped base. Height, thickness.
26. `cross_celtic` Celtic cross, ground: a cross with a ring round the crossing. Height, thickness.
27. `cross_maltese` Maltese cross, ground: four flared arms with notched ends. Height, thickness.
28. `cross_motif` Sarawak motif cross, ground: a cross whose arm ends curl like Orang Ulu aso scrolls. Height,
    thickness.
29. `window_flower_six` Six-petal flower window, wall: a round window with six petal lights round a centre.
    Width, height, push in.
30. `window_flower_twelve` Twelve-petal rose window, wall: a round window with twelve petal lights and an outer
    ring of small circles. Width, height, push in.
31. `window_star` Star rose window, wall: a round window with an eight-pointed star of lights. Width, height, push
    in.

## Approach

Options considered:

1. **All in code, like the existing Church and Gothic pieces (picked).** Each piece is built from outlines given
   depth (`front_profile`, `side_profile`, `prism`), turned shapes (`frustum`, a lathe of a profile) and swept
   profiles, gathered by colour into named parts. Gets sliders, tile pictures, painting by part and explode for
   free, and nothing is downloaded.
2. Ready-made model files (OBJ/SKP) in the app folder. They would look more detailed but have no sliders, need
   hours of modelling per piece by hand anyway, and a source for each.
3. A mix: code for the shapes, ornament.py's traced outlines for the motifs. The motifs here are simple enough to
   draw in code, so this adds a second way for no gain.

## How it is organised

* `postterra_sketchmapper/design_sarawak.py`: the Sarawak kind's shared helpers (a lathe for round profiles, a
  curved-roof sweep, colours for belian timber, atap thatch, copper, gold, red lacquer, the motif colours) and the
  registration. It imports the group modules in a fixed order, so the catalogue's order is the order above.
* One module per group, each with its own designs tuple and builders, registered like design_church.py does
  (`ds.DESIGNS`, `BY_KEY`, `BUILDERS`, `ROUND`, opening outlines):
  `design_sarawak_longhouse.py`, `design_sarawak_malay.py`, `design_sarawak_chinese.py`,
  `design_sarawak_colonial.py`, and `design_church_more.py` (the Church additions).
* Import chain: design_church.py's last line imports design_church_more; design_church_more's last line imports
  design_sarawak (which imports its group modules). `"Sarawak"` is added at the end of `designs.CATEGORIES`.
* designs_panel.py's `_DRAWN_BY` gets the new files, so tiles redraw when their code changes.
* New colours get words in `designs.COLOUR_WORDS` (or every part is named with `piece=`), so no part is called
  "part 3".
* Wall pieces with non-rectangular openings are added to `ds.ROUND` (round) or give their own outline in
  `opening_outline` (the lattice and louvre windows are rectangles and need nothing).

## Tests

One test file per module (`tests/test_design_sarawak_<group>.py`, `tests/test_design_church_more.py`), following
tests/test_design_church.py:
* the kind lists exactly its keys, in order; `CATEGORIES[-1] == "Sarawak"` (the existing Church test's
  `CATEGORIES[-1] == "Church"` changes to "Church" being just before it);
* every piece builds at its defaults, at every slider's low and high end: every part closed and facing outwards,
  the overall size matches the sliders (width, height, depth within 2 %), under 40,000 triangles at defaults;
* each part has a real name (no "part N");
* wall pieces: the opening outline's size matches width and height, and placing one into a test building's wall
  cuts the wall;
* every piece places into a fresh Project and explodes into closed parts;
* test_design_import_order.py includes the new modules.
* The panel test shows the Sarawak kind with its tiles.

## Calls made after the builder check (the designer's, not the owner's)

* **The moon gate stands on the floor like a door** (it is a walk-through doorway). `opening_place` and the tile's
  `_wall_around` treat it as a door by key; its opening is a circle cut flat at the bottom (its own outline in
  `opening_outline`). It has Width and Height sliders like every wall piece (default 2.2 × 2.2 m), not one Diameter.
* **The fretwork air panel is a recess like every other wall piece**, not a hole through the wall: "open behind"
  means the fretwork has no backing board, so the back of the recess shows through it. No new wall cutting.
* **On a pitched roof's ridge:** the four new crosses and the crescent finial join `design_church.ON_RIDGE` (they
  go onto the ridge, or the gable's peak, when a pitched roof is clicked). The onion dome does not: domes sit on
  flat roofs and minaret tops, so it lands where you click.

## Left to the builder

The exact proportions of each piece (from the tradition, within the sliders' ranges), triangle counts per curve,
how each motif's outline is drawn, and the tip text for each piece (one plain sentence like the existing tips).
