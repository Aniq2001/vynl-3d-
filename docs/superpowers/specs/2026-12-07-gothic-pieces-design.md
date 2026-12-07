# Gothic pieces for the Designs panel — design

Date: 2026-12-07. Status: written for approval.

## Why

Building St Peter's Church, Kuching in the app (2026-12-05) showed what the Designs panel can't make yet. The demo had
to use round arches where the church has pointed ones, a plain round window for the rose window, and hand-written
script code for the spires, pinnacles and flying buttresses (`roof_facets`/`Solid.from_roof` called directly, because
the Roof tool stops at 60°). The user asked for these as real pieces in the app, so anyone can build a Gothic church
from the panel with clicks, not code.

Success: the church can be rebuilt from the panel's own pieces, and the rebuilt model looks at least as good as the
script-built v2 (`C:\Users\User\Documents\St Peters Church Kuching (detailed).ptsm`).

## What gets added (8 designs)

| Name in the panel | Key | Kind (tab) | How it goes on |
|---|---|---|---|
| Lancet window | `window_lancet` | Windows | pushed into a wall, centred on the click |
| Twin lancets | `window_twin_lancet` | Windows | pushed into a wall, centred on the click |
| Rose window | `window_rose` | Windows | pushed into a wall, centred on the click |
| Pointed door | `door_pointed` | Doors | pushed into a wall, stands on the floor |
| Pinnacle | `pinnacle` | Pillars | stood on the ground or a flat top |
| Spire | `spire_octagon` | Pillars | stood on a flat top; snaps to the middle of a tower |
| Flying buttress | `flying_buttress` | Pillars | stood on the ground, turned to face the wall |
| Spire roof | `roof_spire` | Roofs | a roof for a tower building, like the other roofs |

The user asked for both spires: **Spire** (a separate model put on a tower top) and **Spire roof** (the tower's own
roof). They are different tools for different cases, and both stay.

Every piece's tip starts with "Gothic", so typing *gothic* in the panel's search finds all 8.

## Goals

- Each piece looks right at its default size and stays a sound, closed shape at every size the panel allows.
- The four wall pieces cut a real recess in the wall, the same as today's windows and doors (one undo step, saved,
  exported, moved with the building).
- Default sizes fit an ordinary wall. The largest sizes are big enough for St Peter's (rose window up to 8 m across,
  lancets up to 8 m tall, spire up to 40 m).
- A window that can't fit on a wall is refused at once with the usual "There's no room…" message, not after a freeze.
- The church gets rebuilt with the new pieces as the showcase, and that rebuild is the acceptance check.

## Non-goals

- No separate "Gothic" tab. The pieces go in the existing tabs (this keeps the door logic in Anthony's code
  untouched: it decides "stands on the floor" by `category == "Doors"` in 8 places).
- No real stained-glass pictures built in. The glass gets a stained-glass texture (see Colours). Pictures can still
  be fitted onto the glass with the Paint Bucket, as the church demo did.
- No separate stone recess per light in Twin lancets: the wall gets one pointed recess, and the stone tracery
  (the central post, the round eye above) sits inside it. Real separate recesses would mean changing
  `opening_outline` to return several outlines, which touches about 10 call sites.
- No broach spire (`spire_broach`), no crockets, no lucarne options in v1.
- No change to the existing 60° limit on the other roofs.
- Nothing called a "Gothic theme" or "design studio", and no change to `ui/appearance.py`, `ui/theme_studio.py` or
  `ui/festive.py` (Anthony's theme work; his wording rule keeps "theme" for colours and "design" for this library).

## Anti-goals (failures even if it "works")

- Placing a big rose window freezes the app while the mouse moves over a wall that is too small.
- Pointed doors float in the middle of the wall like windows.
- A tower with a Spire roof starts reporting the spire's tip as its roof height, so the next roof put on it lands
  at the tip.
- Existing buildings change colour or height after the update for no visible reason.

## Approaches considered

1. **The pieces' code in a new module, `design_gothic.py`, registered into the existing catalogue (chosen).** The
   builders live in their own file; `designs.py` gains only the small hooks that must live there (the pointed arch
   outline, the spire roof's facets, the size check). Anthony edits `designs.py` most days and the repo auto-syncs,
   so keeping our diff in his files small means fewer merge clashes.
2. **Everything inside `designs.py`.** Same result, but it's already ~1,900 lines and every edit there collides with
   Anthony's auto-sync.
3. **A ready "Gothic church" building kit** (one click gives a whole church). Rejected: the user wants pieces to
   build any Gothic building, and a fixed kit can't be shaped.

The user handed over how it's built, so approach 1 is my call.

## How it works

### Where the code goes

- New `postterra_sketchmapper/design_gothic.py`: the 7 model builders, the shared helpers they need
  (a pinnacle builder used by Pinnacle and Flying buttress, an "add every piece of a shape" helper because
  `front_profile` can't take a shape that falls apart into pieces), and the 8 `Design` entries.
- At the bottom of `designs.py`: add the Gothic entries to `DESIGNS` (after the existing ones, so each tab's current
  order and the tests that pin it are unchanged) and to `BY_KEY` and `BUILDERS`. Same pattern
  `design_buildings.py` uses: it imports `designs as ds`.
- Stays in `designs.py` because the wall cutting code calls it: the pointed arch outline (`_pointed_ring` and an
  `ARCH_RATIO` table next to `ARCHED`), the rose window's outline in `opening_outline`, the `roof_spire` branch of
  `roof_facets`, and the size check before the slide search.

### The pointed arch

One helper draws a pointed arch for a given width, height and sharpness *k* (the arc radius as a share of the width):
two arcs from centres on the springing line, meeting once at the apex, 12 points per arc. If the asked height is
too low for the arch, it blunts the arch (lowers *k*) rather than poke above the height; if even a blunt pointed arch
is too tall (a lancet 2.0 wide and 0.8 high, twin lancets 4.0 × 1.6), it keeps the asked height and flattens the
pointed top further (my call: the asked size wins over the arch's shape).

- Lancet window: *k* = 1.5 (tall and sharp).
- Twin lancets and Pointed door: *k* = 1.0 (the classic equilateral arch).

The sharpness is fixed per piece, not a setting.

### The pieces

All sizes are in metres. "Push in" is the recess depth, as on today's windows.

**Lancet window.** A tall narrow pointed window: stone frame, glass, two thin lead bars across it, stone sill.
Width 0.7 (0.3–2.0), height 2.8 (0.8–8.0), push in 0.25 (0.05–0.6).

**Twin lancets.** One pointed arch holding two smaller pointed lights side by side and a round eye (oculus) above
them, cut from one stone plate (plate tracery). Width 1.4 (0.9–4.0), height 2.9 (1.6–9.0), push in 0.25 (0.05–0.6).
The eye is left out when it would be smaller than 0.12 m across its glass.

**Rose window.** A round window with stone tracery: a ring of small round roundels near the rim and pointed lights
fanning out from a central hub, with glass behind. Width 2.4 (1.0–8.0), height 2.4 (1.0–8.0) (unequal sizes give an
oval), push in 0.3 (0.05–0.8), lights 12 (6–24, whole numbers). The builder lowers the number of lights when they'd
be too thin to read (each light at least 0.3 m wide at its head). The wall's recess is a 48-sided circle.

**Pointed door.** A pointed-arch door standing on the floor: plank door with joints and straps, stone frame, and
*orders*: stone rings stepped back into the doorway, like a church portal. Width 1.2 (0.8–3.0), height 2.8
(2.0–5.0), push in 0.3 (0.05–0.8), orders 1 (0–3). Its kind must be Doors and its key must start with `door_` (the
door logic and an existing test rely on both).

**Pinnacle.** A slender stone pinnacle: plinth, square shaft, four little gables, a steep pointed cap, and a round
finial. Width 0.6 (0.3–1.5), height 4.0 (1.0–10.0). Its origin is the middle of its base.

**Spire.** An eight-sided stone or lead spire with a base course, four small gabled dormers (lucarnes) and a cross on
top. Across 3.0 (1.0–10.0), height 12.0 (3.0–40.0, steps of 0.5). When the click lands on a building's flat top, the
spire snaps to the middle of that building's footprint (the tower's centre); elsewhere it goes where you click. It's a
separate model: moving the tower doesn't move it (select both), the same as any model on a building today.

**Spire roof.** A roof for a tower building: a tall pointed spire rising from the tower top.

- Spire height 10 (2–40, steps of 0.5), sides 8 (4–12, whole numbers).
- The spire's base is a regular polygon with that many sides, centred on the footprint and lined up with its longest
  edge, as big as the footprint's nearest edge allows (any corner that would poke past an edge is trimmed to it). On a square tower with 8 sides, that's an octagonal spire whose four corners stay as flat
  ledges at the eaves (where pinnacles go). On an eight-sided tower it fills the top.
- Each face runs from its base edge to the one apex, so the faces always meet cleanly. (The map found the existing
  envelope method leaves gaps at some pitches; this method was tested closed on 25 of 25 shapes.)
- It needs a footprint with no inward corners. On one with inward corners it's refused: "A spire roof needs a
  building with no inward corners."
- The Roof tool's hint shows the height ("Click a building to give it a Spire roof (10 m)"), since this roof has no
  pitch.
- The panel's picture of it is drawn on a square footprint, like the saw-tooth roof's.

**Flying buttress.** A pier with a pinnacle on top, and a sloping arched arm (coping on top, a curved underside)
reaching from the pier to the wall. Reach 3.5 (2.0–6.0), height at the wall 12.5 (4.0–25.0, steps of 0.5), arm width
0.5 (0.3–1.0), pier width 0.9 (0.6–1.4). Its origin is the middle of the pier's outer face; the arm points the way
the model faces, and the user turns it to the wall (the same way stairs are aimed).

Each setting is limited on its own, so some mixes of reach and height would make the arm paper-thin (the map measured
0.04 m). The builder fixes that itself: the arm is never thinner than 0.35 m or an eighth of the reach, whichever is
more, at any allowed setting.

### Colours and textures

- All stone parts use the existing stone colour, which already gets the stone texture.
- New colour **lead** (92, 98, 108) for the Spire's cone and the window bars: textured as metal.
- **Stained glass** (my call, after the builder check): each Gothic window keeps **one** glass part, named "glass",
  in a new colour **stained glass**, deep blue (40, 70, 150), with a new texture kind that draws small pieces of ruby,
  blue, gold and green glass between dark lead lines. Mostly blue, so the texture's average stays close to the part's
  colour (the texture test allows a drift of 25). Without textures the glass is the plain deep blue. One part, not
  one part per tint, so a single picture can still be fitted over the whole window with the Paint Bucket (how the
  church demo put its stained-glass pictures on), and the part list stays short.
- Each new colour gets a name in the colour words list and a texture role in `design_materials.py` (lead → metal,
  stained glass → the new stained-glass kind), so the Paint Bucket and part list show names rather than numbers.

### Two fixes the pieces need

**1. "Too big for this wall" answers at once.** Today, when a window can't fit, the slide search tries every 5 cm
along and up the wall before giving up. A 6 m rose on a 5 m-high wall takes 3.56 s per try, and the wall ghost tries
on every mouse move, so the app freezes. Before the search, check whether the window is bigger than the wall face
(plus the 0.1 m margin each side) and refuse straight away. Also cap the search's work so no single try can take
more than a moment, whatever the wall. The refusal message stays the same.

**2. Steep roof faces count as roof.** Today any face steeper than about 72° is treated as a wall: it gets the wall
colour, and the building's roof height is taken from the faces above it. For a spire that means the tower's roof
height jumps to the spire's tip, and the spire is drawn in wall stone.

New rule, in one shared place in `solid.py`, used everywhere the old "> 0.3" check decides wall versus roof:

- a face is **roof** when it faces up more than today's limit (unchanged), **or** when it leans back even slightly
  (its normal's up part is above 0.02, about 89°), doesn't reach down to the building's lowest level, **and** is
  open to the sky (nothing of the building hangs over it).

So a spire, a steep pinnacle cap or a mansard's steep lower slope counts as roof; ordinary walls, walls that lean in
from the ground (battered walls), and the curved lower sides of round and rose window recesses (they have the wall
over them) stay walls. Without the "open to the sky" part, a rose window's recess would pull the building's roof
height down to the window's middle (found by the builder check). `Solid.heights` already has an "is something
hanging over this face" test for window sills; the rule reuses it.

The places that use the rule: the building's heights (`Solid.heights`), the building colours (`outlines.py`), the
panel's roof pictures (`ui/designs_panel.py`), the ready buildings' roof colouring (`design_buildings.py`), the
export's roof faces (`export.py`), "Doors and windows go on walls" (`designs.py`), the wall split by a line
(`solid.py`), and the **Paint Bucket's roof-or-walls choice** (today "up part > 0.5" in `gui.py`, `ui/components.py`
and `ui/sketchup_extras.py`; check `ui/mappaint.py` too). My call, after the builder check: with the old 0.5 split,
clicking a spire with the Paint Bucket would repaint the tower's walls and leave the spire alone; following the
shared rule, clicking the spire paints the roof, the spire included. This also fixes the same mismatch on faces
between 60° and 72° (a steep mansard) today. It's a one-line change at each site in Anthony's UI files.

The satellite photo laid on roofs (`mapphoto.apply_map_photo`) is projected from above on every face that counts as
roof, spire faces included. Today faces steeper than 60° get the wall-style mapping, which would smear the photo into
a garbled strip on a spire. The slate and stone textures keep their wall-style mapping on steep faces, since that
gives level courses on a spire.

Known side effect, accepted: a wall that leans back, starts above the ground and is open to the sky (for example a
tapered top storey standing on a lower block) now takes the roof colour. Nothing in the app makes such walls by
itself; only hand-made face edits can. Every existing test that checks a roof height must still pass unchanged.

## Testing

Test first, as usual. The existing catalogue-wide tests pick up all 8 new entries and check each one: closed and
facing outwards at the default, the smallest and the largest sizes; textured; unique part names; pushed into a wall
cleanly (wall pieces); a recognisable picture in the panel (coverage above 0.08). One existing test needs one new
line: `test_roofs_keep_the_walls_and_their_openings` lists each roof's expected top, so it gains
`"roof_spire": 9 + v["height"]`.

New tests:

- the pointed arch outline: symmetric, one apex, the asked width and height; blunted rather than too tall;
- the Pointed door stands on the floor (bottom at 0.02 m) when clicked high up the wall;
- a rose window too big for its wall is refused in well under a tenth of a second, with the usual message;
- a Spire roof on a 6 × 6 m tower 20 m high: closed, roof height stays 20, top is 20 + the spire height, the spire's
  faces get the roof colour; on an L-shaped building it's refused with the message above;
- the steep-face rule: a battered wall touching the ground stays wall; a rose window pushed into a wall leaves the
  building's roof height where it was; the existing roof-height tests pass unchanged;
- the Paint Bucket: clicking a spire face fills the roof, not the walls;
- the roof photo on a Spire roof is mapped from above (its picture coordinates follow x and y, not height);
- the stained glass: one "glass" part per Gothic window, its texture's average within 25 of the deep blue;
- the Spire snaps to the middle of a tower's top when clicked off-centre on it;
- the Flying buttress arm is at least max(0.35, reach / 8) thick across a grid of all four settings' extremes;
- searching "gothic" finds exactly the 8 pieces;
- the self-test still passes, and the README's design count goes from 84 to 92.

## Showcase

Rebuild St Peter's Church with the new pieces (a v3 next to the v2 files in Documents): pointed doors and lancets
where v2 had round arches, a real rose window on the west front and transept ends, Spire roofs on the two towers,
pinnacles on the tower corners, and flying buttresses along the nave. Like v2, the main windows get stained-glass
pictures fitted onto their glass (now found by the part name "glass", since the colour is no longer the plain glass
colour); the rest show the new stained-glass texture. Render the same four views as v2 to compare.

## Left to the builder

- The exact proportions inside each piece (frame and bar thickness, how the tracery is spaced) within the sizes above,
  as long as the tests pass and the default looks right in the panel picture.
- How the size check and the search cap are written, as long as a too-big window is refused fast and a window that
  does fit still finds its nearest place.
- How the steep-face rule is shared (a function or constant in `solid.py`).
- How the Spire's snap finds the tower (the clicked building's footprint centre is the expected answer).
