"""The design library: ready architectural designs, like SketchUp's architecture extensions.

Eleven kinds, each with designs whose sizes can be set before placing:

* **Buildings**: ready, editable buildings (houses, a bungalow, a villa, terrace houses, a shophouse, an apartment
  block, an office tower, a warehouse, a factory, a kiosk) put down with one click: real buildings with their roof,
  doors and windows pushed into the walls, wall design and balconies, all in one undo step (design_buildings.py).
* **Stairs** (straight, L-shaped, U-shaped, spiral, entrance steps, a ramp), **Escalators** (and a travelator) and
  **Lifts**: models placed on the ground or a floor.
* **Pillars**: round, square, octagonal, classical, a colonnade and an arcade.
* **Doors** and **Windows**: clicked on a wall, the opening is drawn on the wall and **pushed in** (a recess, as
  Push/Pull would), and the door or window frame is put in it, all in one undo step.
* **Balconies**: balconies, canopies, awnings, sun shades and an air-conditioner unit hung on the clicked wall.
* **Roofs**: gable, hip, shed, pyramid, mansard, gambrel, butterfly, saw-tooth, or a flat roof with a parapet, on
  the clicked building: its top is rebuilt as real faces (Solid.from_roof), so its walls stay and so do its colours,
  textures, doors and windows.
* **Walls**: wall designs (stone, brick, timber, metal, tiles, louvres, plaster, concrete, glass curtain wall,
  marble, bamboo, zinc, green wall) tiled over the clicked building's walls.
* **Outdoor**: trees, a palm, shrubs, fences, a boundary wall, a gate, a street lamp, a bench, a planter, a pergola,
  a car and a water tank.

Models go into the design as copies of a component named after the design (placements with the same sizes share
one component), so they can be selected, moved, turned, copied, deleted, saved and exported like any other. Every
mesh here is closed and faces outwards. Sizes are metres; a model's own axes have x across, y away from you (into
the wall, for doors, windows and balconies) and z up, with the origin at its front-bottom middle (its base middle
for pillars and trees; for a balcony, where its floor meets the wall)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

CATEGORIES = ("Buildings", "Stairs", "Escalators", "Lifts", "Pillars", "Doors", "Windows", "Balconies", "Roofs",
              "Walls", "Outdoor", "Church")  # design_sarawak.py adds its kinds after these
ALSO: dict = {}  # kind -> keys of designs of other kinds it shows too, after its own (Church: the Gothic pieces)
PLACES = ("ground", "wall", "facade", "roof", "material", "site")
SOURCE = "design:"  # ModelObject.source of a placed design: "design:<key>"
KIND = "Design"  # ComponentDef.attributes["type"]
MARGIN = 0.1  # metres of wall kept round a door or window
SLIDE_BUDGET = 6000  # the most places one slide search tries (about 1.9 m round the click; a door or window
#                      that fits nowhere near gives up)
THRESHOLD = 0.02  # metres a door stands above the bottom of its wall

CONCRETE, STEEL, DARK, RAIL = (200, 199, 194), (176, 180, 186), (62, 64, 70), (40, 40, 44)
WOOD, WOOD_DARK, WHITE_FRAME, ALU = (150, 98, 58), (118, 74, 42), (238, 238, 232), (92, 96, 102)
GLASS, STONE, BRASS = (118, 160, 186), (226, 220, 204), (196, 160, 70)
LEAD, STAINED_GLASS = (92, 98, 108), (40, 70, 150)  # a spire's lead, Gothic windows' bars and glass
PLASTER, SOIL, LIGHT = (236, 226, 200), (92, 70, 50), (250, 236, 170)
LEAF, LEAF_LIGHT, LEAF_DARK = (86, 130, 62), (112, 156, 74), (62, 100, 50)
ARCHED = ("window_arched", "door_arched")  # openings with a round top
ROUND = {"window_round", "window_rose"}  # round (or oval) openings; design_church.py adds its round windows
OUTLINES: dict = {}  # key -> fn(width, height) -> (N, 2): a wall piece's own opening outline (design_sarawak.py)
DOORLIKE: set = set()  # wall pieces of other kinds that stand on the floor like a door (a moon gate)
ARCH_RATIO = {"window_lancet": 1.5, "window_twin_lancet": 1.0, "door_pointed": 1.0}  # pointed tops: arc radius / width


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    default: float
    lo: float
    hi: float
    step: float = 0.1
    unit: str = "m"
    decimals: int = 2
    extra: bool = False  # set with the others, but left out of short size captions (a stair's rail size)


@dataclass(frozen=True)
class Design:
    key: str
    category: str
    name: str
    place: str  # "ground" (a model), "wall" (pushed into a wall), "facade" (hung on a wall), "roof" (a building's
    #             top), "material" (its walls), "site" (a whole ready building, design_buildings.py)
    tip: str
    params: tuple = field(default_factory=tuple)

    def values(self, given=None) -> dict:
        """The design's sizes: *given* ones (clamped to their range), defaults for the rest; sizes that hang
        together (a stair's climb, steps and riser; its overall width) made consistent (design_sizes.settle)."""
        out = {}
        for p in self.params:
            v = float((given or {}).get(p.key, p.default))
            out[p.key] = min(p.hi, max(p.lo, v))
        if self.key in LINKED:
            from .design_sizes import settle

            out = settle(self, out, None, given=[k for k in (given or {}) if k in out])
        return out


_P = Param
_RAILS = (_P("rail_h", "Handrail height", 0.9, 0.0, 1.2, 0.05, extra=True),  # 0: no handrail
          _P("rail", "Rail size", 0.05, 0.02, 0.12, 0.01, extra=True))
DESIGNS = (
    Design("house_gable", "Buildings", "House", "site",
           "A brick house with a gable roof, a front door under a canopy and windows all round",
           (_P("width", "Width", 10.0, 6.0, 20.0, 0.5), _P("depth", "Depth", 8.0, 5.0, 16.0, 0.5),
            _P("height", "Wall height", 3.2, 2.6, 6.0), _P("pitch", "Roof pitch", 30, 15, 50, 1, "°", 0))),
    Design("house_two", "Buildings", "Two-storey house", "site",
           "A two-storey house with a hip roof and a glass balcony over the front door",
           (_P("width", "Width", 10.0, 7.0, 20.0, 0.5), _P("depth", "Depth", 9.0, 6.0, 16.0, 0.5),
            _P("floor_height", "Floor height", 3.0, 2.7, 4.0), _P("pitch", "Roof pitch", 25, 10, 45, 1, "°", 0))),
    Design("bungalow", "Buildings", "Bungalow", "site",
           "A wide single-storey house with a hip roof, double front doors and a sliding door at the back",
           (_P("width", "Width", 14.0, 8.0, 30.0, 0.5), _P("depth", "Depth", 10.0, 6.0, 20.0, 0.5),
            _P("height", "Wall height", 3.2, 2.6, 5.0), _P("pitch", "Roof pitch", 25, 10, 45, 1, "°", 0))),
    Design("villa", "Buildings", "Modern villa", "site",
           "A flat-roofed villa in fair-faced concrete with big glass doors and a balcony upstairs",
           (_P("width", "Width", 14.0, 9.0, 30.0, 0.5), _P("depth", "Depth", 10.0, 7.0, 20.0, 0.5),
            _P("floors", "Floors", 2, 1, 3, 1, "", 0), _P("floor_height", "Floor height", 3.3, 2.8, 4.5))),
    Design("terrace", "Buildings", "Terrace houses", "site",
           "A row of terrace houses under one gable roof, each with its own door, windows and canopy",
           (_P("units", "Houses", 4, 2, 10, 1, "", 0), _P("unit_width", "House width", 6.0, 4.5, 8.0, 0.5),
            _P("depth", "Depth", 12.0, 8.0, 20.0, 0.5), _P("floors", "Floors", 2, 1, 3, 1, "", 0),
            _P("floor_height", "Floor height", 3.2, 2.8, 4.0), _P("pitch", "Roof pitch", 25, 10, 40, 1, "°", 0))),
    Design("shophouse", "Buildings", "Shophouse", "site",
           "A shop on the ground floor (a roller shutter under an awning) with rooms over it and a parapet roof",
           (_P("width", "Width", 6.0, 4.5, 9.0, 0.5), _P("depth", "Depth", 18.0, 10.0, 40.0, 0.5),
            _P("floors", "Floors", 2, 1, 5, 1, "", 0), _P("floor_height", "Floor height", 3.6, 3.0, 4.5))),
    Design("apartment", "Buildings", "Apartment block", "site",
           "Flats over a glass entrance: sliding doors onto balconies, sliding windows, a flat roof with a parapet",
           (_P("width", "Width", 24.0, 12.0, 48.0, 1.0), _P("depth", "Depth", 12.0, 8.0, 24.0, 0.5),
            _P("floors", "Floors", 5, 2, 12, 1, "", 0), _P("floor_height", "Floor height", 3.0, 2.7, 4.0))),
    Design("office", "Buildings", "Office tower", "site",
           "A glass curtain-wall office tower with an entrance canopy and a parapet roof",
           (_P("width", "Width", 24.0, 12.0, 60.0, 1.0), _P("depth", "Depth", 20.0, 12.0, 60.0, 1.0),
            _P("floors", "Floors", 8, 2, 40, 1, "", 0), _P("floor_height", "Floor height", 3.6, 3.2, 4.5))),
    Design("warehouse", "Buildings", "Warehouse", "site",
           "A zinc-clad warehouse with a low gable roof, roller shutters and louvres high on its sides",
           (_P("width", "Width", 30.0, 14.0, 80.0, 1.0), _P("depth", "Depth", 20.0, 10.0, 60.0, 1.0),
            _P("height", "Wall height", 8.0, 5.0, 15.0, 0.5), _P("pitch", "Roof pitch", 10, 5, 25, 1, "°", 0))),
    Design("factory", "Buildings", "Factory", "site",
           "A concrete factory with a saw-tooth roof, two sectional doors and windows",
           (_P("width", "Width", 30.0, 14.0, 80.0, 1.0), _P("depth", "Depth", 24.0, 12.0, 60.0, 1.0),
            _P("height", "Wall height", 7.0, 5.0, 12.0, 0.5), _P("spacing", "Roof bay", 6.0, 3.0, 12.0, 0.5))),
    Design("kiosk", "Buildings", "Kiosk", "site",
           "A small timber kiosk with a pyramid roof, a serving window under an awning and a side door",
           (_P("width", "Width", 3.0, 2.4, 6.0), _P("depth", "Depth", 3.0, 2.2, 6.0),
            _P("height", "Wall height", 2.7, 2.5, 3.5))),
    Design("stairs_straight", "Stairs", "Straight stairs", "ground",
           "A straight flight with handrails: click the floor at its foot (it climbs away from you)",
           (_P("width", "Step width", 1.2, 0.6, 4.0), _P("height", "Climb", 3.0, 0.4, 8.0),
            _P("steps", "Steps", 18, 2, 60, 1, "", 0), _P("riser", "Riser (step height)", 0.17, 0.1, 0.25, 0.005, "m", 3),
            _P("going", "Tread depth", 0.28, 0.2, 0.4, 0.01), *_RAILS)),
    Design("stairs_l", "Stairs", "L-shaped stairs", "ground",
           "Two flights with a landing between them, turning right",
           (_P("width", "Step width", 1.1, 0.6, 3.0), _P("height", "Climb", 3.0, 0.8, 8.0),
            _P("steps", "Steps", 18, 4, 60, 1, "", 0),
            _P("riser", "Riser (step height)", 0.17, 0.1, 0.25, 0.005, "m", 3, extra=True),
            _P("going", "Tread depth", 0.28, 0.2, 0.4, 0.01), *_RAILS)),
    Design("stairs_spiral", "Stairs", "Spiral stairs", "ground",
           "Treads round a centre post with a handrail: one full turn, or the Turn you set",
           (_P("radius", "Radius", 1.0, 0.6, 2.5), _P("width", "Step width", 0.91, 0.4, 2.46, extra=True),
            _P("overall", "Overall width", 2.0, 1.2, 5.0, extra=True),
            _P("post", "Centre post", 0.18, 0.08, 0.4, 0.01, extra=True), _P("height", "Climb", 3.0, 1.0, 8.0),
            _P("steps", "Steps", 16, 8, 40, 1, "", 0),
            _P("riser", "Riser (step height)", 0.19, 0.12, 0.25, 0.005, "m", 3, extra=True),
            _P("turn", "Turn", 360, 90, 720, 15, "°", 0),
            _P("going", "Tread depth (walk line)", 0.21, 0.01, 2.2, 0.01, "m", 3, extra=True),
            _P("tread", "Tread thickness", 0.06, 0.03, 0.15, 0.01, extra=True), *_RAILS)),
    Design("stairs_u", "Stairs", "U-shaped stairs", "ground",
           "Two flights side by side with a landing at the back: it comes back to where it started",
           (_P("width", "Flight width", 1.1, 0.6, 3.0), _P("height", "Climb", 3.0, 0.8, 8.0),
            _P("steps", "Steps", 18, 4, 60, 1, "", 0),
            _P("riser", "Riser (step height)", 0.17, 0.1, 0.25, 0.005, "m", 3, extra=True),
            _P("going", "Tread depth", 0.28, 0.2, 0.4, 0.01), *_RAILS)),
    Design("stairs_entrance", "Stairs", "Entrance steps", "ground",
           "Wide steps up to a landing, between low side walls (a porch, a hall's entrance)",
           (_P("width", "Step width", 3.0, 1.0, 12.0), _P("side", "Side walls", 0.3, 0.0, 0.6, 0.05, extra=True),
            _P("overall", "Overall width", 3.6, 1.0, 13.2, extra=True),
            _P("height", "Climb", 0.6, 0.1, 2.4, 0.05, extra=True), _P("steps", "Steps", 4, 1, 12, 1, "", 0),
            _P("riser", "Riser (step height)", 0.15, 0.1, 0.2, 0.005, "m", 3),
            _P("going", "Tread depth", 0.35, 0.25, 0.5, 0.01), _P("landing", "Landing", 1.5, 0.5, 5.0))),
    Design("ramp", "Stairs", "Ramp", "ground",
           "A wheelchair ramp with handrails and a landing at the top",
           (_P("width", "Width", 1.5, 0.9, 4.0), _P("height", "Climb", 0.6, 0.1, 1.5, 0.05),
            _P("slope", "Slope 1 in", 12, 8, 20, 1, "", 0), *_RAILS)),
    Design("stairs_open", "Stairs", "Open stairs", "ground",
           "Timber treads on two steel stringers, open between the steps, with handrails: click the floor at its foot",
           (_P("width", "Tread width", 0.9, 0.6, 2.0), _P("side", "Stringer thickness", 0.05, 0.02, 0.2, 0.01),
            _P("overall", "Overall width", 1.0, 0.64, 2.4, extra=True), _P("height", "Climb", 3.0, 0.4, 8.0),
            _P("steps", "Steps", 17, 2, 60, 1, "", 0), _P("riser", "Riser (step height)", 0.18, 0.1, 0.25, 0.005, "m", 3),
            _P("going", "Tread depth", 0.25, 0.15, 0.4, 0.01),
            _P("tread", "Tread thickness", 0.04, 0.02, 0.1, 0.005, "m", 3, extra=True),
            _P("string_d", "Stringer depth", 0.25, 0.1, 0.5, 0.01, extra=True), *_RAILS)),
    Design("ladder", "Stairs", "Ladder", "ground",
           "Rungs between two stiles, leaning on a wall or upright (Slope 90°): click the floor at its foot (it "
           "leans away from you)",
           (_P("width", "Rung width", 0.45, 0.3, 1.0), _P("side", "Stile size", 0.06, 0.03, 0.15, 0.01),
            _P("overall", "Overall width", 0.57, 0.36, 1.3, extra=True), _P("height", "Climb", 3.0, 0.6, 12.0),
            _P("steps", "Rungs", 10, 2, 48, 1, "", 0), _P("riser", "Rung spacing", 0.3, 0.2, 0.4, 0.01, "m", 3),
            _P("going", "Rung depth", 0.035, 0.02, 0.2, 0.005, "m", 3, extra=True),
            _P("tread", "Rung thickness", 0.035, 0.02, 0.08, 0.005, "m", 3, extra=True),
            _P("angle", "Slope", 75, 60, 90, 1, "°", 0),
            _P("rail_h", "Stiles above the top", 0.9, 0.0, 1.2, 0.05, extra=True))),
    Design("escalator", "Escalators", "Escalator", "ground",
           "Steps between glass balustrades with black handrails, landings at both ends",
           (_P("width", "Step width", 1.0, 0.6, 1.4), _P("height", "Climb", 4.0, 2.0, 10.0),
            _P("angle", "Slope", 30, 27, 35, 1, "°", 0))),
    Design("escalator_pair", "Escalators", "Escalator pair", "ground",
           "Two escalators side by side, one going up, one going down",
           (_P("width", "Step width", 1.0, 0.6, 1.4), _P("height", "Climb", 4.0, 2.0, 10.0))),
    Design("travelator", "Escalators", "Travelator", "ground",
           "A flat moving walkway between glass balustrades (airports, malls)",
           (_P("width", "Width", 1.0, 0.8, 1.6), _P("length", "Length", 12.0, 4.0, 60.0, 0.5))),
    Design("lift_glass", "Lifts", "Glass lift", "ground",
           "A glass lift shaft on steel posts, its car half way up and its doors at the bottom",
           (_P("width", "Width", 1.8, 1.2, 3.0), _P("depth", "Depth", 1.8, 1.2, 3.0),
            _P("height", "Height", 9.0, 3.0, 40.0, 0.5))),
    Design("lift_core", "Lifts", "Lift core", "ground",
           "A concrete lift shaft with landing doors and call buttons on every floor",
           (_P("width", "Width", 2.4, 1.8, 5.0), _P("depth", "Depth", 2.4, 1.8, 5.0),
            _P("floors", "Floors", 3, 2, 30, 1, "", 0), _P("floor_height", "Floor height", 3.5, 2.5, 6.0))),
    Design("pillar_round", "Pillars", "Round pillar", "ground", "A round pillar on a square base, with a cap",
           (_P("diameter", "Diameter", 0.45, 0.15, 2.0), _P("height", "Height", 3.5, 1.0, 15.0))),
    Design("pillar_square", "Pillars", "Square pillar", "ground", "A square pillar with a plinth and a cap",
           (_P("width", "Width", 0.4, 0.15, 2.0), _P("height", "Height", 3.5, 1.0, 15.0))),
    Design("pillar_classical", "Pillars", "Classical column", "ground",
           "A column with a moulded base, a tapering shaft and a capital",
           (_P("diameter", "Diameter", 0.5, 0.2, 2.0), _P("height", "Height", 4.0, 1.5, 15.0))),
    Design("colonnade", "Pillars", "Colonnade", "ground",
           "A row of round pillars under a beam (a five-foot way, a porch)",
           (_P("count", "Pillars", 4, 2, 20, 1, "", 0), _P("spacing", "Spacing", 3.0, 1.0, 8.0),
            _P("height", "Height", 3.5, 2.0, 10.0))),
    Design("pillar_octagon", "Pillars", "Octagonal pillar", "ground", "An eight-sided pillar with a base and a cap",
           (_P("diameter", "Across", 0.5, 0.2, 2.0), _P("height", "Height", 3.5, 1.0, 15.0))),
    Design("arcade", "Pillars", "Arcade", "ground",
           "A row of round arches on piers under a cornice (a heritage five-foot way)",
           (_P("count", "Arches", 4, 1, 20, 1, "", 0), _P("spacing", "Spacing", 3.0, 1.5, 8.0),
            _P("height", "Height", 4.0, 2.5, 10.0))),
    Design("door_panel", "Doors", "Panel door", "wall", "A timber door with two panels, pushed into the wall",
           (_P("width", "Width", 1.0, 0.6, 2.0), _P("height", "Height", 2.2, 1.8, 3.0),
            _P("depth", "Push in", 0.2, 0.05, 0.6, 0.05))),
    Design("door_double", "Doors", "Double door", "wall", "Two timber leaves with glass tops",
           (_P("width", "Width", 1.8, 1.2, 3.6), _P("height", "Height", 2.4, 2.0, 3.6),
            _P("depth", "Push in", 0.2, 0.05, 0.6, 0.05))),
    Design("door_glass", "Doors", "Glass door", "wall", "A shop's glass door in an aluminium frame",
           (_P("width", "Width", 1.0, 0.7, 2.4), _P("height", "Height", 2.3, 2.0, 3.2),
            _P("depth", "Push in", 0.15, 0.05, 0.6, 0.05))),
    Design("door_shutter", "Doors", "Roller shutter", "wall", "A shophouse's rolling steel shutter, closed",
           (_P("width", "Width", 3.0, 1.5, 6.0), _P("height", "Height", 3.0, 2.0, 5.0),
            _P("depth", "Push in", 0.25, 0.1, 0.6, 0.05))),
    Design("door_sliding", "Doors", "Sliding glass door", "wall", "Two sliding glass leaves in a dark frame (a patio door)",
           (_P("width", "Width", 2.4, 1.4, 4.8), _P("height", "Height", 2.2, 2.0, 3.0),
            _P("depth", "Push in", 0.15, 0.05, 0.6, 0.05))),
    Design("door_arched", "Doors", "Arched door", "wall", "A timber plank door with a round top and iron straps",
           (_P("width", "Width", 1.2, 0.8, 2.4), _P("height", "Height", 2.6, 2.0, 4.0),
            _P("depth", "Push in", 0.25, 0.05, 0.6, 0.05))),
    Design("door_garage", "Doors", "Garage door", "wall", "A sectional garage door with a row of small windows",
           (_P("width", "Width", 2.6, 2.0, 6.0), _P("height", "Height", 2.3, 1.8, 3.5),
            _P("depth", "Push in", 0.15, 0.05, 0.6, 0.05))),
    Design("window_casement", "Windows", "Casement window", "wall",
           "Two glass casements in a white frame, with a sill; centred where you click",
           (_P("width", "Width", 1.2, 0.4, 3.0), _P("height", "Height", 1.4, 0.4, 3.0),
            _P("depth", "Push in", 0.2, 0.05, 0.5, 0.05))),
    Design("window_sliding", "Windows", "Sliding window", "wall", "Two sliding glass panes in a dark frame",
           (_P("width", "Width", 1.8, 0.6, 4.0), _P("height", "Height", 1.2, 0.4, 2.5),
            _P("depth", "Push in", 0.15, 0.05, 0.5, 0.05))),
    Design("window_louvre", "Windows", "Louvre window", "wall", "Glass louvre blades, as in tropical houses",
           (_P("width", "Width", 0.9, 0.4, 2.0), _P("height", "Height", 1.4, 0.5, 2.5),
            _P("depth", "Push in", 0.15, 0.05, 0.5, 0.05))),
    Design("window_arched", "Windows", "Arched window", "wall", "A tall window with a round top",
           (_P("width", "Width", 1.0, 0.4, 3.0), _P("height", "Height", 1.9, 0.8, 4.0),
            _P("depth", "Push in", 0.2, 0.05, 0.5, 0.05))),
    Design("window_shop", "Windows", "Shop window", "wall", "A wide shop window, low over the ground",
           (_P("width", "Width", 3.0, 1.0, 8.0), _P("height", "Height", 2.2, 1.0, 3.5),
            _P("depth", "Push in", 0.15, 0.05, 0.5, 0.05))),
    Design("window_round", "Windows", "Round window", "wall",
           "A round window with a cross bar (an oval one when its width and height differ)",
           (_P("width", "Width", 0.9, 0.3, 2.5), _P("height", "Height", 0.9, 0.3, 2.5),
            _P("depth", "Push in", 0.2, 0.05, 0.5, 0.05))),
    Design("window_picture", "Windows", "Picture window", "wall", "One big fixed pane over a small opening vent",
           (_P("width", "Width", 2.0, 0.6, 5.0), _P("height", "Height", 1.6, 0.6, 3.0),
            _P("depth", "Push in", 0.15, 0.05, 0.5, 0.05))),
    Design("window_awning", "Windows", "Awning window", "wall", "A top-hung sash, its bottom pushed open",
           (_P("width", "Width", 1.0, 0.4, 2.0), _P("height", "Height", 0.8, 0.4, 1.6),
            _P("depth", "Push in", 0.15, 0.05, 0.5, 0.05))),
    Design("window_breeze", "Windows", "Breeze-block screen", "wall",
           "A screen of concrete breeze blocks that lets the air through (tropical houses)",
           (_P("width", "Width", 1.2, 0.3, 4.0), _P("height", "Height", 0.9, 0.3, 3.0),
            _P("depth", "Push in", 0.15, 0.05, 0.5, 0.05))),
    Design("balcony_glass", "Balconies", "Glass balcony", "facade",
           "A concrete balcony with glass balustrades: click the wall where its floor goes",
           (_P("width", "Width", 3.0, 1.0, 10.0), _P("depth", "Sticks out", 1.2, 0.6, 3.0))),
    Design("balcony_rail", "Balconies", "Railed balcony", "facade",
           "A concrete balcony with a steel railing: click the wall where its floor goes",
           (_P("width", "Width", 2.6, 1.0, 10.0), _P("depth", "Sticks out", 1.2, 0.6, 3.0))),
    Design("canopy", "Balconies", "Glass canopy", "facade",
           "A glass canopy on steel brackets and tie rods, over a door: click the wall where its underside goes",
           (_P("width", "Width", 2.0, 1.0, 12.0), _P("depth", "Sticks out", 1.2, 0.6, 4.0))),
    Design("awning", "Balconies", "Striped awning", "facade",
           "A sloping striped awning over a shop front or a window: click the wall where its top goes",
           (_P("width", "Width", 3.0, 1.0, 10.0), _P("depth", "Sticks out", 1.2, 0.5, 3.0))),
    Design("sunshade", "Balconies", "Sun shade", "facade",
           "Aluminium slats on brackets over a window (a brise-soleil): click the wall where it goes",
           (_P("width", "Width", 2.0, 0.8, 10.0), _P("depth", "Sticks out", 0.9, 0.4, 2.0))),
    Design("ac_unit", "Balconies", "Air-conditioner unit", "facade",
           "An air-conditioner outdoor unit on wall brackets: click the wall where its bottom goes",
           (_P("width", "Width", 0.8, 0.6, 1.2),)),
    Design("roof_gable", "Roofs", "Gable roof", "roof", "Two slopes meeting at a ridge along the building",
           (_P("pitch", "Pitch", 30, 5, 60, 1, "°", 0),)),
    Design("roof_hip", "Roofs", "Hip roof", "roof", "Slopes on all four sides up to a ridge",
           (_P("pitch", "Pitch", 25, 5, 60, 1, "°", 0),)),
    Design("roof_shed", "Roofs", "Shed roof", "roof", "One slope across the building (a lean-to)",
           (_P("pitch", "Pitch", 10, 2, 45, 1, "°", 0),)),
    Design("roof_pyramid", "Roofs", "Pyramid roof", "roof", "Four slopes meeting at one point",
           (_P("pitch", "Pitch", 30, 5, 60, 1, "°", 0),)),
    Design("roof_parapet", "Roofs", "Flat roof with parapet", "roof", "A low wall round the edge of a flat roof",
           (_P("parapet", "Parapet", 1.0, 0.3, 2.5), _P("thick", "Thickness", 0.25, 0.1, 0.6, 0.05))),
    Design("roof_mansard", "Roofs", "Mansard roof", "roof",
           "Steep lower slopes all round under a low hip on top (room in the roof)",
           (_P("pitch", "Lower pitch", 70, 45, 85, 1, "°", 0), _P("top", "Top pitch", 20, 5, 40, 1, "°", 0))),
    Design("roof_gambrel", "Roofs", "Gambrel roof", "roof", "A barn roof: two slopes on each side, steep then low",
           (_P("pitch", "Lower pitch", 60, 40, 80, 1, "°", 0), _P("top", "Top pitch", 25, 5, 45, 1, "°", 0))),
    Design("roof_butterfly", "Roofs", "Butterfly roof", "roof", "Two slopes falling to a valley along the middle",
           (_P("pitch", "Pitch", 10, 3, 30, 1, "°", 0),)),
    Design("roof_sawtooth", "Roofs", "Saw-tooth roof", "roof",
           "A row of saw-tooth bays (north lights) over a factory floor",
           (_P("pitch", "Pitch", 25, 10, 60, 1, "°", 0), _P("spacing", "Bay", 5.0, 1.5, 12.0, 0.5))),
    Design("wall_stone", "Walls", "Stone", "material", "Stone blocks over the building's walls"),
    Design("wall_timber", "Walls", "Timber cladding", "material", "Horizontal timber boards"),
    Design("wall_metal", "Walls", "Metal panels", "material", "Standing-seam metal panels"),
    Design("wall_tiles", "Walls", "Ceramic tiles", "material", "Square glazed tiles"),
    Design("wall_brick", "Walls", "Brick", "material", "Red bricks in running bond"),
    Design("wall_concrete", "Walls", "Fair-faced concrete", "material", "Smooth concrete with panel joints and tie holes"),
    Design("wall_curtain", "Walls", "Glass curtain wall", "material", "Glass panes and mullions, a band at each floor"),
    Design("wall_marble", "Walls", "Marble", "material", "White marble panels with grey veins"),
    Design("wall_bamboo", "Walls", "Bamboo", "material", "Upright bamboo poles"),
    Design("wall_zinc", "Walls", "Corrugated zinc", "material", "Corrugated metal sheets (sheds, warehouses)"),
    Design("wall_louvres", "Walls", "Louvres", "material", "Aluminium louvres (a screened facade)"),
    Design("wall_plaster", "Walls", "Plaster with grooves", "material", "Shophouse plaster with horizontal grooves"),
    Design("wall_green", "Walls", "Green wall", "material", "A living wall of plants"),
    Design("tree_round", "Outdoor", "Tree", "ground", "A shade tree with a round crown",
           (_P("height", "Height", 6.0, 2.0, 25.0, 0.5), _P("crown", "Crown", 4.0, 1.0, 15.0, 0.5))),
    Design("tree_palm", "Outdoor", "Palm tree", "ground", "A coconut palm with a leaning trunk",
           (_P("height", "Height", 8.0, 3.0, 25.0, 0.5),)),
    Design("shrub", "Outdoor", "Shrub", "ground", "A low bush",
           (_P("size", "Size", 1.2, 0.4, 4.0),)),
    Design("fence", "Outdoor", "Picket fence", "ground", "A white timber picket fence on posts, along x",
           (_P("length", "Length", 6.0, 1.0, 50.0, 0.5), _P("height", "Height", 1.2, 0.6, 2.0))),
    Design("boundary_wall", "Outdoor", "Boundary wall", "ground", "A plastered wall with piers and a coping",
           (_P("length", "Length", 10.0, 1.0, 60.0, 0.5), _P("height", "Height", 1.8, 0.6, 3.0))),
    Design("gate", "Outdoor", "Gate", "ground", "Two steel gate leaves between piers",
           (_P("width", "Width", 4.0, 1.0, 10.0), _P("height", "Height", 1.8, 1.0, 3.0))),
    Design("street_lamp", "Outdoor", "Street lamp", "ground", "A lamp post with an arm reaching out",
           (_P("height", "Height", 6.0, 3.0, 12.0, 0.5),)),
    Design("bench", "Outdoor", "Bench", "ground", "A park bench with timber slats",
           (_P("length", "Length", 1.8, 1.0, 4.0),)),
    Design("planter", "Outdoor", "Planter", "ground", "A concrete planter box with a bush in it",
           (_P("width", "Width", 1.2, 0.5, 4.0), _P("height", "Height", 0.6, 0.3, 1.2))),
    Design("pergola", "Outdoor", "Pergola", "ground", "Timber posts, beams and rafters over a terrace",
           (_P("width", "Width", 4.0, 2.0, 10.0), _P("depth", "Depth", 3.0, 2.0, 8.0),
            _P("height", "Height", 2.6, 2.2, 4.0))),
    Design("car", "Outdoor", "Car", "ground", "A car, to show how big things are; its front faces you",
           (_P("length", "Length", 4.5, 3.5, 5.5), _P("width", "Width", 1.8, 1.5, 2.1))),
    Design("water_tank", "Outdoor", "Water tank", "ground", "A round water tank on a steel stand",
           (_P("diameter", "Diameter", 1.2, 0.6, 3.0), _P("height", "Tank height", 1.4, 0.6, 3.0),
            _P("stand", "Stand", 1.5, 0.0, 6.0))),
)
BY_KEY = {d.key: d for d in DESIGNS}
# designs with sizes that hang together (design_sizes.settle): the climb is steps × riser, the overall width the
# step width plus a stringer (side wall, stile) each side, a spiral's tread follows its turn
LINKED = frozenset(d.key for d in DESIGNS if {"height", "steps", "riser"} <= {p.key for p in d.params})


def design(key: str) -> Design:
    try:
        return BY_KEY[key]
    except KeyError:
        raise ValueError(f"There is no design called {key!r}.") from None


def in_category(category: str) -> list:
    """The designs of a kind: its own, then those of other kinds it also shows (ALSO)."""
    also = ALSO.get(category, ())
    return [d for d in DESIGNS if d.category == category] + [d for d in DESIGNS
                                                             if d.key in also and d.category != category]


# =========================================================================== mesh pieces (closed, facing out)
COLOUR_WORDS = {
    WOOD: "timber", WOOD_DARK: "dark timber", GLASS: "glass", ALU: "aluminium", STEEL: "steel", BRASS: "brass",
    DARK: "dark metal", RAIL: "railing", WHITE_FRAME: "white paint", CONCRETE: "concrete", STONE: "stone",
    PLASTER: "plaster", SOIL: "soil", LIGHT: "light", LEAF: "leaves", LEAF_LIGHT: "light leaves",
    LEAF_DARK: "dark leaves", (70, 128, 56): "fronds", (120, 92, 40): "coconuts", (198, 202, 208): "tank",
    (150, 30, 36): "paint", (196, 58, 52): "red stripes", (240, 232, 214): "white stripes", (230, 190, 40): "arrows",
    (150, 154, 160): "slats", (128, 132, 138): "dark slats", (228, 228, 222): "panels", (216, 216, 210): "panels",
    (238, 236, 228): "screen", LEAD: "lead", STAINED_GLASS: "stained glass",
}


class _Mesh:
    """Pieces gathered by colour, and by the piece they make (a door's frame apart from its leaf); parts() gives
    one MeshPart for each, named for what it is ("Panel door frame", "Panel door timber"), so the Paint Bucket can
    paint each part on its own."""

    def __init__(self):
        self.groups = {}

    def add(self, colour, V, F, piece: str | None = None):
        vs, fs = self.groups.setdefault((tuple(colour), piece), ([], []))
        base = sum(len(v) for v in vs)
        vs.append(np.asarray(V, float))
        fs.append(np.asarray(F, np.int64) + base)

    def parts(self, name: str) -> list:
        from .loaders import MeshPart

        out, used = [], set()
        for k, ((colour, piece), (vs, fs)) in enumerate(self.groups.items()):
            word = piece or COLOUR_WORDS.get(colour, f"part {k + 1}")
            label = f"{name} {word}"
            if label in used:
                label = f"{label} {k + 1}"
            used.add(label)
            out.append(MeshPart(vertices=np.vstack(vs), faces=np.vstack(fs), color=colour, name=label))
        return out


def part_word(design_name: str, part) -> str:
    """What a part of a design's model is ("frame", "timber", "glass"), from its name; "" if it isn't one."""
    name = str(getattr(part, "name", "") or "")
    return name[len(design_name) + 1:] if design_name and name.startswith(design_name + " ") else ""


def _cap(poly: Polygon):
    """(2D points, triangles) covering *poly* (holes kept), counter-clockwise."""
    from .outlines import triangulate_polygon

    tris = triangulate_polygon(poly)
    pts = tris.reshape(-1, 2)
    return pts, np.arange(len(pts)).reshape(-1, 3)


def extrude(poly, es, et, n0: float, n1: float):
    """(V, F): the 2D polygon *poly* (in the plane spanned by unit axes *es*, *et*) swept from n0 to n1 along
    es × et. Closed and facing outwards (holes too)."""
    poly = orient(Polygon(poly) if not isinstance(poly, Polygon) else poly, 1.0)
    es, et = np.asarray(es, float), np.asarray(et, float)
    en = np.cross(es, et)

    def at(st, n):
        st = np.asarray(st, float)
        return st[:, :1] * es + st[:, 1:2] * et + n * en

    pts, tri = _cap(poly)
    V = [at(pts, n0), at(pts, n1)]
    F = [tri[:, ::-1], tri + len(pts)]  # the n0 end faces -en, the n1 end faces +en
    base = 2 * len(pts)
    for ring in [poly.exterior, *poly.interiors]:
        r = np.asarray(ring.coords)[:-1]
        k = len(r)
        V += [at(r, n0), at(r, n1)]
        i = np.arange(k)
        j = (i + 1) % k
        a0, b0, a1, b1 = base + i, base + j, base + k + i, base + k + j
        F += [np.column_stack([a0, b0, b1]), np.column_stack([a0, b1, a1])]
        base += 2 * k
    return np.vstack(V), np.vstack(F)


X, Y, Z = np.eye(3)


def block(x0, y0, z0, x1, y1, z1):
    return extrude(box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), X, Y, min(z0, z1), max(z0, z1))


def prism(poly, z0, z1):
    return extrude(poly, X, Y, z0, z1)


def side_profile(poly_yz, x0, x1):
    """A profile drawn in (y, z) swept across x from x0 to x1."""
    return extrude(poly_yz, Y, Z, x0, x1)


def front_profile(poly_xz, y0, y1):
    """A shape drawn in (x, z) (as seen from the front) given depth from y0 to y1 (y away from you)."""
    return extrude(poly_xz, X, Z, -y1, -y0)  # X × Z = -Y


def circle(cx, cy, r, n=24):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return Polygon(np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]))


def frustum(r0, r1, z0, z1, n=24):
    """A round piece from radius r0 at z0 to r1 at z1 (a cone cut flat), closed."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring0 = np.column_stack([r0 * np.cos(a), r0 * np.sin(a), np.full(n, z0)])
    ring1 = np.column_stack([r1 * np.cos(a), r1 * np.sin(a), np.full(n, z1)])
    V = np.vstack([ring0, ring1, [[0, 0, z0], [0, 0, z1]]])
    i = np.arange(n)
    j = (i + 1) % n
    c0, c1 = 2 * n, 2 * n + 1
    F = np.vstack([np.column_stack([i, j, n + j]), np.column_stack([i, n + j, n + i]),
                   np.column_stack([np.full(n, c0), j, i]), np.column_stack([np.full(n, c1), n + i, n + j])])
    return V, F


def _moved(VF, dx=0.0, dy=0.0, dz=0.0):
    V, F = VF
    return V + (dx, dy, dz), F


def _turned(VF, angle):
    V, F = VF
    c, s = math.cos(angle), math.sin(angle)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return V @ R.T, F


def _band(points_yz, thick):
    """A strip *thick* tall following a polyline in (y, z) (for handrails and balustrades)."""
    pts = [tuple(p) for p in points_yz]
    up = [(y, z + thick) for y, z in reversed(pts)]
    return Polygon(pts + up)


# =========================================================================== stairs and escalators
def _steps_of(v) -> tuple:
    """(steps, riser) of stairs' sizes: whole steps sharing the climb (design_sizes.settle keeps them so)."""
    n = max(1, int(round(v["steps"])))
    return n, v["height"] / n


def _stairs_straight(m: _Mesh, v):
    w, g = v["width"], v["going"]
    n, r = _steps_of(v)
    for i in range(n):
        m.add(CONCRETE, *block(-w / 2, i * g, 0.0, w / 2, (i + 1) * g, (i + 1) * r))
    _rails(m, w, n, g, r, v["rail_h"], v["rail"])


def _rails(m: _Mesh, w, n, g, r, height=0.9, size=0.05, x_side=None):
    """Posts and a sloped handrail *height* over the treads on both sides of a straight flight of *n* steps (none
    when *height* is 0); *size*: the handrail's depth (posts 0.8 of it); *x_side*: how far out they stand (on the
    treads near their ends when None)."""
    if height <= 0:
        return
    pp, half = size * 0.4, (size + 0.01) / 2
    for side in (-1, 1):
        x = side * (w / 2 - max(0.05, half + 0.005) if x_side is None else x_side)
        for i in list(range(0, n, 3)) + [n - 1]:
            y = i * g + g / 2
            m.add(RAIL, *block(x - pp, y - pp, (i + 1) * r, x + pp, y + pp, (i + 1) * r + height))
        line = [(g / 2 - 0.05, r + height), ((n - 1) * g + g / 2 + 0.05, n * r + height)]
        m.add(RAIL, *side_profile(_band(line, size), x - half, x + half))


def _stairs_open(m: _Mesh, v):
    """Timber treads (open between them) on two steel stringers outside the treads' ends."""
    w, s, g, t, depth = v["width"], v["side"], v["going"], v["tread"], v["string_d"]
    n, r = _steps_of(v)
    h, k = n * r, 0.05  # the stringers rise k over the treads' nosings
    for i in range(n):
        z = (i + 1) * r
        m.add(WOOD, *block(-w / 2, i * g, z - t, w / 2, (i + 1) * g, z), "treads")
    slope = r / g
    drop = depth * math.hypot(1.0, slope)  # the stringer's depth, measured straight down
    top_line = [(-10.0, r + k - 10.0 * slope), (n * g + 10.0, r + k + (n * g + 10.0) * slope)]
    strip = Polygon(top_line + [(y, z - drop) for y, z in reversed(top_line)])
    side = strip.intersection(box(0.0, 0.0, n * g, h + k))
    if not side.is_empty and side.geom_type == "Polygon":
        for sx in (-1, 1):
            m.add(STEEL, *side_profile(side, *sorted((sx * w / 2, sx * (w / 2 + s)))), "stringers")
    _rails(m, w, n, g, r, v["rail_h"], v["rail"], x_side=w / 2 + s / 2)


def _ladder(m: _Mesh, v):
    """Two stiles leaning back at the slope, rungs across them every rung spacing; the top rung is at the climb."""
    w, s, h, gd, t, ext = v["width"], v["side"], v["height"], v["going"], v["tread"], v["rail_h"]
    n, r = _steps_of(v)
    lean = 0.0 if v["angle"] >= 89.99 else 1.0 / math.tan(math.radians(v["angle"]))  # metres back for each up
    depth = max(s, gd + 0.01)  # the stiles hold the rungs
    top = h + ext
    for sx in (-1, 1):
        x = sx * (w / 2 + s / 2)
        m.add(ALU, *_beam((x, 0.0, 0.0), (x, top * lean, top), s, thick=depth), "stiles")
    for i in range(n):
        z = (i + 1) * r
        y = z * lean
        m.add(ALU, *block(-w / 2 - s / 2, y - gd / 2, z - t, w / 2 + s / 2, y + gd / 2, z), "rungs")


def _stairs_l(m: _Mesh, v):
    w, g, rh, rs = v["width"], v["going"], v["rail_h"], v["rail"]
    n, r = _steps_of(v)
    n1 = n // 2
    for i in range(n1):  # first flight, away from you
        m.add(CONCRETE, *block(-w / 2, i * g, 0.0, w / 2, (i + 1) * g, (i + 1) * r))
    y0 = n1 * g
    m.add(CONCRETE, *block(-w / 2, y0, 0.0, w / 2, y0 + w, n1 * r))  # the landing
    for k in range(n - n1):  # second flight, to the right
        i = n1 + k
        m.add(CONCRETE, *block(w / 2 + k * g, y0, 0.0, w / 2 + (k + 1) * g, y0 + w, (i + 1) * r))
    if rh <= 0:
        return
    # a handrail on posts along the outer side of each flight
    pp, half = rs * 0.4, (rs + 0.01) / 2
    x = -w / 2 + 0.05
    for i in list(range(0, n1, 3)) + [n1 - 1]:
        y = i * g + g / 2
        m.add(RAIL, *block(x - pp, y - pp, (i + 1) * r, x + pp, y + pp, (i + 1) * r + rh))
    m.add(RAIL, *side_profile(_band([(g / 2 - 0.05, r + rh), ((n1 - 0.5) * g + 0.05, n1 * r + rh)], rs),
                              x - half, x + half))
    y = y0 + w - 0.05
    for k in list(range(0, n - n1, 3)) + [n - n1 - 1]:
        xk = w / 2 + k * g + g / 2
        m.add(RAIL, *block(xk - pp, y - pp, (n1 + k + 1) * r, xk + pp, y + pp, (n1 + k + 1) * r + rh))
    m.add(RAIL, *extrude(_band([(w / 2 + g / 2 - 0.05, (n1 + 1) * r + rh),
                                (w / 2 + (n - n1 - 0.5) * g + 0.05, n * r + rh)], rs), X, Z, -(y + half), -(y - half)))


def _stairs_spiral(m: _Mesh, v):
    R, h, t, rh, rs = v["radius"], v["height"], v["tread"], v["rail_h"], v["rail"]
    n, r = _steps_of(v)
    turn = math.radians(v["turn"]) / n
    pr = v["post"] / 2
    m.add(RAIL, *frustum(pr, pr, 0.0, h + max(rh, 0.0) + 0.1, 16))  # the centre post
    for i in range(n):
        a0 = -math.pi / 2 + i * turn
        a = np.linspace(a0, a0 + turn * 1.08, 6)
        wedge = Polygon([(0.0, 0.0)] + [(R * math.cos(u), R * math.sin(u)) for u in a])
        top = (i + 1) * r
        m.add(STEEL if i % 2 else CONCRETE, *prism(wedge, top - t, top))
        if rh > 0:  # a baluster at the outer end of each tread
            u = a0 + turn / 2
            cx, cy, pp = (R - 0.06) * math.cos(u), (R - 0.06) * math.sin(u), rs * 0.3
            m.add(RAIL, *block(cx - pp, cy - pp, top, cx + pp, cy + pp, top + rh))
    # the handrail: short straight pieces along the helix
    for i in range(n - 1 if rh > 0 else 0):
        t0, t1 = -math.pi / 2 + (i + 0.5) * turn, -math.pi / 2 + (i + 1.5) * turn
        p0 = np.array([(R - 0.06) * math.cos(t0), (R - 0.06) * math.sin(t0), (i + 1) * r + rh])
        p1 = np.array([(R - 0.06) * math.cos(t1), (R - 0.06) * math.sin(t1), (i + 2) * r + rh])
        m.add(RAIL, *_beam(p0, p1, rs))


def _beam(p0, p1, size, thick=None):
    """A square bar from p0 to p1 (closed); with *thick*, a flat blade *size* wide and *thick* thick (a leaf)."""
    d = np.asarray(p1, float) - np.asarray(p0, float)
    length = float(np.linalg.norm(d))
    t = size if thick is None else thick
    V, F = block(-size / 2, 0.0, -t / 2, size / 2, length, t / 2)
    y = d / length
    x = np.cross(y, Z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-9 else X
    z = np.cross(x, y)
    return V @ np.column_stack([x, y, z]).T + p0, F


def _escalator(m: _Mesh, v, x0=0.0, up=True):
    w, h = v["width"], v["height"]
    a = math.radians(v.get("angle", 30))
    lb = lt = 1.4
    run = h / math.tan(a)
    T = min(1.0, 0.45 * h)
    h0 = 0.05
    end = lb + run + lt
    body = Polygon([(0, 0), (lb + T / math.tan(a), 0), (lb + run, h - T), (end, h - T), (end, h), (lb + run, h),
                    (lb, h0), (0, h0)])
    half = w / 2 + 0.15
    m.add(STEEL, *_moved(side_profile(body, -half, half), dx=x0))
    rise = 0.2
    n = int(math.ceil((h - h0) / rise))
    g = (h - h0) / n / math.tan(a)
    for i in range(n):  # the steps, a saw-tooth over the slope
        y = lb + i * g
        z_low = h0 + i * g * math.tan(a)
        m.add(DARK, *block(x0 - w / 2, y, z_low - 0.02, x0 + w / 2, y + g, h0 + (i + 1) * (h - h0) / n))
    m.add(DARK, *block(x0 - w / 2, 0.15, h0, x0 + w / 2, lb, h0 + 0.02))  # comb plates on the landings
    m.add(DARK, *block(x0 - w / 2, lb + run, h, x0 + w / 2, end - 0.15, h + 0.02))
    line = [(0.3, h0 + 0.05), (lb, h0 + 0.05), (lb + run, h + 0.05), (end - 0.3, h + 0.05)]
    for side in (-1, 1):
        x = x0 + side * (w / 2 + 0.08)
        m.add(GLASS, *side_profile(_band(line, 0.9), x - 0.012, x + 0.012))
        top = [(y, z + 0.9) for y, z in line]
        m.add(RAIL, *side_profile(_band(top, 0.08), x - 0.05, x + 0.05))
    # an arrow on the floor plate says which way it runs
    tip = (lb * 0.5 + 0.35, lb * 0.5 - 0.35) if up else (lb * 0.5 - 0.35, lb * 0.5 + 0.35)
    arrow = Polygon([(x0, tip[0]), (x0 - 0.25, tip[1]), (x0 + 0.25, tip[1])])
    m.add((230, 190, 40), *prism(arrow, h0 + 0.02, h0 + 0.03))


def _escalator_pair(m: _Mesh, v):
    w = v["width"]
    gap = w + 0.6
    _escalator(m, dict(v, angle=30), x0=-gap / 2, up=True)
    _escalator(m, dict(v, angle=30), x0=gap / 2, up=False)


# =========================================================================== pillars
def _pillar_round(m: _Mesh, v):
    d, h = v["diameter"], v["height"]
    b = d * 0.7
    m.add(STONE, *block(-b, -b, 0.0, b, b, 0.15))
    m.add(CONCRETE, *frustum(d / 2, d / 2, 0.15, h - 0.12, 28))
    m.add(STONE, *block(-b * 0.9, -b * 0.9, h - 0.12, b * 0.9, b * 0.9, h))


def _pillar_square(m: _Mesh, v):
    s, h = v["width"] / 2, v["height"]
    m.add(STONE, *block(-s - 0.08, -s - 0.08, 0.0, s + 0.08, s + 0.08, 0.2))
    m.add(CONCRETE, *block(-s, -s, 0.2, s, s, h - 0.15))
    m.add(STONE, *block(-s - 0.06, -s - 0.06, h - 0.15, s + 0.06, s + 0.06, h))


def _pillar_classical(m: _Mesh, v):
    d, h = v["diameter"], v["height"]
    r = d / 2
    m.add(STONE, *block(-r * 1.4, -r * 1.4, 0.0, r * 1.4, r * 1.4, 0.12))  # plinth
    m.add(STONE, *frustum(r * 1.22, r * 1.12, 0.12, 0.2, 32))  # torus, as a band
    m.add(STONE, *frustum(r * 1.05, r * 1.0, 0.2, 0.26, 32))
    shaft_top = h - 0.3
    m.add(STONE, *frustum(r, r * 0.86, 0.26, shaft_top, 32))  # the shaft tapers (entasis, simply)
    m.add(STONE, *frustum(r * 0.9, r * 1.25, shaft_top, h - 0.12, 32))  # echinus
    m.add(STONE, *block(-r * 1.4, -r * 1.4, h - 0.12, r * 1.4, r * 1.4, h))  # abacus


def _colonnade(m: _Mesh, v):
    n, s, h = int(round(v["count"])), v["spacing"], v["height"]
    span = (n - 1) * s
    for i in range(n):
        x = -span / 2 + i * s
        m.add(STONE, *block(x - 0.32, -0.32, 0.0, x + 0.32, 0.32, 0.15))
        m.add(CONCRETE, *_moved(frustum(0.22, 0.22, 0.15, h - 0.5, 24), dx=x))
    m.add(CONCRETE, *block(-span / 2 - 0.4, -0.35, h - 0.5, span / 2 + 0.4, 0.35, h))


# =========================================================================== doors and windows (in a recess)
def _pointed_ring(w: float, h: float, k: float = 1.0, n: int = 12) -> tuple:
    """(ring (2n+3, 2), spring, rise): a pointed (Gothic) arch opening *w* wide and *h* high from its bottom middle
    (x across, z up), counter-clockwise: the bottom, up the right side and over both arcs to the left. *k* is the
    arcs' radius as a share of the width (1: equilateral, more: sharper). An opening too low for that arch gets a
    blunter one (k down to 0.55), then a squashed one: the top is always at *h*."""
    k = max(0.55, float(k))
    rise = w * math.sqrt(k - 0.25)
    if h - rise < 0.05:
        k = max(0.55, ((h - 0.05) / w) ** 2 + 0.25)
        rise = w * math.sqrt(k - 0.25)
    squash = min(1.0, (h - 0.05) / rise)
    rise *= squash
    spring = h - rise
    r, c = k * w, (k - 0.5) * w  # the right arc's centre is on the springing line at x = -c
    t = np.linspace(0.0, math.acos(c / r), n + 1)
    right = np.column_stack([-c + r * np.cos(t), spring + squash * r * np.sin(t)])
    left = np.column_stack([-right[-2::-1, 0], right[-2::-1, 1]])
    return np.vstack([[[-w / 2, 0.0], [w / 2, 0.0]], right, left]), spring, rise


def stands_on_floor(d) -> bool:
    """Whether wall design *d* stands on the bottom of the wall like a door (doors, and DOORLIKE pieces)."""
    return d.category == "Doors" or d.key in DOORLIKE


def opening_outline(key: str, w: float, h: float) -> np.ndarray:
    """(N, 2) points (x across, z up) of the opening a door or window is pushed into, from its bottom middle."""
    if key in OUTLINES:
        return np.asarray(OUTLINES[key](w, h), float)
    if key in ARCH_RATIO:
        return _pointed_ring(w, h, ARCH_RATIO[key])[0]
    if key in ROUND:
        n = 32 if key == "window_round" else 48
        a = np.linspace(-math.pi / 2, 1.5 * math.pi, n + 1)[:-1]  # from the bottom, counter-clockwise
        return np.column_stack([w / 2 * np.cos(a), h / 2 + h / 2 * np.sin(a)])
    if key in ARCHED:
        r = w / 2
        spring = max(0.05, h - r)
        a = np.linspace(0, math.pi, 17)
        arc = np.column_stack([r * np.cos(a), spring + r * np.sin(a)])
        sides = np.array([[-r, 0.0], [r, 0.0]])
        return np.vstack([sides, arc])  # the bottom, then up the right side and round the arch to the left
    return np.array([[-w / 2, 0.0], [w / 2, 0.0], [w / 2, h], [-w / 2, h]])


def opening_shape(key: str, vals) -> np.ndarray:
    """The outline (N, 2) an opening is pushed into: its own "outline" when it has one (a traced ornament,
    ornament.py), else the door's or window's (opening_outline)."""
    if vals.get("outline") is not None:
        return np.asarray(vals["outline"], float)
    return opening_outline(key, vals["width"], vals["height"])


def opening_of(attributes) -> tuple | None:
    """(key, values) of the door, window or traced wall ornament (ornament.py) whose component has these *attributes*:
    what opening_shape and its depth come from. None for anything else."""
    a = attributes or {}
    if a.get("type") == "Traced ornament":  # ornament.KIND: its outline is kept with it
        if a.get("place") != "wall" or not a.get("outline"):
            return None
        from .ornament import outline_from

        key, vals = "ornament", {"outline": outline_from(a["outline"]), "depth": float(a.get("depth", 0.2))}
    else:
        key = a.get("design", "") if a.get("type") == KIND else ""
        if key not in BY_KEY or BY_KEY[key].place != "wall":
            return None
        vals = BY_KEY[key].values(values_from(a.get("values", "")))
    if a.get(HOLE_SCALE):  # it was scaled, and made that size its own
        x, y, z = _hole_scale(a)
        vals = {**vals, "outline": opening_shape(key, vals) * (x, z), "depth": vals["depth"] * y}
        for k, size in (("width", x), ("height", z)):
            if k in vals:
                vals[k] *= size
    return key, vals


HOLE_SCALE = "hole_scale"  # ComponentDef.attributes: how much bigger the hole is than the design's sizes say


def _hole_scale(a) -> tuple:
    try:
        x, y, z = (float(v) for v in str(a.get(HOLE_SCALE) or "1;1;1").split(";"))
        return x, y, z
    except ValueError:
        return 1.0, 1.0, 1.0


def scaled_hole(attributes, scale) -> dict:
    """The *attributes* of a component whose copies are *scale* (red, green, blue) bigger from now on: a door's or
    window's hole is too (more_editing.own_scale)."""
    a = dict(attributes or {})
    if opening_of(a) is not None:
        a[HOLE_SCALE] = ";".join(f"{was * k:.9g}" for was, k in zip(_hole_scale(a), scale))
    return a


def _frame(m: _Mesh, colour, w, h, d, f=0.06, bottom=True):
    """Jambs, head and (for windows) a bottom rail inside an opening w x h, from y = 0.02 to d."""
    y0, y1 = 0.02, max(0.06, d - 0.01)
    m.add(colour, *block(-w / 2, y0, 0.0, -w / 2 + f, y1, h), piece="frame")
    m.add(colour, *block(w / 2 - f, y0, 0.0, w / 2, y1, h), piece="frame")
    m.add(colour, *block(-w / 2 + f, y0, h - f, w / 2 - f, y1, h), piece="frame")
    if bottom:
        m.add(colour, *block(-w / 2 + f, y0, 0.0, w / 2 - f, y1, f), piece="frame")


def _sill(m: _Mesh, w):
    m.add(STONE, *block(-w / 2 - 0.06, -0.07, -0.05, w / 2 + 0.06, 0.1, 0.0), piece="sill")


def _door_panel(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.07
    _frame(m, WOOD_DARK, w, h, d, f, bottom=False)
    mid = d * 0.5
    m.add(WOOD, *block(-w / 2 + f, mid, 0.0, w / 2 - f, mid + 0.05, h - f))
    for z0, z1 in ((0.2, h * 0.45), (h * 0.52, h - f - 0.15)):  # raised panels
        m.add(WOOD_DARK, *block(-w / 2 + f + 0.12, mid - 0.015, z0, w / 2 - f - 0.12, mid, z1))
    hx = w / 2 - f - 0.12
    m.add(BRASS, *block(hx - 0.02, mid - 0.07, 1.0, hx + 0.1, mid, 1.04))


def _door_double(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.07
    _frame(m, WOOD_DARK, w, h, d, f, bottom=False)
    mid = d * 0.5
    leaf = (w - 2 * f) / 2
    for side in (-1, 1):
        x0 = 0.005 if side > 0 else -leaf - 0.005  # each leaf's left edge (a small gap in the middle)
        m.add(WOOD, *block(x0, mid, 0.0, x0 + leaf, mid + 0.05, h * 0.55))
        m.add(WOOD, *block(x0, mid, h * 0.55, x0 + leaf, mid + 0.05, h - f))
        m.add(GLASS, *block(x0 + 0.1, mid - 0.006, h * 0.6, x0 + leaf - 0.1, mid, h - f - 0.12))
        hx = 0.08 * side
        m.add(BRASS, *block(hx - 0.02, mid - 0.07, 1.0, hx + 0.02, mid, 1.3))


def _door_glass(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.06
    _frame(m, ALU, w, h, d, f, bottom=False)
    mid = d * 0.5
    m.add(ALU, *block(-w / 2 + f, mid, 0.0, w / 2 - f, mid + 0.04, 0.12))  # kick rail
    m.add(ALU, *block(-w / 2 + f, mid, h - f - 0.08, w / 2 - f, mid + 0.04, h - f))
    m.add(GLASS, *block(-w / 2 + f, mid + 0.015, 0.12, w / 2 - f, mid + 0.025, h - f - 0.08))
    m.add(ALU, *block(w / 2 - f - 0.12, mid - 0.06, 0.8, w / 2 - f - 0.09, mid, 1.4))  # a pull bar


def _door_shutter(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.08
    _frame(m, DARK, w, h, d, f, bottom=False)
    mid = d * 0.4
    m.add(DARK, *block(-w / 2 + f, mid - 0.02, h - 0.4, w / 2 - f, d - 0.02, h - f))  # the roll's box
    k = 0
    z = 0.0
    while z < h - 0.4:
        top = min(z + 0.08, h - 0.4)
        m.add((150, 154, 160) if k % 2 else (128, 132, 138), *block(-w / 2 + f, mid + (0.0 if k % 2 else 0.012), z,
                                                                   w / 2 - f, mid + 0.03, top))
        z, k = top, k + 1


def _window_casement(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.06
    _frame(m, WHITE_FRAME, w, h, d, f)
    mid = d * 0.5
    m.add(GLASS, *block(-w / 2 + f, mid, f, w / 2 - f, mid + 0.01, h - f))
    m.add(WHITE_FRAME, *block(-0.025, mid - 0.025, f, 0.025, mid + 0.035, h - f))  # the meeting stiles
    if h > 1.0:
        m.add(WHITE_FRAME, *block(-w / 2 + f, mid - 0.02, h * 0.72, w / 2 - f, mid + 0.03, h * 0.72 + 0.05))
    _sill(m, w)


def _window_sliding(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.05
    _frame(m, DARK, w, h, d, f)
    mid = d * 0.5
    m.add(GLASS, *block(-w / 2 + f, mid - 0.03, f, f / 2 + 0.03, mid - 0.02, h - f))
    m.add(GLASS, *block(-f / 2 - 0.03, mid + 0.02, f, w / 2 - f, mid + 0.03, h - f))
    m.add(DARK, *block(-0.03, mid - 0.04, f, 0.03, mid + 0.04, h - f))  # where the panes meet
    _sill(m, w)


def _window_louvre(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.05
    _frame(m, ALU, w, h, d, f)
    mid = d * 0.5
    z = f + 0.02
    while z + 0.1 < h - f:  # tilted glass blades
        blade = Polygon([(mid - 0.05, z), (mid + 0.05, z + 0.03), (mid + 0.05, z + 0.042), (mid - 0.05, z + 0.012)])
        m.add(GLASS, *side_profile(blade, -w / 2 + f, w / 2 - f))
        z += 0.1
    _sill(m, w)


def _window_arched(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.07
    outer = Polygon(opening_outline("window_arched", w, h))
    inner = outer.buffer(-f, join_style=2)
    m.add(WHITE_FRAME, *front_profile(outer.difference(inner), 0.02, max(0.06, d - 0.01)))
    mid = d * 0.5
    m.add(GLASS, *front_profile(inner, mid, mid + 0.01))
    m.add(WHITE_FRAME, *block(-0.025, mid - 0.025, f, 0.025, mid + 0.035, max(f + 0.1, h - w / 2)))
    m.add(WHITE_FRAME, *block(-w / 2 + f, mid - 0.02, h - w / 2 - 0.025, w / 2 - f, mid + 0.03, h - w / 2 + 0.025))
    _sill(m, w)


def _window_shop(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.07
    _frame(m, ALU, w, h, d, f)
    mid = d * 0.5
    m.add(GLASS, *block(-w / 2 + f, mid, f, w / 2 - f, mid + 0.01, h - f))
    panes = max(1, int(round(w / 1.5)))
    for k in range(1, panes):
        x = -w / 2 + k * w / panes
        m.add(ALU, *block(x - 0.03, mid - 0.03, f, x + 0.03, mid + 0.04, h - f))
    m.add(ALU, *block(-w / 2 + f, mid - 0.03, h - 0.55, w / 2 - f, mid + 0.04, h - 0.5))  # transom bar


# =========================================================================== more stairs, lifts, pillars
def _rail(m: _Mesh, p0, p1, height=0.9, colour=RAIL, size=0.05):
    """A handrail *height* over the line p0 -> p1 (points on the treads), on posts about 1.2 m apart (none when
    *height* is 0); *size*: the handrail's thickness (posts 0.8 of it)."""
    if height <= 0:
        return
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    k = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / 1.2)))
    pp = size * 0.4
    for i in range(k + 1):
        q = p0 + (p1 - p0) * i / k
        m.add(colour, *block(q[0] - pp, q[1] - pp, q[2], q[0] + pp, q[1] + pp, q[2] + height))
    m.add(colour, *_beam(p0 + (0, 0, height), p1 + (0, 0, height), size))


def _stairs_u(m: _Mesh, v):
    w, g, rh, rs = v["width"], v["going"], v["rail_h"], v["rail"]
    n, r = _steps_of(v)
    n1 = n // 2
    gap = 0.1
    xl0, xl1, xr0, xr1 = -w - gap / 2, -gap / 2, gap / 2, w + gap / 2
    for i in range(n1):  # the first flight (left) climbs away from you
        m.add(CONCRETE, *block(xl0, i * g, 0.0, xl1, (i + 1) * g, (i + 1) * r))
    y0 = n1 * g
    m.add(CONCRETE, *block(xl0, y0, 0.0, xr1, y0 + w, n1 * r))  # the landing across both flights
    for k in range(n - n1):  # the second flight (right) comes back towards you
        m.add(CONCRETE, *block(xr0, y0 - (k + 1) * g, 0.0, xr1, y0 - k * g, (n1 + k + 1) * r))
    _rail(m, (xl0 + 0.05, g / 2, r), (xl0 + 0.05, y0 - g / 2, n1 * r), rh, size=rs)
    _rail(m, (xl0 + 0.05, y0 + w - 0.05, n1 * r), (xr1 - 0.05, y0 + w - 0.05, n1 * r), rh, size=rs)
    _rail(m, (xr1 - 0.05, y0 - g / 2, (n1 + 1) * r), (xr1 - 0.05, y0 - (n - n1 - 0.5) * g, n * r), rh, size=rs)


def _stairs_entrance(m: _Mesh, v):
    w, g, land, sw = v["width"], v["going"], v["landing"], v["side"]
    n, r = _steps_of(v)
    for i in range(n):
        m.add(STONE, *block(-w / 2, i * g, 0.0, w / 2, (i + 1) * g, (i + 1) * r))
    m.add(STONE, *block(-w / 2, n * g, 0.0, w / 2, n * g + land, n * r))  # the landing
    top, end = n * r + 0.25, n * g + land
    cheek = Polygon([(0.0, 0.0), (end, 0.0), (end, top), (n * g, top), (0.0, r + 0.25)])
    for sx in (-1, 1) if sw > 0 else ():  # low side walls
        m.add(CONCRETE, *side_profile(cheek, *sorted((sx * w / 2, sx * (w / 2 + sw)))))


def _ramp(m: _Mesh, v):
    w, h = v["width"], v["height"]
    run, land = h * v["slope"], 1.5
    m.add(CONCRETE, *side_profile(Polygon([(0.0, 0.0), (run + land, 0.0), (run + land, h), (run, h), (0.0, 0.02)]),
                                  -w / 2, w / 2))
    for sx in (-1, 1):
        x = sx * (w / 2 - 0.05)
        _rail(m, (x, 0.3, 0.02 + 0.3 * h / run), (x, run, h), v["rail_h"], size=v["rail"])
        _rail(m, (x, run, h), (x, run + land - 0.05, h), v["rail_h"], size=v["rail"])


def _travelator(m: _Mesh, v):
    w, L = v["width"], v["length"]
    h0, half = 0.12, w / 2 + 0.15
    m.add(STEEL, *block(-half, 0.0, 0.0, half, L, h0))
    m.add(DARK, *block(-w / 2, 0.15, h0, w / 2, L - 0.15, h0 + 0.02))  # the belt and its comb plates
    line = [(0.3, h0 + 0.05), (L - 0.3, h0 + 0.05)]
    for side in (-1, 1):
        x = side * (w / 2 + 0.08)
        m.add(GLASS, *side_profile(_band(line, 0.9), x - 0.012, x + 0.012))
        m.add(RAIL, *side_profile(_band([(y, z + 0.9) for y, z in line], 0.08), x - 0.05, x + 0.05))
    for y in (0.6, L - 1.0):
        m.add((230, 190, 40), *prism(Polygon([(0.0, y + 0.5), (-0.25, y), (0.25, y)]), h0 + 0.02, h0 + 0.03))


def _lift_glass(m: _Mesh, v):
    w, d, h = v["width"], v["depth"], v["height"]
    p = 0.1
    m.add(DARK, *block(-w / 2, 0.0, 0.0, w / 2, d, 0.15))
    for x in (-w / 2, w / 2 - p):
        for y in (0.0, d - p):
            m.add(STEEL, *block(x, y, 0.15, x + p, y + p, h))
    m.add(STEEL, *block(-w / 2 - 0.05, -0.05, h, w / 2 + 0.05, d + 0.05, h + 0.4))  # the head, with the machine
    for sx in (-1, 1):  # glass sides and back
        x = sx * (w / 2 - 0.04)
        m.add(GLASS, *block(x - 0.01, p, 0.15, x + 0.01, d - p, h))
    m.add(GLASS, *block(-w / 2 + p, d - 0.05, 0.15, w / 2 - p, d - 0.03, h))
    m.add(GLASS, *block(-w / 2 + p, 0.03, 2.35, w / 2 - p, 0.05, h))  # the front, over the doors
    m.add(STEEL, *block(-w / 2 + p, 0.0, 2.25, w / 2 - p, 0.06, 2.35))
    for x0, x1 in ((-w / 2 + p, -0.005), (0.005, w / 2 - p)):  # the landing doors
        m.add(STEEL, *block(x0, 0.0, 0.15, x1, 0.03, 2.25))
    z = round(h * 0.45, 2)  # the car, half way up
    if z + 2.5 < h:
        m.add(STEEL, *block(-w / 2 + p + 0.03, p + 0.03, z, w / 2 - p - 0.03, d - p - 0.03, z + 0.12))
        m.add(DARK, *block(-w / 2 + p + 0.03, p + 0.03, z + 2.3, w / 2 - p - 0.03, d - p - 0.03, z + 2.4))
        m.add(DARK, *block(-w / 2 + p + 0.03, d - p - 0.08, z + 0.12, w / 2 - p - 0.03, d - p - 0.03, z + 2.3))


def _lift_core(m: _Mesh, v):
    w, d, n, fh = v["width"], v["depth"], int(round(v["floors"])), v["floor_height"]
    m.add(CONCRETE, *block(-w / 2, 0.0, 0.0, w / 2, d, n * fh + 1.2))  # the shaft and its machine room
    for k in range(n):
        z = k * fh
        m.add(DARK, *block(-0.65, -0.04, z, 0.65, 0.0, z + 2.25))  # the door surround
        for x0, x1 in ((-0.55, -0.005), (0.005, 0.55)):
            m.add(STEEL, *block(x0, -0.05, z, x1, -0.04, z + 2.15))
        m.add(BRASS, *block(0.75, -0.03, z + 1.0, 0.85, 0.0, z + 1.2))  # the call buttons


def _pillar_octagon(m: _Mesh, v):
    d, h = v["diameter"], v["height"]
    r = d / 2 / math.cos(math.pi / 8)  # *d* across the flats
    m.add(STONE, *_turned(frustum(r * 1.35, r * 1.35, 0.0, 0.2, 8), math.pi / 8))
    m.add(CONCRETE, *_turned(frustum(r, r, 0.2, h - 0.15, 8), math.pi / 8))
    m.add(STONE, *_turned(frustum(r * 1.25, r * 1.25, h - 0.15, h, 8), math.pi / 8))


def _arcade(m: _Mesh, v):
    import shapely.ops

    n, s, h = int(round(v["count"])), v["spacing"], v["height"]
    pier = min(0.6, s * 0.25)
    span, t = n * s, 0.5
    band = box(-span / 2 - pier / 2, 0.0, span / 2 + pier / 2, h)
    arches = [Polygon(opening_outline("window_arched", s - pier, h - 0.7) + (-span / 2 + (i + 0.5) * s, 0.0))
              for i in range(n)]
    m.add(PLASTER, *front_profile(band.difference(shapely.ops.unary_union(arches)), -t / 2, t / 2))
    m.add(STONE, *block(-span / 2 - pier / 2 - 0.12, -t / 2 - 0.12, h, span / 2 + pier / 2 + 0.12, t / 2 + 0.12,
                        h + 0.25))  # the cornice
    for i in range(n + 1):  # plinths under the piers
        x = -span / 2 + i * s
        m.add(STONE, *block(x - pier / 2 - 0.05, -t / 2 - 0.05, 0.0, x + pier / 2 + 0.05, t / 2 + 0.05, 0.3))


# =========================================================================== more doors and windows
def _door_sliding(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.05
    _frame(m, DARK, w, h, d, f, bottom=False)
    mid = d * 0.5
    m.add(DARK, *block(-w / 2 + f, 0.02, 0.0, w / 2 - f, max(0.06, d - 0.01), 0.03))  # the track
    for x0, x1, y in ((-w / 2 + f, 0.03, mid - 0.03), (-0.03, w / 2 - f, mid + 0.02)):  # two leaves, one behind
        m.add(GLASS, *block(x0 + 0.05, y + 0.003, 0.11, x1 - 0.05, y + 0.007, h - f - 0.05))
        m.add(DARK, *block(x0, y, 0.03, x0 + 0.05, y + 0.01, h - f))
        m.add(DARK, *block(x1 - 0.05, y, 0.03, x1, y + 0.01, h - f))
        m.add(DARK, *block(x0 + 0.05, y, 0.03, x1 - 0.05, y + 0.01, 0.11))
        m.add(DARK, *block(x0 + 0.05, y, h - f - 0.05, x1 - 0.05, y + 0.01, h - f))
    m.add(ALU, *block(-0.13, mid - 0.06, 0.9, -0.1, mid - 0.03, 1.3))  # a handle


def _door_arched(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.08
    outer = Polygon(opening_outline("door_arched", w, h))
    inner = outer.buffer(-f, join_style=2).union(box(-w / 2 + f, -0.01, w / 2 - f, f + 0.05)).intersection(outer)
    m.add(WOOD_DARK, *front_profile(outer.difference(inner), 0.02, max(0.06, d - 0.01)))
    mid = d * 0.5
    m.add(WOOD, *front_profile(inner, mid, mid + 0.05))
    k = max(2, int(round((w - 2 * f) / 0.15)))
    for i in range(1, k):  # the joints between the planks
        x = -w / 2 + f + i * (w - 2 * f) / k
        strip = inner.intersection(box(x - 0.008, 0.0, x + 0.008, h))
        if strip.geom_type == "Polygon" and strip.area > 1e-6:
            m.add(WOOD_DARK, *front_profile(strip, mid - 0.006, mid))
    spring = max(0.05, h - w / 2)
    for z in (0.35, max(0.5, min(h * 0.5, spring - 0.15))):  # iron straps
        m.add(DARK, *block(-w / 2 + f, mid - 0.012, z, w / 2 - f - 0.02, mid, z + 0.05))
    m.add(BRASS, *block(w / 2 - f - 0.2, mid - 0.06, 1.0, w / 2 - f - 0.14, mid, 1.08))


def _door_garage(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.06
    _frame(m, WHITE_FRAME, w, h, d, f, bottom=False)
    mid = d * 0.5
    k = max(3, int(round(h / 0.55)))
    ph = (h - f) / k
    for i in range(k):
        z0 = i * ph
        m.add((228, 228, 222) if i % 2 == 0 else (216, 216, 210), *block(-w / 2 + f, mid, z0, w / 2 - f, mid + 0.04, z0 + ph))
        if i:  # the joint between two panels
            m.add(DARK, *block(-w / 2 + f, mid - 0.004, z0 - 0.008, w / 2 - f, mid, z0 + 0.008))
    z0 = (k - 1) * ph
    nw = max(2, int((w - 2 * f) / 0.7))
    for j in range(nw):  # a row of small windows in the top panel
        xc = -w / 2 + f + (j + 0.5) * (w - 2 * f) / nw
        m.add(GLASS, *block(xc - 0.18, mid - 0.004, z0 + ph * 0.3, xc + 0.18, mid, z0 + ph * 0.7))
    m.add(DARK, *block(-0.15, mid - 0.04, 0.3, 0.15, mid, 0.34))  # the handle


def _window_round(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.07
    outer = Polygon(opening_outline("window_round", w, h))
    inner = outer.buffer(-f, join_style=2)
    m.add(WHITE_FRAME, *front_profile(outer.difference(inner), 0.02, max(0.06, d - 0.01)))
    mid = d * 0.5
    m.add(GLASS, *front_profile(inner, mid, mid + 0.01))
    m.add(WHITE_FRAME, *block(-0.02, mid - 0.02, f, 0.02, mid + 0.03, h - f))  # the cross bars
    m.add(WHITE_FRAME, *block(-w / 2 + f, mid - 0.02, h / 2 - 0.02, w / 2 - f, mid + 0.03, h / 2 + 0.02))


def _window_picture(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.045
    _frame(m, DARK, w, h, d, f)
    mid = d * 0.5
    vent = min(0.35, h * 0.25)
    m.add(GLASS, *block(-w / 2 + f, mid, f, w / 2 - f, mid + 0.01, h - f))
    m.add(DARK, *block(-w / 2 + f, mid - 0.02, vent, w / 2 - f, mid + 0.03, vent + 0.04))  # over the vent
    _sill(m, w)


def _window_awning(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.05
    _frame(m, WHITE_FRAME, w, h, d, f)
    mid = d * 0.5
    k = min(0.3, 0.25 * h)  # how far its bottom is pushed out
    top, bot = h - f, f + 0.03
    glass = Polygon([(mid, top), (mid + 0.012, top), (mid - k + 0.012, bot), (mid - k, bot)])
    m.add(GLASS, *side_profile(glass, -w / 2 + f + 0.04, w / 2 - f - 0.04))
    stile = Polygon([(mid - 0.01, top), (mid + 0.03, top), (mid - k + 0.03, bot), (mid - k - 0.01, bot)])
    for x0 in (-w / 2 + f, w / 2 - f - 0.04):
        m.add(WHITE_FRAME, *side_profile(stile, x0, x0 + 0.04))
    m.add(WHITE_FRAME, *block(-w / 2 + f, mid - k - 0.015, bot, w / 2 - f, mid - k + 0.035, bot + 0.05))
    _sill(m, w)


def _window_breeze(m: _Mesh, v):
    w, h, d = v["width"], v["height"], v["depth"]
    nx, nz = max(1, round(w / 0.3)), max(1, round(h / 0.3))
    cw, ch = w / nx, h / nz
    r = 0.34 * min(cw, ch)
    holes = []
    for i in range(nx):
        for j in range(nz):
            cx, cz = -w / 2 + (i + 0.5) * cw, (j + 0.5) * ch
            holes.append([(cx, cz - r), (cx + r, cz), (cx, cz + r), (cx - r, cz)])
    screen = Polygon([(-w / 2, 0.0), (w / 2, 0.0), (w / 2, h), (-w / 2, h)], holes)
    m.add((238, 236, 228), *front_profile(screen, 0.02, max(0.08, d - 0.02)))


# =========================================================================== balconies (hung on a wall)
def _slab(m: _Mesh, w, D):
    m.add(CONCRETE, *block(-w / 2, -D, -0.2, w / 2, 0.0, 0.0))


def _balcony_glass(m: _Mesh, v):
    w, D = v["width"], v["depth"]
    _slab(m, w, D)
    top = 1.1
    m.add(GLASS, *block(-w / 2 + 0.05, -D + 0.03, 0.0, w / 2 - 0.05, -D + 0.05, top - 0.05))
    m.add(STEEL, *block(-w / 2 + 0.02, -D + 0.01, top - 0.05, w / 2 - 0.02, -D + 0.07, top))
    for sx in (-1, 1):
        x = sx * (w / 2 - 0.05)
        m.add(GLASS, *block(x - 0.01, -D + 0.07, 0.0, x + 0.01, -0.02, top - 0.05))
        m.add(STEEL, *block(x - 0.03, -D + 0.07, top - 0.05, x + 0.03, -0.01, top))


def _balcony_rail(m: _Mesh, v):
    w, D = v["width"], v["depth"]
    _slab(m, w, D)
    top = 1.1
    sides = [((-w / 2 + 0.04, -D + 0.04), (w / 2 - 0.04, -D + 0.04)),
             ((-w / 2 + 0.04, -0.03), (-w / 2 + 0.04, -D + 0.04)), ((w / 2 - 0.04, -D + 0.04), (w / 2 - 0.04, -0.03))]
    for (x0, y0), (x1, y1) in sides:
        p0, p1 = np.array([x0, y0, 0.0]), np.array([x1, y1, 0.0])
        m.add(RAIL, *_beam(p0 + (0, 0, top - 0.03), p1 + (0, 0, top - 0.03), 0.05))  # the top rail
        m.add(RAIL, *_beam(p0 + (0, 0, 0.1), p1 + (0, 0, 0.1), 0.03))
        k = max(1, int(np.linalg.norm(p1 - p0) / 0.12))
        for i in range(k + 1):  # balusters
            q = p0 + (p1 - p0) * i / k
            m.add(RAIL, *block(q[0] - 0.01, q[1] - 0.01, 0.0, q[0] + 0.01, q[1] + 0.01, top - 0.05))


def _canopy(m: _Mesh, v):
    w, D = v["width"], v["depth"]
    m.add(GLASS, *block(-w / 2, -D, 0.0, w / 2, 0.0, 0.025))
    m.add(STEEL, *block(-w / 2, -D, 0.025, w / 2, -D + 0.06, 0.08))  # its front edge
    k = max(2, int(math.ceil(w / 1.5)) + 1)
    for i in range(k):
        x = -w / 2 + 0.1 + i * (w - 0.2) / (k - 1)
        m.add(STEEL, *block(x - 0.03, -D + 0.06, 0.025, x + 0.03, 0.0, 0.08))  # a bracket
        m.add(STEEL, *block(x - 0.06, -0.02, 0.82, x + 0.06, 0.0, 0.98))  # a plate on the wall
        m.add(STEEL, *_beam((x, -0.03, 0.9), (x, -D + 0.12, 0.08), 0.03))  # its tie rod


def _awning(m: _Mesh, v):
    w, D = v["width"], v["depth"]
    drop = 0.6 * D
    cloth = Polygon([(0.0, 0.0), (-D, -drop), (-D - 0.02, -drop), (-D - 0.02, -drop - 0.25), (-D, -drop - 0.25),
                     (-D, -drop - 0.02), (0.0, -0.02)])  # the slope and its valance, in (y, z)
    k = max(1, int(round(w / 0.3)))
    for i in range(k):
        x0 = -w / 2 + i * w / k
        m.add((196, 58, 52) if i % 2 == 0 else (240, 232, 214), *side_profile(cloth, x0, x0 + w / k))
    m.add(ALU, *block(-w / 2 - 0.03, -0.06, -0.04, w / 2 + 0.03, 0.0, 0.03))  # the roller bar on the wall
    for sx in (-1, 1):
        x = sx * (w / 2 - 0.03)
        m.add(ALU, *_beam((x, -0.01, -drop - 0.3), (x, -D + 0.05, -drop - 0.03), 0.03))  # the arms


def _sunshade(m: _Mesh, v):
    w, D = v["width"], v["depth"]
    k = max(2, int(D / 0.15))
    for j in range(k):  # slats along the wall, one behind another
        y = -0.12 - j * (D - 0.12) / k
        m.add(ALU, *block(-w / 2, y - 0.08, 0.0, w / 2, y, 0.025))
    b = max(2, int(math.ceil(w / 1.5)) + 1)
    for i in range(b):
        x = -w / 2 + 0.05 + i * (w - 0.1) / (b - 1)
        m.add(DARK, *block(x - 0.025, -D, 0.025, x + 0.025, 0.0, 0.12))  # brackets


def _ac_unit(m: _Mesh, v):
    W = v["width"]
    H, Dp = 0.69 * W, 0.36 * W
    m.add(WHITE_FRAME, *block(-W / 2, -Dp - 0.1, 0.0, W / 2, -0.1, H))
    m.add(DARK, *front_profile(circle(-W * 0.12, H / 2, H * 0.36, 24), -Dp - 0.11, -Dp - 0.1))  # the fan grille
    m.add(ALU, *front_profile(circle(-W * 0.12, H / 2, H * 0.08, 12), -Dp - 0.115, -Dp - 0.11))
    for x in (-W / 2 + 0.1, W / 2 - 0.1):  # wall brackets
        m.add(DARK, *block(x - 0.02, -Dp - 0.15, -0.04, x + 0.02, 0.0, 0.0))
        m.add(DARK, *_beam((x, -0.025, -0.4), (x, -Dp - 0.05, -0.04), 0.03))


# =========================================================================== outdoor
def _ellipsoid(cx, cy, cz, rx, ry, rz, n_lon=14, n_lat=8):
    """A closed ellipsoid (a tree's crown, a bush), facing outwards."""
    V = [(cx, cy, cz - rz)]
    for i in range(1, n_lat):
        t = -math.pi / 2 + math.pi * i / n_lat
        for j in range(n_lon):
            a = 2 * math.pi * j / n_lon
            V.append((cx + rx * math.cos(t) * math.cos(a), cy + ry * math.cos(t) * math.sin(a), cz + rz * math.sin(t)))
    V.append((cx, cy, cz + rz))
    top = len(V) - 1

    def at(i, j):
        return 1 + (i - 1) * n_lon + j % n_lon

    F = []
    for j in range(n_lon):
        F.append((0, at(1, j + 1), at(1, j)))
        for i in range(1, n_lat - 1):
            a, b, c, d = at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)
            F += [(a, b, c), (a, c, d)]
        F.append((at(n_lat - 1, j), at(n_lat - 1, j + 1), top))
    return np.asarray(V, float), np.asarray(F, np.int64)


def _tree_round(m: _Mesh, v):
    h = v["height"]
    d = min(v["crown"], h * 0.9)
    m.add(WOOD_DARK, *frustum(0.06 + 0.035 * d, 0.07, 0.0, h - d * 0.55, 10))
    cz = h - d / 2
    m.add(LEAF, *_ellipsoid(0.0, 0.0, cz, d / 2, d / 2, d * 0.45))
    m.add(LEAF_LIGHT, *_ellipsoid(d * 0.18, -d * 0.14, cz + d * 0.1, d * 0.32, d * 0.32, d * 0.3))
    m.add(LEAF_DARK, *_ellipsoid(-d * 0.2, d * 0.12, cz - d * 0.06, d * 0.3, d * 0.3, d * 0.28))


def _tube(centres, radii, n=10):
    """A closed round piece through horizontal rings at *centres* (bottom to top) with *radii* (a bent trunk)."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    k = len(centres)
    V = [np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, c[2])]) for c, r in zip(centres, radii)]
    V.append(np.array([centres[0], centres[-1]], float))
    i = np.arange(n)
    j = (i + 1) % n
    F = []
    for s in range(k - 1):
        lo, hi = s * n, (s + 1) * n
        F += [np.column_stack([lo + i, lo + j, hi + j]), np.column_stack([lo + i, hi + j, hi + i])]
    c0, c1 = k * n, k * n + 1
    F += [np.column_stack([np.full(n, c0), j, i]), np.column_stack([np.full(n, c1), (k - 1) * n + i, (k - 1) * n + j])]
    return np.vstack(V), np.vstack(F)


def _tree_palm(m: _Mesh, v):
    h = v["height"]
    lean = 0.06 * h
    zs = np.linspace(0.0, h, 9)
    m.add(WOOD_DARK, *_tube([(lean * (z / h) ** 2, 0.0, z) for z in zs], [0.2 - 0.07 * z / h for z in zs]))
    top = np.array([lean, 0.0, h])
    for k in range(9):
        a = 2 * math.pi * k / 9 + 0.3
        out = np.array([math.cos(a), math.sin(a), 0.0])
        p1 = top + out * 1.3 + (0, 0, 0.35)
        p2 = top + out * 2.6 - (0, 0, 0.5)
        m.add((70, 128, 56), *_beam(top, p1, 0.5, 0.03))
        m.add((70, 128, 56), *_beam(p1, p2, 0.4, 0.03))
    for k in range(3):  # coconuts
        a = 2 * math.pi * k / 3
        m.add((120, 92, 40), *_ellipsoid(top[0] + 0.2 * math.cos(a), 0.2 * math.sin(a), h - 0.25, 0.13, 0.13, 0.15,
                                         8, 5))


def _shrub(m: _Mesh, v):
    s = v["size"]
    m.add(LEAF, *_ellipsoid(0.0, 0.0, s * 0.38, s / 2, s / 2, s * 0.38))
    m.add(LEAF_LIGHT, *_ellipsoid(s * 0.18, -s * 0.1, s * 0.5, s * 0.28, s * 0.28, s * 0.25))
    m.add(LEAF_DARK, *_ellipsoid(-s * 0.2, s * 0.12, s * 0.42, s * 0.26, s * 0.26, s * 0.24))


def _fence(m: _Mesh, v):
    L, H = v["length"], v["height"]
    n = max(1, int(math.ceil(L / 2.0)))
    for i in range(n + 1):
        x = -L / 2 + i * L / n
        m.add(WHITE_FRAME, *block(x - 0.05, -0.05, 0.0, x + 0.05, 0.05, H + 0.1))
    for z in (0.25, H - 0.3):
        m.add(WHITE_FRAME, *block(-L / 2, -0.09, z, L / 2, -0.05, z + 0.08))
    k = max(2, int(L / 0.15))
    for i in range(k):
        x = -L / 2 + (i + 0.5) * L / k
        m.add(WHITE_FRAME, *front_profile(Polygon([(x - 0.04, 0.05), (x + 0.04, 0.05), (x + 0.04, H - 0.06),
                                                   (x, H), (x - 0.04, H - 0.06)]), -0.11, -0.09))


def _boundary_wall(m: _Mesh, v):
    L, H = v["length"], v["height"]
    m.add(PLASTER, *block(-L / 2, -0.1, 0.0, L / 2, 0.1, H - 0.08))
    m.add(STONE, *block(-L / 2, -0.14, H - 0.08, L / 2, 0.14, H))  # the coping
    n = max(1, int(math.ceil(L / 3.0)))
    for i in range(n + 1):
        x = -L / 2 + i * L / n
        m.add(CONCRETE, *block(x - 0.2, -0.2, 0.0, x + 0.2, 0.2, H + 0.15))
        m.add(STONE, *block(x - 0.25, -0.25, H + 0.15, x + 0.25, 0.25, H + 0.23))


def _gate(m: _Mesh, v):
    w, H = v["width"], v["height"]
    for sx in (-1, 1):
        x0 = sx * w / 2
        m.add(CONCRETE, *block(x0, -0.22, 0.0, x0 + sx * 0.45, 0.22, H + 0.3))
        m.add(STONE, *block(x0 - sx * 0.05, -0.27, H + 0.3, x0 + sx * 0.5, 0.27, H + 0.4))
        xa, xb = sorted((sx * 0.01, sx * (w / 2 - 0.02)))  # a leaf
        for z in (0.08, H - 0.08):
            m.add(DARK, *block(xa, -0.03, z - 0.04, xb, 0.03, z + 0.04))
        k = max(2, int((xb - xa) / 0.12))
        for i in range(k + 1):
            x = xa + 0.02 + i * (xb - xa - 0.04) / k
            m.add(DARK, *block(x - 0.012, -0.012, 0.04, x + 0.012, 0.012, H - 0.04))


def _street_lamp(m: _Mesh, v):
    h = v["height"]
    m.add(DARK, *frustum(0.13, 0.12, 0.0, 0.6, 12))
    m.add(DARK, *frustum(0.08, 0.05, 0.6, h, 12))
    m.add(DARK, *_beam((0.0, 0.0, h - 0.1), (0.0, -1.2, h + 0.15), 0.06))  # the arm, reaching out towards you
    m.add(DARK, *block(-0.15, -1.6, h + 0.08, 0.15, -1.0, h + 0.22))
    m.add(LIGHT, *block(-0.12, -1.55, h + 0.04, 0.12, -1.05, h + 0.08))


def _bench(m: _Mesh, v):
    L = v["length"]
    for sx in (-1, 1):  # cast-iron ends
        x = sx * (L / 2 - 0.15)
        m.add(DARK, *block(x - 0.03, 0.02, 0.0, x + 0.03, 0.08, 0.42))
        m.add(DARK, *block(x - 0.03, 0.42, 0.0, x + 0.03, 0.48, 0.9))
        m.add(DARK, *block(x - 0.03, 0.02, 0.38, x + 0.03, 0.48, 0.42))
        m.add(DARK, *block(x - 0.03, 0.0, 0.62, x + 0.03, 0.42, 0.66))  # the arm rest
        m.add(DARK, *block(x - 0.03, 0.0, 0.42, x + 0.03, 0.06, 0.62))
    for i in range(4):  # seat slats
        y = 0.03 + i * 0.11
        m.add(WOOD, *block(-L / 2, y, 0.42, L / 2, y + 0.09, 0.45))
    for z in (0.5, 0.63, 0.76):  # back slats
        m.add(WOOD, *block(-L / 2, 0.48, z, L / 2, 0.51, z + 0.09))


def _planter(m: _Mesh, v):
    w, h = v["width"], v["height"]
    m.add(CONCRETE, *block(-w / 2, -w / 2, 0.0, w / 2, w / 2, h))
    m.add(SOIL, *block(-w / 2 + 0.06, -w / 2 + 0.06, h, w / 2 - 0.06, w / 2 - 0.06, h + 0.02))
    m.add(LEAF, *_ellipsoid(0.0, 0.0, h + w * 0.3, w * 0.42, w * 0.42, w * 0.32))
    m.add(LEAF_LIGHT, *_ellipsoid(w * 0.12, -w * 0.1, h + w * 0.42, w * 0.22, w * 0.22, w * 0.2))


def _pergola(m: _Mesh, v):
    w, d, h = v["width"], v["depth"], v["height"]
    for x in (-w / 2, w / 2):
        for y in (0.0, d):
            m.add(WOOD, *block(x - 0.08, y - 0.08, 0.0, x + 0.08, y + 0.08, h))
    for y in (0.0, d):
        m.add(WOOD_DARK, *block(-w / 2 - 0.3, y - 0.06, h, w / 2 + 0.3, y + 0.06, h + 0.2))
    k = max(2, int(w / 0.5))
    for i in range(k + 1):
        x = -w / 2 + i * w / k
        m.add(WOOD, *block(x - 0.03, -0.3, h + 0.2, x + 0.03, d + 0.3, h + 0.32))


def _car(m: _Mesh, v):
    L, W = v["length"], v["width"]
    paint = (150, 30, 36)
    body = Polygon([(0.05, 0.3), (0.0, 0.55), (0.1, 0.75), (L * 0.28, 0.85), (L * 0.42, 1.4), (L * 0.78, 1.42),
                    (L * 0.92, 0.9), (L, 0.85), (L, 0.35), (L - 0.05, 0.3)])
    m.add(paint, *side_profile(body, -W / 2, W / 2))
    side = Polygon([(L * 0.45, 0.95), (L * 0.76, 0.95), (L * 0.765, 1.36), (L * 0.455, 1.35)])
    for x0, x1 in ((W / 2, W / 2 + 0.01), (-W / 2 - 0.01, -W / 2)):
        m.add(GLASS, *side_profile(side, x0, x1))
    for (y0, z0), (y1, z1) in (((L * 0.28, 0.85), (L * 0.42, 1.4)), ((L * 0.78, 1.42), (L * 0.92, 0.9))):
        t = np.array([y1 - y0, z1 - z0]) / math.hypot(y1 - y0, z1 - z0)
        out = np.array([-t[1], t[0]]) if y1 > y0 and z1 > z0 else np.array([t[1], -t[0]])
        a, b = np.array([y0, z0]) + t * 0.06, np.array([y1, z1]) - t * 0.06
        pane = Polygon([a + out * 0.004, b + out * 0.004, b + out * 0.016, a + out * 0.016])
        m.add(GLASS, *side_profile(pane, -W / 2 + 0.1, W / 2 - 0.1))
    for y in (L * 0.18, L * 0.8):
        for sx in (-1, 1):
            xa, xb = sorted((sx * (W / 2 - 0.2), sx * (W / 2 + 0.01)))
            m.add(DARK, *side_profile(circle(y, 0.32, 0.32, 16), xa, xb))
            xa, xb = sorted((sx * (W / 2 + 0.01), sx * (W / 2 + 0.02)))
            m.add(ALU, *side_profile(circle(y, 0.32, 0.16, 12), xa, xb))
    for sx in (-1, 1):
        m.add(LIGHT, *block(sx * (W / 2 - 0.35) - 0.15, -0.005, 0.58, sx * (W / 2 - 0.35) + 0.15, 0.05, 0.68))


def _water_tank(m: _Mesh, v):
    d, h, st = v["diameter"], v["height"], v["stand"]
    r = d / 2
    if st > 0.05:
        a = r * 0.75
        for x in (-a, a):
            for y in (-a, a):
                m.add(DARK, *block(x - 0.04, y - 0.04, 0.0, x + 0.04, y + 0.04, st))
        m.add(DARK, *block(-r - 0.05, -r - 0.05, st - 0.08, r + 0.05, r + 0.05, st))
    m.add((198, 202, 208), *frustum(r, r, st, st + h, 24))
    m.add((198, 202, 208), *frustum(r * 0.96, r * 0.3, st + h, st + h + 0.15, 24))
    m.add((198, 202, 208), *frustum(r * 0.3, r * 0.3, st + h + 0.15, st + h + 0.25, 16))


BUILDERS = {
    "stairs_straight": _stairs_straight, "stairs_l": _stairs_l, "stairs_spiral": _stairs_spiral,
    "stairs_open": _stairs_open, "ladder": _ladder,
    "escalator": _escalator, "escalator_pair": _escalator_pair,
    "pillar_round": _pillar_round, "pillar_square": _pillar_square, "pillar_classical": _pillar_classical,
    "colonnade": _colonnade,
    "door_panel": _door_panel, "door_double": _door_double, "door_glass": _door_glass, "door_shutter": _door_shutter,
    "window_casement": _window_casement, "window_sliding": _window_sliding, "window_louvre": _window_louvre,
    "window_arched": _window_arched, "window_shop": _window_shop,
    "stairs_u": _stairs_u, "stairs_entrance": _stairs_entrance, "ramp": _ramp, "travelator": _travelator,
    "lift_glass": _lift_glass, "lift_core": _lift_core, "pillar_octagon": _pillar_octagon, "arcade": _arcade,
    "door_sliding": _door_sliding, "door_arched": _door_arched, "door_garage": _door_garage,
    "window_round": _window_round, "window_picture": _window_picture, "window_awning": _window_awning,
    "window_breeze": _window_breeze,
    "balcony_glass": _balcony_glass, "balcony_rail": _balcony_rail, "canopy": _canopy, "awning": _awning,
    "sunshade": _sunshade, "ac_unit": _ac_unit,
    "tree_round": _tree_round, "tree_palm": _tree_palm, "shrub": _shrub, "fence": _fence,
    "boundary_wall": _boundary_wall, "gate": _gate, "street_lamp": _street_lamp, "bench": _bench,
    "planter": _planter, "pergola": _pergola, "car": _car, "water_tank": _water_tank,
}


def build(key: str, values=None) -> list:
    """The design's model as MeshParts (one per colour), in its own axes."""
    d = design(key)
    if key not in BUILDERS:
        raise ValueError(f"{d.name} is not a model: " + ("it is a whole building." if d.place == "site" else
                                                          "it goes on a building."))
    m = _Mesh()
    BUILDERS[key](m, d.values(values))
    return m.parts(d.name)


# =========================================================================== putting models in the design
def _look(textured: bool) -> str:
    return "textured" if textured else "plain"


@dataclass(frozen=True)
class DesignVariant:
    """A community preset of a design (preset_use.py): *parts* (part number -> MeshPart) take the place of the
    design's own parts. Copies of one preset share one component, named *name*, kept apart from the user's own
    copies of the design by its attribute "preset" = *preset_id*."""
    preset_id: str
    parts: dict = field(default_factory=dict)
    name: str = ""


def _preset_id(variant) -> str:
    return "" if variant is None else str(variant.preset_id)


def _find_definition(prj, key: str, values, textured: bool = True, variant: DesignVariant | None = None):
    """The component already made for design *key* at these sizes and look (placements with the same sizes and
    look share it; components made before the looks existed are plain), and the same community preset (none for
    the design itself)."""
    text = values_text(values)
    look = _look(textured)
    pid = _preset_id(variant)
    for cd in prj.definitions:
        a = cd.attributes
        if (a.get("type") == KIND and a.get("design") == key and a.get("values") == text and not a.get(HOLE_SCALE)
                and a.get("look", "plain") == look and a.get("preset", "") == pid and cd.content.get("models")):
            return cd
    return None


def _glue_axis(d: Design) -> tuple:
    return (0.0, -1.0, 0.0) if d.place in ("wall", "facade") else (0.0, 0.0, 1.0)


def _after_added(prj, cd):
    """A design copy was added: groups tidied, stickers put on it. The buildings' 3D blocks stay as they are (a
    copy only changes them if its component cuts an opening), so a model in a big scene goes in at once."""
    prj._tidy_groups()
    if cd is not None and getattr(cd, "cut_opening", False) and prj.building_mesh is not None:
        prj._rebuild()
    elif prj.stickers:
        prj._refresh_stickers()


def add_copy(prj, key: str, values, axes, after: bool = True, textured: bool = True,
             variant: DesignVariant | None = None):
    """A copy of design *key*'s component at *axes* (no undo step of its own): the component made before for these
    sizes, or a new one. *after*: tidy up now (pass False when adding many, then call prj._after_group_change()
    once). *textured*: real textures (timber, glass, metal ...), else plain colours. *variant*: a community
    preset's parts. Returns the group."""
    from .groups import Group

    d = design(key)
    vals = d.values(values)
    cd = _find_definition(prj, key, vals, textured, variant)
    if cd is None:
        return _add_component(prj, d, vals, build(key, vals), axes, undo=False, after=after, textured=textured,
                              variant=variant)[0]
    g = Group(id=prj._next_group_id(), definition=cd.name, parent=None, matrix=np.asarray(axes, float).copy(),
              glue_axis=_glue_axis(d))
    prj.groups.append(g)
    prj._unpack_into(g, cd.content)
    if after:
        _after_added(prj, cd)
    return g


def _add_component(prj, d: Design, values, parts, axes, undo: bool = True, after: bool = True,
                   textured: bool = True, variant: DesignVariant | None = None):
    from .groups import ComponentDef, content_signature
    from .project import ModelObject

    if undo:
        prj.checkpoint()
    found = _find_definition(prj, d.key, values, textured, variant)
    if found is not None:  # these sizes were placed before: another copy of that component
        g = add_copy(prj, d.key, values, axes, after=after, textured=textured, variant=variant)
        return g, prj.model(g.models[0])
    if textured:
        from .design_materials import textured as with_textures

        parts = with_textures(parts)
    if variant is not None:  # a community preset: its painted parts over the design's own
        parts = list(parts)
        for i, p in variant.parts.items():
            if 0 <= int(i) < len(parts):
                parts[int(i)] = p
    model = ModelObject(id=prj._next_model_id(), name=d.name, parts=parts, matrix=np.asarray(axes, float).copy(),
                        layer=prj.current_layer, source=SOURCE + d.key)
    prj.models.append(model)
    size = " × ".join(f"{values[p.key]:g}{p.unit}" for p in d.params if p.unit == "m" and not p.extra)
    attributes = {"type": KIND, "design": d.key, "size": size, "values": values_text(values),
                  "look": _look(textured)}
    if variant is not None:
        attributes["preset"] = _preset_id(variant)
    cd = ComponentDef(name=prj.unique_definition_name((variant.name if variant is not None else "") or d.name),
                      description=f"{d.tip}. {size}".strip(),
                      glue="vertical" if d.place in ("wall", "facade") else "horizontal", attributes=attributes)
    prj.definitions.append(cd)
    g = prj._new_group([], [model.id], None, definition=cd.name, axes=np.asarray(axes, float).copy(),
                       glue_axis=_glue_axis(d))
    cd.content = prj._pack(g.id)
    cd.signature = content_signature(cd.content)
    if after:
        _after_added(prj, cd)
    return g, model


def values_text(values) -> str:
    """A design's sizes as text for its component's attributes: "width=1;height=2.2"."""
    return ";".join(f"{k}={float(v):g}" for k, v in values.items())


def values_from(text: str) -> dict:
    out = {}
    for item in str(text or "").split(";"):
        k, _, v = item.partition("=")
        try:
            out[k.strip()] = float(v)
        except ValueError:
            pass
    return out


# =========================================================================== Scale (the Designs panel's Scale row)
SCALE_MODEL = (0.1, 4.0)  # a model design (stairs, a tree, a balcony ...) can be drawn at 10 % .. 400 %
SCALED_BY_SIZES = ("wall", "site")  # doors, windows and ready buildings: Scale multiplies their metre sizes


def _scaled_params(d: Design) -> list:
    """The sizes Scale multiplies for a door, window or ready building: every metre size, but a door's or window's
    depth (how far it is pushed into the wall, which is the wall's business)."""
    return [p for p in d.params if p.unit == "m" and not (d.place == "wall" and p.key == "depth")]


def scale_range(key: str, values=None) -> tuple:
    """(lowest, highest) factor Scale can take for design *key* at these sizes. A model (stairs, pillars, a tree, a
    balcony) is simply drawn bigger or smaller: SCALE_MODEL. A door, window or ready building has its metre sizes
    multiplied, so its range stops where the first of them would leave its own range: the sizes stay what they
    say and the design stays in proportion. Roofs and wall designs follow the building they go on: (1, 1)."""
    d = design(key)
    if d.place in ("ground", "facade"):
        return SCALE_MODEL
    if d.place not in SCALED_BY_SIZES:
        return 1.0, 1.0
    v = d.values(values)
    lo, hi = 0.0, math.inf
    for p in _scaled_params(d):
        if v[p.key] > 0:
            lo, hi = max(lo, p.lo / v[p.key]), min(hi, p.hi / v[p.key])
    lo = min(1.0, math.ceil(lo * 100 - 1e-6) / 100)  # whole percents, inside the sizes' ranges
    hi = max(1.0, math.floor(hi * 100 + 1e-6) / 100) if math.isfinite(hi) else SCALE_MODEL[1]
    return lo, hi


def scaled(key: str, values=None, scale: float = 1.0) -> tuple:
    """(sizes, model scale) of design *key* at *scale* (1: the sizes as typed; kept inside scale_range). A model
    keeps its sizes and is drawn *scale* times bigger (the model scale goes in its copy's axes: copies at any scale
    share one component, as in SketchUp). A door, window or ready building gets its sizes multiplied (model
    scale 1). Roofs and wall designs are not scaled."""
    d = design(key)
    v = d.values(values)
    lo, hi = scale_range(key, v)
    s = min(hi, max(lo, float(scale)))
    if d.place in ("ground", "facade"):
        return v, s
    if d.place in SCALED_BY_SIZES and abs(s - 1.0) > 1e-9:
        v = d.values({**v, **{p.key: round(v[p.key] * s, 4) for p in _scaled_params(d)}})
    return v, 1.0


def place_model(prj, key: str, position, values=None, turn_deg: float = 0.0, textured: bool = True,
                variant: DesignVariant | None = None, scale: float = 1.0):
    """Put a stairs, escalator or pillar design at *position* (its front-bottom middle; x, y, z), turned *turn_deg*
    about z, as a new component copy, with real textures or (*textured* False) plain colours, drawn *scale* times
    its sizes (the copy is scaled; its component keeps the sizes). One undo step. Returns (group, model)."""
    d = design(key)
    if d.place != "ground":
        raise ValueError(f"{d.name} goes on a {'wall' if d.place in ('wall', 'facade') else 'building'}: click one."
                         if d.place != "site" else f"{d.name} is a whole building: see design_buildings.py.")
    if not float(scale) > 0:
        raise ValueError("The scale must be more than 0 %.")
    vals = d.values(values)
    parts = build(key, vals)
    a = math.radians(float(turn_deg))
    axes = np.eye(4)
    axes[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    axes[:3, :3] *= float(scale)
    axes[:3, 3] = np.asarray(position, float)[:3]
    return _add_component(prj, d, vals, parts, axes, textured=textured, variant=variant)


def wall_frame(prj, bid: int, point, normal):
    """(solid, face, u, n, face outline in (u, z) as a Polygon, origin) for the wall face of building *bid* under
    *point*: u runs along the wall (to the right seen from outside), n out of it. A gable end is one face, the
    walls' part and the roof piece's triangle over it (Project.view_solid)."""
    from .solid import FaceError

    b = prj.building(int(bid))
    if b is None:
        raise ValueError(f"There is no building #{bid}.")
    s = prj.view_solid(b.id)
    f = s.face_at(point, normal, tol=0.1)
    if f is None:
        raise FaceError("Click on a wall of the building.")
    n = s.normal(f)
    if s.roof_faces()[f] or n[2] < -0.3:
        raise FaceError("Doors and windows go on walls: click a wall, not a roof.")
    n = np.array([n[0], n[1], 0.0]) / math.hypot(n[0], n[1])
    u = np.cross(Z, n)
    o = s.vertices[s.faces[f][0][0]]
    loops = [s.vertices[loop] for loop in s.faces[f]]
    rings = [np.column_stack([(L - o) @ u, L[:, 2]]) for L in loops]
    outline = Polygon(rings[0], rings[1:]).buffer(0)
    return s, f, u, n, outline, o


def opening_place(prj, key: str, bid: int, point, normal, values=None):
    """Where a door or window goes on the wall under *point*: (corners (N, 3) on the wall, axes 4x4, values).
    A door stands on the bottom of the wall face; a window is centred on *point*. Raises ValueError when it
    does not fit."""
    d = design(key)
    if d.place != "wall":
        raise ValueError(f"{d.name} is not a door or a window.")
    vals = d.values(values)
    w, h = vals["width"], vals["height"]
    s, f, u, n, outline, o = wall_frame(prj, bid, point, normal)
    p = np.asarray(point, float)
    cu = float((p - o) @ u)
    lo_u, lo_z, hi_u, hi_z = outline.bounds
    door = stands_on_floor(d)
    if door or key == "window_shop":
        # stands on the bottom of the wall right under the click
        col = outline.intersection(box(cu - 1e-3, lo_z - 1, cu + 1e-3, hi_z + 1))
        z0 = col.bounds[1] if not col.is_empty else lo_z
        z0 += THRESHOLD if door else 0.3  # a door's threshold keeps the floor (and footprint) whole
    else:
        z0 = float(p[2]) - h / 2
    cu = round(cu / 0.05) * 0.05
    z0 = round(z0 / 0.05) * 0.05 if not door else z0
    shape = opening_outline(key, w, h)
    room = outline.buffer(-MARGIN + 1e-6, join_style=2)

    def fits(cx, bz):
        piece = Polygon(shape + (cx, bz))
        if door:  # a door stands on its threshold: only its sides and top keep the margin
            piece = piece.intersection(box(cx - w, bz + MARGIN + 1e-3, cx + w, bz + h + 1.0))
            if not outline.buffer(-THRESHOLD / 2, join_style=2).contains(Polygon(shape + (cx, bz))):
                return False
        return room.contains(piece)

    no_room = ValueError(f"There's no room for a {w:.2f} × {h:.2f} m {d.name.lower()} on that wall: make it "
                         "smaller or pick a bigger wall.")
    stands = door or key == "window_shop"  # on the bottom of the wall: the margin only on top
    if w + 2 * MARGIN > hi_u - lo_u or h + (1 if stands else 2) * MARGIN > hi_z - lo_z:
        raise no_room  # bigger than the whole wall: no need to look (the ghost asks on every mouse move)

    # only places where it lies inside the wall's extent (less the margin) can fit: start from the nearest of them
    u_lo, u_hi = lo_u + MARGIN - shape[:, 0].min(), hi_u - MARGIN - shape[:, 0].max()
    z_lo, z_hi = (z0, z0) if door else (lo_z + MARGIN - shape[:, 1].min(),
                                                          hi_z - MARGIN - shape[:, 1].max())
    if u_lo > u_hi + 1e-9 or z_lo > z_hi + 1e-9:
        raise no_room
    cu, z0 = min(max(cu, u_lo), u_hi), min(max(z0, z_lo), z_hi)
    step = 0.05
    i0, i1 = -int((cu - u_lo) / step + 1e-9), int((u_hi - cu) / step + 1e-9)
    j0, j1 = -int((z0 - z_lo) / step + 1e-9), int((z_hi - z0) / step + 1e-9)

    def tries():  # rings of growing size round the click (nearest first, along the wall before up or down)
        for k in range(1, max(-i0, i1, -j0, j1) + 1):
            ring = [(i, j) for j in (-k, k) if j0 <= j <= j1 for i in range(max(-k, i0), min(k, i1) + 1)]
            ring += [(i, j) for i in (-k, k) if i0 <= i <= i1 for j in range(max(1 - k, j0), min(k - 1, j1) + 1)]
            for i, j in sorted(ring, key=lambda ij: (ij[0] ** 2 + ij[1] ** 2, abs(ij[1]))):
                yield cu + i * step, z0 + j * step

    if not fits(cu, z0):  # slide it to the nearest place it fits, trying at most SLIDE_BUDGET places
        best = next((p for p, _k in zip(tries(), range(SLIDE_BUDGET)) if fits(*p)), None)
        if best is None:
            raise no_room
        cu, z0 = best
    corners = np.array([o + (cu + x) * u for x, _z in shape])
    corners[:, 2] = z0 + shape[:, 1]
    origin = o + cu * u
    origin[2] = z0
    axes = np.eye(4)
    axes[:3, 0], axes[:3, 1], axes[:3, 2], axes[:3, 3] = u, -n, Z, origin
    return corners, axes, vals


def place_in_wall(prj, key: str, bid: int, point, normal, values=None, textured: bool = True,
                  variant: DesignVariant | None = None):
    """A door or window on the wall under *point*: its opening is drawn on the wall and pushed in by its depth (a
    recess), and its frame put in, in one undo step. Returns (building, group, model)."""
    d = design(key)
    corners, axes, vals = opening_place(prj, key, bid, point, normal, values)
    prj.checkpoint()
    try:
        b = cut_opening_at(prj, bid, key, axes, vals, checkpoint=False)
        parts = build(key, vals)
        g, model = _add_component(prj, d, vals, parts, axes, undo=False, textured=textured, variant=variant)
    except Exception:
        prj.undo()
        prj._redo.pop() if prj._redo else None
        raise
    return b, g, model


def facade_place(prj, key: str, bid: int, point, normal, values=None, scale: float = 1.0):
    """Where a balcony, canopy, awning, sun shade or air-conditioner unit goes on the wall under *point*: (axes 4x4,
    values). It hangs at the height clicked, slid along the wall to the nearest place it fits on it. *scale*: it is
    drawn that many times its sizes (the axes carry it)."""
    from shapely.geometry import LineString

    d = design(key)
    if d.place != "facade":
        raise ValueError(f"{d.name} does not hang on a wall.")
    if not float(scale) > 0:
        raise ValueError("The scale must be more than 0 %.")
    vals = d.values(values)
    w = vals.get("width", 1.0) * float(scale)
    _s, _f, u, n, outline, o = wall_frame(prj, bid, point, normal)
    p = np.asarray(point, float)
    cu = round(float((p - o) @ u) / 0.05) * 0.05
    z = round(float(p[2]) / 0.05) * 0.05
    on = outline.buffer(1e-3, join_style=2)

    def fits(c):
        return on.contains(LineString([(c - w / 2, z), (c + w / 2, z)]))

    if not fits(cu):
        lo_u, _lo_z, hi_u, _hi_z = outline.bounds
        best = next((cu + sgn * du for du in np.arange(0.05, hi_u - lo_u + 0.1, 0.05) for sgn in (1, -1)
                     if fits(cu + sgn * du)), None)
        if best is None:
            raise ValueError(f"There's no room for a {w:.2f} m wide {d.name.lower()} on that wall at that height: "
                             "make it narrower or pick a wider wall.")
        cu = best
    origin = o + cu * u
    origin[2] = z
    axes = np.eye(4)
    axes[:3, 0], axes[:3, 1], axes[:3, 2], axes[:3, 3] = u, -n, Z, origin
    axes[:3, :3] *= float(scale)
    return axes, vals


def place_on_wall(prj, key: str, bid: int, point, normal, values=None, textured: bool = True,
                  variant: DesignVariant | None = None, scale: float = 1.0):
    """Hang a balcony (canopy, awning ...) design on building *bid*'s wall under *point*, as a component copy
    (one undo step), drawn *scale* times its sizes. Returns (group, model)."""
    d = design(key)
    axes, vals = facade_place(prj, key, bid, point, normal, values, scale=scale)
    return _add_component(prj, d, vals, build(key, vals), axes, textured=textured, variant=variant)


def cut_opening_at(prj, bid: int, key: str, axes, vals, checkpoint: bool = True):
    """Push door/window *key* (placed at *axes*) into building *bid* (one undo step): into its walls as cut_opening
    does; one reaching above the eaves of its roof piece (roofs.py) is cut like a Cut shape instead, its part above
    the eaves into the roof's gable, so it comes back when the roof is made again. Returns the building."""
    b = prj.building(int(bid))
    shape = opening_shape(key, vals)
    o, u, z = axes[:3, 3], axes[:3, 0], axes[:3, 2]
    corners = np.array([o + x * u + h * z for x, h in shape])
    if b is None or b.roof is None or corners[:, 2].max() <= b.roof.eave + 1e-6:
        return prj._face_edit(bid, lambda s: cut_opening(s, key, axes, vals), checkpoint=checkpoint)
    q = Polygon(shape).representative_point()
    return prj.cut_shape(bid, o + q.x * u + q.y * z, -axes[:3, 1], corners, -float(vals["depth"]),
                         checkpoint=checkpoint)


def cut_opening(s, key: str, axes, vals):
    """*s* with the opening of door/window *key* (placed at *axes*) drawn on its wall and pushed in by its depth."""
    from .solid import FaceError

    shape = opening_shape(key, vals)
    o, u, z = axes[:3, 3], axes[:3, 0], axes[:3, 2]
    n = -axes[:3, 1]
    corners = np.array([o + x * u + h * z for x, h in shape])
    q = Polygon(shape).representative_point()  # a point inside the opening (its middle, for a rectangle)
    inside = o + q.x * u + q.y * z
    f = s.face_at(inside, n, tol=0.1)
    if f is None:
        raise FaceError("Click on a wall of the building.")
    s2 = s.draw_on_face(f, corners)
    g = s2.face_at(inside, n, tol=0.01)
    if g is None:
        raise FaceError("The opening could not be drawn on that wall.")
    return s2.push_pull(g, -vals["depth"])


def cut_openings(s, items):
    """(solid, skipped): *s* with many doors and windows [(key, axes, values)] cut in one go, as cut_opening would
    one by one, but in one pass (fast for a whole building). An opening that is not on a wall face, sticks out of
    it or overlaps one cut before is skipped: *skipped* lists those items (the same objects)."""
    import shapely.ops

    from .solid import Solid, _polygons

    by_face, skipped = {}, []
    for item in items:
        key, axes, vals = item
        shape = opening_shape(key, vals)
        o, u, z = axes[:3, 3], axes[:3, 0], axes[:3, 2]
        q = Polygon(shape).representative_point()
        f = s.face_at(o + q.x * u + q.y * z, -axes[:3, 1], tol=0.1)
        if f is None:
            skipped.append(item)
            continue
        by_face.setdefault(f, []).append((np.array([o + x * u + h * z for x, h in shape]), vals["depth"], item))
    V, count = [s.vertices], len(s.vertices)
    faces = [list(face) for face in s.faces]
    extra = []

    def vid(pt):
        nonlocal count
        V.append(np.asarray(pt, float)[None])
        count += 1
        return count - 1

    for f, ops in by_face.items():
        poly, o, u, v = s.polygon2d(f)
        n = s.normal(f)
        room = poly.buffer(1e-6)
        shapes = []
        for corners, depth, item in ops:
            q = corners - o
            shp = orient(Polygon(np.column_stack([q @ u, q @ v])).buffer(0), 1.0)
            if shp.is_empty or not room.contains(shp) or any(shp.intersects(other) for other, _ in shapes):
                skipped.append(item)
                continue
            shapes.append((shp, depth))
        if not shapes:
            continue
        rest = _polygons(poly.difference(shapely.ops.unary_union([shp for shp, _ in shapes])))
        loops_of = []
        for part in rest:
            part = orient(part, 1.0)
            loops_of.append([[vid(o + x * u + y * v) for x, y in np.asarray(r.coords)[:-1]]
                             for r in [part.exterior, *part.interiors]])
        faces[f] = loops_of[0] if loops_of else faces[f]
        extra += loops_of[1:]
        for shp, depth in shapes:  # the recess: its back faces out, its sides face into the opening
            ring = np.asarray(shp.exterior.coords)[:-1]
            front = [vid(o + x * u + y * v) for x, y in ring]
            back = [vid(o + x * u + y * v - n * depth) for x, y in ring]
            extra.append([back])
            m = len(ring)
            extra += [[[front[k], front[(k + 1) % m], back[(k + 1) % m], back[k]]] for k in range(m)]
    if not by_face:
        return s.copy(), skipped
    return Solid._cleaned(np.vstack(V), faces + extra), skipped


def openings_on(prj, bid: int) -> list:
    """[(key, axes, values)] of the doors and windows (and traced ornaments, ornament.py) pushed into building
    *bid*'s walls."""
    b = prj.building(int(bid))
    if b is None:
        return []
    lines = [b.polygon.exterior, *b.polygon.interiors]
    out = []
    for g in prj.groups:
        cd = prj.definition(g.definition) if g.definition else None
        opening = None if cd is None else opening_of(cd.attributes)
        if opening is None:
            continue
        key, vals = opening
        o = np.asarray(g.matrix, float)[:3, 3]
        near = min(line.distance(shapely.Point(o[0], o[1])) for line in lines)
        top = b.top_z if b.top_z is not None else b.roof_z  # a plain block has no top_z
        if near <= vals["depth"] + 0.05 and b.base_z - 0.05 <= o[2] <= top:
            out.append((key, np.asarray(g.matrix, float).copy(), vals))
    return out


def _local(points, axes):
    """(x across, z up) of world *points* in a door/window's axes."""
    rel = np.asarray(points, float) - axes[:3, 3]
    return np.column_stack([rel @ axes[:3, 0], rel @ axes[:3, 2]])


# =========================================================================== roofs
def _rectangle_axes(poly: Polygon):
    """(centre, long axis, short axis, half length, half width) of the footprint's smallest turned rectangle."""
    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
    if np.linalg.norm(e1) < np.linalg.norm(e2):
        e1, e2 = e2, e1
    c = rect.mean(axis=0)
    a, b = e1 / np.linalg.norm(e1), e2 / np.linalg.norm(e2)
    return c, a, b, np.linalg.norm(e1) / 2, np.linalg.norm(e2) / 2


def _plane_through(edge_point, inward, slope, eave):
    """(a, b, c) of z = a x + b y + c: *eave* along a line through *edge_point*, rising *slope* per metre inwards."""
    m = np.asarray(inward, float)
    p = np.asarray(edge_point, float)
    return (slope * m[0], slope * m[1], eave - slope * float(m @ p))


def roof_facets(poly: Polygon, key: str, values, eave: float) -> list:
    """[(2D polygon, (a, b, c))] roof planes over the footprint for Solid.from_roof."""
    c, a, b, L, Wd = _rectangle_axes(poly)
    t = math.tan(math.radians(values.get("pitch", 30)))
    grow = 1.0  # pieces reach a little past the footprint (from_facets keeps them inside it)

    def P(*pts):
        return Polygon([tuple(c + x * a + y * b) for x, y in pts])

    L2, W2 = L + grow, Wd + grow
    if key == "roof_shed":
        return [(P((-L2, -W2), (L2, -W2), (L2, W2), (-L2, W2)), _plane_through(c - Wd * b, b, t, eave))]
    if key == "roof_gable":
        return [(P((-L2, 0), (L2, 0), (L2, W2), (-L2, W2)), _plane_through(c + Wd * b, -b, t, eave)),
                (P((-L2, -W2), (L2, -W2), (L2, 0), (-L2, 0)), _plane_through(c - Wd * b, b, t, eave))]
    if key == "roof_hip":
        r = max(0.0, L - Wd)
        return [(P((-L2, W2), (-r, 0), (r, 0), (L2, W2)), _plane_through(c + Wd * b, -b, t, eave)),
                (P((L2, -W2), (r, 0), (-r, 0), (-L2, -W2)), _plane_through(c - Wd * b, b, t, eave)),
                (P((L2, W2), (r, 0), (L2, -W2)), _plane_through(c + L * a, -a, t, eave)),
                (P((-L2, -W2), (-r, 0), (-L2, W2)), _plane_through(c - L * a, a, t, eave))]
    if key == "roof_pyramid":
        top = t * Wd
        return [(P((-L2, W2), (0, 0), (L2, W2)), _plane_through(c + Wd * b, -b, top / Wd, eave)),
                (P((L2, -W2), (0, 0), (-L2, -W2)), _plane_through(c - Wd * b, b, top / Wd, eave)),
                (P((L2, W2), (0, 0), (L2, -W2)), _plane_through(c + L * a, -a, top / L, eave)),
                (P((-L2, -W2), (0, 0), (-L2, W2)), _plane_through(c - L * a, a, top / L, eave))]
    if key in ("roof_mansard", "roof_gambrel"):
        d = min(1.2, 0.35 * Wd)  # how far in the steep lower slopes reach
        t2 = math.tan(math.radians(values.get("top", 20)))
        eave2 = eave + t * d
        Li, Wi = L - d, Wd - d
        if key == "roof_mansard":
            r = max(0.0, Li - Wi)
            return [(P((-L2, W2), (-Li, Wi), (Li, Wi), (L2, W2)), _plane_through(c + Wd * b, -b, t, eave)),
                    (P((L2, -W2), (Li, -Wi), (-Li, -Wi), (-L2, -W2)), _plane_through(c - Wd * b, b, t, eave)),
                    (P((L2, W2), (Li, Wi), (Li, -Wi), (L2, -W2)), _plane_through(c + L * a, -a, t, eave)),
                    (P((-L2, -W2), (-Li, -Wi), (-Li, Wi), (-L2, W2)), _plane_through(c - L * a, a, t, eave)),
                    (P((-Li, Wi), (-r, 0), (r, 0), (Li, Wi)), _plane_through(c + Wi * b, -b, t2, eave2)),
                    (P((Li, -Wi), (r, 0), (-r, 0), (-Li, -Wi)), _plane_through(c - Wi * b, b, t2, eave2)),
                    (P((Li, Wi), (r, 0), (Li, -Wi)), _plane_through(c + Li * a, -a, t2, eave2)),
                    (P((-Li, -Wi), (-r, 0), (-Li, Wi)), _plane_through(c - Li * a, a, t2, eave2))]
        return [(P((-L2, Wi), (L2, Wi), (L2, W2), (-L2, W2)), _plane_through(c + Wd * b, -b, t, eave)),
                (P((-L2, -W2), (L2, -W2), (L2, -Wi), (-L2, -Wi)), _plane_through(c - Wd * b, b, t, eave)),
                (P((-L2, 0), (L2, 0), (L2, Wi), (-L2, Wi)), _plane_through(c + Wi * b, -b, t2, eave2)),
                (P((-L2, -Wi), (L2, -Wi), (L2, 0), (-L2, 0)), _plane_through(c - Wi * b, b, t2, eave2))]
    if key == "roof_butterfly":  # rises from a valley along the middle
        return [(P((-L2, 0), (L2, 0), (L2, W2), (-L2, W2)), _plane_through(c, b, t, eave)),
                (P((-L2, -W2), (L2, -W2), (L2, 0), (-L2, 0)), _plane_through(c, -b, t, eave))]
    if key == "roof_sawtooth":  # bays across the short side, each rising to a step (where the glass goes)
        n = max(1, int(round(2 * Wd / max(0.5, values.get("spacing", 5.0)))))
        ys = [-Wd + 2 * Wd * k / n for k in range(n + 1)]
        out = []
        for k in range(n):
            y0 = -W2 if k == 0 else ys[k]
            y1 = W2 if k == n - 1 else ys[k + 1]
            out.append((P((-L2, y0), (L2, y0), (L2, y1), (-L2, y1)), _plane_through(c + ys[k] * b, b, t, eave)))
        return out
    if key == "roof_spire":
        from .design_gothic import spire_roof_facets

        return spire_roof_facets(poly, values, eave)
    raise ValueError(f"{key} is not a sloped roof.")


def roof_solid(poly: Polygon, key, values, base: float, eave: float):
    """The Solid of a footprint *poly* from *base* to its *eave* with roof design *key* on top (None: flat)."""
    from .solid import Solid

    vals = design(key).values(values) if key else {}
    if not key:
        return Solid.from_prism(poly, base, eave)
    if key == "roof_parapet":
        s = Solid.from_prism(poly, base, eave)
        top = s.face_at((*poly.representative_point().coords[0], eave), Z)
        s = s.offset_face(top, vals["thick"])
        inner = poly.buffer(-vals["thick"] - 0.01, join_style=2)
        if inner.is_empty:
            raise ValueError("The building is too small for a parapet that thick.")
        rim_pt = _rim_point(poly, vals["thick"])
        rim = s.face_at((rim_pt[0], rim_pt[1], eave), Z)
        return s.push_pull(rim, vals["parapet"])
    return Solid.from_roof(poly, base, roof_facets(poly, key, vals, eave)).merged_coplanar()  # a turned gable is one wall


ROOF_KIND = {"roof_gable": "gable", "roof_hip": "hip", "roof_shed": "shed", "roof_pyramid": "pyramid",
             "roof_mansard": "mansard", "roof_gambrel": "gambrel", "roof_butterfly": "butterfly",
             "roof_sawtooth": "sawtooth", "roof_parapet": "flat", "roof_spire": "spire"}


def roof_spec(key: str, values=None):
    """The roofs.RoofSpec of roof design *key* at these values: flush on the walls (no eaves), as the Designs roofs
    always were. Mansard / gambrel: their "pitch" is the steep lower slope, "top" the low slope on top."""
    from .roofs import RoofSpec

    d = design(key)
    if d.place != "roof" or key not in ROOF_KIND:
        raise ValueError(f"{d.name} is not a roof.")
    v = d.values(values)
    kind = ROOF_KIND[key]
    if kind == "flat":
        return RoofSpec("flat", overhang=0.0, parapet=float(v["parapet"]), extra={"ring": float(v["thick"])})
    if kind == "spire":
        return RoofSpec("spire", overhang=0.0, extra=dict(v))
    if kind in ("mansard", "gambrel"):
        return RoofSpec(kind, pitch=float(v["top"]), overhang=0.0, extra={"lower": float(v["pitch"])})
    if kind == "sawtooth":
        return RoofSpec(kind, pitch=float(v["pitch"]), overhang=0.0, spacing=float(v["spacing"]))
    return RoofSpec(kind, pitch=float(v["pitch"]), overhang=0.0)


def apply_roof(prj, key: str, bid: int, values=None):
    """Give building *bid* the roof design *key* (one undo step): a roof piece of its own on the walls, in place of
    the roof it had; its walls, colours, textures, doors, windows and cuts stay (Project.set_roof). Returns the
    building."""
    if prj.building(int(bid)) is None:
        raise ValueError(f"There is no building #{bid}.")
    return prj.set_roof(int(bid), roof_spec(key, values))


def _rim_point(poly: Polygon, thick: float):
    """A point on the rim between the footprint's edge and the line *thick* inside it."""
    ring = shapely.LinearRing(orient(poly, 1.0).exterior.coords)
    seg = np.asarray(ring.coords)[:2]
    mid = seg.mean(axis=0)
    e = seg[1] - seg[0]
    inward = np.array([-e[1], e[0]]) / np.linalg.norm(e)  # counter-clockwise: the inside is on the left
    return mid + inward * thick / 2


# =========================================================================== wall designs
def wall_material(key: str):
    """(RGB image, tile width m, tile height m) of a wall design."""
    rng = np.random.default_rng(11)
    if key == "wall_stone":
        h, w = 384, 512
        img = np.full((h, w, 3), (150, 145, 135), float)
        y = 0
        while y < h:
            rh = int(rng.integers(40, 70))
            x = int(-rng.integers(0, 60))
            while x < w:
                bw = int(rng.integers(60, 130))
                tone = np.array([196, 186, 168]) * rng.uniform(0.86, 1.08) + rng.normal(0, 3, 3)  # greys and buffs
                img[y + 3:y + rh - 3, max(0, x + 3):min(w, x + bw - 3)] = tone
                x += bw
            y += rh
        img += rng.normal(0, 6, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8), 2.0, 1.5
    if key == "wall_timber":
        h, w = 256, 512
        img = np.zeros((h, w, 3))
        board = 32
        for k in range(h // board):
            tone = np.array([156, 104, 62]) + rng.normal(0, 10, 3)
            grain = np.sin(np.linspace(0, rng.uniform(20, 40), w))[None, :, None] * 8
            img[k * board:(k + 1) * board] = tone + grain + rng.normal(0, 4, (board, w, 3))
            img[(k + 1) * board - 3:(k + 1) * board] = tone * 0.55
        return np.clip(img, 0, 255).astype(np.uint8), 2.4, 1.2
    if key == "wall_metal":
        h, w = 256, 256
        x = np.linspace(0, 1, w)
        shade = 186 + 18 * np.cos(2 * math.pi * x)[None, :, None]
        img = np.broadcast_to(shade, (h, w, 1)) * np.array([1.0, 1.02, 1.05])
        img = img.copy()
        img[:, :6] = (112, 116, 122)
        img[:, 6:10] = (232, 234, 238)
        return np.clip(img, 0, 255).astype(np.uint8), 0.5, 1.0
    if key == "wall_tiles":
        h = w = 256
        img = np.full((h, w, 3), (150, 150, 146), float)
        for i in range(4):
            for j in range(4):
                tone = np.array([236, 234, 226]) * rng.uniform(0.97, 1.01)
                img[i * 64 + 2:(i + 1) * 64 - 2, j * 64 + 2:(j + 1) * 64 - 2] = tone
        return np.clip(img, 0, 255).astype(np.uint8), 1.2, 1.2
    if key == "wall_louvres":
        h, w = 256, 64
        img = np.zeros((h, w, 3))
        for k in range(8):
            y0 = k * 32
            ramp = np.linspace(214, 150, 24)[:, None, None]
            img[y0:y0 + 24] = ramp * np.array([1.0, 1.01, 1.03])
            img[y0 + 24:y0 + 32] = (52, 56, 62)
        return np.clip(img, 0, 255).astype(np.uint8), 0.5, 1.0
    if key == "wall_plaster":
        h, w = 256, 256
        img = np.full((h, w, 3), (232, 222, 196), float) + rng.normal(0, 3, (h, w, 3))
        img[:4] = (170, 160, 138)
        img[4:7] = (246, 240, 222)
        return np.clip(img, 0, 255).astype(np.uint8), 1.0, 0.45
    if key == "wall_green":
        h = w = 256
        base = rng.random((h // 8, w // 8))
        big = np.kron(base, np.ones((8, 8)))
        leaf = rng.random((h, w))
        g = 0.55 * big + 0.45 * leaf
        img = np.stack([40 + 50 * g, 90 + 90 * g, 36 + 40 * g], axis=-1)
        return np.clip(img, 0, 255).astype(np.uint8), 1.0, 1.0
    if key == "wall_brick":
        bw, bh, jt = 96, 32, 4  # px: a 225 x 75 mm brick with its joint
        h, w = 8 * bh, 5 * bw
        img = np.full((h, w, 3), (196, 188, 172), float)  # the mortar
        for k in range(8):
            off = bw // 2 if k % 2 else 0
            for i in range(-1, 6):
                x0 = i * bw + off
                tone = np.array([168, 84, 58]) * rng.uniform(0.84, 1.1)
                img[k * bh + jt // 2:(k + 1) * bh - jt // 2, max(0, x0 + jt // 2):min(w, x0 + bw - jt // 2)] = tone
        img += rng.normal(0, 5, (h, w, 1))
        return np.clip(img, 0, 255).astype(np.uint8), 1.125, 0.6
    if key == "wall_concrete":
        h, w = 256, 512  # one 2.4 x 1.2 m form panel
        yy, xx = np.mgrid[0:h, 0:w]
        v = 178 + 5 * np.sin(xx / 37.0) * np.cos(yy / 23.0) + 3 * np.sin(xx / 11.0 + yy / 17.0) + rng.normal(0, 4, (h, w))
        v[:2], v[:, :2] = 146, 146  # the panel joints
        for cx in (w / 6, w / 2, 5 * w / 6):
            for cy in (h / 4, 3 * h / 4):
                v[(xx - cx) ** 2 + (yy - cy) ** 2 < 36] = 118  # tie holes
        img = np.repeat(v[:, :, None], 3, axis=2) * np.array([1.0, 1.0, 0.98])
        return np.clip(img, 0, 255).astype(np.uint8), 2.4, 1.2
    if key == "wall_curtain":
        h, w = 460, 192  # a 1.5 m pane by a 3.6 m floor
        yy = np.linspace(0, 1, h)[:, None]
        sky = np.array([156, 186, 208]) * (1 - yy[..., None]) + np.array([72, 98, 124]) * yy[..., None]
        img = np.broadcast_to(sky, (h, w, 3)).copy()
        img += np.linspace(8, -8, w)[None, :, None]  # a soft reflection across the pane
        img[:64] = (58, 68, 80)  # the band at the floor's edge
        img[62:68] = img[-4:] = (150, 156, 162)  # transoms
        img[:, :6] = (150, 156, 162)  # the mullion
        return np.clip(img, 0, 255).astype(np.uint8), 1.5, 3.6
    if key == "wall_marble":
        h, w = 256, 512  # a 1.2 x 0.6 m panel
        yy, xx = np.mgrid[0:h, 0:w]
        v = np.full((h, w), 236.0) + rng.normal(0, 2, (h, w))
        for _ in range(6):
            y0, amp, per, ph, tilt = rng.uniform(0, h), rng.uniform(8, 30), rng.uniform(30, 90), rng.uniform(0, 6),                 rng.uniform(-0.3, 0.3)
            curve = y0 + amp * np.sin(xx / per + ph) + tilt * xx
            v[np.abs(yy - curve) < rng.uniform(0.6, 1.8)] *= rng.uniform(0.72, 0.86)
        v[:2], v[:, :2] = 208, 208
        img = np.repeat(v[:, :, None], 3, axis=2) * np.array([1.0, 0.99, 0.97])
        return np.clip(img, 0, 255).astype(np.uint8), 1.2, 0.6
    if key == "wall_bamboo":
        h, w, cw = 320, 160, 32  # five 10 cm poles across 0.5 m, 1 m high
        x = (np.arange(w) % cw) / cw
        shade = 0.62 + 0.38 * np.sin(np.pi * x)  # each pole is round
        img = np.zeros((h, w, 3))
        for k in range(w // cw):
            tone = np.array([200, 172, 104]) * rng.uniform(0.9, 1.06)
            img[:, k * cw:(k + 1) * cw] = tone * shade[k * cw:(k + 1) * cw, None]
            for node in (int(rng.integers(20, 120)), int(rng.integers(160, 290))):
                img[node:node + 4, k * cw:(k + 1) * cw] *= 0.7  # the nodes
                img[node + 4:node + 6, k * cw:(k + 1) * cw] *= 1.08
        img[:, ::cw] = img[:, 1::cw] = (70, 58, 36)
        return np.clip(img, 0, 255).astype(np.uint8), 0.5, 1.0
    if key == "wall_zinc":
        h, w = 256, 160  # ten 76 mm corrugations
        x = np.arange(w)
        v = 168 + 32 * np.sin(2 * math.pi * x / 16.0)
        img = np.broadcast_to(v[None, :, None], (h, w, 1)) * np.array([0.97, 1.0, 1.04])
        img = img + rng.normal(0, 3, (h, w, 1))
        img[:3] = (110, 114, 120)  # where two sheets overlap
        return np.clip(img, 0, 255).astype(np.uint8), 0.76, 0.76 * h / w
    raise ValueError(f"{key} is not a wall design.")


def apply_wall_design(prj, key: str, bid: int):
    """Tile the wall design over building *bid*'s walls (one undo step); its roof keeps its look."""
    d = design(key)
    if d.place != "material":
        raise ValueError(f"{d.name} is not a wall design.")
    if prj.building(int(bid)) is None:
        raise ValueError(f"There is no building #{bid}.")
    img, tw, th = wall_material(key)
    prj.set_surface_texture("walls", img, tw, th, name=d.name, building_ids=[int(bid)])
    return prj.building(int(bid))


from . import design_gothic  # noqa: E402,F401  the Gothic pieces add themselves to DESIGNS (design_gothic.py)
# design_church (the Church kind's ornaments) is imported at the end of design_gothic.py, after the Gothic pieces:
# from here it would find design_gothic half-loaded whenever design_gothic is the first one imported
