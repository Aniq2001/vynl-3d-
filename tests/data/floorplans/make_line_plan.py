"""Makes line_apartment.png and line_apartment.json: a plain black-and-white floor plan (the kind of picture people
export from a CAD program or scan from a brochure) and its exact truth, for the floor plan converter's tests.

Run it once and keep the files:
    python tests/data/floorplans/make_line_plan.py

The apartment is 12 x 9 m between wall centre lines: living, kitchen, hall, two bedrooms and a bath, all closed by
walls and doors. Exterior walls are 0.25 m, interior 0.12 m, filled black. Doors are a gap with a 2-px leaf line open at
90 degrees and a 1-px quarter-circle swing; windows are a gap in an exterior wall with three 1-px lines (both faces and
the middle). Furniture is outlined in 2-px lines, room names are text, and two dimension lines (1 px, ticks, a number)
sit outside the walls. The kitchen opens to the hall through a doorless passage (a gap with no leaf or swing; it
counts as a door), so there are 6 doors, one of them the entrance.

Truth: lengths in metres, x to the right, y DOWN, origin at the PNG's top-left pixel (pixel = metres * px_per_m).
Wall pixels are rounded to whole pixels (the 0.12 m walls come out 7 px = 0.117 m at 60 px/m)."""
from __future__ import annotations

import json
import math
import os

from PIL import Image, ImageChops, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
WIDTH_M, HEIGHT_M = 12.0, 9.0          # centre-line rectangle of the exterior walls
EXTERIOR_M, INTERIOR_M = 0.25, 0.12
MARGIN_LEFT, MARGIN_BOTTOM = 1.0, 1.0  # white margin outside the outer wall faces
MARGIN_TOP, MARGIN_RIGHT = 1.7, 1.9    # more where the dimension lines and their numbers go
DIM_GAP_M = 0.7                        # dimension line distance from the outer wall face
TICK_M = 0.15
FURNITURE_LINE_PX = 2
LEAF_LINE_PX = 2

# Wall centre lines in plan coordinates (origin = the exterior centre-line corner, y down).
WALLS = [
    (0, 0, 12, 0, "ext"), (0, 9, 12, 9, "ext"), (0, 0, 0, 9, "ext"), (12, 0, 12, 9, "ext"),
    (6.5, 0, 6.5, 9, "int"), (0, 5.5, 6.5, 5.5, "int"), (6.5, 3.5, 12, 3.5, "int"),
    (9, 3.5, 9, 9, "int"), (9, 6.5, 12, 6.5, "int"),
]
# Doors: (wall index, centre along the wall, width, side the leaf swings to (+1/-1 across the wall), hinge at the
# low (0) or high (1) end of the gap).
DOORS = [
    (1, 7.75, 1.0, -1, 0),   # entrance, bottom wall, opens up into the hall
    (4, 4.5, 0.9, -1, 1),    # hall -> living, opens left into the living room
    (6, 7.75, 0.9, -1, 0),   # hall -> bedroom 1, opens up
    (7, 5.0, 0.9, +1, 0),    # hall -> bedroom 2, opens right
    (8, 10.5, 0.8, +1, 0),   # bedroom 2 -> bath, opens down
    (4, 7.25, 1.0, 0, 0),    # kitchen -> hall: a doorless passage (no leaf, no swing)
]
WINDOWS = [
    (0, 3.25, 1.8), (2, 2.75, 1.2), (2, 7.25, 1.2), (0, 9.25, 1.6), (3, 5.25, 1.5),
]
# Rooms: name, centre-line bounds (x0, y0, x1, y1), a blank point inside.
ROOMS = [
    ("Living", (0, 0, 6.5, 5.5), (2.0, 2.8)),
    ("Kitchen", (0, 5.5, 6.5, 9), (4.5, 7.9)),
    ("Hall", (6.5, 3.5, 9, 9), (7.7, 5.2)),
    ("Bedroom 1", (6.5, 0, 12, 3.5), (7.4, 1.4)),
    ("Bedroom 2", (9, 3.5, 12, 6.5), (10.4, 5.0)),
    ("Bath", (9, 6.5, 12, 9), (11.4, 7.3)),
]
# Furniture bounding boxes in plan coordinates (kind, x0, y0, x1, y1).
FURNITURE = [
    ("bed", 8.5, 0.6, 10.5, 2.5),
    ("sofa", 1.0, 3.9, 3.4, 4.8),
    ("table", 3.5, 1.4, 5.1, 3.0),
    ("counter", 1.0, 5.9, 5.0, 6.5),
    ("tub", 9.4, 7.9, 11.1, 8.55),
]
# Where each room name starts (plan coordinates, top-left of the text).
LABELS = {"Living": (0.9, 0.9), "Kitchen": (2.0, 7.6), "Hall": (7.0, 6.0), "Bedroom 1": (8.6, 2.75),
          "Bedroom 2": (9.4, 5.75), "Bath": (9.3, 7.2)}


def half(value: float, size: float) -> float:
    return EXTERIOR_M / 2 if value in (0, size) else INTERIOR_M / 2


def draw(png_path: str, json_path: str, px_per_m: float = 60) -> dict:
    s = float(px_per_m)
    ox, oy = MARGIN_LEFT + EXTERIOR_M / 2, MARGIN_TOP + EXTERIOR_M / 2
    width_m = ox + WIDTH_M + EXTERIOR_M / 2 + MARGIN_RIGHT
    height_m = oy + HEIGHT_M + EXTERIOR_M / 2 + MARGIN_BOTTOM
    img = Image.new("RGB", (math.ceil(width_m * s), math.ceil(height_m * s)), (255, 255, 255))
    d = ImageDraw.Draw(img)
    black = (0, 0, 0)

    def px(v: float) -> int:
        return int(round(v * s))

    def box(x0, y0, x1, y1):
        """Plan metres -> a PIL rectangle covering whole pixels (edges rounded)."""
        a, b, c, e = px(x0 + ox), px(y0 + oy), px(x1 + ox), px(y1 + oy)
        return [min(a, c), min(b, e), max(a, c) - 1, max(b, e) - 1]

    def wall_rect(w):
        x0, y0, x1, y1, kind = w
        t = EXTERIOR_M if kind == "ext" else INTERIOR_M
        ext = EXTERIOR_M / 2 if kind == "ext" else 0.0     # exterior corners are squared off
        if y0 == y1:
            return box(min(x0, x1) - ext, y0 - t / 2, max(x0, x1) + ext, y0 + t / 2)
        return box(x0 - t / 2, min(y0, y1) - ext, x0 + t / 2, max(y0, y1) + ext)

    for w in WALLS:
        d.rectangle(wall_rect(w), fill=black)

    def wall_t(w):
        return EXTERIOR_M if w[4] == "ext" else INTERIOR_M

    openings = []

    def gap_box(w, centre, width):
        x0, y0, x1, y1, _ = w
        t = wall_t(w)
        if y0 == y1:
            return (centre - width / 2, y0 - t / 2, centre + width / 2, y0 + t / 2)
        return (x0 - t / 2, centre - width / 2, x0 + t / 2, centre + width / 2)

    def gap_line(w, centre, width):
        x0, y0, x1, y1, _ = w
        if y0 == y1:
            return (centre - width / 2, y0, centre + width / 2, y0)
        return (x0, centre - width / 2, x0, centre + width / 2)

    def pt(x, y):
        return (px(x + ox), px(y + oy))

    # Doors: clear the gap, then the leaf (2 px) and the swing arc (1 px).
    for wi, centre, width, side, hinge_end in DOORS:
        w = WALLS[wi]
        d.rectangle(box(*gap_box(w, centre, width)), fill=(255, 255, 255))
        if side == 0:  # doorless passage: only the gap
            openings.append({"kind": "door", **_line(gap_line(w, centre, width), ox, oy), "width_m": width})
            continue
        horizontal = w[1] == w[3]
        t = wall_t(w)
        lo, hi = centre - width / 2, centre + width / 2
        h_along = hi if hinge_end else lo
        o_along = lo if hinge_end else hi
        face = (w[1] if horizontal else w[0]) + side * t / 2   # the wall face the door swings towards
        hinge = (h_along, face) if horizontal else (face, h_along)
        leaf = (h_along, face + side * width) if horizontal else (face + side * width, h_along)
        other = (o_along, face) if horizontal else (face, o_along)
        d.line([pt(*hinge), pt(*leaf)], fill=black, width=LEAF_LINE_PX)
        r = px(width)
        hx, hy = pt(*hinge)
        a1 = math.degrees(math.atan2(leaf[1] - hinge[1], leaf[0] - hinge[0]))
        a2 = math.degrees(math.atan2(other[1] - hinge[1], other[0] - hinge[0]))
        start, end = (a1, a2) if round((a2 - a1) % 360) == 90 else (a2, a1)
        d.arc([hx - r, hy - r, hx + r, hy + r], start, end, fill=black, width=1)
        openings.append({"kind": "door", **_line(gap_line(w, centre, width), ox, oy), "width_m": width})

    # Windows: clear the gap, then both faces and the middle as 1-px lines.
    for wi, centre, width in WINDOWS:
        w = WALLS[wi]
        d.rectangle(box(*gap_box(w, centre, width)), fill=(255, 255, 255))
        horizontal = w[1] == w[3]
        t = EXTERIOR_M
        lo, hi = centre - width / 2, centre + width / 2
        for off in (-t / 2, 0.0, t / 2):
            if horizontal:
                y = px(w[1] + off + oy)
                y = y - 1 if off > 0 else y
                d.line([(px(lo + ox), y), (px(hi + ox) - 1, y)], fill=black, width=1)
            else:
                x = px(w[0] + off + ox)
                x = x - 1 if off > 0 else x
                d.line([(x, px(lo + oy)), (x, px(hi + oy) - 1)], fill=black, width=1)
        openings.append({"kind": "window", **_line(gap_line(w, centre, width), ox, oy), "width_m": width})

    # Furniture outlines (2 px), with a few inner lines so they read as furniture.
    lw = FURNITURE_LINE_PX
    for kind, x0, y0, x1, y1 in FURNITURE:
        b = box(x0, y0, x1, y1)
        if kind == "table":
            d.ellipse(b, outline=black, width=lw)
            ins = px(0.25)
            d.ellipse([b[0] + ins, b[1] + ins, b[2] - ins, b[3] - ins], outline=black, width=1)
        elif kind == "tub":
            d.rounded_rectangle(b, radius=px(0.2), outline=black, width=lw)
            ins = px(0.1)
            d.rounded_rectangle([b[0] + ins, b[1] + ins, b[2] - ins, b[3] - ins], radius=px(0.15), outline=black,
                                width=1)
        else:
            d.rectangle(b, outline=black, width=lw)
            if kind == "bed":
                mid = (b[0] + b[2]) // 2
                d.rectangle([b[0] + px(0.1), b[1] + px(0.1), mid - px(0.05), b[1] + px(0.5)], outline=black, width=1)
                d.rectangle([mid + px(0.05), b[1] + px(0.1), b[2] - px(0.1), b[1] + px(0.5)], outline=black, width=1)
            elif kind == "sofa":
                d.line([(b[0], b[1] + px(0.25)), (b[2], b[1] + px(0.25))], fill=black, width=1)
            elif kind == "counter":
                sink = box(x0 + 0.4, y0 + 0.1, x0 + 1.0, y1 - 0.1)
                d.rectangle(sink, outline=black, width=1)
                for cx in (3.2, 3.9, 4.6):
                    cb = box(cx - 0.12, 6.2 - 0.12, cx + 0.12, 6.2 + 0.12)
                    d.ellipse(cb, outline=black, width=1)

    # Room names.
    font = ImageFont.load_default(size=max(8, round(0.33 * s)))
    for name, (x, y) in LABELS.items():
        d.text(pt(x, y), name, fill=black, font=font)

    # Dimension lines (outside the exterior walls, not touching them).
    outer = EXTERIOR_M / 2
    dim_font = ImageFont.load_default(size=max(8, round(0.3 * s)))
    ty = -outer - DIM_GAP_M
    d.line([pt(-outer, ty), pt(WIDTH_M + outer, ty)], fill=black, width=1)
    for x in (-outer, WIDTH_M + outer):
        d.line([pt(x, ty - TICK_M), pt(x, ty + TICK_M)], fill=black, width=1)
    label = f"{WIDTH_M + EXTERIOR_M:.2f}"
    tw = d.textlength(label, font=dim_font)
    d.text((pt(WIDTH_M / 2, ty)[0] - tw / 2, pt(0, ty)[1] - px(0.4)), label, fill=black, font=dim_font)
    tx = WIDTH_M + outer + DIM_GAP_M
    d.line([pt(tx, -outer), pt(tx, HEIGHT_M + outer)], fill=black, width=1)
    for y in (-outer, HEIGHT_M + outer):
        d.line([pt(tx - TICK_M, y), pt(tx + TICK_M, y)], fill=black, width=1)
    label = f"{HEIGHT_M + EXTERIOR_M:.2f}"
    tw = int(d.textlength(label, font=dim_font)) + 2
    th = px(0.4)
    tmp = Image.new("RGB", (tw, th), (255, 255, 255))
    ImageDraw.Draw(tmp).text((1, 0), label, fill=black, font=dim_font)
    tmp = tmp.rotate(90, expand=True)
    at = (pt(tx, 0)[0] + px(0.12), pt(0, HEIGHT_M / 2)[1] - tmp.size[1] // 2)
    img.paste(ImageChops.darker(img.crop((at[0], at[1], at[0] + tmp.size[0], at[1] + tmp.size[1])), tmp), at)

    # Truth.
    rooms = []
    for name, (x0, y0, x1, y1), (cx, cy) in ROOMS:
        fx0, fx1 = x0 + half(x0, WIDTH_M), x1 - half(x1, WIDTH_M)
        fy0, fy1 = y0 + half(y0, HEIGHT_M), y1 - half(y1, HEIGHT_M)
        rooms.append({"name": name, "area_m2": round((fx1 - fx0) * (fy1 - fy0), 4),
                      "x": round(cx + ox, 4), "y": round(cy + oy, 4)})
    walls = [{"x0": round(w[0] + ox, 4), "y0": round(w[1] + oy, 4), "x1": round(w[2] + ox, 4),
              "y1": round(w[3] + oy, 4), "thickness_m": wall_t(w)} for w in WALLS]
    truth = {
        "px_per_m": s, "exterior_m": EXTERIOR_M, "interior_m": INTERIOR_M,
        "doors": len(DOORS), "windows": len(WINDOWS), "walls": walls, "openings": openings,
        "furniture": [[round(x0 + ox, 4), round(y0 + oy, 4), round(x1 + ox, 4), round(y1 + oy, 4)]
                      for _k, x0, y0, x1, y1 in FURNITURE],
        "rooms": rooms,
        "wall_axis_length_m": round(sum(math.hypot(w[2] - w[0], w[3] - w[1]) for w in WALLS), 4),
    }
    img.save(png_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=1)
    return truth


def _line(line, ox, oy):
    x0, y0, x1, y1 = line
    return {"x0": round(x0 + ox, 4), "y0": round(y0 + oy, 4), "x1": round(x1 + ox, 4), "y1": round(y1 + oy, 4)}


if __name__ == "__main__":
    out = draw(os.path.join(HERE, "line_apartment.png"), os.path.join(HERE, "line_apartment.json"))
    print(f"wrote line_apartment.png/json: {len(out['walls'])} walls, {out['doors']} doors, "
          f"{out['windows']} windows, {len(out['rooms'])} rooms, axis length {out['wall_axis_length_m']} m")
