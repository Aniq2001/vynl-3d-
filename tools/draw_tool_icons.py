"""Draws the tool icons (postterra_sketchmapper/icons) in the colours SketchUp users know: blue-grey faces, red for
what the tool moves or sets (the Push/Pull arrow, the Move arrows), a yellow pencil, a pink eraser, red / green / blue
axes. Outlines are the theme's colour (currentColor), so they read on the light and the dark theme. Our own drawings:
SketchUp's pictures as ideas only, never its artwork. Chosen by the owner on 2026-12-18 (option C of three).
Run it again after a change; the file names stay the same.

    python tools/draw_tool_icons.py"""
import math
from pathlib import Path

ICONS = Path(__file__).resolve().parents[1] / "postterra_sketchmapper" / "icons"
INK = "currentColor"
W, WA = 1.3, 1.9  # outline width; width of a coloured (red) line

# what each part is -> (fill colour, fill opacity)
ROLES = dict(ink=(INK, 1), lead=(INK, 1), act=("#E8453C", 1), face=("#A8C8EE", 1), face2=("#5E8CC4", 1),
             face3=("#7FA8DA", 1), pencil=("#F7C531", 1), wood=("#EDC897", 1), rubber=("#F28BA2", 1),
             metal=("#B7C0CB", 1), glass=("#CDE9F8", 1), glove=("#FFFFFF", 1), paint=("#2F7DF6", 1),
             x=("#E8453C", 1), y=("#2FAE55", 1), z=("#3A78E8", 1), cut=("#F39A2E", .9), grip=("#2FAE55", 1),
             tag=("#F7C531", 1), haze=("#FFFFFF", .8))


# --- the parts of a drawing ---------------------------------------------------------------------------------------
def S(d, role="ink", w=None, dash="", cap=""):
    """A line."""
    return ("S", d, role, w, dash, cap)


def F(d, role):
    """A filled shape without an outline."""
    return ("F", d, role)


def FS(d, role, w=None):
    """A filled shape with the theme-coloured outline."""
    return ("FS", d, role, w)


def G(transform, parts):
    return ("G", transform, parts)


def circ(x, y, r):
    return f"M{x - r} {y}a{r} {r} 0 1 0 {2 * r} 0a{r} {r} 0 1 0 {-2 * r} 0z"


def D(x, y, r=2.2, role="act"):
    """A dot: a clicked point."""
    return F(circ(x, y, r), role)


def arrowhead(x, y, dx, dy, size=3.2, role="act"):
    """A filled arrow head with its tip at (x, y), pointing along (dx, dy)."""
    n = math.hypot(dx, dy)
    ux, uy = dx / n, dy / n
    bx, by = x - ux * size, y - uy * size
    px, py = -uy * size * .62, ux * size * .62
    return F(f"M{x:.2f} {y:.2f}L{bx + px:.2f} {by + py:.2f}L{bx - px:.2f} {by - py:.2f}z", role)


def pencil(t="rotate(-45 12 12)"):
    """A pencil, tip at the left before turning; turned: tip at the bottom left."""
    return G(t, [
        FS("M6 9.4H19V14.6H6z", "pencil"),
        FS("M19 9.4h2.2a1.3 1.3 0 0 1 1.3 1.3v2.6a1.3 1.3 0 0 1 -1.3 1.3H19z", "rubber"),
        FS("M1.5 12L6 9.4V14.6z", "wood"),
        F("M1.5 12L3.4 10.9V13.1z", "lead"),
        S("M6 12H19", "ink", .8),
    ])


def cube(x, y, s, red=False):
    """A small box, its top-left corner at (x, y), *s* wide; *red*: its outline red (a picked one)."""
    h = s / 2
    parts = [FS(f"M{x} {y + h / 2}l{h} {-h / 2}l{h} {h / 2}l{-h} {h / 2}z", "face", 1),
             FS(f"M{x} {y + h / 2}v{s * .9}l{h} {h / 2}v{-s * .9}z", "face2", 1),
             FS(f"M{x + h} {y + h}v{s * .9}l{h} {-h / 2}v{-s * .9}z", "face3", 1)]
    if red:
        parts.append(S(f"M{x} {y + h / 2}l{h} {-h / 2}l{h} {h / 2}v{s * .9}l{-h} {h / 2}l{-h} {-h / 2}z", "act", 1.4))
    return G("", parts)


POINTER = "M6 2.5l12.5 9.6l-5.8 1.1l3.4 6.5l-2.7 1.4l-3.4 -6.5l-3.9 4z"
LENS = circ(10, 10, 6.3)
HAND = ("M8.8 14.2v-8.4a1.6 1.6 0 0 1 3.2 0v5.7l5.3 .9a2.1 2.1 0 0 1 1.8 2.3l-.6 3.8a3.2 3.2 0 0 1 -3.2 2.7h-3.7"
        "a4.2 4.2 0 0 1 -3.2 -1.5l-3.9 -4.5a1.5 1.5 0 0 1 2.1 -2.1z")
EYE = "M2.5 12c2.5 -4.5 5.7 -6.5 9.5 -6.5s7 2 9.5 6.5c-2.5 4.5 -5.7 6.5 -9.5 6.5s-7 -2 -9.5 -6.5z"

SUN_PARTS = [F("M14 20.2l4 -2l5.2 1.6l-4 2.2z", "metal"),
           FS("M10 13.5l4 -2l4 2l-4 2z", "face"), FS("M10 13.5v4.7l4 2v-4.7z", "face2"),
           FS("M14 15.5v4.7l4 -2v-4.7z", "face3"),
           S(" ".join(f"M{6.5 + 5.1 * math.cos(a):.2f} {6.5 + 5.1 * math.sin(a):.2f}"
                      f"L{6.5 + 6.6 * math.cos(a):.2f} {6.5 + 6.6 * math.sin(a):.2f}"
                      for a in (i * math.pi / 4 for i in range(8))), "cut", 1.6),
           FS(circ(6.5, 6.5, 3.4), "pencil")]

TOOLS = {
    # select, erase, paint
    "pointer": [FS(POINTER, "ink")],
    "su-lasso": [S("M8 14.5c-3.2 -1 -5 -3 -5 -5.2c0 -3.5 4 -6 9 -6s9 2.5 9 6c0 1.6 -.8 2.9 -2.2 3.9", "ink", 1.5,
                   "3 2.2"), S("M8 14.5c-1 1.5 -1 3.5 1 5", "ink", 1.5), G("translate(8.6 9.6) scale(.58)",
                                                                             [FS(POINTER, "ink", 2.2)])],
    "eraser": [
        FS("M3.6 15.2l9.3 -9.3a1.5 1.5 0 0 1 2.1 0l4.6 4.6a1.5 1.5 0 0 1 0 2.1l-9.3 9.3z", "metal"),
        FS("M3.6 15.2l5.4 -5.4l6.7 6.7l-5.4 5.4h-2.6l-4.1 -4.1a1.8 1.8 0 0 1 0 -2.6z", "rubber"),
        S("M14 21.6h7", "act", 1.6, "1 2.4")],
    "bucket": [
        FS("M11 5.5l8 8l-6.5 6.5a1.5 1.5 0 0 1 -2.1 0l-5.9 -5.9a1.5 1.5 0 0 1 0 -2.1z", "metal"),
        F("M5.2 12.6h12.9l-5.6 5.6a1.5 1.5 0 0 1 -2.1 0z", "paint"),
        S("M11 5.5l8 8l-6.5 6.5a1.5 1.5 0 0 1 -2.1 0l-5.9 -5.9a1.5 1.5 0 0 1 0 -2.1z"),
        S("M11 5.5c-1.8 -2.8 -3.8 -3.6 -5 -2.4s-.4 3.4 2.4 5.2"),
        F("M20 15c1.4 2 2.3 3.3 2.3 4.4a2.3 2.3 0 0 1 -4.6 0c0 -1.1 .9 -2.4 2.3 -4.4z", "paint")],
    "tag": [FS("M3.5 3.5h7.8l9 9a1.8 1.8 0 0 1 0 2.5l-5.3 5.3a1.8 1.8 0 0 1 -2.5 0l-9 -9z", "tag"), D(8, 8, 2)],

    # draw
    "line": [pencil()],
    "su-freehand": [
        S("M2.5 21c2.5 -1 2.5 -4 1.5 -5s-1.5 1.5 .5 2s4 -1 5 -3s.5 -3.2 2.4 -4", "act", 1.7),
        G("translate(8.3 -3.4) scale(.66)", [pencil()])],
    "square": [FS("M3.5 6.5h17v11h-17z", "face"), S("M5.6 15.8l12.8 -7.6", "act", 1.5, "2.6 2.2"),
               D(3.5, 17.5, 2.4), D(20.5, 6.5, 2.4)],
    "su-rect-rotated": [FS("M3.5 14.5l10 -5.5l3.5 6.5l-10 5.5z", "face"), S("M11.5 4.2c4 -.9 7.6 1.7 8.8 5.8", "act", 1.8),
                        arrowhead(20.7, 12.6, .15, 1, 3.6), D(7, 21, 2.3)],
    "circle": [FS(circ(12, 12, 8.5), "face"), S("M12 12h8.5", "act", 1.6), D(12, 12, 2), D(20.5, 12, 2.4)],
    "polygon": [FS("M12 3.3l7.6 4.35v8.7l-7.6 4.35l-7.6 -4.35v-8.7z", "face"), S("M12 12l7.6 -4.35", "act", 1.6),
                D(12, 12, 2), D(19.6, 7.65, 2.4)],
    "su-arc": [F("M6.5 18.5V5a13.5 13.5 0 0 1 12.5 13.5z", "face"), S("M6.5 5a13.5 13.5 0 0 1 12.5 13.5"),
               S("M6.5 7.5v11h10", "act", 1.5, "2.6 2.2"), D(6.5, 18.5, 2.2), D(6.5, 5, 2.4), D(19, 18.5, 2.4)],
    "su-arc-2pt": [F("M3.5 18a8.5 10.5 0 0 1 17 0z", "face"), S("M3.5 18a8.5 10.5 0 0 1 17 0"),
                   S("M6 18h12M12 14.5v-5.6", "act", 1.5, "2.6 2.2"), D(3.5, 18, 2.4), D(20.5, 18, 2.4),
                   D(12, 7.5, 2)],
    "su-arc-3pt": [F("M3.5 18a8.5 10.5 0 0 1 17 0z", "face"), S("M3.5 18a8.5 10.5 0 0 1 17 0"),
                   D(3.5, 18, 2.4), D(12, 7.5, 2.4), D(20.5, 18, 2.4)],
    "su-pie": [FS("M12 19l-8.5 -8.5a12 12 0 0 1 17 0z", "face"), S("M12 19l-8.5 -8.5M12 19l8.5 -8.5", "act", 1.6),
               D(12, 19, 2.3)],
    "curve": [S("M3 18h18", "ink", 1.3, "2.2 1.8"), FS("M3 18c3 -10 15 -10 18 0z", "face"),
              S("M12 16.5v-6.6", "act", 1.9), arrowhead(12, 5.6, 0, -1, 3.6), D(3, 18, 2.2), D(21, 18, 2.2)],

    # modify
    "arrow-autofit-height": [
        FS("M2.5 14l9.5 -4.6l9.5 4.6l-9.5 4.6z", "face"),
        FS("M2.5 14v3.6l9.5 4.6v-3.6z", "face2"), FS("M12 18.6v3.6l9.5 -4.6v-3.6z", "face3"),
        F("M12 1.2l4.8 5.4h-2.9v7.2h-3.8v-7.2h-2.9z", "act")],
    "arrows-move": [
        S("M12 5v14M5 12h14", "act", 2.2),
        arrowhead(12, 1.6, 0, -1, 4.2), arrowhead(12, 22.4, 0, 1, 4.2),
        arrowhead(1.6, 12, -1, 0, 4.2), arrowhead(22.4, 12, 1, 0, 4.2), D(12, 12, 2.1, "ink")],
    "rotate-clockwise": [
        FS("M5 21a7 7 0 0 1 14 0z", "face"),
        S("M12 14v2M7.05 16.05l1.4 1.4M16.95 16.05l-1.4 1.4", "ink", 1.3),
        S("M2.94 16.77A10 10 0 0 1 20.19 15.26", "act", 2), arrowhead(21.9, 17.7, .57, .82, 4.2),
        D(12, 21, 1.9)],
    "arrows-maximize": [
        S("M3 3h18v18h-18z", "ink", None, "2.6 2"), FS("M3 13.5h7.5v7.5h-7.5z", "face"),
        S("M8.5 15.5l8.4 -8.4", "act", 2), arrowhead(19.3, 4.7, 1, -1, 4.6),
        F("M1.7 1.7h2.6v2.6h-2.6zM19.7 19.7h2.6v2.6h-2.6zM1.7 19.7h2.6v2.6h-2.6z", "grip")],
    "su-flip": [FS("M9.5 5v14h-7.5z", "face2"), FS("M14.5 5v14h7.5z", "face"),
                S("M12 2v20", "act", 1.9, "3.6 2.2"), S("M8 3.3c2.5 -1.6 5.5 -1.6 8 0", "act", 1.4),
                arrowhead(17.3, 4.4, .8, .6, 2.6)],
    "su-mirror": [FS("M8.5 7v10h-6z", "face2"), FS("M15.5 7v10h6z", "face"), FS("M10.5 4.5l3 -2v17l-3 2z", "cut"),
                  S("M10.5 4.5l3 -2v17l-3 2z", "act", 1.4)],
    "su-follow-me": [
        S("M6.5 15.5c.8 -6.5 5 -10 13 -10.5", "act", 2.1),
        FS("M2.5 14.5l7 1.6l-1.6 5.6l-6.4 -1.6z", "face"), arrowhead(21.8, 5, 1, -.06, 3.8)],
    "offset": [FS("M2.5 4.5h19v15h-19z", "face"), S("M7 9h10v6h-10z", "act", 1.9),
               arrowhead(7.4, 9.4, 1, 1, 2.6), arrowhead(16.6, 14.6, -1, -1, 2.6)],
    "scissors": [S("M8.2 8.3l12.3 10.2M8.2 15.7l12.3 -10.2", "ink", 1.8),
                 FS(circ(5.6, 7, 2.7), "act"), FS(circ(5.6, 17, 2.7), "act")],
    "roof": [FS("M5 12v8.5h14v-8.5z", "face"), FS("M2 12.5l10 -8l10 8z", "act"), FS("M10 20.5v-5h4v5z", "face2", 1.1)],
    "split-plane": [FS("M3 9.5l7 -3v13.5l-7 -2.5z", "face3", 1.2), FS("M21 9.5l-7 -3v13.5l7 -2.5z", "face", 1.2),
                    FS("M10 5l4 -3v17l-4 3z", "cut", 1.2)],
    "image-face": [FS("M4 5l12 -2v15l-12 3z", "glass"), F("M4 17l4 -5l3 3l2 -2l3 4v1l-12 3z", "y"),
                   D(12.2, 7.3, 1.6, "pencil"), S("M4 5l12 -2v15l-12 3z"), D(20, 6, 2),
                   S("M20 9.5v8", "act", 1.6, "2.5 2")],
    "pin-texture": [FS("M5 5h14v14h-14z", "face"), F("M5 5h7v7h-7zM12 12h7v7h-7z", "face3"),
                    S("M5 5h14v14h-14z"), D(5, 5, 2.5, "act"), D(19, 5, 2.5, "y"), D(5, 19, 2.5, "z"),
                    D(19, 19, 2.5, "pencil")],
    "sticker": [FS("M4 4h16v10l-6 6h-10z", "tag"), FS("M14 20v-6h6z", "pencil"), D(9, 9, 2)],
    "drag-drop": [F("M4 4h11v11h-11z", "face"), S("M4 4h11v11h-11z", "ink", 1.4, "3 2.2"),
                  G("translate(9.4 8.6) scale(.62)", [FS(POINTER, "ink", 2)]), S("M3 21l3 -3", "act", 1.8)],
    "shapes": [FS("M12 2.8l4.6 7.7h-9.2z", "act"), FS("M3.5 13.8h6.8v6.8h-6.8z", "face"),
               FS(circ(17, 17.2, 3.5), "pencil")],

    # measure and note
    "ruler-measure": [
        FS("M9 17.6h13v3.4h-13z", "pencil"), S("M13 17.6v1.6M16 17.6v1.6M19 17.6v1.6", "ink", 1.1),
        S("M22 15.8v6.2", "act", 1.8),
        FS(circ(9, 10.6, 7), "metal"), FS(circ(9, 10.6, 2.4), "face")],
    "su-protractor": [FS("M3 18a9 9 0 0 1 18 0z", "face"),
                      S("M12 9v2.2M5.6 11.6l1.6 1.6M18.4 11.6l-1.6 1.6", "ink", 1.3),
                      S("M12 18l8.5 -11", "act", 1.6, "2.6 2.2"), D(12, 18, 2.3)],
    "su-dimension": [S("M4 11v8M20 11v8", "ink", 1.4, "2.2 1.8"), S("M6 8h12", "act", 1.8),
                     arrowhead(3.4, 8, -1, 0, 3.6), arrowhead(20.6, 8, 1, 0, 3.6),
                     S("M9.6 4.2h4.8", "ink", 1.6), D(4, 20, 1.9, "ink"), D(20, 20, 1.9, "ink")],
    "typography": [FS("M8 2.5h13.5v10.5h-13.5z", "face"), S("M10.8 6h8M10.8 9.5h5.2", "ink", 1.6),
                   S("M8 13l-4.4 6"), D(3.4, 19.6, 2.4)],
    "su-text-3d": [FS("M12.4 4h3.4l6 15.5h-3.4z", "face2"),
                   FS("M8.6 4h3.8l6 15.5h-3.8l-1.4 -3.9h-5.4l-1.4 3.9h-3.8zM8.8 12.6h3.4l-1.7 -4.7z", "face")],
    "su-axes": [S("M8.5 15.5v-12", "z", 2.1), arrowhead(8.5, 1.8, 0, -1, 3.6, "z"),
                S("M8.5 15.5h11.5", "x", 2.1), arrowhead(22.2, 15.5, 1, 0, 3.6, "x"),
                S("M8.5 15.5l-4.6 4.6", "y", 2.1), arrowhead(2.2, 21.8, -1, 1, 3.6, "y"), D(8.5, 15.5, 2.2, "ink")],
    "north": [FS(circ(12, 14.5, 7.2), "face"), F("M12 8.8l3 9.5l-3 -2l-3 2z", "act"),
              S("M10 5.5v-4l4 4v-4", "ink", 1.5)],

    # section
    "section": [FS("M4 3.5l9 3v14l-9 -3z", "cut"), S("M4 3.5l9 3v14l-9 -3z", "act", 1.6),
                S("M15 8.5h4.5M15 15.5h4.5", "act", 1.8), arrowhead(22.3, 8.5, 1, 0, 3.4),
                arrowhead(22.3, 15.5, 1, 0, 3.4)],
    "section-box": [FS("M8 10h8v7h-8z", "face"),
                    S("M3 8v-2.5l3 -2.5h3M15 3h6v4M21 12v6l-3 3h-3M9 21h-6v-5M3 6h3M18 6l3 -3M18 6v3M18 21v-3",
                      "act", 1.8)],

    # camera
    "rotate-360": [
        FS(circ(12, 12, 4.2), "face"),
        S("M3.54 8.92A9 9 0 0 1 18.89 6.21", "act", 2), arrowhead(20.7, 8.4, .64, .77, 4),
        S("M20.46 15.08A9 9 0 0 1 5.11 17.79", "act", 2), arrowhead(3.3, 15.6, -.64, -.77, 4)],
    "su-pan": [FS(HAND, "glove"), S("M5.5 5h-3.5M16 5h5.5", "act", 1.8), arrowhead(1.2, 5, -1, 0, 3),
               arrowhead(22.8, 5, 1, 0, 3)],
    "su-zoom": [FS(LENS, "glass"), S("M14.6 14.6l6 6", "ink", 3.2), S("M10 7.3v5.4M7.3 10h5.4", "act", 1.8)],
    "su-zoom-window": [S("M2.5 2.5h19v19h-19z", "act", 1.7, "3.4 2.4"), FS(circ(10.5, 10.5, 4.3), "glass"),
                       S("M13.6 13.6l4 4", "ink", 2.8)],
    "su-zoom-extents": [S("M2.5 7v-4.5h4.5M17 2.5h4.5v4.5M21.5 17v4.5h-4.5M7 21.5h-4.5v-4.5", "act", 1.9),
                        FS(circ(11, 11, 4.4), "glass"), S("M14.2 14.2l3.6 3.6", "ink", 2.8)],
    "su-previous": [FS(LENS, "glass"), S("M14.6 14.6l6 6", "ink", 3.2), S("M13.2 10h-4.6", "act", 1.8),
                    arrowhead(6.2, 10, -1, 0, 3.4)],
    "su-position-camera": [FS("M3 8h4l1.5 -3h7l1.5 3h4v10h-18z", "metal"), FS(circ(12, 12.8, 3.4), "glass"),
                           F("M9 20.2h6l-3 3z", "act")],
    "su-walk": [F("M7.5 10c2.3 0 3.2 2 2.8 4.2c-.3 1.7 -1 2.5 -2.6 2.5s-3.2 -1 -3.2 -3.2s1 -3.5 3 -3.5z"
                  "M5.8 18.3h3.6c.3 2 -.4 3.2 -1.8 3.2s-2 -1.2 -1.8 -3.2z", "ink"),
                F("M16.5 2.5c2 0 3 1.3 3 3.5s-1.6 3.2 -3.2 3.2s-2.3 -.8 -2.6 -2.5c-.4 -2.2 .5 -4.2 2.8 -4.2z"
                  "M14.6 10.8h3.6c.2 2 -.4 3.2 -1.8 3.2s-2.1 -1.2 -1.8 -3.2z", "act")],
    "su-look-around": [FS(EYE, "glove"), FS(circ(12, 12, 3.4), "face2", 1.1), D(12, 12, 1.4, "ink")],

    # terrain and solids
    "su-sandbox": [FS("M2 18c4 0 5 -11 9.5 -11s4.5 7 10.5 7v6h-20z", "y"),
                   S("M5.5 16.5c2 -.5 3 -5 6 -5s3.5 3.2 7 3.2", "ink", 1), D(11.5, 7, 2.2)],
    "su-solid-tools": [FS(circ(8.5, 12, 6.3), "face"), FS(circ(15.5, 12, 6.3), "face"),
                       F("M12 6.8a6.3 6.3 0 0 1 0 10.4a6.3 6.3 0 0 1 0 -10.4z", "face2"),
                       S(circ(8.5, 12, 6.3)), S(circ(15.5, 12, 6.3))],
    # added 2026-12-18 for Fillet, Guide Point, GeoPath and Terrain platform
    "fillet": [FS("M3 21V5h9a9 9 0 0 1 9 9v7z", "face"), S("M12 5h9v9", "ink", 1.2, "2 1.8"),
               S("M12 5a9 9 0 0 1 9 9", "act", 2.3), D(12, 5, 2), D(21, 14, 2)],
    "guide-point": [S("M3.5 20.5l8.5 -8.5", "ink", 1.5, "2.4 2"), D(3.5, 20.5, 2.1, "ink"),
                    S("M15.5 3v11M10 8.5h11", "act", 2.1), D(15.5, 8.5, 1.7, "ink")],
    "geopath": [FS("M2 5l6.5 -2.5l7 2.5l6.5 -2.5v16.5l-6.5 2.5l-7 -2.5l-6.5 2.5z", "glass"),
                S("M8.5 2.5v16.5M15.5 5v16.5", "ink", .9),
                S("M2 17c4.5 0 5.5 -8.5 10.5 -8.5s5 4.5 9.5 3.5", "ink", 6.6, "", "butt"),
                S("M2 17c4.5 0 5.5 -8.5 10.5 -8.5s5 4.5 9.5 3.5", "metal", 4.2, "", "butt"),
                S("M2 17c4.5 0 5.5 -8.5 10.5 -8.5s5 4.5 9.5 3.5", "pencil", 1.2, "2 1.8", "butt")],
    # added 2026-12-18 for Copy Map Piece (ui/map_piece_tool.py): a piece of the map carried onto a face
    "map-piece": [FS("M1.5 5l5 -2l5 2l5 -2v11l-5 2l-5 -2l-5 2z", "glass"), F("M3.5 6.5h5v4.5h-5z", "y"),
                  S("M3 6h6v5.5h-6z", "act", 1.1, "1.8 1.3"), FS("M12.5 14.5l9 -2.5v8.5l-9 2.5z", "face"),
                  F("M14.5 15.6l5 -1.4v4.4l-5 1.4z", "y"), S("M7 12.5c0 4 2 6 4.5 6.5", "act", 1.6),
                  arrowhead(13.2, 19.2, 1, .25, 2.8)],
    "terrain-platform": [FS("M2 20V11.5c2 -2.5 4 -3.8 6 -3.5L10.5 14h4.5L17.5 8.5c1.8 -.4 3.3 .6 4.5 2.3V20z", "y"),
                         S("M8 8c3 -.7 6 -.7 9.5 .5", "ink", 1.1, "2 1.6"), S("M10.5 14h4.5", "act", 2.6)],

    # added 2026-12-18: own icons for the tool bar's Sun and the Large Tool Set's Make Component (the side panels keep
    # their sun.svg and components.svg)
    "su-sun": SUN_PARTS,
    "su-make-component": [S("M2.5 6.5h14.5v15h-14.5z", "z", 1.4, "2.4 1.8"),
                          FS("M4.8 11l5 -2.5l5 2.5l-5 2.5z", "face"), FS("M4.8 11v6l5 2.5v-6z", "face2"),
                          FS("M9.8 13.5v6l5 -2.5v-6z", "face3"), S("M19.5 1.5v6M16.5 4.5h6", "act", 2)],

    # the side panel buttons (ui/tray.py PANELS), 2026-12-18; their old plain files stay for the menus that use them
    "panel-scene": [cube(3, 1.5, 7.5), F("M3 13.2h3.6v3.6h-3.6zM3 18.6h3.6v3.6h-3.6z", "face2"),
                    S("M14 7.5h7.5M9.5 15h12M9.5 20.4h9", "ink", 1.6)],
    "panel-entity": [FS(circ(12, 12, 9.3), "face2"), D(12, 7.4, 1.8, "glove"), S("M12 11v6.8", "glove", 2.8)],
    "panel-outliner": [S("M5.5 7v12.5h5M5.5 13h5", "ink", 1.4), FS("M3 2.5h5v5h-5z", "face2"),
                       FS("M10.5 10.5h5v5h-5z", "face"), FS("M10.5 17h5v5h-5z", "face"),
                       S("M11 5h10M18 13h3.5M18 19.5h3.5", "ink", 1.4)],
    "panel-designs": [FS("M2.5 21.5v-4.5h4.7v-4.5h4.7v-4.5h4.7v-4.5h4.9v18z", "face"),
                      S("M3.5 14l15 -11.5", "act", 1.8), S("M6 12v-2M11 8.2v-2M16 4.4v-2", "act", 1.4)],
    "panel-components": [cube(8.25, 1.5, 7.5, True), cube(3, 11.5, 7.5), cube(13.5, 11.5, 7.5)],
    "panel-instructor": [FS("M6 10.5v5c3.5 2.6 8.5 2.6 12 0v-5", "face"), FS("M12 3.5l10 4.6l-10 4.6l-10 -4.6z", "face2"),
                         S("M20 8.6v6.4", "pencil", 1.7), D(20, 15.6, 1.7, "pencil")],
    "panel-library": [FS("M3 10l9 -6l9 6v11.5h-18z", "face"), FS("M7.5 21.5v-7.5h9v7.5", "face2"),
                      S("M7.5 16.5h9M7.5 19h9", "ink", 1), S("M2 10.6l10 -6.8l10 6.8", "act", 2.2)],
    "panel-materials": [FS("M12 2.8a9.2 9.2 0 0 0 0 18.4c1.6 0 2.1 -1 2.1 -2s-1 -1.6 -1 -2.6s1 -1.6 2.6 -1.6h2.5"
                           "a3 3 0 0 0 3 -3c0 -5 -4.2 -9.2 -9.2 -9.2z", "wood"),
                        D(7.2, 12.4, 1.9, "act"), D(8.6, 7.4, 1.9, "z"), D(13.4, 6.2, 1.9, "y"),
                        D(17.4, 9.4, 1.9, "pencil")],
    "panel-styles": [G("rotate(40 12 12)", [FS("M10.6 1.2h2.8v9h-2.8z", "wood"), FS("M9.4 10.2h5.2v3.4h-5.2z", "metal"),
                                            FS("M9.4 13.6h5.2v3c0 2.6 -1.5 5.4 -2.6 6.6c-1.1 -1.2 -2.6 -4 -2.6 -6.6z",
                                               "paint")])],
    "panel-shadows": [G("translate(24 0) scale(-1 1)", SUN_PARTS)],
    "panel-fog": [FS("M3 21v-10h5v10zM10 21v-15h5v15zM17 21v-7h4v7z", "face"),
                  F("M1.5 12.3h21v2.6h-21zM1.5 17.3h21v2.6h-21z", "haze")],
    "panel-scenes": [FS("M3 9h18v12h-18z", "face"), FS("M3 9l17.2 -3.6l-.7 -3.2l-17.2 3.6z", "glove"),
                     S("M7.3 4.9l2.6 3.2M12.3 3.8l2.6 3.2M17.2 2.8l2.4 3", "ink", 1.3), F("M10 12.2v6l5.2 -3z", "act")],
    "panel-display": [S("M3 13l1.2 -6h2.3M21 13l-1.2 -6h-2.3M10.8 13.6c.8 -.9 1.6 -.9 2.4 0", "ink", 1.5),
                      FS(circ(7, 14.5, 4.1), "glass"), FS(circ(17, 14.5, 4.1), "glass")],
    "panel-soften": [FS(circ(12, 12, 9), "face"), F("M12 3a9 9 0 0 1 0 18a6.5 9 0 0 0 0 -18z", "face2"),
                     D(8.6, 8.4, 2.2, "glove"), S(circ(12, 12, 9))],
    "panel-modelinfo": [FS("M5.5 3h13a2.5 2.5 0 0 1 2.5 2.5v13a2.5 2.5 0 0 1 -2.5 2.5h-13a2.5 2.5 0 0 1 -2.5 -2.5v-13"
                           "a2.5 2.5 0 0 1 2.5 -2.5z", "face2"), D(12, 7.4, 1.8, "glove"), S("M12 11v6.8", "glove", 2.8)],
}


def render(parts) -> str:
    out = []
    for part in parts:
        kind = part[0]
        if kind == "G":
            out.append((f'<g transform="{part[1]}">' if part[1] else "<g>") + render(part[2]) + "</g>")
        elif kind in ("F", "FS"):
            colour, alpha = ROLES[part[2]]
            fill = f'<path d="{part[1]}" fill="{colour}"' + (f' fill-opacity="{alpha}"' if alpha < 1 else "")
            out.append(fill + (f' stroke="{INK}" stroke-width="{part[3] or W}"/>' if kind == "FS" else ' stroke="none"/>'))
        else:
            _, d, role, w, dash, cap = part
            colour = ROLES[role][0]
            w = w or (WA if role != "ink" else W)
            out.append(f'<path d="{d}" stroke="{colour}" stroke-width="{w}"'
                       + (f' stroke-dasharray="{dash}"' if dash else "")
                       + (f' stroke-linecap="{cap}"' if cap else "") + "/>")
    return "".join(out)


def svg(name: str) -> str:
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="{W}" stroke-linecap="round" stroke-linejoin="round">\n'
            f"  <!-- PostTerra SketchMapper's own icon ({name}), drawn by tools/draw_tool_icons.py -->\n"
            f"  {render(TOOLS[name])}\n</svg>\n")


def main(folder: Path = ICONS):
    for name in TOOLS:
        (folder / f"{name}.svg").write_text(svg(name), encoding="utf-8")
    print(len(TOOLS), "icons drawn")


if __name__ == "__main__":
    main()
