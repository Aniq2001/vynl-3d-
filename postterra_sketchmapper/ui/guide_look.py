"""How the Tape Measure draws, as SketchUp's does (a part of SketchUpExtras). Our own code: only what SketchUp shows on
the screen was looked at.

* A **guide** is a hairline of short dashes, black (grey in the dark themes), while it is dragged and once it is placed.
  Its dashes are the same size on the screen near and far and at every zoom: they are laid out in pixels, and again at
  the start of each frame that looks from somewhere else (each view has its own).
* The **measuring line** from the edge to the guide is thin, with a small arrow at the mouse's end, in the colour of the
  axis it runs along: red, green or blue, else black.
* A **picked** guide turns bright blue and bolder, dash for dash; its black dashes are not drawn meanwhile (two lines in
  one place fought over the pixels, and it looked patchy).
* **View > Guide thickness** (typed GUIDETHICKNESS) makes all of them thicker, for a big or far screen: Thin (as
  SketchUp's), Medium or Thick. It is kept with the person's settings, not in the design.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv
from PySide6 import QtGui

from ..line_align import OFF_AXIS_COLOR, classify_line_alignment
from ..project import guide_endpoints_3d
from . import store

DASH_PX, GAP_PX = 5.0, 5.0  # a dash and the gap after it, on the screen
GUIDE_WIDTH = 1.0  # pixels
PICKED_WIDTH = 3.0  # ... a picked guide's: bolder than the one under the mouse (HOVER_WIDTH), or it looks let go
HOVER_WIDTH = 2.0
PICKED_INK = "#0a5cff"  # ... on a light sky, as SketchUp's blue (the light theme's own is near the guides' black)
RULER_WIDTH = 1.5  # ... the measuring line's
ARROW_PX = 9.0  # its arrow, along the line
GUIDE_DARK_INK = "#8a94a3"  # guides in the dark themes: seen on their dark sky and on a white wall
LABEL_PAPER, LABEL_INK, LABEL_SIZE = "#fffde7", "#1f2328", 11  # the length beside the mouse
LABEL_PX = (10.0, 8.0)  # ... right of the arrow's point and above it, so the arrow shows
PREVIEW = "preview_guide"  # the guide being dragged
# View > Guide thickness: its name, pixels more on every line, and how many times as long the dashes and the arrow are
# (thick lines with dashes as short as a thin one's would look dotted)
THICKNESS = {"thin": ("Thin", 0.0, 1.0), "medium": ("Medium", 1.0, 1.6), "thick": ("Thick", 2.0, 2.2)}
THICKNESS_KEY = "guides/thickness"
EYE = 1e-3  # nearer to the eye than this (metres ahead of it) nothing is drawn
END = 1e-4  # a line's own ends stay in its mesh, as dashes this share of it long (see _dash_mesh)


def clip_matrix(ren) -> np.ndarray:
    """4 x 4: world point -> (x, y, z, w) of *ren*'s picture, which shows -w..w of x and y."""
    m = ren.GetActiveCamera().GetCompositeProjectionTransformMatrix(ren.GetTiledAspectRatio(), -1.0, 1.0)
    return np.array([[m.GetElement(r, c) for c in range(4)] for r in range(4)], float)


def screen_dashes(P, Q, to_clip, size, dash: float = DASH_PX, gap: float = GAP_PX) -> tuple:
    """(starts, ends) in the world of the dashes along the lines P[i] -> Q[i] that a picture of *size* pixels shows:
    *dash* pixels drawn, *gap* pixels not, whatever the distance from the eye."""
    P, Q = np.asarray(P, float).reshape(-1, 3), np.asarray(Q, float).reshape(-1, 3)
    none = np.zeros((0, 3)), np.zeros((0, 3))
    if not len(P):
        return none
    one = np.ones((len(P), 1))
    hp, hq = np.hstack([P, one]) @ to_clip.T, np.hstack([Q, one]) @ to_clip.T

    def inside(h):  # >= 0 where the point is ahead of the eye and between the picture's four sides
        x, y, w = h[:, 0], h[:, 1], h[:, 3]
        return np.column_stack([w - EYE, w + x, w - x, w + y, w - y])

    fp, fq = inside(hp), inside(hq)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = fp / (fp - fq)
    enter = np.where((fp < 0) & (fq >= 0), cross, 0.0).max(axis=1)
    leave = np.where((fp >= 0) & (fq < 0), cross, 1.0).min(axis=1)
    seen = ~((fp < 0) & (fq < 0)).any(axis=1) & (enter < leave)
    if not seen.any():
        return none
    P, Q, hp, hq, enter, leave = P[seen], Q[seen], hp[seen], hq[seen], enter[seen], leave[seen]
    ha, hb = hp + (hq - hp) * enter[:, None], hp + (hq - hp) * leave[:, None]
    wa, wb = ha[:, 3], hb[:, 3]
    half = np.asarray(size, float)[:2] / 2.0
    long = np.linalg.norm((hb[:, :2] / wb[:, None] - ha[:, :2] / wa[:, None]) * half, axis=1)  # pixels in the picture
    long = np.maximum(long, 1e-9)
    step = float(dash) + float(gap)
    n = np.maximum(1, np.ceil(long / step - 1e-9)).astype(np.int64)
    i = np.repeat(np.arange(len(P)), n)
    k = np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)

    def at(px):  # the world point this many pixels along line i (a pixel is more metres further from the eye)
        f = np.minimum(px / long[i], 1.0)
        t = f * wa[i] / (wb[i] + f * (wa[i] - wb[i]))
        t = enter[i] + (leave[i] - enter[i]) * t
        return P[i] + (Q - P)[i] * t[:, None]

    return at(k * step), at(k * step + float(dash))


def _dash_mesh(row, to_clip, size, scale) -> pv.PolyData:
    """The dashes of *row* for one view (*scale* times DASH_PX long), its whole lines (a guide point's cross), and a
    speck at both ends of each dashed line: so the mesh reaches as far as its lines do from everywhere, and the view's
    depth range is right."""
    P, Q = row["P"], row["Q"]
    a, b = screen_dashes(P, Q, to_clip, size, DASH_PX * scale, GAP_PX * scale)
    speck = (Q - P) * END
    a = np.vstack([a, P, Q - speck, row["A"]])
    b = np.vstack([b, P + speck, Q, row["B"]])
    pts = np.empty((2 * len(a), 3))
    pts[0::2], pts[1::2] = a, b
    k = np.arange(len(a)) * 2
    return pv.PolyData(pts, lines=np.column_stack([np.full(len(a), 2), k, k + 1]).ravel())


class GuideLook:
    _guide_dash_rows = None  # actor name -> {"actor", "P", "Q" (dashed), "A", "B" (whole), "key" (the view drawn for)}

    _guide_ends = ()  # (from, to) of every guide line as render_guides laid them out
    _guide_thick = None  # the THICKNESS in use (None: not read from the settings yet)

    # ------------------------------------------------------------------ View > Guide thickness
    def _install_guide_look(self) -> tuple:
        menu = self._menu_named("View").addMenu("Guide thickness")
        group = QtGui.QActionGroup(self)
        self._guide_thick_acts = {}
        for size, (name, _more, _long) in THICKNESS.items():
            act = QtGui.QAction(name, self, checkable=True, checked=size == self.guide_thickness())
            act.setToolTip(f"{name} Tape Measure guides and measuring line" + (", as SketchUp's" if size == "thin" else ""))
            act.triggered.connect(lambda _=False, size=size: self.set_guide_thickness(size))
            group.addAction(act)
            menu.addAction(act)
            self._guide_thick_acts[size] = act
        return [("guidethickness", "guidewidth", "How thick the Tape Measure's guides are: GUIDETHICKNESS thin, medium "
                 "or thick.", "Guide thickness")], {"guidethickness": lambda text="": self.set_guide_thickness(text)}

    def guide_thickness(self) -> str:
        if self._guide_thick is None:
            kept = str(store.settings().value(THICKNESS_KEY, "thin") or "").lower()
            self._guide_thick = kept if kept in THICKNESS else "thin"
        return self._guide_thick

    def set_guide_thickness(self, size) -> bool:
        """Draw the guides and the measuring line "thin", "medium" or "thick" from now on, and the next time too."""
        size = str(size).strip().lower()
        if size not in THICKNESS:
            self._hint(f"Guide thickness is {self.guide_thickness()}. Type GUIDETHICKNESS thin, medium or thick")
            return False
        self._guide_thick = size
        store.settings().setValue(THICKNESS_KEY, size)
        self._guide_thick_acts[size].setChecked(True)
        self._clear_label_hover(render=False)
        self.render_guides(render=False)
        self._show_label_pick(render=False)  # a picked guide stays picked
        self.plotter.render()
        self.statusBar().showMessage(f"Guide thickness: {THICKNESS[size][0]}", 4000)
        return True

    def _guide_wide(self, width: float) -> float:
        """How many of the screen's pixels wide a line of *width* is drawn now."""
        return (width + THICKNESS[self.guide_thickness()][1]) * self._guide_px()

    # ------------------------------------------------------------------ dashes that keep their size on the screen
    def _guide_ink(self) -> str:
        """A guide's colour: black on a light sky, as SketchUp's."""
        sky = pv.Color(self.view_style.bg).float_rgb
        return OFF_AXIS_COLOR if sum(sky) / 3.0 > 0.5 else GUIDE_DARK_INK

    def _guide_px(self) -> float:
        """Screen pixels to a pixel at 100 % (Windows' scaling)."""
        return max(1.0, float(self.plotter.interactor.devicePixelRatioF()))

    def _guide_drawn_ends(self, g: dict, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """Where guide *g* is drawn from and to: on the ground a little above it, so the ground doesn't hide it."""
        lift = 0.0 if abs(float(g.get("z", 0.0)) - float(self.project.ground_z())) > 0.05 else 0.03
        return guide_endpoints_3d(g, reach=reach, z_lift=lift)

    def _guide_shown_ends(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """The two ends of guide line *i* as it is on the screen now, so what lights it up covers it dash for dash (in
        an empty design the guides count as the design, and _guide_reach grows once they are drawn)."""
        if len(self._guide_ends) == len(self.guides):
            return self._guide_ends[i]
        return self._guide_drawn_ends(self.guides[i], self._guide_reach())

    def _guide_picked_ink(self) -> str:
        return PICKED_INK if self._guide_ink() == OFF_AXIS_COLOR else self.view_style.highlight

    def _guides_plain(self):
        """Draw the guides that are neither picked nor under the mouse, black as ever (ui/labelpick.py draws those)."""
        lines, points = (set(some) for some in self.selected_guides_now())
        kind, i = self._hover_label or (None, None)
        if kind in ("guide", "gpoint") and "label_hover_line" in self.plotter.actors:
            (lines if kind == "guide" else points).add(i)
        if len(self._guide_ends) != len(self.guides):  # changed since: render_guides is on its way
            return
        self._guide_dashes_show("guides", [e for k, e in enumerate(self._guide_ends) if k not in lines],
                                self._guide_ink(), whole=[(q - v, q + v) for k, q in enumerate(self.guide_points)
                                                          if k not in points for v in np.eye(3) * 0.3])

    def _guide_dashes_show(self, name, lines, colour, *, whole=(), width: float = GUIDE_WIDTH, front: float = -8.0):
        """Draw *lines* ((from, to), ...) dashed, and *whole* ones plain, as the actor *name* (none: it goes).
        *front*: how far it is pulled towards the eye, for what is drawn over a guide."""
        rows = self._guide_dash_rows = self._guide_dash_rows or {}
        ends = [np.array([e[i] for e in some], float).reshape(-1, 3) for some in (lines, whole) for i in (0, 1)]
        if not len(ends[0]) and not len(ends[2]):
            rows.pop(name, None)
            self.plotter.remove_actor(name, render=False)
            return None
        row = dict(zip(("P", "Q", "A", "B"), ends))
        to_clip, size, scale, row["key"] = self._guide_view(self.plotter.renderer)
        mesh = _dash_mesh(row, to_clip, size, scale)
        actor = self.plotter.actors.get(name)
        if actor is not None and name in rows and rows[name]["actor"] is actor:  # the last one takes the new dashes
            actor.GetMapper().GetInput().ShallowCopy(mesh)
            actor.GetProperty().SetColor(*pv.Color(colour).float_rgb)
        else:
            actor = self.plotter.add_mesh(mesh, color=colour, name=name, pickable=False, reset_camera=False,
                                          lighting=False, render=False)
        actor.GetProperty().SetLineWidth(self._guide_wide(width))
        actor.GetMapper().SetRelativeCoincidentTopologyLineOffsetParameters(-2.0, front)
        row["actor"] = actor
        rows[name] = row
        return actor

    def _guide_view(self, ren) -> tuple:
        """(clip matrix, size in pixels, how much longer than DASH_PX a dash is, what tells this view from another) of
        *ren*."""
        to_clip, size = clip_matrix(ren), ren.GetSize()
        scale = self._guide_px() * THICKNESS[self.guide_thickness()][2]
        return to_clip, size, scale, (to_clip[[0, 1, 3]].tobytes(), tuple(size), scale)  # (not its depth range)

    def _guide_dashes_follow(self, ren, _event=None):
        """A frame of *ren* starts: lay the dashes out for where it looks from, if that is new."""
        rows = self._guide_dash_rows
        if not rows:
            return
        to_clip, size, scale, key = self._guide_view(ren)
        for name, row in list(rows.items()):
            if self.plotter.actors.get(name) is not row["actor"]:  # taken away, or its name drawn otherwise
                del rows[name]
            elif row["key"] != key:
                row["actor"].GetMapper().GetInput().ShallowCopy(_dash_mesh(row, to_clip, size, scale))
                row["key"] = key

    # ------------------------------------------------------------------ the measuring line
    def _ruler_lines(self, a, b) -> list[np.ndarray]:
        """The measuring line a -> b and, where it can be seen, its arrow at b: a V as big on the screen from any
        distance, and never longer than half the line."""
        a, b = np.asarray(a, float)[:3], np.asarray(b, float)[:3]
        line = np.vstack([a, b])
        d = b - a
        long = float(np.linalg.norm(d))
        if long < 1e-6:
            return [line]
        d /= long
        cam = self.plotter.renderer.GetActiveCamera()
        look = np.array(cam.GetDirectionOfProjection(), float)
        if not cam.GetParallelProjection():
            look = b - np.array(cam.GetPosition(), float)
        side = np.cross(d, look)
        wide = float(np.linalg.norm(side))
        if wide < 1e-3 * max(float(np.linalg.norm(look)), 1e-9):  # seen end on
            return [line]
        arrow = ARROW_PX * self._guide_px() * THICKNESS[self.guide_thickness()][2]
        size = min(arrow * self._gpt_metres_per_px(b), long / 2.0)
        back, side = b - d * size, side / wide * size * 0.4
        return [line, np.vstack([back + side, b, back - side])]

    def _ruler_label_at(self, b) -> np.ndarray:
        """Where the length of a measuring line that ends at *b* goes: beside its arrow, not on it."""
        cam = self.plotter.renderer.GetActiveCamera()
        look, up = np.array(cam.GetDirectionOfProjection(), float), np.array(cam.GetViewUp(), float)
        right = np.cross(look, up)
        right /= max(float(np.linalg.norm(right)), 1e-9)
        px = self._guide_px() * self._gpt_metres_per_px(b)
        return np.asarray(b, float) + (right * LABEL_PX[0] + np.cross(right, look) * LABEL_PX[1]) * px

    def _guide_show_drag(self, a, b, metres, guide=None, at=None):
        """What dragging a guide shows: the dashed guide (*guide*: its two ends; a guide point has none), the measuring
        line a -> b and how long it is, at *at* or beside b."""
        self._guide_dashes_show(PREVIEW, () if guide is None else (guide,), self._guide_ink())
        align = classify_line_alignment(a, b, axes_angle=self._infer_axes_angle())
        self._preview_alignment = align
        self._show_preview(self._ruler_lines(a, b), [self._ruler_label_at(b) if at is None else at],
                           [f"{abs(float(metres)):.2f} m"],
                           color=align.color if align.aligned else self._guide_ink(), label_color=LABEL_PAPER,
                           line_width=self._guide_wide(RULER_WIDTH), label_text=LABEL_INK, label_size=LABEL_SIZE)
