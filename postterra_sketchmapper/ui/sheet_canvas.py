"""Working on the sheet itself in the Drawing sheets window: the preview with what is chosen on it, zooming, and tools that
put dimensions, lines, details and guides there by clicks. A part of ui/sheets_window.py's window; picking and moving
are in ui/sheet_picking.py, the menus in ui/sheet_menus.py and the geometry in sheets/.

Nothing here adds a panel or a bar: what to click next is said in the text under the picture. Esc stops a tool; Enter, a
double click or the right button ends a chain.
"""
from __future__ import annotations

import datetime
import math
from types import SimpleNamespace

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..sheets import anchors, arrange, details, handdims, model, shapes
from ..sheets.drawing import Drawing

SNAP_PX = 9.0
MAX_ZOOM = 12.0
BLUE, ORANGE, GUIDE = QtGui.QColor(30, 110, 235), QtGui.QColor(215, 120, 0), QtGui.QColor(0, 150, 160)
DIMS = {"dim-line": "line", "dim-chain": "chain", "dim-base": "base", "dim-angle": "angle"}
SAY = {
    "dim-line": ("Click the first end of the size.", "Click the other end.",
                 "Click where the line goes. Hold Shift to measure straight across or straight up."),
    "dim-chain": ("Click the first point of the chain.", "Click the next point.", "Click where the line goes.",
                  "Click more points. Enter or a double click ends the chain."),
    "dim-base": ("Click the point all sizes start from.", "Click the next point.", "Click where the first line goes.",
                 "Click more points. Enter or a double click ends it."),
    "dim-angle": ("Click the corner of the angle.", "Click a point on the first side.", "Click a point on the second side.",
                  "Click where the angle goes."),
    "line": ("Click where the line starts.", "Click where it ends. Hold Shift to keep it straight."),
    "arrow": ("Click where the arrow starts.", "Click where it points."),
    "polyline": ("Click the first point.", "Click the next point.",
                 "Click more points. Enter or a double click ends it; a click on the first point closes it."),
    "rect": ("Click one corner.", "Click the opposite corner."),
    "circle": ("Click the middle.", "Click a point on the circle."),
    "text": ("Click what the text is about.", "Click where the text goes."),
    "textbox": ("Click where the text goes.",),
    "detail-circle": ("Click the middle of the part to show bigger.", "Click how far it reaches."),
    "detail-box": ("Click one corner of the part to show bigger.", "Click the opposite corner."),
    "guide-x": ("Click where the upright guide goes.",),
    "guide-y": ("Click where the level guide goes.",),
}
MANY = ("dim-chain", "dim-base", "polyline")  # tools that go on until they are ended
ON_VIEWS = (*DIMS, "detail-circle", "detail-box")
NEEDS = {"line": 2, "arrow": 2, "rect": 2, "circle": 2, "text": 2, "textbox": 1, "detail-circle": 2, "detail-box": 2,
         "guide-x": 1, "guide-y": 1}


def _tool(name: str) -> dict:
    return {"name": name, "hits": [], "off": None, "dir": None, "view": None}


class SheetCanvas:
    """Mixed into SheetsWindow."""

    _cv_reuse = False  # the preview may use the views as they were drawn last

    def _cv_init(self) -> None:
        self._picked: list = []  # what is chosen on the sheet (named as in sheets/arrange.py)
        self._tool: dict | None = None
        self._sd = None  # the sheet as it was composed last ...
        self._sd_of = None  # ... and what it was made from (_cv_stamp)
        self._cv_ends: dict = {}  # view -> (its line ends on the paper, the same in the model)
        self._zoom, self._centre = 1.0, None
        self._press = None  # while the mouse is down: {"kind", "px", "at", "ref", ...}
        self._hover = None
        self._cv_base = None
        self._style = dict(shapes.STYLE)
        self._skip_menu = False

    # ---- the sheet as drawn ------------------------------------------------------------------------------------------
    def _cv_stamp(self):
        return id(self._prj), getattr(self.prj, "_rev", None), self.sheet_list.currentRow()

    def _cv_compose(self, reuse: bool = False):
        """Compose the current sheet (with the views as they were drawn last when *reuse*) and keep it."""
        from ..sheets import layout

        row = self.sheet_list.currentRow()
        sd = layout.compose(self.prj, self._cur_sheet(), self._project_name(), datetime.date.today(),
                            first_section=layout.sections_before(self._sheets, row), sheets=self._sheets,
                            reuse=self._sd.results if reuse and self._sd is not None else None)
        if reuse and self._sd is not None:  # what was said when the views were drawn is still so
            sd.built = self._sd.built
            sd.warnings[:0] = sd.built
        self._sd, self._sd_of, self._cv_ends = sd, self._cv_stamp(), {}
        return sd

    def _cv_now(self):
        """The current sheet composed as it is now; None without a sheet or for one that cannot be drawn."""
        if self._cur_sheet() is None:
            return None
        if self._sd is None or self._sd_of != self._cv_stamp() or self._timer.isActive():
            self.refresh_preview()
            if not self.isVisible():
                self._cv_compose()
        return self._sd

    def _cv_commit(self) -> bool:
        """Save a change of what lies on the paper or is drawn on a view: the views need not be drawn again."""
        fresh = self._sd is not None and self._sd_of == self._cv_stamp() and not self._timer.isActive()
        sh = self._cur_sheet()
        if not self._commit(preview=False):  # nothing changed, or the project moved on and the edit was dropped
            self._cv_forget()
            self._cv_over()
            return False
        self._timer.stop()
        self._cv_reuse = fresh and len(self._sd.results) == len(sh.views)
        try:
            self.refresh_preview()
        finally:
            self._cv_reuse = False
        return True

    def _cv_forget(self) -> None:
        """Let go of chosen things that are not there any more."""
        sh = self._cur_sheet()
        self._picked = [r for r in self._picked if sh is not None and arrange.thing(sh, r) is not None]

    # ---- paper and pixels --------------------------------------------------------------------------------------------
    def _cv_frame(self) -> tuple:
        """(pixels per mm, x, y of the paper's top left corner) on the preview."""
        w, h = model.sheet_size(self._cur_sheet())
        area = self.preview.contentsRect()
        s = max(min(area.width() / w, area.height() / h), 1e-3) * self._zoom
        if self._zoom <= 1.0 or self._centre is None:
            return s, area.x() + (area.width() - w * s) / 2, area.y() + (area.height() - h * s) / 2
        cx, cy = self._centre
        return s, area.x() + area.width() / 2 - cx * s, area.y() + area.height() / 2 - (h - cy) * s

    def _cv_paper(self, pos) -> tuple:
        """The place on the paper (mm) under a point of the preview."""
        s, ox, oy = self._cv_frame()
        return (pos.x() - ox) / s, model.sheet_size(self._cur_sheet())[1] - (pos.y() - oy) / s

    def _cv_pixel(self, x: float, y: float) -> QtCore.QPointF:
        s, ox, oy = self._cv_frame()
        return QtCore.QPointF(ox + x * s, oy + (model.sheet_size(self._cur_sheet())[1] - y) * s)

    def zoom_sheet(self, factor: float, at=None) -> None:
        """Bigger or smaller about a point of the preview; never smaller than the whole sheet."""
        sh = self._cur_sheet()
        if sh is None:
            return
        area = self.preview.contentsRect()
        pos = QtCore.QPointF(area.center()) if at is None else at
        x, y = self._cv_paper(pos)
        self._zoom = min(max(self._zoom * factor, 1.0), MAX_ZOOM)
        if self._zoom <= 1.001:
            self._zoom, self._centre = 1.0, None
        else:
            w, h = model.sheet_size(sh)
            s = min(area.width() / w, area.height() / h) * self._zoom
            self._centre = (x - (pos.x() - area.x() - area.width() / 2) / s,
                            y + (pos.y() - area.y() - area.height() / 2) / s)
        self._show_image()

    def _cv_show(self) -> bool:
        """Show the sheet with what is chosen and being made; False: the plain picture will do."""
        sh = self._cur_sheet()
        if not self._full or sh is None or self._sd is None:
            return False
        area = self.preview.contentsRect()
        if area.width() < 2 or area.height() < 2:
            return False
        if self._zoom <= 1.0:
            pm = QtGui.QPixmap.fromImage(self._preview_img).scaled(area.size(), Qt.KeepAspectRatio,
                                                                   Qt.SmoothTransformation)
        else:
            from ..sheets import paint

            pm = QtGui.QPixmap(area.size())
            pm.fill(self.palette().color(QtGui.QPalette.Window))
            s, ox, oy = self._cv_frame()
            p = QtGui.QPainter(pm)
            p.translate(ox - area.x(), oy - area.y())
            p.fillRect(QtCore.QRectF(0, 0, self._sd.width * s, self._sd.height * s), Qt.white)
            paint.paint(p, self._sd, s)
            p.end()
        self._cv_base = pm
        self._cv_over()
        return True

    def _cv_over(self) -> None:
        """Draw the help lines, the frames of what is chosen and what is being made over the picture of the sheet."""
        if self._cv_base is None or self._cur_sheet() is None or not self._full:
            return
        pm, area = self._cv_base.copy(), self.preview.contentsRect()
        s, ox, oy = self._cv_frame()
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        try:
            self._cv_paint(p, s, ox - area.x() - (area.width() - pm.width()) / 2,
                           oy - area.y() - (area.height() - pm.height()) / 2)
        finally:
            p.end()
        self.preview.setPixmap(pm)

    def _cv_paint(self, p, s, ox, oy) -> None:
        sh, sd, k = self._cur_sheet(), self._sd, self._press
        w, h = model.sheet_size(sh)

        def at(x, y):
            return QtCore.QPointF(ox + x * s, oy + (h - y) * s)

        def frame(b, colour, style=Qt.DashLine, grow=1.0):
            p.setPen(QtGui.QPen(colour, 1.3, style))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QtCore.QRectF(at(b[0] - grow, b[3] + grow), at(b[2] + grow, b[1] - grow)))

        step = arrange.grid_of(sh)[0]
        while step and step * s < 5:
            step *= 5
        if step:
            p.setPen(QtGui.QPen(QtGui.QColor(60, 130, 220, 45), 1))
            for i in range(1, int(w / step) + 1):
                p.drawLine(at(i * step, 0), at(i * step, h))
            for i in range(1, int(h / step) + 1):
                p.drawLine(at(0, i * step), at(w, i * step))
        for i, (axis, v) in enumerate(arrange.guides(sh)):
            p.setPen(QtGui.QPen(GUIDE, 2.2 if ("guide", i) in self._picked else 1.1, Qt.DashDotLine))
            p.drawLine(*((at(v, 0), at(v, h)) if axis == "x" else (at(0, v), at(w, v))))
        for r in self._picked:
            b = arrange.box_of(sd, r)
            if b is not None:
                frame(b, ORANGE if arrange.locked(sh, r) else BLUE)
                if k is not None and k["kind"] == "move" and k.get("by") and not arrange.locked(sh, r):
                    dx, dy = k["by"]
                    frame((b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy), BLUE, Qt.SolidLine)
        if k is not None and k["kind"] == "band" and k.get("to"):
            (x0, y0), (x1, y1) = k["at"], k["to"]
            frame((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), BLUE, Qt.DotLine, 0.0)
        ghost = self._cv_ghost()
        if ghost is not None and ghost.prims:
            from ..sheets import paint

            p.save()
            p.translate(ox, oy)
            paint.paint(p, SimpleNamespace(width=w, height=h, drawing=ghost), s)
            p.restore()
        if self._tool is not None and self._hover is not None and self._hover["snapped"]:
            c = at(*self._hover["at"])
            p.setPen(QtGui.QPen(ORANGE, 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QtCore.QRectF(c.x() - 4, c.y() - 4, 8, 8))

    # ---- snapping ----------------------------------------------------------------------------------------------------
    def _cv_view_at(self, x: float, y: float):
        """The number of the view that measures true at a place on the paper, None for none."""
        sd, sh = self._cv_now(), self._cur_sheet()
        tol = SNAP_PX / self._cv_frame()[0]
        got = [((b[2] - b[0]) * (b[3] - b[1]), i) for i, b in enumerate(sd.boxes)
               if b is not None and sh.views[i].kind in handdims.VIEWS and sd.results[i].ctx is not None
               and b[0] - tol <= x <= b[2] + tol and b[1] - tol <= y <= b[3] + tol]
        return min(got)[1] if got else None

    def _cv_line_ends(self, i: int) -> tuple:
        if i not in self._cv_ends:
            v, w = anchors.snap_points(self._sd.results[i].ctx)
            self._cv_ends[i] = (v + np.asarray(self._sd.places[i], float), w)
        return self._cv_ends[i]

    def _cv_snap(self, x: float, y: float, view=None) -> dict:
        """{"at": the place to use, "world": the model point of a line end or None, "view", "snapped"}."""
        tol = SNAP_PX / self._cv_frame()[0]
        i = self._cv_view_at(x, y) if view is None else view
        if i is not None:
            P, W = self._cv_line_ends(i)
            if len(P):
                d = np.hypot(P[:, 0] - x, P[:, 1] - y)
                j = int(np.argmin(d))
                if d[j] <= tol:
                    return {"at": (float(P[j, 0]), float(P[j, 1])), "world": W[j], "view": i, "snapped": True}
        a = arrange.snap_point(self._cur_sheet(), x, y, tol)
        return {"at": a, "world": None, "view": i, "snapped": a != (x, y)}

    def _cv_world(self, hit: dict):
        """The model point of a place on its view."""
        if hit["world"] is not None:
            return hit["world"]
        i = hit["view"]
        return anchors.to_world(self._sd.results[i].ctx, np.asarray(hit["at"], float) - self._sd.places[i])

    # ---- tools -------------------------------------------------------------------------------------------------------
    def start_tool(self, name: str) -> bool:
        sh = self._cur_sheet()
        if sh is None:
            self._warn(["Add a sheet first."])
            return False
        self.flush_spin()
        self._wait_for_click(None)
        if self._cv_now() is None:
            return False
        if name in ON_VIEWS and not any(v.kind in handdims.VIEWS for v in sh.views):
            self._warn(["There is no plan, section or elevation on this sheet to do that on. Add one with Add view."])
            return False
        self._picked, self._tool, self._hover = [], _tool(name), None
        self.preview.setCursor(Qt.CrossCursor)
        self.preview.setFocus()
        self._cv_say()
        self._cv_over()
        return True

    def _cv_say(self) -> None:
        t = self._tool
        n = 3 if t["name"] in ("dim-chain", "dim-base") and t["off"] is not None else len(t["hits"])
        rows = SAY[t["name"]]
        self._warn([rows[min(n, len(rows) - 1)], "Esc stops."])

    def stop_tool(self) -> None:
        if self._tool is None:
            return
        self._tool = self._hover = None
        self.preview.setCursor(Qt.ArrowCursor)
        self._warn(getattr(self._sd, "warnings", None) or [])
        self._cv_over()

    def _cv_straight(self, x, y, shift) -> tuple:
        """With Shift a line goes level, upright or at 45 degrees."""
        t = self._tool
        if not shift or not t["hits"] or t["name"] not in ("line", "arrow", "polyline"):
            return x, y
        x0, y0 = t["hits"][-1]["at"]
        a = math.atan2(y - y0, x - x0)
        b = round(a / (math.pi / 4)) * math.pi / 4
        r = math.hypot(x - x0, y - y0) * math.cos(a - b)
        return x0 + r * math.cos(b), y0 + r * math.sin(b)

    def tool_click(self, x: float, y: float, shift: bool = False) -> None:
        """A click of the tool at a place on the paper (mm)."""
        t = self._tool
        if t is None or self._cv_now() is None:
            return
        name, hits = t["name"], t["hits"]
        if name in DIMS and t["off"] is None and len(hits) == (3 if name == "dim-angle" else 2):
            d = self._cv_dim(t, (x, y), shift)
            if d is None:
                return
            t["off"], t["dir"], t["big"] = d["off"], d["dir"], bool(d.get("big"))
            if name in ("dim-line", "dim-angle"):
                self.finish_tool()
                return
        elif name in ON_VIEWS:
            hit = self._cv_snap(x, y, t["view"])
            if hit["view"] is None:
                self._warn(["Click on a plan, a section or an elevation.", "Esc stops."])
                return
            if any(math.dist(hit["at"], h["at"]) < 0.02 for h in hits):
                return
            t["view"] = hit["view"]
            hit["world"] = np.asarray(self._cv_world(hit), float)
            hits.append(hit)
        else:
            hit = self._cv_snap(*self._cv_straight(x, y, shift))
            if name == "polyline" and len(hits) >= 3 \
                    and math.dist(hit["at"], hits[0]["at"]) <= SNAP_PX / self._cv_frame()[0]:
                t["closed"] = True
                self.finish_tool()
                return
            if hits and name != "text" and math.dist(hit["at"], hits[-1]["at"]) < 0.02:
                return
            hits.append(hit)
        if len(hits) == NEEDS.get(name):
            self.finish_tool()
            return
        self._cv_say()
        self._cv_over()

    def _cv_dim(self, t: dict, at, shift: bool = False):
        """The dimension of the tool's points, its line through *at* while that is open; None: not enough points."""
        hits, kind = t["hits"], DIMS[t["name"]]
        if len(hits) < (3 if kind == "angle" else 2):
            return None
        P = np.array([h["at"] for h in hits], float)
        ends = [h.get("anchor") or {"at": [float(v) for v in h["world"]]} for h in hits]
        off = t["off"]
        if kind == "angle":
            big = t.get("big")
            if off is None:
                off = max(math.dist(at, P[0]), 4.0)
                a0, a1, m = (math.atan2(q[1] - P[0, 1], q[0] - P[0, 0]) for q in (P[1], P[2], at))
                sweep = (a1 - a0) % (2 * math.pi)
                if sweep > math.pi:
                    a0, sweep = a1, 2 * math.pi - sweep
                big = (m - a0) % (2 * math.pi) > sweep
            return handdims.make(kind, ends, off, None, **({"big": True} if big else {}))
        turn, way = handdims.turn_of(self._cur_sheet().views[t["view"]]), t["dir"]
        if off is None and shift:
            x0, x1 = sorted((P[0, 0], P[1, 0]))
            across = abs(P[0, 1] - P[1, 1]) < 1e-6 or (x0 <= at[0] <= x1 and x1 - x0 > 1e-6)
            way = (0.0 if across else 90.0) - turn
        d = handdims.make(kind, ends, 0.0 if off is None else off, way)
        if off is None:
            u = handdims.along(d, P[:2], turn)
            if u is None:
                return None
            d["off"] = round(handdims.offset_at(P, u, at), 3)
        return d

    def _cv_ghost(self):
        """What a click here would make, as a Drawing on the paper."""
        t, h = self._tool, self._hover
        if t is None:
            return self._press.get("ghost") if self._press is not None else None
        if h is None or not t["hits"]:
            return None
        name, at = t["name"], h["at"]
        if name in ("detail-circle", "detail-box"):
            c = t["hits"][0]["at"]
            return shapes.draw({"t": "circle" if name == "detail-circle" else "rect", "c": c, "r": math.dist(c, at),
                                "pts": [c, at], "dash": "dashed", "weight": 0.35})
        if name not in DIMS:
            s = self._cv_shape(t, at)
            return None if s is None else shapes.draw(s)
        i, d = t["view"], Drawing()
        tt, need = dict(t, hits=list(t["hits"])), 3 if name == "dim-angle" else 2
        if (len(tt["hits"]) < need or t["off"] is not None) and h["view"] == i and h["world"] is not None:
            tt["hits"].append(h)
        got = self._cv_dim(tt, h["raw"], h["shift"]) if len(t["hits"]) >= need else None
        if got is None:
            d.line("dim", [p["at"] for p in t["hits"]] + [at], rgb=(30, 110, 235))
            return d
        for _j, g in handdims.draw(self.prj, self._cur_sheet().views[i], got, self._sd.results[i].ctx)[0]:
            d.extend(g.moved(*self._sd.places[i]))
        return d

    def _cv_shape(self, t: dict, at=None):
        """The dict of what the tool's points (and *at*) make; None for too few points."""
        pts = [[round(float(v), 3) for v in h["at"]] for h in t["hits"]]
        pts += [list(map(float, at))] if at is not None else []
        name = t["name"]
        if name == "textbox" or len(pts) < 2:
            return None
        if name == "text":  # while the place of its words is looked for
            return {"t": "line", "pts": [pts[1], pts[0]], "arrow": "end", **self._style}
        if name == "circle":
            r = round(math.dist(pts[0], pts[1]), 3)
            return {"t": "circle", "c": pts[0], "r": r, **self._style} if r > 0.05 else None
        if name == "rect":
            return {"t": "rect", "pts": pts[:2], **self._style}
        more = {"arrow": "end"} if name == "arrow" else {"closed": True} if t.get("closed") else {}
        return {"t": "line", "pts": pts, **self._style, **more}

    def finish_tool(self):
        """Make what was clicked. The name of what was made (a detail: its view), None for nothing."""
        t = self._tool
        if t is None:
            return None
        name, hits, sh = t["name"], t["hits"], self._cur_sheet()
        sd, made = self._cv_now(), None
        if name in DIMS:
            if len(hits) >= (3 if name == "dim-angle" else 2):
                if t["off"] is None:
                    t["off"] = 20.0 if name == "dim-angle" else 10.0
                for h in hits:
                    h["anchor"] = anchors.make(self.prj, sd.results[t["view"]].ctx.scene, h["world"])
                made = arrange.add_dim(sh, t["view"], self._cv_dim(t, hits[0]["at"]))
        elif name in ("detail-circle", "detail-box"):
            self.stop_tool()
            return self._cv_detail(t) if len(hits) == 2 else None
        elif name in ("guide-x", "guide-y"):
            if hits:
                axis = name[-1]
                arrange.set_guides(sh, [*arrange.guides(sh), [axis, hits[0]["at"][0 if axis == "x" else 1]]])
                made = ("guide", len(arrange.guides(sh)) - 1)
        elif name in ("text", "textbox"):
            self.stop_tool()
            text = self._ask_words("Text on the sheet", "") if len(hits) == NEEDS[name] else ""
            if not text or sh is not self._cur_sheet():
                return None
            made = arrange.add_shape(sh, {
                "t": "text", "at": [round(v, 2) for v in hits[-1]["at"]], "text": text, "size": shapes.TEXT, "box": True,
                "to": [round(v, 2) for v in hits[0]["at"]] if name == "text" else None, **self._style})
        else:
            s = self._cv_shape(t)
            made = None if s is None else arrange.add_shape(sh, s)
        if made is None:
            self.stop_tool()
            return None
        self._cv_commit()
        if self._tool is not None and made[0] != "guide":  # the same again, until Esc
            self._tool = _tool(name)
            self._cv_say()
        else:
            self.stop_tool()
            self._picked = [made]
        self._cv_over()
        return made

    def _ask_words(self, title: str, now: str) -> str:
        text, ok = QtWidgets.QInputDialog.getMultiLineText(self, title, "Write the words:", now)
        return text.strip("\n") if ok and text.strip() else ""

    # ---- details -----------------------------------------------------------------------------------------------------
    def _cv_detail(self, t: dict):
        """A new detail view round what was clicked, on this sheet where there is most room."""
        sh, sd, i = self._cur_sheet(), self._sd, t["view"]
        src, ctx = sh.views[i], sd.results[i].ctx
        if src.kind == "detail":
            self._warn(["A detail cannot be taken from another detail. Take it from the view itself."])
            return None
        a, b = (np.asarray(h["at"], float) for h in t["hits"])
        w0, w1 = (np.asarray(h["world"], float) for h in t["hits"])
        k, round_one = float(ctx.proj.k), t["name"] == "detail-circle"
        size = math.dist(a, b) / k if round_one else tuple(abs(float(v)) / k for v in (b - a))
        if (size if round_one else min(size)) < details.MIN_M:
            self._warn(["That is too small to show bigger. Click the two points further apart."])
            return None
        arrange.pin(sh, sd)
        if details.view_id(src) is None:
            src.extra["id"] = details.new_id(self._sheets)
        scale = max([s for s in model.ALL_SCALES if s <= src.scale / 4] or [1])
        centre = w0 if round_one else (w0 + w1) / 2
        v = details.make(self.prj, ctx.scene, src, "circle" if round_one else "box", centre, size, scale)
        v.extra["id"] = details.new_id(self._sheets)
        x, y = self._cv_free_place(sh, sd, *(m * 1000.0 / scale for m in details.size_of(v.options)))
        # a detail is drawn round the origin of its view: its middle has to come to x, y
        c = np.asarray(ctx.to_view(centre.reshape(1, 3)), float)[0] * src.scale / scale
        v.x, v.y = round(x - float(c[0]), 3), round(y - float(c[1]), 3)
        sh.views.append(v)
        self._commit()
        self._show_sheet(len(sh.views) - 1)
        self._wait_for_click("place")
        self.preview.setFocus()
        self._cv_now()
        self._warn(["The detail is on the sheet. Click where its middle should be, or press Esc to leave it there. Its "
                    f"scale is 1:{scale}: change it left of the picture.", *self._sd.warnings])
        return v

    @staticmethod
    def _cv_free_place(sh, sd, w: float, h: float) -> tuple:
        """The middle of the place where a drawing of w x h mm (and its title) covers least of the other views."""
        from ..sheets import layout

        x0, y0, x1, y1 = layout.view_area(sh)
        W, H = min(w + 8, x1 - x0), min(h + 2 * layout.VIEW_TITLE_BAND, y1 - y0)
        best = None
        for y in np.linspace(y1 - H / 2, y0 + H / 2, 9):
            for x in np.linspace(x0 + W / 2, x1 - W / 2, 13):
                over = sum(max(0.0, min(x + W / 2, b[2]) - max(x - W / 2, b[0]))
                           * max(0.0, min(y + H / 2, b[3]) - max(y - H / 2, b[1])) for b in sd.boxes if b is not None)
                if best is None or over < best[0] - 1e-6:
                    best = (over, float(x), float(y))
        return best[1], best[2]
