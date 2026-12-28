"""Faces and edges chosen one by one in the window (the work itself is in face_pick.py).

In Select a click still takes the whole object; a double click takes the one face under the mouse with its edges and a
triple click the whole object again. On an exploded building (loose_faces.py) one click takes one face or edge, as
in SketchUp. With Tools › Faces and Edges › Select Faces and Edges on, one click takes one
face or edge, Ctrl and Shift add or take out, and a selection box takes the faces in it. What is chosen can then be
deleted, moved (Move tool), pushed together (Push/Pull), painted together (Paint Bucket) and copied."""
from __future__ import annotations

import contextlib

import numpy as np
from PySide6 import QtCore, QtWidgets
from shapely.geometry import Polygon

from .. import cad, editable, face_make, lines3d, units, wall_things
from .. import face_pick as fp
from ..cad import CadInputError
from ..modeling import line_ray_param
from ..solid import FaceError

COMMANDS = [
    ("pickfaces", "selectfaces", "One click in Select takes one face or edge (again: whole objects)",
     "Select Faces and Edges"),
    ("growfaces", "addneighbours", "Add the neighbours of the chosen faces or edges", "Add the Neighbours"),
    ("movefaces", "", "Move the chosen faces and edges: type right, back, up (like 1,0,0.5)", "Move Faces"),
    ("pushfaces", "", "Push or pull all chosen faces by a distance", "Push/Pull the Faces"),
    ("paintfaces", "", "Paint all chosen faces with the current material", "Paint the Faces"),
    ("copyfaces", "", "The chosen faces as free faces, the chosen edges as 3D lines", "Copy Faces and Edges"),
    ("deletefaces", "", "Delete the chosen faces and edges", "Delete Faces and Edges"),
    ("closeholes", "closeopenings", "Close the flat openings of the selected open shapes", "Close Openings"),
]
EDGE_PX = 6  # this near an edge, a click takes the edge
MOST_TRIANGLES = 20_000  # a model with more is not looked at face by face
CHOSEN = "#ff7a00"
KEY_AXIS = {"Right": "x", "Left": "y", "Up": "z", "Down": None}
DRAGS = ("fsmove", "fspush")


class FaceSelect:
    """MainWindow part: faces and edges as a selection of their own."""

    # ------------------------------------------------------------------ entry point (called by _install_face_editing)
    def _fs_install(self) -> tuple:
        self._fs_on = False
        self._fs_faces, self._fs_edges = set(), set()  # (part, face number), (part, (vertex, vertex))
        self._fs_keys = {}  # part -> what its shape was when it was chosen (it changed: the choice is let go)
        self._fs_solids = {}
        self._fs_clicks = None  # (time, x, y, which click of the row, was it on a size label?)
        self._fs_inside = False
        self._fs_last = None  # the move or push that a typed number makes exact
        self._fs_lock = None
        self._fs_usual_click, self.click_at = self.click_at, self._fs_click_at
        self._fs_usual_update, self._drag_update = self._drag_update, self._fs_drag_update
        self._fs_usual_end, self._end_drag = self._end_drag, self._fs_end_drag
        self._fs_usual_cancel, self._cancel_active_drag = self._cancel_active_drag, self._fs_cancel_drag
        self._fs_usual_begin, self._begin_drag = self._begin_drag, self._fs_begin_drag
        self._fs_usual_paint, self._paint_click = self._paint_click, self._fs_paint_click
        safe = self._md_safe
        runs = self._fs_runs = {
            "pickfaces": safe(lambda _t: self._fs_act.toggle()),
            "growfaces": safe(self._fs_grow),
            "movefaces": safe(self._fs_move_typed),
            "pushfaces": safe(self._fs_push_typed),
            "paintfaces": safe(lambda _t: self._fs_paint()),
            "copyfaces": safe(self._fs_copy),
            "deletefaces": safe(lambda _t: self._fs_delete()),
            "closeholes": safe(self._fs_close),
        }
        entry = self._fe_entry
        self._fs_act = entry("Select Faces and Edges", "One click in Select takes one face or edge; Ctrl or Shift adds "
                             "or takes out. Off: a double click takes a face", None, checkable=True)
        self._fs_act.toggled.connect(self._fs_switch)
        self._fs_context = [
            entry("Add the Neighbours", "The faces beside the chosen ones are chosen too", runs["growfaces"]),
            entry("Move Faces…", "Move the chosen faces and edges by typed distances (or drag them with the Move tool)",
                  lambda _t: self._fs_ask_move()),
            entry("Push/Pull the Faces…", "Push or pull all chosen faces the same distance",
                  lambda _t: self._fs_ask_push()),
            entry("Paint the Faces", "All chosen faces take the current material", runs["paintfaces"]),
            entry("Copy Faces and Edges", "Free faces and 3D lines where the chosen faces and edges are",
                  runs["copyfaces"]),
            entry("Delete Faces and Edges", "Delete what is chosen (or press Delete)", runs["deletefaces"]),
        ]
        entry("Close Openings", "Close the flat openings of the selected open shapes", runs["closeholes"])
        return list(COMMANDS), runs

    def _fs_switch(self, on):
        self._fs_on = bool(on)
        if on:
            if self.click_mode != "select":
                self.set_mode("select")
            self._set_selection(set(), set())
        else:
            self._fs_clear()
        self.plotter.render()
        self._md_say("Select takes faces and edges now · Ctrl adds, Shift adds or takes out" if on else
                     "Select takes whole objects again · a double click takes one face")

    # ------------------------------------------------------------------ what is chosen
    def _fs_chosen(self) -> bool:
        return bool(getattr(self, "_fs_faces", None) or getattr(self, "_fs_edges", None))

    def _fs_key(self, part):
        kind, iid, what = part
        if kind == "m":
            m = self.project.model(iid)
            return None if m is None else (*[id(p.vertices) for p in m.parts], m.matrix.tobytes())
        b = self.project.building(iid)
        if b is None or (what == "roof" and b.roof is None):
            return None
        if what == "roof":
            return (id(b.roof.solid),)
        return (id(b.solid),) if b.solid is not None else (b.polygon.wkb, b.base_z, b.roof_z)

    def _fs_solid(self, part):
        """The faces of one part: a building's walls, its roof piece, or a model (NotEditable when it has none)."""
        from ..project import _solid_of

        key = self._fs_key(part)
        if key is None:
            return None
        got = self._fs_solids.get(part)
        if got is None or got[0] != key:
            kind, iid, what = part
            if kind == "m":
                m = self.project.model(iid)
                if m.triangles > MOST_TRIANGLES:
                    raise editable.NotEditable(f"'{m.name}' is too big to choose its faces one by one.")
                got = (key, editable.kept_shape(m, editable.AUTO_FACES).solid, m.parts)
            else:
                b = self.project.building(iid)
                got = (key, b.roof.solid if what == "roof" else _solid_of(b), b)
            if len(self._fs_solids) > 200:
                self._fs_solids.clear()
            self._fs_solids[part] = got
        return got[1]

    def _fs_parts(self) -> list:
        return sorted({p for p, _x in self._fs_faces | self._fs_edges})

    def _fs_of(self, part) -> tuple:
        return {f for p, f in self._fs_faces if p == part}, {e for p, e in self._fs_edges if p == part}

    def _fs_set(self, faces=(), edges=(), say=True):
        self._fs_faces, self._fs_edges = set(faces), set(edges)
        self._fs_keys = {p: self._fs_key(p) for p in self._fs_parts()}
        if self._fs_chosen():
            if self._has_selection():
                self._set_selection(set(), set())
            if getattr(self, "selected_roof", None) is not None:
                self.clear_roof_selection()
        self._fs_draw()
        self._update_edit_actions()  # the Delete key takes chosen faces and edges too
        if say and self._fs_chosen():
            self.statusBar().showMessage(self._fs_words())

    def _fs_clear(self):
        if self._fs_chosen():
            self._fs_set()

    def _fs_tidy(self):
        """What changed meanwhile (undone, edited, deleted, hidden) is not chosen any more."""
        hb, hm = self._hidden_now()
        gone = {p for p in self._fs_parts() if self._fs_keys.get(p) is None or self._fs_key(p) != self._fs_keys[p]
                or p[1] in (hm if p[0] == "m" else hb)}
        if gone:
            self._fs_faces = {x for x in self._fs_faces if x[0] not in gone}
            self._fs_edges = {x for x in self._fs_edges if x[0] not in gone}

    def _fs_words(self) -> str:
        unit = getattr(self.project, "display_unit", "m")
        area, long, loose, bits = 0.0, 0.0, 0, []
        for part in self._fs_parts():
            s = self._fs_solid(part)
            faces, edges = self._fs_of(part)
            area += sum(s.area(f) for f in faces)
            edges = edges - fp.edges_of_faces(s, faces)
            loose += len(edges)
            long += fp.edge_length(s, edges)
        n = len(self._fs_faces)
        if n:
            bits.append(f"{n} face{'s' if n > 1 else ''} · {units.format_area(area, unit=unit)}")
        if loose:
            bits.append(f"{loose} edge{'s' if loose > 1 else ''} · {units.format_length(long, unit=unit)}")
        return " · ".join(bits) + " · Delete, Move, Push/Pull, Paint or right-click"

    # ------------------------------------------------------------------ drawing
    def _sketch_after_render(self):
        super()._sketch_after_render()
        if getattr(self, "_fs_faces", None) is not None:
            self._fs_tidy()
            self._fs_draw()

    def _fs_draw(self):
        from ..gui import lines_mesh, poly_mesh

        Vs, Fs, thin, thick, at = [], [], [], [], 0
        for part in self._fs_parts():
            s = self._fs_solid(part)
            faces, edges = self._fs_of(part)
            V, F, own = s.triangles()
            F = np.asarray(F)[np.isin(own, sorted(faces))]
            if len(F):
                Vs.append(V)
                Fs.append(F + at)
                at += len(V)
            rim = fp.edges_of_faces(s, faces)
            thin += [s.vertices[list(e)] for e in rim]
            thick += [s.vertices[list(e)] for e in edges - rim]
        pl = self.plotter
        for name, there in (("fs_faces", Fs), ("fs_rims", thin), ("fs_edges", thick)):
            if not there and name in pl.actors:
                pl.remove_actor(name, render=False)
        same = dict(pickable=False, reset_camera=False, render=False, lighting=False, color=CHOSEN)
        if Fs:
            a = pl.add_mesh(poly_mesh(np.vstack(Vs), np.vstack(Fs)), name="fs_faces", opacity=0.45, **same)
            a.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -4.0)
        for name, rows, wide in (("fs_rims", thin, 3), ("fs_edges", thick, 6)):
            if rows:
                self._pull_line_in_front(pl.add_mesh(lines_mesh(rows), name=name, line_width=wide, **same))

    # ------------------------------------------------------------------ clicks
    def _fs_under(self, x, y):
        """(part, solid, face, the hit) under the mouse, or None; only what may be edited now."""
        if self._in_plan(x, y):
            return None
        hit = self._model_hit(x, y)
        if hit is None:
            return None
        if hit.get("mid") is not None:
            if not self._fe_can_edit(hit["mid"]):
                return None
            part = ("m", int(hit["mid"]), "model")
        elif hit.get("bid") is not None and self._loose(hit["bid"]):
            part = ("b", int(hit["bid"]), "roof" if hit.get("roof") else "walls")
        else:
            return None
        s = self._fs_solid(part)
        f = None if s is None else s.face_at(hit["pos"], hit["normal"], tol=0.1)
        if f is None:
            return None
        ray = self._display_ray(x, y)
        if ray is not None:
            f = self._face_toward(s, f, hit["pos"], ray[1])
        return part, s, int(f), hit

    def _fs_edge_at(self, x, y, s, f):
        """The edge of face *f* within a few pixels of the mouse."""
        edges = sorted(fp.edges_of_faces(s, [f]))
        project = self._pp_make_projector(self._renderer_at(x, y))
        if project is None or not edges:
            return None
        xy, front = project(s.vertices[np.array(edges).reshape(-1)])
        A, B, ok = xy[0::2], xy[1::2], front[0::2] & front[1::2]
        d, at = B - A, np.array([x, y], float)
        t = np.clip(np.einsum("ij,ij->i", at - A, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-12), 0, 1)
        far = np.where(ok, np.linalg.norm(A + t[:, None] * d - at, axis=1), np.inf)
        k = int(np.argmin(far))
        return edges[k] if far[k] <= EDGE_PX else None

    def _fs_count(self, x, y) -> int:
        """Which click of a quick row on one spot this is: 1, 2 or 3."""
        now = QtCore.QTime.currentTime().msecsSinceStartOfDay()
        last = self._fs_clicks
        n, boxed = 1, False
        if (last is not None and 0 <= now - last[0] <= QtWidgets.QApplication.doubleClickInterval()
                and abs(last[1] - x) + abs(last[2] - y) <= 8):
            n, boxed = last[3] % 3 + 1, last[4]
        if n == 1:
            boxed = bool(getattr(self, "_size_boxes", None)) and self._size_box_at(x, y) is not None
        self._fs_clicks = (now, x, y, n, boxed)
        return n

    def _fs_free(self, x, y) -> bool:
        """Nothing else wants this click: no command, sticker, size box or placing under way."""
        if (self.click_mode != "select" or self.is_presenting or self._in_plan(x, y) or self._placing is not None
                or self._axes_pick is not None or self.is_texture_positioning() or self.is_placing_image()
                or getattr(self, "_ask", None) is not None):
            return False
        if self._fs_clicks is not None and self._fs_clicks[4]:  # a size label (one that only the first click of a
            return False  # double click brought up does not count)
        return self._sticker_at(x, y) is None and self.label_at(x, y) is None  # (a guide or label lies over the faces)

    def _fs_click_at(self, x, y, ctrl=False, shift=None, keys=True):
        if self._fs_inside or self.click_mode != "select" or self.is_presenting:
            return self._fs_usual_click(x, y, ctrl, shift, keys)
        held = self._shift_held() if shift is None and keys else bool(shift)
        n = self._fs_count(x, y)
        self._fs_inside = True
        try:
            done = None
            if self._fs_on or self._fs_apart(x, y):
                done = self._fs_pick(x, y, n, ctrl, held)
            elif n == 2 and not ctrl and not held:
                done = self._fs_double(x, y)
            else:
                self._fs_clear()
            if done is not None:
                return done
            done = self._fs_usual_click(x, y, ctrl, shift, keys)
        finally:
            self._fs_inside = False
        if n == 3 and done and self._has_selection():
            self.statusBar().showMessage("The whole object is selected · a double click takes one face")
        return done

    def _fs_apart(self, x, y) -> bool:
        """Is the thing under the mouse an exploded building (loose_faces.py)? One click takes one face or edge."""
        if not any(b.exploded for b in self.project.buildings) or self._in_plan(x, y):
            return False
        hit = self._model_hit(x, y) or {}
        b = self.project.building(hit["bid"]) if hit.get("mid") is None and hit.get("bid") is not None else None
        return b is not None and b.exploded and self._loose(b.id)

    def _fs_double(self, x, y):
        """The second click of a double click: the face under the mouse with its edges. None: the click does what it
        always did (a group opens, a label or sticker is picked)."""
        if not self._fs_free(x, y):
            return None
        try:
            got = self._fs_under(x, y)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return True
        if got is None:
            return None
        part, s, f, _hit = got
        bids, mids = self._selection()
        roof = getattr(self, "selected_roof", None)
        if part[1] not in (mids if part[0] == "m" else [*bids, roof]):
            return None  # the first click took something else (a label, a guide)
        self._last_click = None
        self._fs_set({(part, f)}, {(part, e) for e in fp.edges_of_faces(s, [f])})
        self.plotter.render()
        return True

    def _fs_pick(self, x, y, n, ctrl, shift):
        """A click with Select Faces and Edges on."""
        if not self._fs_free(x, y):
            return None
        if n == 3 and not ctrl and not shift:
            self._fs_clear()
            return None  # the whole object
        if n == 2 and self.project.groups:
            hit = self._model_hit(x, y) or {}
            kind, iid = ("model", hit["mid"]) if hit.get("mid") is not None else ("building", hit.get("bid"))
            if iid is not None and self._group_target(kind, iid) is not None:
                self._fs_clear()
                return None  # opens the group
        try:
            got = self._fs_under(x, y)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return True
        if got is None:
            if not (ctrl or shift):
                self._fs_clear()
            return None
        if n == 2 and (ctrl or shift):  # (the second click would take out what the first one added)
            return True
        part, s, f, _hit = got
        if n == 2:
            faces, edges = {(part, f)}, {(part, i) for i in fp.edges_of_faces(s, [f])}
        else:
            e = self._fs_edge_at(x, y, s, f)
            faces, edges = (set(), {(part, e)}) if e is not None else ({(part, f)}, set())
            if shift and ctrl:
                faces, edges = self._fs_faces - faces, self._fs_edges - edges
            elif shift:
                faces, edges = self._fs_faces ^ faces, self._fs_edges ^ edges
            elif ctrl:
                faces, edges = self._fs_faces | faces, self._fs_edges | edges
        self._last_click = None
        self._fs_set(faces, edges)
        self.plotter.render()
        return True

    def _end_box(self, d):
        """A selection box or Lasso with Select Faces and Edges on takes faces."""
        if not getattr(self, "_fs_on", False) or not d["started"]:
            return super()._end_box(d)
        from .sketchup_extras import loop_is_anticlockwise

        band = d.get("band")
        if band is not None:
            band.hide()
            band.deleteLater()
        iren = self.plotter.iren.interactor
        add, flip = bool(iren.GetControlKey() or iren.GetAltKey()), bool(iren.GetShiftKey())
        (px, py), (x, y) = d["press"], d.get("end", d["press"])
        if d.get("lasso"):
            area = Polygon(d["loop"]).buffer(0) if len(d["loop"]) >= 3 else None
            if area is None or area.is_empty:
                self.statusBar().showMessage("Draw a loop round the faces you want")
                return None
            crossing = loop_is_anticlockwise(d["loop"])
        else:
            area, crossing = (min(px, x), min(py, y), max(px, x), max(py, y)), x < px
        got, left = self._fs_in_box(d["ren"], area, crossing)
        if add and flip:
            got = self._fs_faces - got
        elif add:
            got |= self._fs_faces
        elif flip:
            got ^= self._fs_faces
        self._fs_set(got, self._fs_edges if add or flip else ())
        more = f" · {left} model(s) too big for this were left out" if left else ""
        self.statusBar().showMessage((self._fs_words() if self._fs_chosen() else "No faces in the box") + more)
        self.plotter.render()
        return None

    def _fs_in_box(self, ren, area, crossing) -> tuple:
        """The faces in a box or loop on the screen, and how many models were too big to look at."""
        from .sketchup_extras import box_hits

        prj, out, left = self.project, set(), 0
        hb, hm = self._hidden_now()
        parts = [("b", b.id, w) for b in prj.buildings if b.id not in hb and self._loose(b.id)
                 for w in (("walls", "roof") if b.roof is not None else ("walls",))]
        parts += [("m", m.id, "model") for m in prj.models if m.id not in hm and not lines3d.is_lines(m)
                  and not self._is_ground_model(m)
                  and (not prj.groups or (prj.is_inside("model", m.id, self.edit_context)
                                          and prj.pick_target("model", m.id, self.edit_context) is None))]
        project = self._pp_make_projector(ren)
        for part in parts:
            try:
                s = self._fs_solid(part)
            except ValueError:
                left += 1
                continue
            xy, front = project(s.vertices)
            out |= {(part, f) for f, face in enumerate(s.faces)
                    if box_hits(xy[list(face[0])], front[list(face[0])], area, crossing)}
        return out, left

    def escape_pressed(self):
        if self._fs_chosen() and self.click_mode == "select" and not self.is_presenting and self._drag is None:
            self._fs_clear()
            self.plotter.render()
            return
        super().escape_pressed()

    def _ext_context_items(self, menu):
        super()._ext_context_items(menu)
        if self._fs_chosen():
            menu.addMenu("Chosen Faces and Edges").addActions(self._fs_context)

    # ------------------------------------------------------------------ changing what is chosen
    def _fs_need(self, faces=False):
        if not self._fs_chosen() or (faces and not self._fs_faces):
            raise ValueError("Choose a face first: double-click it in Select, or turn on Tools › Faces and Edges › "
                             "Select Faces and Edges.")
        locked = self.project.locked_items()
        for kind, iid, _w in self._fs_parts():
            if iid in locked[1 if kind == "m" else 0]:
                raise ValueError("It is locked (its tag or its group): unlock it first.")

    @contextlib.contextmanager
    def _fs_step(self):
        """One undo step; nothing has changed when it fails. Models in the choice become editable first (the parts
        stay in the same order: new buildings get the highest numbers)."""
        from ..solid_ops import _OneStep

        prj = self.project
        was = (set(self._fs_faces), set(self._fs_edges))
        try:
            with _OneStep(prj):
                mids = [p[1] for p in self._fs_parts() if p[0] == "m"]
                if mids:
                    got = editable.make_editable(prj, mids, most=editable.AUTO_FACES, unique=not self.edit_path)
                    now = {p: ("b", got["ids"][p[1]], "walls") if p[0] == "m" else p for p in self._fs_parts()}
                    self._fs_faces = {(now[p], f) for p, f in self._fs_faces}
                    self._fs_edges = {(now[p], e) for p, e in self._fs_edges}
                yield
        except ValueError:
            prj.undo()
            prj._redo.pop()
            self._fs_faces, self._fs_edges = was
            raise

    def _fs_edit(self, part, fn):
        """Part *part* changed by fn(solid) -> solid."""
        prj = self.project
        (prj.roof_face_edit if part[2] == "roof" else prj._face_edit)(part[1], fn, checkpoint=False)

    def _fs_changed(self, keep, text):
        """After a change: redraw, and choose *keep* [(part, [(point, normal)], [(a, b)])] again where they are now."""
        faces, edges = set(), set()
        for part, spots, ends in keep:
            s = self._fs_solid(part)
            if s is not None:
                faces |= {(part, f) for f in (fp.find_face(s, p, n) for p, n in spots) if f is not None}
                edges |= {(part, e) for e in (fp.find_edge(s, a, b) for a, b in ends) if e is not None}
        self._fs_faces, self._fs_edges = faces, edges
        self._fs_keys = {p: self._fs_key(p) for p in self._fs_parts()}
        self._after_model_change(select=[])
        self._md_say(text, undo=True)

    def _fs_spots(self, part, delta=(0.0, 0.0, 0.0)) -> tuple:
        """Where the chosen faces and edges of a part are, to find them again after a change."""
        s = self._fs_solid(part)
        faces, edges = self._fs_of(part)
        d = np.asarray(delta, float)
        return ([(fp.inside_point(s, f) + d, s.normal(f)) for f in sorted(faces)],
                [(s.vertices[a] + d, s.vertices[b] + d) for a, b in sorted(edges)])

    def _fs_grow(self, _text=""):
        self._fs_need()
        faces, edges = set(), set()
        for part in self._fs_parts():
            f, e = fp.grown(self._fs_solid(part), *self._fs_of(part))
            faces |= {(part, i) for i in f}
            edges |= {(part, i) for i in e}
        more = faces != self._fs_faces or bool(edges - self._fs_edges)
        self._fs_set(faces, edges)
        self.plotter.render()
        self._md_say(self._fs_words() if more else "There are no more neighbours")

    def delete_chosen_faces(self) -> bool:
        """The Delete key (gui.delete_selection): True when faces or edges were chosen."""
        if not self._fs_chosen():
            return False
        self._fs_runs["deletefaces"]("")
        return True

    def _fs_delete(self):
        self._fs_need()
        prj = self.project
        total = {"faces": 0, "closed": 0, "joined": 0, "open": 0}
        with self._fs_step():
            gone = []
            for part in self._fs_parts():
                out, what = fp.without(self._fs_solid(part), *self._fs_of(part))
                if out is None:
                    if part[2] == "roof":
                        raise ValueError("That is the whole roof: select the roof and press Delete.")
                    gone.append(part[1])
                elif what["open"] and prj.building(part[1]).roof is not None:
                    raise ValueError("A building with a roof piece has to stay closed. Explode it first (Ctrl+Shift+G): "
                                     "after that any face can go.")
                else:
                    self._fs_edit(part, lambda _s, out=out: out)
                for k in total:
                    total[k] += what[k]
            if gone:
                prj.remove_items(gone, [])
        n, e = total["faces"], total["joined"]
        bits = [f"{e} edge{'s' if e > 1 else ''} gone, the faces are one now"] if e else []
        bits += [f"{n} face{'s' if n > 1 else ''} deleted"] if n else []
        bits += ["the surface closed up"] if total["closed"] else []
        bits += ["it is open there now (Close Openings closes it)"] if total["open"] else []
        self._fs_changed([], " · ".join(bits))

    def _fs_close(self, _text=""):
        from ..project import _solid_of

        prj = self.project
        ids = sorted({p[1] for p in self._fs_parts() if p[0] == "b"} | set(self._selection()[0]))
        if not ids:
            raise ValueError("Select an open shape first (Make Editable makes one of a model).")
        rows = [(i, *fp.close_openings(_solid_of(prj.building(i)))) for i in ids]
        done, left = sum(r[2] for r in rows), sum(r[3] for r in rows)
        if not done:
            raise ValueError("The openings are not flat, so one face cannot close them: move their edges level first."
                             if left else "There are no openings to close.")
        self._fs_set(say=False)
        with self._fs_step():
            for i, s, n, _left in rows:
                if n:
                    prj._face_edit(i, lambda _s, s=s: s, checkpoint=False)
        self._after_model_change(select=ids)
        self._md_say((f"{done} openings closed" if done > 1 else "The opening is closed")
                     + (f" · {left} that are not flat stay open" if left else ""), undo=True)

    def _fs_paint(self):
        self._fs_need(faces=True)
        mat = self._current_material()
        if mat is None:
            raise ValueError("Choose a material first (Materials panel).")
        name, img = mat
        prj = self.project
        spots = [self._fs_spots(part) for part in self._fs_parts()]
        n = len(self._fs_faces)
        with self._fs_step():
            parts = self._fs_parts()
            for part, (faces, _ends) in zip(parts, spots):
                for point, normal in faces:
                    key = prj.face_key_at(part[1], point, normal, roof_part=part[2] == "roof")
                    if key:
                        prj.set_face_texture(part[1], key, img, self.t_w.value(), self.t_h.value(), name,
                                             checkpoint=False)
        self._fs_changed([(p, *s) for p, s in zip(parts, spots)],
                         f"{n} faces painted with {name}" if n > 1 else f"Face painted with {name}")

    def _fs_paint_click(self, x, y):
        if (self._fs_faces and not self._alt_held() and not getattr(self, "_sample_pick_mode", False)
                and not self.is_projected_map_paint_active()):
            try:
                got = self._fs_under(x, y)
            except ValueError:
                got = None
            if got is not None and (got[0], got[2]) in self._fs_faces:
                return self._fs_runs["paintfaces"]("")
        return self._fs_usual_paint(x, y)

    def _fs_copy(self, text=""):
        """Free faces and 3D lines over the chosen faces and edges; a distance typed puts the faces that far off."""
        self._fs_need()
        off = cad.parse_length(text) if text else 0.01
        prj = self.project
        sheets, runs = [], []
        for part in self._fs_parts():
            s = self._fs_solid(part)
            faces, edges = self._fs_of(part)
            for f in sorted(faces):
                n = s.normal(f)
                at = s.vertices[s.faces[f][0][0]]
                plane = face_make.Plane.of(at, n)
                rings = [plane.flat(s.vertices[list(loop)]) for loop in s.faces[f]]
                sheets.append((face_make.Plane(at + n * off, plane.u, plane.v, plane.n), Polygon(rings[0], rings[1:])))
            runs += [(s.vertices[list(e)], False) for e in sorted(edges - fp.edges_of_faces(s, faces))]
        prj.checkpoint()
        made = [face_make.add_face(prj, plane, poly).id for plane, poly in sheets]
        bits = [f"{len(sheets)} free face{'s' if len(sheets) > 1 else ''}"] if sheets else []
        if runs:
            made.append(lines3d.add_lines(prj, lines3d.weld_runs(runs), name="Edges").id)
            bits.append("3D lines along the edges")
        self._fs_set(say=False)
        self._md_done(made, " and ".join(bits) + " made"
                      + (f", {self._md_len(off)} off the surface" if sheets else "") + " · Move takes them away")

    # ---- moving and pushing: typed
    def _fs_numbers(self, text) -> np.ndarray:
        bits = [t for t in str(text).replace("@", "").split(",") if t.strip()]
        if len(bits) not in (2, 3):
            raise ValueError("Type how far right, back and up, like 1,0,0.5")
        return np.array([cad.parse_length(t) for t in bits] + [0.0] * (3 - len(bits)))

    def _fs_ready(self, faces=False) -> bool:
        """Is something chosen that can be changed? Says so when not."""
        return self._md_safe(lambda _t: self._fs_need(faces))("")

    def _fs_move_typed(self, text=""):
        if not text:
            return self._fs_ask_move()
        self._fs_need()
        return self._fs_move_by(self._fs_numbers(text))

    def _fs_ask_move(self):
        if not self._fs_ready():
            return False
        got = self._md_ask("Move Faces", "How far? (The Move tool drags them too.)",
                           [("x", "Right (red)", "text", "0", None), ("y", "Back (green)", "text", "0", None),
                            ("z", "Up (blue)", "text", "0", None)], "Move")
        return False if got is None else self._fs_runs["movefaces"](f"{got['x']},{got['y']},{got['z']}")

    def _fs_push_typed(self, text=""):
        if not text:
            return self._fs_ask_push()
        self._fs_need(faces=True)
        return self._fs_push_by(cad.parse_length(text))

    def _fs_ask_push(self):
        if not self._fs_ready(faces=True):
            return False
        got = self._md_ask("Push/Pull the Faces", "How far? A number below 0 pushes in.",
                           [("d", "Distance", "text", "0.5", None)], "OK")
        return False if got is None else self._fs_runs["pushfaces"](got["d"])

    def _fs_move_by(self, delta):
        delta = np.asarray(delta, float)
        long = float(np.linalg.norm(delta))
        if long < 1e-9:
            raise ValueError("That is no distance.")
        before = (set(self._fs_faces), set(self._fs_edges), dict(self._fs_keys))
        n, e = len(self._fs_faces), len(self._fs_edges)
        spots = [self._fs_spots(p, delta) for p in self._fs_parts()]
        with self._fs_step():
            parts = self._fs_parts()
            for part in parts:
                ids = fp.vertices_of(self._fs_solid(part), *self._fs_of(part))
                self._fs_edit(part, lambda s, ids=ids: fp.moved(s, ids, delta))
        what = ("Faces" if n > 1 else "Face") if n else ("Edges" if e > 1 else "Edge")
        self._fs_changed([(p, *s) for p, s in zip(parts, spots)], f"{what} moved {self._md_len(long)}")
        self._fs_last = {"kind": "fsmove", "before": before, "way": delta / long, "undo": len(self.project._undo)}

    def _fs_push_by(self, d):
        if abs(d) < 1e-9:
            raise ValueError("That is no distance.")
        prj = self.project
        before = (set(self._fs_faces), set(self._fs_edges), dict(self._fs_keys))
        n = len(self._fs_faces)
        rows = []
        for part in self._fs_parts():
            s = self._fs_solid(part)
            rows.append([[(fp.inside_point(s, f), s.normal(f)) for f in g]
                         for g in fp.flat_groups(s, self._fs_of(part)[0])])
        with self._fs_step():
            parts = self._fs_parts()
            for part, groups in zip(parts, rows):
                groups = self._fs_fronts(part, groups)
                if prj.building(part[1]).roof is None and not self._fs_hung(part, [])[0].sides:
                    self._fs_push(part, groups, d)
                    continue
                for g in groups:  # walls and roof go together as Push/Pull does it, and doors stop at each other
                    try:
                        if len(g) == 1:
                            prj.push_pull_face(part[1], *g[0], d, checkpoint=False)
                        else:
                            self._fs_push(part, [g], d)
                    except FaceError:
                        if g is groups[0] or fp.find_face(self._fs_solid(part), *g[0]) is not None:
                            raise
                        raise FaceError(fp.RUN_INTO) from None  # (the ones before it took its place)
        self._fs_changed([(p, [(at + way * d, way) for g in groups for at, way in g], [])
                          for p, groups in zip(parts, rows)],
                         f"{f'{n} faces' if n > 1 else 'Face'} {'pulled' if d > 0 else 'pushed'} {self._md_len(abs(d))}")
        self._fs_last = {"kind": "fspush", "before": before, "sign": 1.0 if d > 0 else -1.0, "undo": len(prj._undo)}

    def _fs_hung(self, part, spots) -> tuple:
        """(what hangs on the building of part *part* (wall_things.Hung), its faces at *spots* [(point, normal)])."""
        s = self._fs_solid(part)
        return (wall_things.hung(self.project, self.project.building(part[1])),
                [(part[2], fp.find_face(s, at, way)) for at, way in spots])

    def _fs_fronts(self, part, groups) -> list:
        """*groups* without the backs of the doors and windows in the other faces: those go along with their wall."""
        found, faces = self._fs_hung(part, [spot for g in groups for spot in g])
        backs, faces = found.backs(faces), iter(faces)
        rows = [[spot for spot in g if next(faces) not in backs] for g in groups]
        return [g for g in rows if g]

    def _fs_push(self, part, groups, d) -> None:
        """The faces *groups* of part *part* pushed (face_pick.pushed), with the doors and windows in them."""
        prj = self.project
        found, faces = self._fs_hung(part, [spot for g in groups for spot in g])
        hung = prj.hung_push(prj.building(part[1]), found.on(faces), d)
        edit = prj.roof_face_edit if part[2] == "roof" else prj._face_edit
        edit(part[1], lambda s: fp.pushed(s, groups, d), checkpoint=False, hung=hung)

    def _typed_after_drag(self, text) -> bool:
        """A number typed after chosen faces were dragged makes that exact."""
        last = getattr(self, "_fs_last", None)
        if last is None or last["undo"] != len(self.project._undo) or not last.get("drag"):
            return super()._typed_after_drag(text)
        try:
            if last["kind"] == "fspush":
                value = cad.parse_length(text) * last["sign"]
            else:
                value = self._fs_numbers(text) if "," in str(text) else cad.parse_length(text) * last["way"]
        except (CadInputError, ValueError):
            return False
        prj = self.project
        prj.undo()
        prj._redo.pop()
        self._fs_last = None
        self._fs_faces, self._fs_edges, self._fs_keys = last["before"]
        do = self._fs_push_by if last["kind"] == "fspush" else self._fs_move_by
        if self._md_safe(lambda _t: do(value))("") and self._fs_last is not None:
            self._fs_last["drag"] = True
        else:
            self._after_model_change(select=[])
        return True

    # ---- moving and pushing: dragged
    def _fs_begin_drag(self, x, y):
        mode = self.click_mode
        if mode not in ("movebld", "pushpull") or not self._fs_chosen():
            return self._fs_usual_begin(x, y)
        try:
            got = self._fs_under(x, y)
        except ValueError:
            got = None
        if got is None:
            return self._fs_usual_begin(x, y)
        part, s, f, hit = got
        pos = np.asarray(hit["pos"], float)
        if mode == "pushpull" and (part, f) in self._fs_faces and len(self._fs_faces) > 1:
            d = {"kind": "fspush", "pos": pos, "dir": s.normal(f), "t": 0.0}
        elif mode == "movebld" and part in self._fs_parts():  # (pressed beside a chosen edge is near enough)
            e = self._fs_edge_at(x, y, s, f)
            if e is not None:
                a, b = s.vertices[list(e)]
                t = np.clip((pos - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-12), 0, 1)
                pos = a + t * (b - a)
            d = {"kind": "fsmove", "pos": pos, "delta": np.zeros(3)}
        else:
            self._fs_clear()
            return self._fs_usual_begin(x, y)
        if not self._fs_ready():
            return False
        d["ids"], d["fs"], self._fs_lock = [], self._fs_follow(d["kind"]), None
        self._drag = d
        if hasattr(self, "_pp_clear"):
            self._pp_clear()
        return True

    def _fs_follow(self, kind) -> list:
        """The edges that follow the mouse: [(starts, ends, does the start move?, the end?, the way or None)]."""
        out = []
        for part in self._fs_parts():
            s = self._fs_solid(part)
            faces, edges = self._fs_of(part)
            if kind == "fspush":
                for f in sorted(faces):
                    E = np.array(sorted(fp.edges_of_faces(s, [f])))
                    on = np.ones(len(E), bool)
                    out.append((s.vertices[E[:, 0]], s.vertices[E[:, 1]], on, on, s.normal(f)))
                continue
            ids = np.zeros(len(s.vertices), bool)
            ids[fp.vertices_of(s, faces, edges)] = True
            E = np.array(sorted(s._edge_faces()))
            E = E[ids[E[:, 0]] | ids[E[:, 1]]]
            out.append((s.vertices[E[:, 0]], s.vertices[E[:, 1]], ids[E[:, 0]], ids[E[:, 1]], None))
        return out

    def _fs_drag_update(self, x, y):
        d = self._drag
        if d is None or d.get("kind") not in DRAGS:
            return self._fs_usual_update(x, y)
        push = d["kind"] == "fspush"
        if push:
            o, ray = self._display_ray(x, y)
            d["t"] = self._md_stepped(line_ray_param(d["pos"], d["dir"], o, ray))
            move, at = None, d["pos"] + d["dir"] * d["t"]
            text = f"{self._md_len(abs(d['t']))} {'out' if d['t'] >= 0 else 'in'}"
        else:
            if self._fs_lock is not None:
                o, ray = self._display_ray(x, y)
                u = self._md_axis(self._fs_lock)
                move = u * self._md_stepped(line_ray_param(d["pos"], u, o, ray))
            else:
                got = self._md_point(x, y, base=d["pos"])
                if got is None:
                    return None
                move = got[0] - d["pos"]
            d["delta"], at = move, d["pos"] + move
            text = self._md_len(float(np.linalg.norm(move)))
        lines = []
        for A, B, a_on, b_on, way in d["fs"]:
            m = way * d["t"] if push else move
            lines += list(np.stack([A + a_on[:, None] * m, B + b_on[:, None] * m], axis=1))
        self._show_preview(lines, np.array([at]), [text])
        self.statusBar().showMessage(text + " · let go, then type a distance to make it exact"
                                     + ("" if push else " · the arrow keys hold a direction"))
        self.plotter.render()
        return None

    def arrow_lock(self, key) -> bool:
        d = self._drag
        if not isinstance(d, dict) or d.get("kind") != "fsmove" or key not in KEY_AXIS:
            return super().arrow_lock(key)
        axis = KEY_AXIS[key]
        self._fs_lock = None if axis is None or axis == self._fs_lock else axis
        self._hint("Goes any way" if self._fs_lock is None else
                   f"Held on the {dict(x='red', y='green', z='blue')[axis]} direction · the same arrow again lets go")
        return True

    def _fs_drag_over(self):
        if hasattr(self, "_drag_pacer"):
            self._drag_pacer.cancel()
        self._drag, self._press_pos, self._fs_lock = None, None, None
        self._cancel_drawing()  # takes the preview away
        self._pp_show_hit(None)

    def _fs_end_drag(self):
        d = self._drag
        if not isinstance(d, dict) or d.get("kind") not in DRAGS:
            return self._fs_usual_end()
        self._fs_drag_over()
        push = d["kind"] == "fspush"
        if (abs(d["t"]) if push else float(np.linalg.norm(d["delta"]))) > 1e-6:
            if self._md_safe(lambda _t: self._fs_push_by(d["t"]) if push else self._fs_move_by(d["delta"]))(""):
                self._fs_last["drag"] = True
                self.cmd_bar.set_prompt("Type the exact distance")
        self.plotter.render()
        return None

    def _fs_cancel_drag(self):
        d = self._drag
        if not isinstance(d, dict) or d.get("kind") not in DRAGS:
            return self._fs_usual_cancel()
        self._fs_drag_over()
        self.plotter.render()
        return None
