"""Follow Me with a shape and a path of your own (a part of SketchUpTools; the geometry is followme.py).

☰ Tools > Follow Me > Your own shape and path: click the face that is the shape (its corner, or its middle, nearest
the click rides on the path), then click the path's points and press Enter, or click the first point again to close
it. Alt+click a face instead: the shape runs all the way round its edge (a roof, or a door or window drawn on a
wall). A length typed while the path is being drawn places its next point; a number typed afterwards makes the
result that many times as big, and Tab puts it on the other side of the path.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from .. import cad
from .. import followme as fm

OWN = "own"
OWN_LABEL = "Your own shape and path"
HINT_SHAPE = ("Follow Me · your own shape: click the face that is the shape, by the corner (or the middle) "
              "that should ride on the path · Tab: ready-made shapes")
HINT_PATH = ("Now click the path's points, then Enter (the first point again closes it) · Alt+click a face: round its "
             "edge · type a length for the next point · Esc: another shape")
HINT_MADE = "type a size like 2 to change it · Tab: the other side of the path · Ctrl+Z takes it away"


class FollowMeOwn:
    def _own_alt(self) -> bool:
        return bool(QtWidgets.QApplication.keyboardModifiers() & Qt.AltModifier)

    def _own_state(self) -> dict | None:
        st = self._su_state
        return st if st is not None and st.get("mode") == "followme" else None

    def _own_reset(self):
        """Forget the shape and the path (another profile was chosen)."""
        if self._own_state() is not None:
            self._su_state = self._ext_state = None
            self._ext_preview()

    def _own_hint(self):
        self._hint(HINT_SHAPE if self._own_state() is None else HINT_PATH)

    def _own_click(self, x, y) -> bool:
        st = self._own_state()
        if st is None:
            return self._own_pick_shape(x, y)
        if self._own_alt() and not st["pts"]:
            face = self._face_under(x, y)
            if face is None:
                self._hint("Follow Me: Alt+click a face of a building to run the shape round its edge")
                return False
            return self.own_round_face(face)
        return self.own_path_point(self._ext_snap(self._tape_point(x, y), x, y))

    # ---- the shape
    def _own_pick_shape(self, x, y) -> bool:
        if self._in_plan(x, y):  # from above: the outline of what was drawn there
            hit = self._model_hit(x, y)
            b = None if hit is None or hit.get("bid") is None else self.project.building(hit["bid"])
            if b is not None:
                top = np.array([0.0, 0.0, float(b.roof_z)])
                at = np.array([*np.asarray(hit["pos"], float)[:2], top[2]])
                return self.own_take_shape(b.polygon, top, (1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0), at)
        else:
            face = self._face_under(x, y)
            if face is not None:
                return self.own_take_shape(*face["solid"].polygon2d(face["face"]), face["normal"], face["pos"])
            hit = self._model_hit(x, y)
        self._hint("Follow Me: models have no face to take. Click a drawn shape, or a wall or roof of a building"
                   if hit is not None and hit.get("mid") is not None else
                   "Follow Me: first click the face that is the shape (draw one on the ground or on a wall)")
        return False

    def own_take_shape(self, poly, origin, u, v, normal, at) -> bool:
        """The face that is the shape; its corner or middle nearest *at* rides on the path."""
        try:
            shape = fm.Shape.from_face(poly, origin, u, v, normal, fm.nearest_corner(poly, origin, u, v, at))
        except ValueError as e:
            self._hint(f"Follow Me: {e}")
            return False
        pts = []
        self._su_state = {"mode": "followme", "shape": shape, "pts": pts, "mouse": None}
        self._ext_state = {"mode": "followme", "pts": pts}  # the path's own points are snapped to
        self._fm_last = None
        self._own_preview()
        self._hint(HINT_PATH)
        return True

    # ---- the path
    def own_path_point(self, p) -> bool:
        st = self._own_state()
        if st is None or p is None:
            return False
        p = np.asarray(p, float)
        pts = st["pts"]
        if pts and np.linalg.norm(p - pts[-1]) < 1e-6:
            return False
        if len(pts) >= 3 and np.linalg.norm(p - pts[0]) < 1e-6:
            return self._own_make(lambda **k: fm.follow(st["shape"], np.array(pts), True, **k))
        pts.append(p)
        self._fm_last = None
        self._own_preview()
        n = len(pts)
        self.statusBar().showMessage(f"{n} point{'s' if n > 1 else ''} · Enter ends the path, the first point closes "
                                     "it · or type a length · Esc starts again")
        return True

    def _own_move(self, x, y):
        st = self._own_state()
        if st is None or not st["pts"]:
            return
        q = self._ext_snap(self._tape_point(x, y), x, y)
        if q is not None:
            st["mouse"] = np.asarray(q, float)
            self._own_preview(st["mouse"])

    def _own_preview(self, q=None):
        """The shape where it was drawn, or run along the path so far (to the mouse)."""
        st = self._own_state()
        if st is None:
            return self._ext_preview()
        shape = st["shape"]
        pts = [*st["pts"], *([] if q is None else [q])]
        lines, sections = [], [shape.anchor + shape.offsets]
        if len(pts) >= 2:
            lines.append(np.array(pts))
            try:
                made = fm.follow(shape, pts, scale=self.fm_scale)
            except ValueError:
                pass  # the mouse is still on the last point
            else:
                sections = made.rings
                lines += [np.array([r[i] for r in made.rings]) for i in range(*shape.loops[0])
                          if shape.loops[0][1] <= 24]
        for S in sections:
            lines += [np.vstack([S[a:b], S[a:a + 1]]) for a, b in shape.loops]
        self._ext_preview(lines)

    def _own_finish(self) -> bool:
        """Enter: the path is done."""
        st = self._own_state()
        if st is None or len(st["pts"]) < 2:
            return False
        pts = np.array(st["pts"])
        return self._own_make(lambda **k: fm.follow(st["shape"], pts, **k))

    def own_round_face(self, face) -> bool:
        """The shape run round the edge of a face ({"bid", "solid", "face", "normal"}); it belongs to the building."""
        st = self._own_state()
        if st is None:
            return False
        ring = np.array(face["solid"].loop_points(face["face"]), float)
        return self._own_make(lambda **k: fm.follow_round(st["shape"], ring, face["normal"], **k), face["bid"])

    # ---- the result
    def _own_make(self, sweep, attach_to=None) -> bool:
        """One undo step: the model, the shape kept in hand for another path."""
        st = self._own_state()
        try:
            made = sweep(scale=self.fm_scale)
        except ValueError as e:
            self._hint(f"Follow Me: {e}")
            return False
        m = self._add_shape_model("Follow Me", made.vertices, made.faces, self._own_colour(), "followme:own")
        if attach_to is not None:
            self.project.attach_model(m.id, attach_to)
        pts = []
        self._su_state = dict(st, pts=pts, mouse=None)
        self._ext_state = {"mode": "followme", "pts": pts}
        self._ext_preview()
        self._fm_last = {"kind": OWN, "mid": m.id, "undo": len(self.project._undo), "sweep": sweep,
                         "scale": self.fm_scale, "flip": False, "attach": attach_to}
        self.statusBar().showMessage(self._own_said("Follow Me done", made))
        return True

    @staticmethod
    def _own_colour():
        from .sketchup_tools import SWEEP_COLOUR

        return SWEEP_COLOUR

    @staticmethod
    def _own_said(text, made) -> str:
        return (f"{text}, but the shape is wider than a bend and runs into itself there · {HINT_MADE}" if made.folds
                else f"{text} · {HINT_MADE}")

    def _own_remake(self, scale=None, flip=None) -> bool:
        """The result just made, at another size or on the other side (the same undo step)."""
        last = self._fm_last
        if last is None or last.get("kind") != OWN:
            return False
        scale = last["scale"] if scale is None else float(scale)
        flip = last["flip"] if flip is None else bool(flip)
        made = last["sweep"](scale=scale, flip=flip)
        st, ext = self._su_state, self._ext_state
        if not self._replace_shape_model(last, made.vertices, made.faces):
            return False
        self._su_state, self._ext_state = st, ext
        if last["attach"] is not None and self.project.building(last["attach"]) is not None:
            self.project.attach_model(last["mid"], last["attach"])
        last["scale"], last["flip"] = scale, flip
        self.statusBar().showMessage(self._own_said(f"Follow Me {scale:g} times as big" if scale != 1 else "Follow Me",
                                                    made))
        return True

    def _own_tab(self) -> bool:
        """Tab with your own shape: the last result goes to the other side of the path."""
        last = self._fm_last
        st = self._own_state()
        if st is None or last is None or last.get("kind") != OWN:
            return False
        return self._own_remake(flip=not last["flip"])

    def _own_typed(self, text) -> bool:
        st = self._own_state()
        if st is None:
            return False
        try:
            value = float(cad.parse_length(text))
        except Exception:
            return False
        if not np.isfinite(value) or value <= 0:
            self.statusBar().showMessage("Type a number above 0")
            return True
        if st["pts"]:  # the next point, that far towards the mouse
            a, q = st["pts"][-1], st["mouse"]
            way = None if q is None else q - a
            if way is None or np.linalg.norm(way) < 1e-6:
                self.statusBar().showMessage("Move the mouse the way the path goes, then type the length")
                return True
            return self.own_path_point(a + way / np.linalg.norm(way) * value)
        if self._own_remake(scale=value):
            return True
        self.fm_scale = value
        self.statusBar().showMessage(f"The shape will be {value:g} times as big · click the path's points")
        return True
