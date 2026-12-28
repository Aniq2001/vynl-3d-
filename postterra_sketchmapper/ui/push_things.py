"""The doors, windows and other things on a wall go with it while Push/Pull drags it (a part of the main window; what
hangs on it and the change itself: wall_things.py).

The drag only draws its building, so the things are drawn where they will be by the matrices of their own actors, and
put back before anything else is drawn. The drag stops where a door or window can't go: at the wall behind it, or at a
neighbour."""
from __future__ import annotations

from .. import overlap, wall_things
from ..door_holes import _solids
from .smooth_drag import _clone_vtk_matrix, compose_vtk_matrix, translation_matrix


class PushThings:
    def _push_sides(self, d) -> list:
        """[wall_things.Side] of the faces, or a plain block's wall, that the Push/Pull drag *d* moves, with what hung
        on them before it."""
        if d.get("kind") == "wall" and d.get("base"):
            if "_push_sides" not in d:
                d["_push_sides"] = [wall_things.Side(d["dir"], False, "walls", {}, pose=pose) for pose in
                                    self.project.on_the_wall(d["ids"][0], d["ring"], d["edge"], d["base"])[1]]
            return d["_push_sides"]
        if d.get("kind") != "face" or d.get("roofedge") or d.get("roofpush") or not d.get("base"):
            return []
        roof, slant = bool(d.get("roof_solid")), d.get("push_dir") is not None
        kept = d.get("_push_sides")
        if kept is None or kept[0] != (roof, slant):
            prj, base = self.project, d["base"]
            b0 = base["buildings"][d["ids"][0]]
            if roof or slant:  # that face alone
                f = _solids(b0)["roof" if roof else "walls"].face_at(d["pos"], d["normal"], tol=0.05)
                sides = wall_things.hung(prj, b0, base).on([("roof" if roof else "walls", f)])
            else:
                sides = prj.hung_at(b0, d["pos"], d["normal"], d.get("soft"), base, bool(d.get("roof_alone")))
            kept = d["_push_sides"] = ((roof, slant), sides)
        return kept[1]

    def _push_ways(self, d, t: float) -> list:
        """[(Side, the vector its things go by)] when drag *d* is at *t*."""
        return wall_things.moves(self._push_sides(d), t, bool(d.get("pushcopy")), d.get("push_dir"))

    def _push_models(self, d) -> set:
        """The numbers of the models that go along with what drag *d* moves; for the edge of a building all that can."""
        sides = self._push_sides(d)
        if d.get("kind") == "edge" and not d.get("roof") and d.get("base"):
            b0 = d["base"]["buildings"][d["ids"][0]]
            sides = wall_things.hung(self.project, b0, d["base"]).sides.values()
        return {i for side in sides for i in side.pose.get("models", {})}

    def _things_stop(self, d, t: float) -> tuple:
        """(*t*, or how far the doors and windows can go with the wall; None, or what to say then)."""
        stop, words = wall_things.stop(self._push_sides(d), t, d.get("push_dir"), bool(d.get("pushcopy")))
        return (stop, words) if words else (t, None)

    def _things_clamp(self, d, t: float, static) -> tuple:
        """(*t*, or how far the things on the wall can go with it until they meet another building or model; None, or
        its name). What they touched before the drag doesn't stop them."""
        kept = d.get("_push_bodies")
        sides = self._push_sides(d)
        if kept is None or kept[0] is not sides:
            rows = [(i, c) for i, side in enumerate(sides)
                    for c in overlap.colliders_from_pose(self.project, {"models": side.pose.get("models", {})})]
            free = [s for s in static if overlap.first_overlap([c for _i, c in rows], [s]) is None]
            kept = d["_push_bodies"] = (sides, rows, free)
        _sides, rows, free = kept
        if not rows or not free:
            return t, None

        def there(v):
            ways = {id(side): way for side, way in self._push_ways(d, v)}
            return [overlap.shift_collider(c, *ways.get(id(sides[i]), (0, 0, 0))) for i, c in rows]

        t, _stopped, name = overlap.clamp_param(there, t, free)
        return t, name

    # ------------------------------------------------------------------ drawn
    def _live_things(self, live: dict) -> None:
        """Draw what hangs on the wall where the drag has the wall now (*live*: cuttools.LiveBuilding)."""
        self._live_things_back(live)
        d = getattr(self, "_drag", None)
        if not isinstance(d, dict) or not d.get("t") or live["bid"] not in d.get("ids", ()):
            return
        moves = self._push_ways(d, d["t"])
        if not moves:
            return
        if live.get("bodies_drawn") != live["drawn"]:  # {number of a model: its actors}, as long as they are the same
            bodies = live["bodies"] = {}
            for o, actor in zip(self.model_objs, self.model_actors):
                if getattr(o, "model_id", None) is not None:
                    bodies.setdefault(o.model_id, []).append(actor)
            live["bodies_drawn"] = live["drawn"]
        for side, way in moves:
            a = translation_matrix(*way)
            actors = [x for i in side.pose.get("models", {}) for x in live["bodies"].get(i, ())]
            stickers = [self.project.stickers[i] for i in side.pose.get("stickers", {})]
            for actor in actors + [self.sticker_actors.get(id(st)) for st in stickers]:
                if actor is not None:
                    was = _clone_vtk_matrix(actor.GetUserMatrix())
                    actor.SetUserMatrix(compose_vtk_matrix(a, was))
                    live["moved"].append((actor, was))

    @staticmethod
    def _live_things_back(live: dict) -> None:
        for actor, was in live.get("moved", ()):
            actor.SetUserMatrix(was)
        live["moved"] = []
