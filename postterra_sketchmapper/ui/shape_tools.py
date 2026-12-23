"""More of Tools › Faces and Edges: Follow Me along lines or edges already there (to add or to carve), Bend, Taper and
Twist, lines onto a terrain and the terrain cut along them, a section cut as a group, and doors and windows that fit
the opening clicked and stay on their wall (Unglue lets them go). The work itself is in path_sweep.py, warp.py,
drape_lines.py, section_group.py and opening_fit.py."""
from __future__ import annotations

import numpy as np

from .. import drape_lines, face_make, lines3d, opening_fit, path_sweep, section_group, warp
from .sandbox_tools import is_terrain

COMMANDS = [
    ("followpath", "sweepalong", "Run a face along the selected 3D lines or the chosen edges", "Follow Lines or Edges"),
    ("carvepath", "sweepcut", "Run a face along the selected 3D lines or the chosen edges and take it away from the "
     "building", "Carve along Lines or Edges"),
    ("bendmodel", "", "Bend the selected models or buildings: BENDMODEL 90 z x 12 (angle, axis, towards, steps)",
     "Bend"),
    ("tapermodel", "", "Make the far end of the selected models or buildings smaller or bigger: TAPERMODEL 50 z "
     "(percent of its size, axis)", "Taper"),
    ("twistmodel", "", "Twist the selected models or buildings: TWISTMODEL 90 z 12 (angle, axis, steps)", "Twist"),
    ("drapelines", "linesontoterrain", "Drop the selected lines and outlines onto the terrain", "Lines onto Terrain"),
    ("cutterrain", "splitterrain", "Cut the terrain along the selected outline, so that its inside can be painted",
     "Cut Terrain along Outline"),
    ("sectionlines", "sectiongroup", "The section cut as free lines and faces in a group", "Group from Section Cut"),
    ("fitopening", "fitdoor", "Stretch the selected door, window or model to the opening or wall panel you click",
     "Fit into an Opening"),
    ("unglue", "", "The selected doors, windows and components let go of their wall", "Unglue"),
    ("glueagain", "gluetowall", "The selected doors, windows and components stick to the wall behind them again",
     "Glue to the Wall"),
]
WORDS = {"bend": "Bend", "taper": "Taper", "twist": "Twist"}


class ShapeTools:
    """MainWindow part: the second half of the Faces and Edges menu."""

    # ------------------------------------------------------------------ entry point (called by _install_face_editing)
    def _st_install(self) -> tuple:
        self._st_wait = None  # what the next click in Select is for: {"do": callable(x, y), "hint": text}
        self._st_usual_click, self.click_at = self.click_at, self._st_click_at
        self._st_usual_update, self._drag_update = self._drag_update, self._st_drag_update
        self._st_usual_nudge, self.nudge_selection = self.nudge_selection, self._st_nudge
        safe = self._md_safe
        runs = {
            "followpath": safe(lambda _t: self._st_follow(False)),
            "carvepath": safe(lambda _t: self._st_follow(True)),
            "bendmodel": safe(lambda t: self._st_warp("bend", t)),
            "tapermodel": safe(lambda t: self._st_warp("taper", t)),
            "twistmodel": safe(lambda t: self._st_warp("twist", t)),
            "drapelines": safe(self._st_drape),
            "cutterrain": safe(self._st_cut_terrain),
            "sectionlines": safe(self._st_section),
            "fitopening": safe(self._st_fit),
            "unglue": safe(self._st_unglue),
            "glueagain": safe(self._st_glue),
        }
        entry = self._fe_entry
        entry("Follow Lines or Edges", "Select 3D lines or choose edges as the path, then click the face that runs "
              "along it (or select a free face with the lines)", runs["followpath"])
        entry("Carve along Lines or Edges", "The same, but what the face runs through is taken away from the building",
              runs["carvepath"])
        self.fe_menu.addSeparator()
        entry("Bend…", "Bend the selected models or buildings round, by an angle", runs["bendmodel"])
        entry("Taper…", "Make one end of the selected models or buildings smaller or bigger", runs["tapermodel"])
        entry("Twist…", "Twist the selected models or buildings round their middle", runs["twistmodel"])
        self.fe_menu.addSeparator()
        entry("Lines onto Terrain", "The selected lines, faces and building outlines as lines on the terrain",
              runs["drapelines"])
        entry("Cut Terrain along Outline", "The terrain is cut along the selected outline; the Paint Bucket paints the "
              "inside alone", runs["cutterrain"])
        entry("Group from Section Cut", "The cut of the section plane as lines and faces in a group",
              runs["sectionlines"])
        self.fe_menu.addSeparator()
        entry("Fit into an Opening", "The selected door, window or model is stretched to the hole, recess or wall "
              "panel you click", runs["fitopening"])
        entry("Unglue", "What is glued to a wall moves freely again and cuts no opening", runs["unglue"])
        entry("Glue to the Wall", "Components stick to the wall behind them again and slide along it",
              runs["glueagain"])
        return list(COMMANDS), runs

    # ------------------------------------------------------------------ one click to come
    def _st_next(self, hint, do):
        if self.click_mode != "select":
            self.set_mode("select")
        self._st_wait = {"do": self._md_safe(lambda _t: do(*self._st_at)), "hint": hint}
        self._md_say(hint + " · Esc leaves it")

    def _st_click_at(self, x, y, ctrl=False, shift=None, keys=True):
        wait = self._st_wait
        if wait is not None and (self.click_mode != "select" or self.is_presenting or self._in_plan(x, y)
                                 or self._placing is not None):
            wait = self._st_wait = None
        if wait is None:
            return self._st_usual_click(x, y, ctrl, shift, keys)
        self._st_at = (x, y)
        if wait["do"](""):
            if self._st_wait is wait:
                self._st_wait = None
        return True  # (a click that did not work leaves the tool waiting; the status line says why)

    def escape_pressed(self):
        if self._st_wait is not None and self.click_mode == "select" and not self.is_presenting:
            self._st_wait = None
            self.statusBar().showMessage("Left as it was")
            return
        super().escape_pressed()

    # ------------------------------------------------------------------ Follow Me along what is there
    def _st_edge_runs(self) -> list:
        """The chosen edges as runs; with faces only, the line round them."""
        runs = []
        loose = any(e for part in self._fs_parts() for e in self._st_loose(part))
        for part in self._fs_parts():
            s = self._fs_solid(part)
            edges = self._st_loose(part)
            if not loose:
                faces = sorted(self._fs_of(part)[0])
                if len(faces) == 1:  # (its holes are not part of the way round)
                    runs.append((s.vertices[list(s.faces[faces[0]][0])], True))
                    continue
                count = {}
                for f in faces:
                    for loop in s.faces[f]:
                        for a, b in zip(loop, [*loop[1:], loop[0]]):
                            k = (min(a, b), max(a, b))
                            count[k] = count.get(k, 0) + 1
                edges = {e for e, n in count.items() if n == 1}
            runs += [(s.vertices[list(e)], False) for e in sorted(edges)]
        return runs

    def _st_loose(self, part) -> set:
        from .. import face_pick

        faces, edges = self._fs_of(part)
        return edges - face_pick.edges_of_faces(self._fs_solid(part), faces) if faces else edges

    def _st_follow(self, carve: bool):
        prj = self.project
        bids, mids = self._selection()
        lines = [i for i in mids if lines3d.is_lines(prj.model(i))]
        host = None
        if self._fs_chosen():
            runs = self._st_edge_runs()
            hosts = {p[:2] for p in self._fs_parts()}
            host = next(iter(hosts)) if len(hosts) == 1 else None
        elif lines:
            runs = lines3d.picked_runs(prj, lines)
        else:
            raise ValueError("Choose the path first: select 3D lines, or choose edges (Tools › Faces and Edges › "
                             "Select Faces and Edges).")
        path = path_sweep.one_path(runs)
        sheets = [i for i in mids if i not in lines and face_make.face_of(prj.model(i)) is not None]
        rest = [("b", i) for i in bids] + [("m", i) for i in mids if i not in lines and i not in sheets]
        if host is None and len(rest) == 1:
            host = rest[0]
        if len(sheets) == 1:
            plane, poly = face_make.face_of(prj.model(sheets[0]))
            return self._st_run((poly, plane.origin, plane.u, plane.v, plane.n), None, path, carve, host)
        self._st_next("Now click the face that " + ("is cut out along the path" if carve else "runs along the path"),
                      lambda x, y: self._st_shape_click(x, y, path, carve, host))

    def _st_shape_click(self, x, y, path, carve, host):
        got = self._fs_under(x, y)
        if got is None:
            raise ValueError("Click a flat face (a face drawn on a wall, a free face, or the side of a model).")
        part, s, f, hit = got
        poly, o, u, v = s.polygon2d(f)
        if host is None and part[0] == "b":
            host = part[:2]
        return self._st_run((poly, o, u, v, s.normal(f)), hit["pos"], path, carve, host)

    def _st_run(self, face, at, path, carve, host):
        prj = self.project
        points, closed = path
        self._st_wait = None
        if carve:
            if host is None:
                raise ValueError("What shall it be carved from? Select that building or model together with the lines.")
            if host[1] in prj.locked_items()[0 if host[0] == "b" else 1]:
                raise ValueError("It is locked (its tag or its group): unlock it first.")
            with self._md_wait():
                got = path_sweep.carve(prj, path_sweep.carver(*face, points, closed, at), host)
            self._fs_set(say=False)
            return self._md_done(got["models"], "Carved along the path", bids=got["buildings"])
        with self._md_wait():
            shape, way = path_sweep.prepared(*face, points, closed, at)
            made = path_sweep.swept(shape, way, closed)
        self._fs_set(say=False)
        m = self._add_shape_model("Follow Me", made.vertices, made.faces, self._own_colour(), "followme:own")
        if host is not None and host[0] == "b":
            prj.attach_model(m.id, host[1])
        self._md_say("Follow Me done" + (", but the shape is wider than a bend and runs into itself there"
                                         if made.folds else ""), undo=True)

    # ------------------------------------------------------------------ Bend, Taper, Twist
    def _st_warp(self, kind, text=""):
        bids, mids = self._selection()
        if not bids and not mids:
            raise ValueError(f"Select the models or buildings to {kind} first.")
        if text:
            got = self._st_warp_words(kind, text)
        else:
            axis = warp.longest(*warp.box_of(self.project, bids, mids))
            amount = {"bend": ("Angle in degrees", "45"), "taper": ("Size of the far end, in percent", "50"),
                      "twist": ("Angle in degrees", "90")}[kind]
            fields = [("amount", amount[0], "text", amount[1], None),
                      ("axis", "Along: x (red), y (green) or z (blue, up)", "text", axis, None)]
            if kind == "bend":
                fields.append(("toward", "Towards: x, y, z, or -x, -y, -z", "text", "x" if axis == "z" else "z", None))
            if kind != "taper":
                fields.append(("steps", "Steps (more is smoother)", "text", "12", None))
            note = {"bend": "Bends it round; the near end stays where it is.", "taper": "100 leaves it, 50 makes the "
                    "far end half as big, 0 a point.", "twist": "The near end stays, the far end turns by the angle."}
            got = self._md_ask(WORDS[kind], note[kind] + (" Buildings become models." if bids else ""), fields,
                               WORDS[kind])
            if got is None:
                return False
            got = self._st_warp_words(kind, f"{got['amount']} {got['axis']} {got.get('toward', '')} "
                                            f"{got.get('steps', '')}")
        with self._md_wait():
            done = warp.apply(self.project, sorted(bids), sorted(mids), kind, unique=not self.edit_path, **got)
        word = {"bend": f"Bent {got['amount']:g}°", "taper": f"Tapered to {got['amount']:g} %",
                "twist": f"Twisted {got['amount']:g}°"}[kind]
        n = done["buildings"]
        self._md_done(done["models"], word + (f" · {'the building is a model' if n == 1 else f'{n} buildings are models'}"
                                              " now" if n else ""))

    @staticmethod
    def _st_warp_words(kind, text) -> dict:
        """"90 z -x 12" -> amount, axis, toward, steps."""
        how = {"bend": "BENDMODEL 90 z x 12", "taper": "TAPERMODEL 50 z", "twist": "TWISTMODEL 90 z 12"}[kind]
        wrong = ValueError(f"Type it like {how}")
        numbers, axes = [], []
        for w in str(text).replace(",", " ").replace("%", " ").replace("°", " ").lower().split():
            if w.lstrip("+-") in ("x", "y", "z"):
                axes.append(w.lstrip("+"))
            else:
                try:
                    numbers.append(float(w))
                except ValueError:
                    raise wrong from None
        if (not 1 <= len(numbers) <= 2 or len(axes) > (2 if kind == "bend" else 1) or not np.isfinite(numbers).all()
                or (axes and axes[0].startswith("-"))):
            raise wrong
        out = {"amount": numbers[0], "axis": axes[0] if axes else "", "toward": axes[1] if len(axes) > 1 else ""}
        if len(numbers) > 1:
            if not 1 <= numbers[1] <= 200:
                raise ValueError("The steps go from 1 to 200.")
            out["steps"] = int(numbers[1])
        return out

    # ------------------------------------------------------------------ lines and outlines on a terrain
    def _st_ground(self) -> tuple:
        """(terrain model id, buildings, models, chosen runs): what is dropped on what."""
        prj = self.project
        bids, mids = self._selection()
        runs = self._st_edge_runs() if self._fs_chosen() else []
        if runs:
            runs = lines3d.weld_runs(runs)
        for part in self._fs_parts():
            if part[0] == "m" and is_terrain(prj.model(part[1])):
                raise ValueError("Those edges are the terrain's own: choose lines or edges above it.")
        grounds = [i for i in mids if is_terrain(prj.model(i))]
        if not grounds:
            rest = [i for i in mids if not lines3d.is_lines(prj.model(i))]
            shown = [m.id for m in self.terrains()]
            if bids or len(rest) < len(mids) or runs or shown:
                if len(shown) > 1:  # the one under the things
                    lo, hi = self._st_box(bids, mids, runs)
                    under = [i for i in shown if np.all(prj.model(i).bounds()[0][:2] <= hi)
                             and np.all(prj.model(i).bounds()[1][:2] >= lo)]
                    if len(under) > 1:
                        raise ValueError("There are several terrains there: select the one you mean as well.")
                    shown = under or shown[:1]
                grounds = shown
            if not grounds and rest:  # any mesh will do: the widest one selected
                grounds = [max(rest, key=lambda i: float(np.prod(np.subtract(*prj.model(i).bounds()[::-1])[:2])))]
        if not grounds:
            raise ValueError("There is no terrain. Make one from Sandbox or bring one in, or select the model to use "
                             "as ground together with the lines.")
        if len(grounds) > 1:
            raise ValueError("Select only one terrain.")
        return grounds[0], sorted(bids), [i for i in sorted(mids) if i != grounds[0]], runs

    def _st_box(self, bids, mids, runs) -> tuple:
        pts = [np.asarray(b)[:2] for i in mids for b in self.project.model(i).bounds()]
        pts += [np.reshape(self.project.building(i).polygon.bounds, (2, 2))[k] for i in bids for k in (0, 1)]
        pts += [p[:2] for P, _c in runs for p in P]
        if not pts:
            raise ValueError("Select the lines, faces or buildings to drop onto the terrain.")
        return np.min(pts, axis=0), np.max(pts, axis=0)

    def _st_drape(self, _text=""):
        ground, bids, mids, runs = self._st_ground()
        with self._md_wait():
            got = drape_lines.drape(self.project, ground, bids, mids, runs)
        self._fs_set(say=False)
        self._md_done(got["lines"], f"Lines on the terrain: {self._md_len(got['length'])}"
                      + (f" · {got['missed']} lie beside it" if got["missed"] else ""))

    def _st_cut_terrain(self, _text=""):
        ground, bids, mids, runs = self._st_ground()
        with self._md_wait():
            got = drape_lines.cut_terrain(self.project, ground, bids, mids, runs, unique=not self.edit_path)
        self._fs_set(say=False)
        self._md_done([ground], "The terrain is cut along the outline · the Paint Bucket paints the inside alone"
                      if got["parts"] else "")

    # ------------------------------------------------------------------ section cut
    def _st_section(self, _text=""):
        with self._md_wait():
            got = section_group.make(self.project, context=self.edit_context)
        self._after_model_change()
        self.select_group(got["group"])
        n = len(got["faces"])
        self._md_say(f"The section cut is a group now: {n} face{'s' if n != 1 else ''} and its lines · turn the section "
                     "plane off to see it whole", undo=True)

    # ------------------------------------------------------------------ doors and windows
    def _st_fit(self, _text=""):
        bids, mids = self._selection()
        if not bids and not mids:
            raise ValueError("Select a door, a window or another model first, then click the opening.")
        if bids:
            raise ValueError("Buildings are not stretched into openings: use Make into a Model first.")
        opening_fit._pack_of(self.project, bids, mids)
        self._st_next("Click the hole, recess or wall panel it shall fill",
                      lambda x, y: self._st_fit_click(x, y, sorted(mids)))

    def _st_fit_click(self, x, y, mids):
        prj = self.project
        if any(prj.model(i) is None for i in mids):
            self._st_wait = None
            raise ValueError("It is not there any more.")
        ray = self._display_ray(x, y)
        if ray is None:
            return False
        hit = self._model_hit(x, y) or {}
        bid = hit.get("bid") if hit.get("mid") is None else None
        place = opening_fit.place_under(prj, ray[0], ray[1], bid, hit.get("pos"), hit.get("normal"),
                                        self._hidden_now()[0])
        if place is None:
            raise ValueError("Click a hole, a recess or a flat panel in a building's wall.")
        got = opening_fit.fit(prj, [], mids, place)
        word = {"hole": "the opening", "recess": "the recess", "panel": "the wall panel"}[got["kind"]]
        self._md_done(mids, f"It fills {word} now: {self._md_len(got['w'])} wide, {self._md_len(got['h'])} high"
                      + ("" if got["exact"] else " (the rectangle round it)"))

    def _st_unglue(self, _text=""):
        bids, mids = self._st_things()
        n = opening_fit.unglue(self.project, bids, mids)
        self._md_done(mids, ("Unglued" if n == 1 else f"{n} unglued") + ": it moves freely and cuts no opening",
                      bids=bids)

    def _st_glue(self, _text=""):
        bids, mids = self._st_things()
        n = opening_fit.glue(self.project, bids, mids)
        self._md_done(mids, ("Glued" if n == 1 else f"{n} glued") + ": it slides along its wall now", bids=bids)

    def _st_things(self) -> tuple:
        bids, mids = self._selection()
        if not bids and not mids:
            raise ValueError("Select the doors, windows or components first.")
        locked = self.project.locked_items()
        if set(bids) & set(locked[0]) or set(mids) & set(locked[1]):
            raise ValueError("It is locked (its tag or its group): unlock it first.")
        return bids, mids

    # ---- glued things slide on their wall
    def _st_drag_update(self, x, y):
        d = self._drag
        base = d.get("base") if d is not None and d.get("kind") == "move" else None
        if isinstance(base, dict) and "wall" not in base:  # (the first move: it is still where it was)
            prj, ids, mids = self.project, d.get("ids", ()), d.get("mids", ())
            base["wall"] = opening_fit.glued_normal(prj, ids, mids)
            base["walls"] = opening_fit.walls_for(prj, ids, mids, d["pos"],
                                                   skip={*self._hidden_now()[0], *self.outside_context()[0], *ids})
            if base["wall"] is not None and d.get("selmove"):
                self._hint("Moving along its wall · hold Alt to move it freely · type a distance to make it exact")
        if isinstance(base, dict) and base["wall"] is not None:  # Alt held: off the wall, anywhere (IngeTrazo); let
            off = base.pop("off", None)  # go: on the wall again. ("off": the key was pressed or let go just now)
            base["glue"] = None if (self._alt_held() if off is None else off) else base["wall"]
            if d.pop("alt_vertical", False):
                d["lock"] = None  # (Alt moves other things straight up and down: ui/selectmove.py)
        done = self._st_usual_update(x, y)
        if isinstance(base, dict) and base.get("glue") is not None and d.get("last") is not None:
            self.statusBar().showMessage(f"Moved {self._md_len(float(np.linalg.norm(d['last'])))} along its wall · type "
                                         "a distance to make it exact · hold Alt to move it freely")
        return done

    def _st_nudge(self, *args, **more):
        """Arrow keys: a glued thing does not leave its wall."""
        prj = self.project
        n = opening_fit.glued_normal(prj, *self._selection()) if self.click_mode == "select" else None
        if n is None:
            return self._st_usual_nudge(*args, **more)
        usual = prj.item_pose
        prj.item_pose = lambda *a, **k: {**usual(*a, **k), "glue": n}
        try:
            return self._st_usual_nudge(*args, **more)
        finally:
            del prj.item_pose
