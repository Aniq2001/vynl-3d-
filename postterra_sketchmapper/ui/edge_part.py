"""Edge looks for the main window (edge_looks.py): View > Lifelike view > Edge looks… and the typed EDGELOOK. It changes
the edges that the view draws anyway, after they are drawn the usual way; with the usual look nothing is touched. A part
of MoreRealism (ui/more_realism.py)."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import edge_looks as el, realism, view_shade

READY = {"Usual": {}, "Bold outline": {"outline": 4.0}, "Architect": {"extend": 0.35, "outline": 2.5},
         "Pencil sketch": {"sketchy": 4, "outline": 2.0}, "Marked ends": {"ends": 3.0},
         "By direction": {"colour": "axis", "thick": 1.5}}


class EdgePart:
    _rl_outline = None  # the thick outer edges (edge_looks.OutlineActor)
    _rl_outline_key = None
    _rl_outline_tags = ()
    _rl_ends = None
    _rl_faces = ()  # [(actor, its usual colour or None, whether it had a back of its own)]
    _rl_edges_try = None  # a look that is only tried in the box

    def _rl_edge_setup(self):
        self._ml_hook("_render_outlines_now", self._rl_after_outlines)
        self._ml_hook("_render_style_edges", self._rl_after_style_edges)
        self._ml_hook("_apply_section", self._rl_edge_section)

    def edge_look(self) -> dict:
        return self._rl_edges_try or el.clean_edges(realism.get(self.project).get("edges"))

    def set_edge_look(self, **parts) -> dict:
        """Change how the edges are drawn (the keys of edge_looks.PLAIN), as one undo step."""
        self._rl_edges_try = None
        new = el.clean_edges({**self.edge_look(), **parts})
        realism.put(self.project, edges=None if new == el.PLAIN else new)
        self._rl_edges_redraw()
        return new

    def _rl_edges_redraw(self):
        self._render_style_edges()
        self.render_outlines()
        self._rl_open_faces()
        self.plotter.render()

    # ---- the lines that are there, in the look
    def _rl_after_outlines(self, usual, *args, **kwargs):
        out = usual(*args, **kwargs)
        look = self.edge_look()
        if el.lines_changed(look) and self.outline_actor is not None:
            self._rl_restyle(self.outline_actor, look, self._rl_building_colours, 2.0)
        self._rl_edge_extras(look)
        return out

    def _rl_after_style_edges(self, usual, *args, **kwargs):
        out = usual(*args, **kwargs)
        look = self.edge_look()
        actor = self.plotter.actors.get("style_edges")
        if actor is not None and el.lines_changed(look):
            self._rl_restyle(actor, look, self._rl_model_colours, 1.5)
        return out

    def _rl_plain_edge_rgb(self):
        return np.array(QtGui.QColor(self._edge_colour_hex(self.view_style.outline)).getRgb()[:3], np.uint8)

    def _rl_restyle(self, actor, look, colours_by, width):
        import pyvista as pv

        mapper = actor.GetMapper()
        mapper.Update()  # its lines are only there after this
        P, Q, colours = el.pieces(pv.wrap(mapper.GetInput()))
        if not len(P) or len(P) > el.MAX_EDGES:
            actor.GetProperty().SetLineWidth(width * look["thick"])
            return
        if colours is None:
            colours = np.broadcast_to(self._rl_plain_edge_rgb(), (len(P), 3))
        if look["colour"] == "axis":
            axes = getattr(self.project, "axes", None)
            colours = el.by_direction(P, Q, colours, float(axes.get("angle", 0.0)) if isinstance(axes, dict) else 0.0)
        elif look["colour"] != "plain":
            mine = colours_by(look["colour"], len(P))
            colours = colours if mine is None else mine
        mesh = el.mesh_of(*el.strokes(P, Q, colours, look))
        self._rl_colour_lines(mapper, mesh)
        actor.GetProperty().SetLineWidth(width * look["thick"])
        actor._rl_pieces = (P, Q, colours, width)

    @staticmethod
    def _rl_colour_lines(mapper, mesh):
        mapper.SetInputData(mesh)
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SelectColorArray("rgb")
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        mapper.Modified()

    def _rl_building_colours(self, by, count):
        """A colour for every piece of the buildings' edges, in the order they are drawn (gui._render_outlines_now)."""
        kept = self.__dict__.get("_edge_blocks")
        if kept is None or self.project.is_outline_file and self.project.data.lines:
            return None
        hidden = self._hidden_now()[0] | set(getattr(self, "_drag_hidden_bids", ()))
        dashes = self._dashed_tags()
        rows, sizes = [], []
        for b in self.project.buildings:
            hit = kept._kept.get(b.id)
            if b.id in hidden or getattr(b, "layer", "0") in dashes or hit is None or not len(hit[2]):
                continue
            rows.append(self._rl_tag_rgb(getattr(b, "layer", "0")) if by == "tag" else self._rl_paint_rgb(b.id))
            sizes.append(len(hit[2]) - len(hit[3]))
        return np.repeat(np.array(rows, np.uint8).reshape(-1, 3), sizes, axis=0) if sum(sizes) == count else None

    def _rl_model_colours(self, by, count):
        rows, sizes = [], []
        for m, mesh in self._model_edges(lambda m: not self._dashed_model(m)):
            part = m.parts[0] if getattr(m, "parts", None) else None
            rows.append(self._rl_tag_rgb(getattr(m, "layer", "0")) if by == "tag" else
                        self._rl_darker(getattr(part, "color", None) or (128, 128, 128)))
            sizes.append(mesh.n_lines)
        return np.repeat(np.array(rows, np.uint8).reshape(-1, 3), sizes, axis=0) if sum(sizes) == count else None

    def _rl_tag_rgb(self, name):
        lay = self.project.layer(name)
        return self._rl_plain_edge_rgb() if lay is None else np.array(lay.color[:3], np.uint8)

    def _rl_paint_rgb(self, bid):
        """The colour of a building's walls, dark enough to show as a line on them."""
        prj = self.project
        tex = prj.building_textures.get(bid, {}).get("walls") or prj.textures.get("walls")
        if tex is not None:
            return self._rl_darker(np.asarray(tex.image)[::8, ::8, :3].reshape(-1, 3).mean(axis=0))
        from ..outlines import WALL

        return self._rl_darker(prj.colors.get(WALL, (128, 128, 128)))

    @staticmethod
    def _rl_darker(colour):
        return (np.asarray(colour[:3], float) * 0.6).astype(np.uint8)

    # ---- the thick outer edges and the marked ends
    def _rl_edge_extras(self, look):
        shown = self.outline_actor is not None or self.plotter.actors.get("style_edges") is not None
        self._rl_mark_ends(look if shown and look["ends"] else None)
        if not (shown and look["outline"]) or getattr(self, "_in_fast_drag", False):
            self._rl_outline_off()
            return
        actors = [(a, o) for a, o in zip(self.model_actors, self.model_objs) if a.GetVisibility() or self.batch.shown]
        key = tuple((a.__this__, a.GetMapper().GetInput().GetMTime(), self._rl_place_of(a)) for a, _o in actors)
        width = 2.0 * look["thick"] + look["outline"]
        colour = tuple(self._rl_plain_edge_rgb() / 255.0)
        if self._rl_outline is None or key != self._rl_outline_key:
            self._rl_outline_off()
            total = sum(a.GetMapper().GetInput().GetNumberOfCells() for a, _o in actors)
            if not actors or total > el.MAX_OUTLINE:
                return
            meshes, rims = [], []
            for a, o in actors:
                mesh = view_shade.actor_mesh(a, cut=False)  # the whole surface: the lines themselves are cut
                if mesh is not None:
                    meshes.append(mesh)
                    rims.append(np.full(len(mesh[1]), getattr(o, "model_id", None) is not None))
            V, F = view_shade.merge(meshes)
            self._rl_outline = el.OutlineActor(el.OuterEdges(V, F, np.concatenate(rims) if rims else None), colour,
                                               width)
            self._rl_outline_key = key
            self.main_view.renderer.AddViewProp(self._rl_outline.actor)
            self._rl_outline_tags = [(v.renderer, v.renderer.AddObserver("StartEvent", self._rl_outline_place))
                                     for v in self.order if not self._is_plan(v)]
        p = self._rl_outline.actor.GetProperty()
        p.SetLineWidth(width)
        p.SetColor(*colour)
        view_shade.of(self)  # fog takes the lines in by itself
        if not self.main_view.renderer.HasViewProp(self._rl_outline.actor):
            self.main_view.renderer.AddViewProp(self._rl_outline.actor)
        self._rl_edge_planes()

    @staticmethod
    def _rl_place_of(actor):
        m = actor.GetMatrix()
        return None if m.IsIdentity() else tuple(m.GetElement(i, j) for i in range(3) for j in range(4))

    def _rl_outline_place(self, renderer, *_):
        if self._rl_outline is not None:
            self._rl_outline.place(renderer)

    def _rl_outline_off(self):
        for ren, tag in self._rl_outline_tags:
            ren.RemoveObserver(tag)
        self._rl_outline_tags = ()
        if self._rl_outline is not None:
            self.main_view.renderer.RemoveViewProp(self._rl_outline.actor)
        self._rl_outline = self._rl_outline_key = None

    def _rl_mark_ends(self, look):
        if look is None:
            if self._rl_ends is not None:
                self.plotter.remove_actor("edge_ends", render=False)
                self._rl_ends = None
            return
        rows = [a._rl_pieces for a in (self.outline_actor, self.plotter.actors.get("style_edges"))
                if a is not None and hasattr(a, "_rl_pieces")]
        if not rows:
            return
        P, Q, c = (np.concatenate([r[i] for r in rows]) for i in range(3))
        self._rl_ends = self.plotter.add_mesh(el.mesh_of(*el.ends(P, Q, c, look)), scalars="rgb", rgb=True,
                                              line_width=2.0 * look["thick"] + look["ends"], pickable=False,
                                              name="edge_ends", reset_camera=False, lighting=False)

    def _rl_edge_section(self, usual, *args, **kwargs):
        out = usual(*args, **kwargs)
        self._rl_edge_planes()
        return out

    def _rl_edge_planes(self):
        """The section cuts the extra lines as it cuts the design."""
        mine = [a for a in (self._rl_ends, self._rl_outline.actor if self._rl_outline else None) if a is not None]
        if not mine:
            return
        planes = next((c for a in self.model_actors if (c := a.GetMapper().GetClippingPlanes()) is not None), None)
        for a in mine:
            a.GetMapper().RemoveAllClippingPlanes()
            for i in range(planes.GetNumberOfItems() if planes is not None else 0):
                a.GetMapper().AddClippingPlane(planes.GetItem(i))

    # ---- the two sides of the faces of open models
    def _rl_open_faces(self):
        """Colours for the front and the back of the models' faces that have no picture on them."""
        from vtkmodules.vtkRenderingCore import vtkProperty

        for actor, colour in self._rl_faces:
            if colour is not None:
                actor.GetProperty().SetColor(*colour)
            actor.SetBackfaceProperty(None)
        self._rl_faces = []
        look = self.edge_look()
        if look["front"] is None and look["back"] is None:
            return
        for actor, o in zip(self.model_actors, self.model_objs):
            if getattr(o, "model_id", None) is None or getattr(o, "image", None) is not None:
                continue
            own = actor.GetProperty()
            was = None
            back = vtkProperty()
            back.DeepCopy(own)
            if look["front"] is not None:
                was = own.GetColor()
                own.SetColor(*el.rgb(look["front"]))
            if look["back"] is not None:
                back.SetColor(*el.rgb(look["back"]))
            actor.SetBackfaceProperty(back)
            self._rl_faces.append((actor, was))

    # ---- the box and the command
    def open_edge_box(self):
        box = EdgeBox(self)
        ok = box.exec() == QtWidgets.QDialog.Accepted
        look = box.look()
        self._rl_edges_try = None
        if ok:
            self.set_edge_look(**look)
        else:
            self._rl_edges_redraw()
        box.deleteLater()

    def try_edge_look(self, look):
        """Show a look without keeping it (the box is open)."""
        self._rl_edges_try = el.clean_edges(look)
        self._rl_edges_redraw()

    def _rl_edge_menu(self, menu):
        act = QtGui.QAction("Edge looks…", self, toolTip="Bold outlines, lines past the corners, pencil strokes, colours")
        act.triggered.connect(lambda *_: self.open_edge_box())
        menu.addAction(act)

    def _rl_cmd_edges(self, text):
        """EDGELOOK · EDGELOOK outline 4 · EDGELOOK sketchy 5 extend 0.3 · EDGELOOK colour axis · EDGELOOK off"""
        words = str(text).lower().split()
        if not words:
            return self.open_edge_box()
        ready = {k.lower(): v for k, v in READY.items()}
        if words[0] in ("off", "usual"):
            look = dict(el.PLAIN)
        elif " ".join(words) in ready:
            look = {**el.PLAIN, **ready[" ".join(words)]}
        else:
            look = {}
            for key, value in zip(words[::2], words[1::2]):
                key = {"color": "colour", "lines": "thick", "profiles": "outline"}.get(key, key)
                value = None if key in ("front", "back") and value == "off" else value
                if key not in el.PLAIN or (value is not None and str(el.clean_edges({key: value})[key])
                                           == str(el.PLAIN[key]) and not self._rl_same(key, value)):
                    self._rl_say("Type for example EDGELOOK outline 4, sketchy 5, extend 0.3, ends 3, thick 2, colour "
                                 "axis (or tag, material, plain), back #7a8fb5 or OFF")
                    return None
                look[key] = value
            if not look or len(words) % 2:
                self._rl_say("Type a name and a value, for example EDGELOOK outline 4")
                return None
        new = self.set_edge_look(**look)
        told = ", ".join(f"{k} {v}" for k, v in new.items() if v != el.PLAIN[k])
        self._rl_say(f"Edges: {told or 'as usual'}" + ("" if self.show_outlines.isChecked() or not told else
                                                       ". Turn Edges on to see them"))
        return new

    @staticmethod
    def _rl_same(key, value) -> bool:
        """Whether the typed value is the usual one (and not a wrong one)."""
        if isinstance(el.PLAIN[key], (int, float)):
            try:
                float(value)
                return True
            except ValueError:
                return False
        return value == el.PLAIN[key]


class EdgeBox(QtWidgets.QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Edge looks")
        form = QtWidgets.QFormLayout(self)
        self.ready = QtWidgets.QComboBox()
        self.ready.addItems(["Pick one…", *READY])
        self.ready.activated.connect(self._pick)
        form.addRow("Ready looks", self.ready)
        self.boxes = {}
        for key, name, step, suffix in (("thick", "Line thickness", 0.25, " ×"), ("outline", "Bold outline", 0.5, " px"),
                                        ("extend", "Past the corners", 0.05, " m"), ("sketchy", "Pencil sketch", 1, ""),
                                        ("ends", "Marked ends", 0.5, " px")):
            lo, hi = el.LIMITS[key]
            b = QtWidgets.QDoubleSpinBox(minimum=lo, maximum=hi, singleStep=step, suffix=suffix,
                                         decimals=0 if key == "sketchy" else 2)
            b.setToolTip(el.HELP[key])
            self.boxes[key] = b
            form.addRow(name, b)
        self.colour = QtWidgets.QComboBox()
        for key, name in el.COLOURS:
            self.colour.addItem(name, key)
        form.addRow("Colour of the lines", self.colour)
        self.sides = {}
        for key, name in (("front", "Front of open models"), ("back", "Back of open models")):
            b = QtWidgets.QPushButton()
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, k=key: self._side(k))
            self.sides[key] = b
            form.addRow(name, b)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.wait = QtCore.QTimer(self, singleShot=True, interval=120,
                                  timeout=lambda: self.win.try_edge_look(self.look()))
        self._put(win.edge_look())
        for b in self.boxes.values():
            b.valueChanged.connect(lambda *_: self.wait.start())
        self.colour.currentIndexChanged.connect(lambda *_: self.wait.start())

    def _put(self, look):
        for key, b in self.boxes.items():
            b.setValue(look[key])
        self.colour.setCurrentIndex(self.colour.findData(look["colour"]))
        for key, b in self.sides.items():
            self._paint(key, look[key])

    def _paint(self, key, colour):
        b = self.sides[key]
        b.setProperty("hex", colour)
        b.setText(colour or "Its own colour")
        b.setStyleSheet(f"border-left: 14px solid {colour};" if colour else "")

    def _side(self, key):
        """A colour; pressed again with a colour in it, back to the model's own."""
        if self.sides[key].property("hex"):
            self._paint(key, None)
        else:
            c = QtWidgets.QColorDialog.getColor(QtGui.QColor("#8fa3c7"), self, "Colour of this side")
            if not c.isValid():
                return
            self._paint(key, c.name())
        self.wait.start()

    def _pick(self, i):
        if i > 0:
            self._put({**el.PLAIN, **READY[self.ready.itemText(i)]})
            self.wait.start()

    def look(self) -> dict:
        return el.clean_edges({**{k: b.value() for k, b in self.boxes.items()}, "colour": self.colour.currentData(),
                               **{k: b.property("hex") for k, b in self.sides.items()}})

    def done(self, result):
        self.wait.stop()
        super().done(result)
