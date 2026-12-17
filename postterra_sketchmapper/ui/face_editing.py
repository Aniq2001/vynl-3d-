"""Models made into editable shapes in the window, and the Faces and Edges menu (Tools).

Make Editable turns the selected models and free faces into buildings of flat faces (editable.py), so that Push/Pull,
Line, Offset, Cut and the Paint Bucket work on each face; Back into a Model goes the other way. Push/Pull pressed on
a small model does it by itself: the press that only clicked leaves the model as it was.

The other parts of the menu are ui/face_select.py (faces and edges chosen one by one) and ui/shape_tools.py."""
from __future__ import annotations

from PySide6 import QtGui, QtWidgets

from .. import editable, lines3d

COMMANDS = [
    ("editmodel", "makeeditable", "Make the selected models or faces editable: Push/Pull, Line, Offset and paint work "
     "on each face", "Make Editable"),
    ("tomodel", "backtomodel", "Make the selected buildings or editable shapes into models", "Make into a Model"),
]
AUTO_TRIANGLES = 20_000  # Push/Pull does not even look at a model with more


class FaceEditing:
    """MainWindow part: Make Editable and back, and Push/Pull on models."""

    # ------------------------------------------------------------------ entry point
    def _install_face_editing(self) -> tuple:
        self._fe_auto = None  # the model Push/Pull has just made editable: {"bid", "solid", "undo", "sel"}
        self._fe_usual_begin, self._begin_drag = self._begin_drag, self._fe_begin_drag
        self._fe_usual_end, self._end_drag = self._end_drag, self._fe_end_drag
        self._fe_usual_cancel, self._cancel_active_drag = self._cancel_active_drag, self._fe_cancel_drag
        menu = self.fe_menu = QtWidgets.QMenu("Faces and Edges", self)
        menu.setToolTipsVisible(True)
        safe = self._md_safe
        specs, runs = list(COMMANDS), {"editmodel": safe(self._fe_make_editable), "tomodel": safe(self._fe_to_model)}
        self._fe_entry("Make Editable", "The selected models and free faces become shapes: Push/Pull, Line, Offset, "
                       "Cut and paint work on each of their faces", runs["editmodel"])
        self._fe_entry("Make into a Model", "The other way: the selected buildings and shapes become models",
                       runs["tomodel"])
        for part in ("_fs_install", "_st_install"):
            more = getattr(self, part, None)
            if more is not None:
                menu.addSeparator()
                s, r = more()
                specs += s
                runs.update(r)
        tools = self._menu_named("Tools")
        acts = tools.actions()
        near = getattr(self, "md_menu", None)
        at = acts.index(near.menuAction()) + 1 if near is not None and near.menuAction() in acts else len(acts)
        tools.insertMenu(acts[at] if at < len(acts) else None, menu)
        return specs, runs

    def _fe_entry(self, text, tip, run, checkable=False):
        act = QtGui.QAction(text, self, toolTip=tip, checkable=checkable)
        if run is not None:
            act.triggered.connect(lambda *_: run(""))
        self.fe_menu.addAction(act)
        return act

    # ------------------------------------------------------------------ the commands
    def _fe_make_editable(self, _text=""):
        bids, mids = self._selection()
        if not mids:
            if bids:
                raise ValueError("Buildings can be edited face by face already: Push/Pull, Line, Offset and Cut work "
                                 "on them.")
            raise ValueError("Select the models or faces to make editable first.")
        with self._md_wait():
            got = editable.make_editable(self.project, mids, unique=not self.edit_path)
        made = list(got["ids"].values())
        self.selected_models = set(mids) - set(got["ids"])
        faces = sum(len(self.project.building(i).solid.faces) for i in made)
        text = (f"Editable now: {faces:,} face{'s' if faces != 1 else ''}" if len(made) == 1 else
                f"{len(made)} shapes are editable now ({faces:,} faces)")
        if got["open"]:
            text += " · open, it has no inside" if len(made) == 1 else f" · {len(got['open'])} are open"
        text += " · Push/Pull, Line, Offset and Cut work on its faces" if len(made) == 1 else ""
        if got["left"]:
            text += f" · {len(got['left'])} left as they were: {got['left'][0]}"
        self._md_done(self.selected_models, text, bids=[*bids, *made])

    def _fe_to_model(self, _text=""):
        bids, mids = self._selection()
        if not bids:
            raise ValueError("Select the buildings or editable shapes to make into models first.")
        locked = self.project.locked_items()[0]
        if set(bids) & set(locked):
            raise ValueError("Part of the selection is locked (its tag or its group): unlock it first.")
        with self._md_wait():
            made = editable.to_model(self.project, sorted(bids), unique=not self.edit_path)
        self._md_done([*mids, *made], "It is a model now" if len(made) == 1 else f"{len(made)} models made")

    # ------------------------------------------------------------------ Push/Pull on a model
    def _fe_can_edit(self, mid) -> bool:
        """Is it a model whose faces could be edited: not lines, not the ground photo, not shut in a group?"""
        prj = self.project
        m = None if mid is None else prj.model(int(mid))
        if m is None or lines3d.is_lines(m) or self._is_ground_model(m):
            return False
        return not prj.groups or (self._group_target("model", m.id) is None)

    def _fe_auto_edit(self, mid) -> int | None:
        """Model *mid* made editable for the action under way (one undo step); the building's id."""
        m = self.project.model(int(mid))
        if m.triangles > AUTO_TRIANGLES:
            raise ValueError(f"'{m.name}' is big ({m.triangles:,} triangles), so it is not made editable by itself. "
                             "Simplify it first, or use Tools › Faces and Edges › Make Editable.")
        with self._md_wait():
            try:
                editable.kept_shape(m, editable.AUTO_FACES)
            except editable.NotEditable as e:
                if "faces, more than" not in str(e):
                    raise
                raise ValueError(f"'{m.name}' has more than {editable.AUTO_FACES:,} faces, so it is not made editable "
                                 "by itself. Use Tools › Faces and Edges › Make Editable.") from None
            got = editable.make_editable(self.project, [m.id], most=editable.AUTO_FACES, unique=not self.edit_path)
        self.selected_models = set(self.selected_models) - {m.id}
        return got["ids"][m.id]

    def _fe_begin_drag(self, x, y):
        self._fe_auto = None
        if self.click_mode != "pushpull" or self._in_plan(x, y):
            return self._fe_usual_begin(x, y)
        hit = self._model_hit(x, y)
        if hit is None or hit.get("mid") is None or not self._fe_can_edit(hit["mid"]):
            return self._fe_usual_begin(x, y)
        prj = self.project
        sel = (set(self._selected_building_ids()), set(self.selected_models))
        try:
            bid = self._fe_auto_edit(hit["mid"])
        except ValueError as e:
            self._hint(str(e))
            self.statusBar().showMessage(str(e))
            return False
        self._after_model_change(select=[bid])
        self._fe_auto = {"bid": bid, "solid": prj.building(bid).solid, "undo": len(prj._undo), "sel": sel,
                         "name": prj.building(bid).name}
        prj.checkpoint = lambda: None  # (the model becoming a shape is the same undo step)
        try:
            begun = self._fe_usual_begin(x, y)
        finally:
            del prj.checkpoint
        if not begun:
            self._fe_settle()
            return False
        return True

    def _fe_settle(self) -> bool:
        """The press is over: when nothing was pushed, the model is put back. True when it stays editable."""
        auto, self._fe_auto = self._fe_auto, None
        if auto is None:
            return False
        prj = self.project
        b = prj.building(auto["bid"])
        if b is not None and b.solid is not auto["solid"]:
            return True
        if len(prj._undo) == auto["undo"] and prj.undo():
            prj._redo.pop()
            self._last_drag = None
            self._after_model_change(select=sorted(auto["sel"][0]))
            self.selected_models = set(auto["sel"][1])
            self._model_selection_changed()
        return False

    def _fe_end_drag(self):
        done = self._fe_usual_end()
        name = (self._fe_auto or {}).get("name")
        if self._fe_settle():
            said = self.statusBar().currentMessage()
            self.statusBar().showMessage((said + " · " if said else "") + f"'{name}' is an editable shape now, not a model")
            self.cmd_bar.log(f"'{name}' is an editable shape now, not a model (Ctrl+Z to undo)")
        return done

    def _fe_cancel_drag(self):
        done = self._fe_usual_cancel()
        if self._drag is None:
            self._fe_settle()
        return done
