"""More ways in and out for files (a part of the main window).

Each is an entry of the File menu and a command; a file name after the command saves or opens that file straight away."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _path(arg):
    """A file name typed after a command (None: ask for one)."""
    arg = str(arg or "").strip().strip('"')
    return arg or None


class FileExtras:
    """Main window mixin; call _install_file_extras() once the menus are there."""

    def _install_file_extras(self) -> tuple:
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        file, edit = menus.get("File"), menus.get("Edit")
        specs, runs = [], {}

        def action(text, tip, fn):
            act = QtGui.QAction(text, self, toolTip=tip)
            act.triggered.connect(lambda *_: fn())
            return act

        def after(menu, starts):
            """The action that comes after the one starting with *starts* (None: the end of the menu)."""
            acts = menu.actions()
            at = next((i for i, a in enumerate(acts) if a.text().startswith(starts)), len(acts))
            return acts[at + 1] if at + 1 < len(acts) else None

        def command(name, aliases, help_, title, fn):
            specs.append((name, aliases, help_, title))
            runs[name] = fn

        self._fx_wire(file, edit, action, after, command)
        return specs, runs

    def _fx_wire(self, file, edit, action, after, command):
        if file is not None:
            file.insertAction(after(file, "Import SVG"), action(
                "Walls from a plan drawing… (DXF / DWG)", "The double wall lines of a floor plan become solid walls "
                "with their doors and windows cut out", self._fx_plan_walls))
        exports = getattr(self, "_morefiles_menu", None)
        if exports is not None:
            exports.insertAction(after(exports, "FBX"), action(
                "3D DXF with faces… (AutoCAD)", "Every building, roof and model as a polyface mesh on its tag's layer",
                self._fx_export_dxf_faces))
            exports.insertAction(after(exports, "3D DXF"), action(
                "SKP with groups and tags… (SketchUp)", "Groups, components with their copies, tags and scenes stay "
                "what they are", self._fx_export_skp))
            exports.addSeparator()
            exports.addAction(action("Only what is selected…", "The selected things alone, in any of the formats",
                                     self._fx_export_selection))
        self._fx_live, self._fx_live_act = None, None
        if file is not None:
            act = self._fx_live_act = QtGui.QAction("Keep a live file for other programs…", self, checkable=True,
                                                    toolTip="A GLB or OBJ file that is written again a few seconds "
                                                            "after each change, until you switch it off or open "
                                                            "another project")
            act.triggered.connect(lambda on: self._fx_live_file(None if on else "off"))
            file.insertAction(after(file, "Export other formats"), act)
        command("livefile", "keeplivefile", "Keep a GLB or OBJ file up to date while you work. Type a file name, or "
                                            "off to stop.", "Live file for other programs",
                lambda a="": self._fx_live_file(_path(a)))
        command("dxffaces", "exportdxffaces", "Save the design as a 3D DXF drawing with its faces. Type a file name, "
                                              "or 3dface for single 3D faces.", "3D DXF with faces",
                self._fx_dxf_faces_command)
        command("skpout", "exportskpgroups", "Save the design as a SKP file with its groups, components, tags and "
                                             "scenes.", "SKP with groups and tags",
                lambda a="": self._fx_export_skp(_path(a)))
        command("exportselection", "expsel", "Save only what is selected, in any of the export formats: the file "
                                             "name's ending says which.", "Export only the selection",
                lambda a="": self._fx_export_selection(_path(a)))
        if file is not None:
            file.insertAction(after(file, "Save as"), action(
                "Earlier versions…", "The versions kept each time you saved, with their date", self._fx_versions))
        command("versions", "earlierversions", "Open a version of the project from before an earlier save, as a copy "
                                               "that isn't saved yet.", "Earlier versions",
                lambda _a="": self._fx_versions())
        if file is not None:
            file.insertAction(after(file, "Import SVG"), action(
                "Import SKP with its groups and tags…", "A SketchUp file as it is made up: groups, components with their "
                "copies, tags, scenes, texts and dimensions. Import 3D model brings it in as one model, which is faster",
                self._fx_import_skp))
        command("skpgroups", "importskpgroups", "Bring in a SKP file with its groups, components, tags and scenes "
                                                "kept apart.", "Import SKP with its groups and tags",
                lambda a="": self._fx_import_skp(_path(a)))
        if edit is not None:
            last = after(edit, "Make This Its Own Size")
            for text, tip, fn in (
                    ("Save Component as a File…", "The selected component as a project of its own, to open and change "
                     "by itself", self._fx_save_component),
                    ("Reload Component…", "Every copy of the selected component becomes what is in a project file",
                     self._fx_reload_component)):
                edit.insertAction(last, action(text, tip, fn))
        command("savecomponent", "componentout", "Save the selected component as a project file of its own.",
                "Save component as a file", lambda a="": self._fx_save_component(_path(a)))
        command("reloadcomponent", "componentin", "Put what is in a project file into every copy of the selected "
                                                  "component.", "Reload component",
                lambda a="": self._fx_reload_component(_path(a)))
        command("planwalls", "wallsfromplan", "Raise the double wall lines of a DXF or DWG floor plan to solid walls, "
                                              "with openings at its doors and windows.", "Walls from a plan drawing",
                lambda a="": self._fx_plan_walls(_path(a)))

    def _fx_say(self, msg, extra=""):
        self.cmd_bar.log(msg + extra)
        self.statusBar().showMessage(msg)

    # ------------------------------------------------------------------ an AutoCAD drawing, everything as drawn
    def _fx_dxf_as_drawn(self, drawing, path, layers, unit_scale):
        """The "Everything as drawn" choice of the DXF import dialog (cadtools._dxf_read)."""
        from .. import dxf_all

        def done(contents):
            try:
                got = dxf_all.bring_in(self.project, drawing, layers, unit_scale, contents)
            except ValueError as e:
                return self.error(str(e))
            self._remember_file(path)
            self._after_model_change()
            self.reset_view()
            self.go_to_step(1)
            left = contents.said()
            self._fx_say(f"Imported {Path(path).name} as drawn: {got.said()}"
                         + (f". Left out: {left}" if left else "") + " (Ctrl+Z to undo)",
                         " · parts of the drawing on layers that are off are hidden: see Tags"
                         if any(not on for _n, _c, on in contents.layers) else "")

        self.run_task(f"Reading {Path(path).name}…", lambda: dxf_all.collect(drawing, layers, unit_scale), done)

    # ------------------------------------------------------------------ a SketchUp file as it is made up
    def _fx_import_skp(self, path=None):
        from .. import skp_structure
        from ..skp_open import SkpOpenError

        if path is None:
            paths = self._ask_open_paths("Import SKP with its groups and tags", "SketchUp files (*.skp);;All files (*)")
            if len(paths) > 1:
                return self.open_many(paths, self._fx_import_skp)
            if not paths:
                return
            path = paths[0]
        path = str(path)
        if not Path(path).is_file():
            return self.error(f"There is no file {path}.")
        self.cancel_command(quiet=True)

        def work():
            try:
                return skp_structure.read(path), None
            except SkpOpenError as e:
                return None, e

        def done(result):
            contents, err = result
            if err is not None:
                return self.error(f"The groups and tags of {Path(path).name} could not be read ({err}). Import 3D model… "
                                  "may still open it as one model.")
            try:
                got = skp_structure.bring_in(self.project, path, contents)
            except ValueError as e:
                return self.error(str(e))
            self._remember_file(path)
            self._after_model_change()
            self.reset_view()
            self.go_to_step(1)
            left = contents.said()
            msg = f"Imported {Path(path).name}: {got.said()}" + (f". Left out: {left}" if left else "")
            if contents.joined:
                msg += ". The deepest groups were joined, there are too many"
            self._fx_say(msg + " (Ctrl+Z to undo)")

        self.run_task(f"Reading {Path(path).name}…", work, done)

    # ------------------------------------------------------------------ a live file
    def _fx_live_file(self, path=None):
        """Switch it on for *path* (None: ask), or "off"."""
        from .live_file import KINDS, LiveFile

        if str(path).lower() == "off":
            if self._fx_live is not None:
                name = self._fx_live.path.name
                self._fx_live_ended(f"{name} is not kept up to date any more. The file stays as it is.")
            return
        if path is None:
            base = self._fx_base_name() + " live.glb"
            path, _c = QtWidgets.QFileDialog.getSaveFileName(self, "Live file for other programs", base,
                                                             ";;".join(KINDS.values()))
            if not path:
                self._fx_live_sync()
                return
        path = Path(path)
        if not path.suffix:
            path = path.with_suffix(".glb")
        if path.suffix.lower() not in KINDS or not path.parent.is_dir():
            self._fx_live_sync()
            return self.error("A live file is a .glb or .obj file in a folder that is there.")
        if self._fx_live is not None:
            self._fx_live.stop()
        self._fx_live = LiveFile(self, path, lambda: self._fx_live_ended(
            f"{path.name} is not kept up to date any more: another project is open."))
        self._fx_live_sync()
        self._fx_say(f"{path.name} is written again a few seconds after each change, until you switch it off in the "
                     "File menu.")

    def _fx_live_ended(self, msg):
        if self._fx_live is not None:
            self._fx_live.stop()
            self._fx_live.deleteLater()
            self._fx_live = None
        self._fx_live_sync()
        self._fx_say(msg)

    def _fx_live_sync(self):
        if self._fx_live_act is not None:
            self._fx_live_act.setChecked(self._fx_live is not None)

    # ------------------------------------------------------------------ a component as a file
    def _fx_component(self, title) -> str | None:
        """The component the selected copies are of; asked for when they don't say it."""
        prj = self.project
        names = sorted({g.definition for g in map(prj.group, self.selected_group_ids())
                        if g is not None and g.is_component}, key=str.lower)
        if len(names) == 1:
            return names[0]
        names = names or sorted((d.name for d in prj.definitions), key=str.lower)
        if not names:
            self.error("There is no component in the design yet. Select something and use Make Component first.")
            return None
        if len(names) == 1:
            return names[0]
        name, ok = QtWidgets.QInputDialog.getItem(self, title, "Which component?", names, 0, False)
        return name if ok else None

    def _fx_save_component(self, path=None):
        from ..component_files import save_component

        name = self._fx_component("Save component as a file")
        if name is None:
            return
        if path is None:
            clean = "".join("_" if c in '<>:"/\\|?*' else c for c in name).strip(" .") or "component"
            path, _c = QtWidgets.QFileDialog.getSaveFileName(self, f"Save {name} as a file", clean + ".ptsm",
                                                             "PostTerra SketchMapper project (*.ptsm)")
            if not path:
                return
        path = str(path) if str(path).lower().endswith(".ptsm") else f"{path}.ptsm"
        if self.project.file_path and Path(path).resolve() == Path(self.project.file_path):
            return self.error("That is the project you have open. Choose another name for the component.")
        try:
            save_component(self.project, name, path)
        except (OSError, ValueError) as e:
            return self.error(f"The component was not saved: {e}")
        self._fx_say(f"Saved {name} to {path}. Open and change it there, then use Reload Component here.")

    def _fx_reload_component(self, path=None):
        from ..component_files import reload_component

        name = self._fx_component("Reload component")
        if name is None:
            return
        if path is None:
            path, _c = QtWidgets.QFileDialog.getOpenFileName(self, f"Reload {name} from a file", "",
                                                             "PostTerra SketchMapper project (*.ptsm)")
            if not path:
                return
        self.cancel_command(quiet=True)
        try:
            n = reload_component(self.project, name, path)
        except ValueError as e:
            return self.error(f"{name} stays as it was: {e}")
        self._me_after_groups([g.id for g in self.project.instances(name)])
        self._fx_say(f"{name} is now what is in {Path(path).name}, in {n:,} {'copy' if n == 1 else 'copies'} "
                     "(Ctrl+Z to undo)")

    # ------------------------------------------------------------------ earlier versions
    def _fx_versions(self):
        from .versions_dialog import VersionsDialog

        dlg = VersionsDialog(self.project.file_path, self)
        if dlg.exec() == QtWidgets.QDialog.Accepted and dlg.chosen() is not None:
            self._fx_open_version(*dlg.chosen())

    def _fx_open_version(self, version, path):
        from ..project import Project

        name = Path(path).stem
        if not self._may_close(f"an earlier version of {name}"):
            return
        when = QtCore.QLocale().toString(QtCore.QDateTime.fromSecsSinceEpoch(int(version.when)), "d MMM, h:mm ap")

        def opened(prj):
            self._project_opened(prj)  # without a file: Save asks for a name
            prj.mark_changed()
            self.top_bar.set_file_name(f"{name} ({when})")
            self._fx_say(f"This is {name} as it was saved on {when}. Save asks for a name; your project file is not "
                         "changed until you choose it there.")

        self.run_task("Opening the earlier version…", lambda: Project.open(version.file), opened)

    # ------------------------------------------------------------------ exports
    def _fx_dxf_faces_command(self, arg=""):
        arg = str(arg or "").strip()
        kind = "polyface"
        first, _, rest = arg.partition(" ")
        if first.lower() in ("3dface", "polyface"):
            kind, arg = first.lower(), rest
        self._fx_export_dxf_faces(_path(arg), kind)

    def _fx_export_dxf_faces(self, path=None, kind=None):
        from ..dxf_faces import export_faces

        if self._morefiles_nothing():
            return
        if path is None:
            names = {"AutoCAD drawing, polyface meshes (*.dxf)": "polyface", "AutoCAD drawing, 3D faces (*.dxf)": "3dface"}
            order = sorted(names, key=lambda n: names[n] != (kind or "polyface"))
            path, chosen = QtWidgets.QFileDialog.getSaveFileName(
                self, "Export 3D DXF with faces", self._fx_base_name() + ".dxf", ";;".join(order))
            if not path:
                return
            kind = names.get(chosen, kind)
        self._morefiles_save("", ".dxf", "", path, lambda p: export_faces(self.project, p, kind or "polyface"),
                             lambda r: f": {_plural(r['things'], 'thing')}, {_plural(r['faces'], 'face')}"
                             + (f", {_plural(r['lines'], 'line')}" if r["lines"] else ""))

    def _fx_export_skp(self, path=None):
        from ..skp_groups import save
        from ..skp_save import busy_label

        if self._morefiles_nothing():
            return
        if path is None:
            path = self._save_path("Export SKP with groups and tags", ".skp", "SketchUp (*.skp)")
        if not path:
            return
        path = str(path) + ("" if str(path).lower().endswith(".skp") else ".skp")
        real = self.georef.isChecked()

        def done(n):
            rows = [(n["things"], "thing"), (n["groups"], "group"), (n["components"], "component")]
            msg = f"Saved {Path(path).name}: " + ", ".join(_plural(k, w) for k, w in rows if k)
            if n["left out"]:
                msg += f". {n['left out']:,} faces, dimensions or scenes could not be written"
            self._fx_say(msg)
            if hasattr(self, "_pet_react"):
                self._pet_react("export")

        self.run_task(busy_label(f"Saving {Path(path).name}…", self.project),
                      lambda: save(self.project, path, real), done)

    def _fx_base_name(self) -> str:
        return Path(self.project.source).stem if self.project.source else "design"

    def _fx_selected_project(self):
        from ..part_export import only

        return only(self.project, *self._selection())

    def _fx_export_selection(self, path=None):
        from .. import part_export

        if not self._has_selection():
            return self.error("Select the buildings or models to export first.")
        kind = None
        if path is None:
            names = {f"{name} (*{ext})": (name, ext) for name, ext, _w in part_export.kinds()}
            path, chosen = QtWidgets.QFileDialog.getSaveFileName(
                self, "Export only what is selected", self._fx_base_name() + " part.obj", ";;".join(names))
            if not path:
                return
            kind, ext = names.get(chosen, (None, ".obj"))
            if not Path(path).suffix:
                path += ext
        path = str(path)
        if Path(path).suffix.lower() == ".skp" and not self.sketchup_ready_or_explain():
            return
        part, real = self._fx_selected_project(), self.georef.isChecked()
        n = len(part.buildings) + len(part.models)

        def done(_r):
            self._fx_say(f"Saved {_plural(n, 'selected thing')} as {Path(path).name}")
            if hasattr(self, "_pet_react"):
                self._pet_react("export")

        self.run_task(f"Saving {Path(path).name}…", lambda: part_export.write(part, path, kind, real), done)

    # ------------------------------------------------------------------ walls from a plan
    def _fx_plan_walls(self, path=None):
        from .. import dxf_import
        from .dwg_dialog import configured_converter, ensure_dwg_converter

        if path is None:
            paths = self._ask_open_paths("Walls from a plan drawing", "AutoCAD drawings (*.dxf *.dwg);;All files (*)")
            if not paths:
                return
            path = paths[0]
        path, conv = str(path), None
        if not Path(path).is_file():
            return self.error(f"There is no file {path}.")
        if path.lower().endswith(".dwg"):
            if ensure_dwg_converter(self, offer_dxf_fallback=False, mode="read") != "ready":
                return
            conv = configured_converter()
        self.cancel_command(quiet=True)
        self.run_task(f"Reading {Path(path).name}…", lambda: dxf_import.read_dxf(path, converter=conv),
                      lambda drawing: self._fx_plan_read(drawing, path))

    def _fx_plan_read(self, drawing, path):
        from .. import plan_walls
        from .plan_walls_dialog import PlanWallsDialog

        dlg = PlanWallsDialog(drawing, parent=self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        try:
            new = plan_walls.build(self.project, drawing, dlg.settings(), dlg.plan)
        except ValueError as e:
            return self.error(str(e))
        self._remember_file(path)
        self._after_model_change(select=[b.id for b in new])
        self.reset_view()
        self.go_to_step(1)
        self._fx_say(f"Walls from {Path(path).name}: {dlg.plan.said()} (Ctrl+Z to undo)")
