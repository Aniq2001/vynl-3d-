"""Save as: the project (.ptsm), or the design as GDB, SLPK, OBJ, KMZ, DAE, SKP or 3DML, picked from "Save as type".

GDB, SLPK, KMZ and 3DML are map formats: they need the design's place on Earth, and ask for it first when it isn't set
(MapTools.export_map). 3DML (Skyline TerraExplorer) is made by Skyline's own converter, so it needs TerraExplorer Pro
on this computer (skyline3dml.py); without it the window says so. A geodatabase is a folder, so replacing one is asked here (the file window only asks about
files). OBJ and DAE follow "Use real-world coordinates"; SKP is always centred near 0,0, because SketchUp loses
precision far from its origin. SKP is written by the built-in writer (SketchUp 2017 files, skp_save.py); Trimble's
SketchUp C SDK is optional and used instead when it is set up (MapTools.sketchup_ready_or_explain).
Saving another format leaves the project as it is.
"""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtWidgets

SAVE_TYPES = {  # extension: its line in "Save as type", in the list's order
    ".ptsm": "PostTerra SketchMapper project (*.ptsm)",
    ".gdb": "Esri File Geodatabase (*.gdb)",
    ".slpk": "Esri Scene Layer Package (*.slpk)",
    ".obj": "Wavefront OBJ (*.obj)",
    ".kmz": "Google Earth (*.kmz)",
    ".dae": "Collada (*.dae)",
    ".skp": "SketchUp (*.skp)",
    ".3dml": "Skyline 3D mesh layer (*.3dml)",
}
MAP_EXTS = (".gdb", ".slpk", ".kmz", ".3dml")
MODEL_EXTS = (".obj", ".dae", ".skp")


def filters() -> str:
    return ";;".join(SAVE_TYPES.values())


def ext_for(path: str, chosen: str = "") -> str:
    """The format to write: the extension typed in the name when it is one of the list's, else the type chosen."""
    typed = Path(path).suffix.lower()
    if typed in SAVE_TYPES:
        return typed
    for ext, line in SAVE_TYPES.items():
        if line == chosen:
            return ext
    return ".ptsm"


def with_ext(path: str, ext: str) -> str:
    return path if path.lower().endswith(ext) else path + ext


def default_name(win) -> str:
    """The name the window offers: the opened file's (shown in the top bar), else the design's."""
    from .export_dialog import default_name as design_name

    prj = win.project
    if not prj.source:
        label = getattr(getattr(win, "top_bar", None), "file_label", None)
        shown = Path(label.toolTip()) if label is not None and label.toolTip() else None
        if shown is not None and shown.suffix.lower() in SAVE_TYPES:
            return shown.stem
    return design_name(prj)


def ask_path(win) -> tuple[str, str]:
    """The Save as window: (path ending in its extension, extension), or ("", "") when it is closed."""
    path, chosen = QtWidgets.QFileDialog.getSaveFileName(win, "Save as", default_name(win) + ".ptsm", filters(),
                                                         SAVE_TYPES[".ptsm"])
    if not path:
        return "", ""
    ext = ext_for(path, chosen)
    return with_ext(path, ext), ext


def save_as(win, path, ext: str | None = None) -> None:
    """Write the project or the design to *path* in format *ext* (by default *path*'s extension)."""
    path = str(path)
    ext = (ext or Path(path).suffix).lower()
    if ext not in SAVE_TYPES:
        names = ", ".join(e[1:].upper() for e in SAVE_TYPES)
        return win.error(f"Save as {ext or 'a name without an extension'} isn't possible: use {names}.")
    path = with_ext(path, ext)
    name = Path(path).name

    def saved(_result=None):
        win.statusBar().showMessage(f"Saved {path}")
        win.cmd_bar.log(f"Saved {name}")
        if ext != ".ptsm" and hasattr(win, "_pet_react"):
            win._pet_react("export")

    if ext == ".ptsm":  # straight away, as before: the project mustn't change while it is written
        from .safe_save import backup_path

        old = backup_path(path) if win.project.has_unsaved_changes else None  # nothing new: the backup stays
        if win.project.has_unsaved_changes or str(Path(path).resolve()) != win.project.file_path:
            from .versions_dialog import keep

            keep(path)  # the file that is there now becomes an earlier version (File > Earlier versions...)
        try:
            win.project.save(path, backup=old)
        except Exception as e:
            return win.error(f"The project was not saved: {e}")
        if hasattr(win, "project_saved"):
            win.project_saved(path)
        if hasattr(win, "_remember_file"):
            win._remember_file(path)
        bar = getattr(win, "top_bar", None)
        if bar is not None:  # the open file is now this one, as after opening it (drawing sheets name it)
            bar.set_file_name(name)
        saved()
        return
    if ext in MAP_EXTS:
        if ext == ".gdb" and Path(path).exists() and not win.synchronous:
            answer = QtWidgets.QMessageBox.question(win, "Replace the geodatabase?",
                                                    f"{name} already exists. Replace it with this design?")
            if answer != QtWidgets.QMessageBox.Yes:
                return
        win.export_map(ext, path)
        return
    if ext == ".skp" and not win.sketchup_ready_or_explain():
        return
    if ext == ".dae":
        from ..loaders import collada_available

        if not collada_available():
            return win.error("Saving DAE needs the pycollada package:  python -m pip install pycollada")
    georef = ext != ".skp" and bool(getattr(win, "georef", None) is not None and win.georef.isChecked())
    label = f"Saving {ext[1:].upper()}…"
    if ext == ".skp":  # a big design says how long it takes
        from ..skp_save import busy_label
        label = busy_label(label, win.project)
    win.run_task(label, lambda: win.project.export_3d(path, georeferenced=georef), saved)
