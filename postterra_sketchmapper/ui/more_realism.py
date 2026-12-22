"""MoreRealism, the window part for a more lifelike look: see-through paint and glass (Edit), the sun's shadow on
everything, matched photos, a sky picture, edge looks (View) and big pictures of the view (File). Each is a file of its
own. What a project keeps of them is in realism.py.

``_install_more_realism`` is called once by ui/more_tools.py, before the looks group (that one lists every menu entry).
"""
from __future__ import annotations

from PySide6 import QtGui, QtWidgets

from .edge_part import EdgePart
from .photo_part import PhotoPart
from .picture_part import PicturePart
from .see_through_part import FACE_MODE, SeeThroughPart
from .sky_part import SkyPart
from .sun_shadow_part import SunShadowPart

COMMANDS = (  # (name, "aliases", help, title)
    ("seethrough", "glasspaint", "How solid the selection is: 40, roof 40, all 40, face 40, or a glass: clear, green, "
                                 "blue, grey, smoked, frosted.", "See-through and glass"),
    ("sunshadow", "", "Where the sun's shadow falls and how dark: on, ground, or 0 to 100.", "Sun shadow"),
    ("bigpicture", "", "Save the 3D view as a picture up to 8000 pixels wide: 6000 C:\\house.png clear.",
     "Big picture of the view"),
    ("matchphoto", "", "Stand where a site photo was taken, with the photo behind the design: a file, 1, faces, "
                       "strength 60, leave or remove.", "Match a photo"),
    ("edgelook", "", "How the edges look: outline 4, sketchy 5, extend 0.3, ends 3, thick 2, colour axis, pencil sketch "
                     "or off.", "Edge looks"),
    ("sky", "", "A sky picture all round the design: clear day, golden, cloudy, blue night, studio, a file, turn 90, "
                "light off, off.", "Sky picture"),
    ("linedrawing", "", "Save the lines in sight as an SVG or PDF drawing.", "Line drawing of the view"),
)


class MoreRealism(SeeThroughPart, SunShadowPart, PicturePart, PhotoPart, EdgePart,
                  SkyPart):
    def _install_more_realism(self):
        from .. import gui as _gui
        from . import tray as _tray

        tip = "Click the faces to make see-through"
        _gui.STEP_HINTS.update({FACE_MODE: tip})
        _tray.INSTRUCTOR.setdefault(FACE_MODE, (tip + ".", [tip + "."], ["Esc: back to Select"]))
        self.tool_labels = dict(getattr(self, "tool_labels", {}), **{FACE_MODE: "See-through"})
        self._ml_hook("click_at", self._rl_click)
        self._ml_hook("_render_model_now", self._rl_draw_model)
        edit, view = self._rl_menu("Edit"), self._rl_menu("View")
        act = QtGui.QAction("See-through and glass…", self, toolTip="How solid walls, roofs, faces and models are")
        act.triggered.connect(lambda *_: self.open_see_through())
        edit.addAction(act)
        face = QtGui.QAction("See-through faces", self, checkable=True, toolTip=tip)
        face.triggered.connect(lambda *_: self.see_through_face(self._rl_glass or 50))
        group = self.tool_actions["select"].actionGroup()
        if group is not None:
            group.addAction(face)
        self.tool_actions[FACE_MODE] = face
        edit.addAction(face)
        real = QtWidgets.QMenu("Lifelike view", self)
        real.setToolTipsVisible(True)
        self._rl_shadow_menu(real)
        real.addSeparator()
        self._rl_edge_menu(real)
        self._rl_sky_menu(real)
        view.addMenu(real)
        self._rl_photo_menu(view)
        self._rl_shadow_setup()
        self._rl_edge_setup()
        self._ml_hook("set_graphics_quality", self._rl_sky_quality)
        for name in ("set_view_count", "_set_view_kind"):
            self._ml_hook(name, self._rl_views_changed)
        self._rl_picture_menu(self._rl_menu("File"))
        runs = {"seethrough": self._rl_cmd_see_through, "sunshadow": self._rl_cmd_shadow,
                "bigpicture": self._rl_cmd_picture, "linedrawing": self._rl_cmd_drawing,
                "matchphoto": self._rl_cmd_photo, "edgelook": self._rl_cmd_edges,
                "sky": self._rl_cmd_sky}
        return list(COMMANDS), runs

    def _rl_menu(self, title):
        for act in self.main_menu.actions():
            if act.menu() is not None and act.text().replace("&", "") == title:
                return act.menu()
        return self.main_menu.addMenu(title)

    def _rl_say(self, text):
        self.statusBar().showMessage(text, 10000)
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(text)

    def _rl_click(self, usual, x, y, *args, **kwargs):
        if self.click_mode == FACE_MODE:
            return self._rl_face_click(x, y)
        return usual(x, y, *args, **kwargs)

    def _rl_views_changed(self, usual, *args, **kwargs):
        """Each 3D view looks after its own sky and outer edges."""
        out = usual(*args, **kwargs)
        self._rl_sky_sync()
        if self._rl_outline is not None:
            self._rl_outline_off()
            self.render_outlines()
        return out

    def _rl_draw_model(self, usual, *args, **kwargs):
        out = usual(*args, **kwargs)
        if getattr(self, "_view_shade", None) is not None:
            self._view_shade.forget_gone()  # the surfaces that this drawing replaced
        self._rl_sky_sync()
        self._rl_plain_looks()
        self._rl_photo_check()
        self._rl_open_faces()
        return out
