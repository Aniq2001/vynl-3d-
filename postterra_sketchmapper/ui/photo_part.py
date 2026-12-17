"""Matched photos for the main window (match_photo.py): View > Matched photos and the typed MATCHPHOTO. The user marks
two pairs of lines and one known length on a site photo; the view then stands where the camera stood, with the photo
behind the design. A part of MoreRealism (ui/more_realism.py)."""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import match_photo as mp, realism, view_shade

PICTURES = "Photos (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp)"
GROUND = ("ground", "grid", "draw_axes_red", "draw_axes_green", "draw_axes_blue")  # they would cover the photo
RED, GREEN, BLUE = "#e5484d", "#30a46c", "#3e63dd"
MAX_EDGES = 20_000
START = {"first": [0.55, 0.30, 0.90, 0.38, 0.55, 0.75, 0.90, 0.68],
         "second": [0.45, 0.30, 0.10, 0.38, 0.45, 0.75, 0.10, 0.68], "corner": [0.5, 0.76], "end": [0.5, 0.29]}


class PhotoPart:
    _rl_sheet = None
    _rl_photo = None  # the photo that is shown now
    _rl_photo_back = None  # the camera from before
    _rl_photo_tag = None
    _rl_photo_hidden = ()  # ground things put out of sight while the photo shows

    def matched_photos(self) -> list:
        return list(realism.get(self.project).get("photos", ()))

    # ---- making one
    def match_photo_box(self, path=None, number=None):
        """Pick a photo and mark it; *number*: change the marks of one that is there."""
        photos = self.matched_photos()
        try:
            if number is not None:
                photo = photos[number]
            else:
                if not path:
                    path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Match a photo", "", PICTURES)
                    if not path:
                        return None
                photo = mp.open_photo(path)
            box = PhotoBox(self, photo)
        except mp.PhotoError as e:
            self._rl_say(str(e))
            return None
        done = box.exec() == QtWidgets.QDialog.Accepted and box.camera is not None
        got = self.add_matched_photo({**photo, "camera": box.camera, "marks": box.marks()}, number) if done else None
        box.deleteLater()
        return got

    def add_matched_photo(self, photo, number=None):
        """Keep a photo with its camera (one undo step) and show it; the number it has."""
        photo = mp.clean_photo({"opacity": 100, **photo})
        if photo is None:
            self._rl_say("This photo could not be kept. Match it again.")
            return None
        photos = self.matched_photos()
        if number is None:
            photos.append(photo)
            number = len(photos) - 1
        else:
            photos[number] = photo
        realism.put(self.project, photos=photos)
        self.show_matched_photo(number)
        return number

    def remove_matched_photo(self, number):
        photos = self.matched_photos()
        if not 0 <= number < len(photos):
            return False
        gone = photos.pop(number)
        if self._rl_photo is not None and self._rl_photo["camera"] == gone["camera"]:
            self.leave_matched_photo()
        realism.put(self.project, photos=photos or None)
        self._rl_say(f"Photo \"{gone['name']}\" removed · Ctrl+Z to undo")
        return True

    # ---- showing it
    def show_matched_photo(self, number) -> bool:
        photos = self.matched_photos()
        if not 0 <= number < len(photos):
            self._rl_say("There is no such photo. Match one first: View › Matched photos")
            return False
        photo = photos[number]
        if self._rl_sheet is None:
            self._rl_sheet = mp.PhotoSheet()
            view_shade.of(self).skip.add(self._rl_sheet.actor.__this__)
        try:
            self._rl_sheet.show(photo)
        except mp.PhotoError as e:
            self._rl_say(str(e))
            return False
        if self._rl_photo is None:
            self._rl_photo_back = self._camera_state()
        self._rl_photo = photo
        ren = self.main_view.renderer
        if not ren.HasViewProp(self._rl_sheet.actor):
            ren.AddViewProp(self._rl_sheet.actor)
        if self._rl_photo_tag is None:
            self._rl_photo_tag = ren.AddObserver("StartEvent", self._rl_photo_place)
        c = photo["camera"]
        self._set_camera({**c, "parallel": False,
                          "view_angle": mp.view_angle_for(c, photo["size"], self._rl_view_size())})
        self._rl_say(f"Photo \"{photo['name']}\": the view stands where the camera stood. Turn the view to walk away; "
                     "View › Matched photos › Leave the photo goes back")
        return True

    def leave_matched_photo(self) -> bool:
        if self._rl_photo is None:
            return False
        ren = self.main_view.renderer
        self._rl_photo = None
        if self._rl_photo_tag is not None:
            ren.RemoveObserver(self._rl_photo_tag)
            self._rl_photo_tag = None
        ren.RemoveViewProp(self._rl_sheet.actor)
        self._rl_photo_ground(True)
        if self._rl_photo_back is not None:
            self._set_camera(self._rl_photo_back)
            self._rl_photo_back = None
        self.plotter.render()
        return True

    def set_photo_strength(self, percent, keep: bool = True) -> int | None:
        """How strongly the photo shows, 0 to 100."""
        if self._rl_photo is None:
            self._rl_say("Show a matched photo first: View › Matched photos")
            return None
        percent = int(round(realism.number(percent, 100, 0, 100)))
        self._rl_sheet.set_opacity(percent)
        if keep and percent != self._rl_photo["opacity"]:
            now = self._rl_photo["camera"]
            photos = [{**p, "opacity": percent} if p["camera"] == now else p for p in self.matched_photos()]
            realism.put(self.project, photos=photos)
            self._rl_photo = next((p for p in self.matched_photos() if p["camera"] == now), self._rl_photo)
        self.plotter.render()
        return percent

    def _rl_photo_place(self, *_):
        """Just before the view is drawn."""
        ren = self.main_view.renderer
        home = self._rl_sheet.place(ren)
        if home:
            angle = mp.view_angle_for(self._rl_photo["camera"], self._rl_photo["size"], self._rl_view_size())
            if abs(ren.GetActiveCamera().GetViewAngle() - angle) > 1e-6:
                ren.GetActiveCamera().SetViewAngle(angle)
        self._rl_photo_ground(not home)

    def _rl_photo_ground(self, on):
        if on:
            for actor in self._rl_photo_hidden:
                actor.SetVisibility(True)
            self._rl_photo_hidden = ()
            return
        things = [a for n in GROUND if (a := self.plotter.actors.get(n)) is not None] + self._rl_map_actors()
        hide = [a for a in things if a.GetVisibility()]
        for a in hide:
            a.SetVisibility(False)
        self._rl_photo_hidden = (*self._rl_photo_hidden, *hide)

    def _rl_photo_check(self):
        """After a change or an undo: the photo that is shown may be gone."""
        if self._rl_photo is None:
            return
        now = next((p for p in self.matched_photos() if p["camera"] == self._rl_photo["camera"]), None)
        if now is None:
            self.leave_matched_photo()
        else:
            self._rl_photo = now
            self._rl_sheet.set_opacity(now["opacity"])
            if not self.main_view.renderer.HasViewProp(self._rl_sheet.actor):
                self.main_view.renderer.AddViewProp(self._rl_sheet.actor)

    # ---- the photo on the faces
    def photo_on_faces(self, number=None, buildings=None) -> int:
        """The photo (the one shown) onto the faces of the buildings it shows: the selected ones, or all."""
        photos = self.matched_photos()
        photo = self._rl_photo if number is None else photos[number] if 0 <= number < len(photos) else None
        if photo is None and number is None and len(photos) == 1:
            photo = photos[0]
        if photo is None:
            self._rl_say("Show the matched photo first: View › Matched photos")
            return 0
        if buildings is None:
            buildings = self._selection()[0] or None
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            meshes = [m for a, o in zip(self.model_actors, self.model_objs)
                      if getattr(getattr(o, "pbr", None), "opacity", 1.0) >= 0.9
                      and (m := view_shade.actor_mesh(a)) is not None]
            n = mp.paint(self.project, photo, *view_shade.merge(meshes), hidden=self._hidden_now()[0], only=buildings)
        except mp.PhotoError as e:
            self._rl_say(str(e))
            return 0
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._after_model_change(select=self._selection()[0])
        self._rl_say(f"The photo is on {n} face{'' if n == 1 else 's'} · Ctrl+Z to undo")
        return n

    # ---- menu and command
    def _rl_photo_menu(self, menu):
        sub = QtWidgets.QMenu("Matched photos", self)
        sub.setToolTipsVisible(True)
        sub.aboutToShow.connect(lambda: self._rl_photo_fill(sub))
        self._rl_photo_fill(sub)
        menu.addMenu(sub)
        self._rl_photo_sub = sub

    def _rl_photo_fill(self, sub):
        for act in sub.actions():
            sub.removeAction(act)
            act.deleteLater()

        def add(text, tip, fn, on=True):
            act = QtGui.QAction(text, sub, toolTip=tip)
            act.triggered.connect(lambda *_: fn())
            act.setEnabled(on)
            sub.addAction(act)
            return act

        shown = self._rl_photo is not None
        add("Match a photo…", "Stand where a site photo was taken, with the photo behind the design",
            self.match_photo_box)
        photos = self.matched_photos()
        if photos:
            sub.addSeparator()
        for i, p in enumerate(photos[:20]):
            act = add(p["name"], "Show this photo", lambda i=i: self.show_matched_photo(i))
            act.setCheckable(True)
            act.setChecked(shown and p["camera"] == self._rl_photo["camera"])
        sub.addSeparator()
        add("Photo strength…", "How strongly the photo shows behind the design", self.photo_strength_box, shown)
        add("Put the photo on the faces", "The faces the photo shows get it as their picture (only the selected "
                                          "buildings, when some are selected)", self.photo_on_faces, shown)
        add("Change the marks…", "Move the lines on this photo", self._rl_photo_again, shown)
        add("Remove this photo", "Take it out of the project", self._rl_photo_remove, shown)
        add("Leave the photo", "Back to the view from before", self.leave_matched_photo, shown)

    def _rl_photo_number(self):
        now = self._rl_photo
        return next((i for i, p in enumerate(self.matched_photos()) if now and p["camera"] == now["camera"]), None)

    def _rl_photo_again(self):
        n = self._rl_photo_number()
        return self.match_photo_box(number=n) if n is not None else None

    def _rl_photo_remove(self):
        n = self._rl_photo_number()
        return self.remove_matched_photo(n) if n is not None else None

    def photo_strength_box(self):
        was = self._rl_photo["opacity"]
        box = QtWidgets.QDialog(self)
        box.setWindowTitle("Photo strength")
        lay = QtWidgets.QVBoxLayout(box)
        label = QtWidgets.QLabel(f"{was} %")
        bar = QtWidgets.QSlider(Qt.Horizontal, minimum=0, maximum=100, value=was)
        bar.setMinimumWidth(260)
        bar.valueChanged.connect(lambda v: (label.setText(f"{v} %"), self.set_photo_strength(v, keep=False)))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(box.accept)
        buttons.rejected.connect(box.reject)
        for w in (label, bar, buttons):
            lay.addWidget(w)
        ok = box.exec() == QtWidgets.QDialog.Accepted
        self.set_photo_strength(bar.value() if ok else was, keep=ok)
        box.deleteLater()

    def _rl_cmd_photo(self, text):
        """MATCHPHOTO · MATCHPHOTO C:\\site.jpg · MATCHPHOTO 1 · ... faces · ... strength 60 · ... leave · ... remove"""
        text = str(text).strip()
        words = text.lower().split()
        if not words:
            return self.match_photo_box()
        if words[0] == "leave":
            return self.leave_matched_photo()
        if words[0] == "faces":
            return self.photo_on_faces()
        if words[0] == "remove":
            return self._rl_photo_remove()
        if words[0] == "strength":
            return self.set_photo_strength(words[1].rstrip("%") if len(words) > 1 else 100)
        if words[0].isdigit() and len(words) == 1:
            return self.show_matched_photo(int(words[0]) - 1)
        return self.match_photo_box(text.strip('"'))


class _Grip(QtWidgets.QGraphicsEllipseItem):
    """An end of a line on the photo: the same size at every zoom."""

    def __init__(self, box, colour, r=7):
        super().__init__(-r, -r, 2 * r, 2 * r)
        self.box = box
        self.setPen(QtGui.QPen(QtGui.QColor("white"), 2))
        self.setBrush(QtGui.QColor(colour))
        self.setFlags(self.GraphicsItemFlag.ItemIsMovable | self.GraphicsItemFlag.ItemIgnoresTransformations
                      | self.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setCursor(Qt.CrossCursor)
        self.setZValue(5)

    def itemChange(self, change, value):
        if change == self.GraphicsItemChange.ItemPositionChange:  # it stays on the photo
            r = self.box.area
            return QtCore.QPointF(min(max(value.x(), r.left()), r.right()), min(max(value.y(), r.top()), r.bottom()))
        if change == self.GraphicsItemChange.ItemPositionHasChanged:
            self.box.moved()
        return super().itemChange(change, value)


class PhotoBox(QtWidgets.QDialog):
    """The photo with two red lines, two green lines and one blue length to lay on it. The design's edges are drawn over
    it as the camera that is found sees them, so a good match is seen at once."""

    def __init__(self, win, photo):
        super().__init__(win)
        self.win, self.photo = win, photo
        self.camera = None
        self.setWindowTitle("Match a photo")
        img = mp.pixels(photo)
        h, w = img.shape[:2]
        pic = QtGui.QPixmap.fromImage(QtGui.QImage(img.tobytes(), w, h, 3 * w, QtGui.QImage.Format_RGB888))
        self.area = QtCore.QRectF(0, 0, w, h)
        self.scene = QtWidgets.QGraphicsScene(self.area, self)
        self.scene.addPixmap(pic)
        self.sheet = QtWidgets.QGraphicsView(self.scene)
        self.sheet.setRenderHint(QtGui.QPainter.Antialiasing)
        self.sheet.setMinimumSize(720, 480)
        self.sheet.setTransformationAnchor(self.sheet.ViewportAnchor.AnchorUnderMouse)
        self.sheet.setDragMode(self.sheet.DragMode.ScrollHandDrag)
        self.sheet.wheelEvent = self._wheel
        P, Q = win._back_edge_segments()
        self.edges = (P[:MAX_EDGES], Q[:MAX_EDGES])
        self.over = self.scene.addPath(QtGui.QPainterPath(), self._pen("#ffd60a", 1.5))
        self.over.setZValue(2)
        self.ready = False
        self._build()
        self.put_marks({**START, **(photo.get("marks") or {})})
        self.ready = True
        self.moved()

    @staticmethod
    def _pen(colour, width):
        pen = QtGui.QPen(QtGui.QColor(colour), width)
        pen.setCosmetic(True)
        return pen

    def _build(self):
        self.lines, self.grips = {}, {}
        for key, colour, pairs in (("first", RED, 2), ("second", GREEN, 2), ("length", BLUE, 1)):
            for i in range(pairs):
                line = self.scene.addLine(QtCore.QLineF(), self._pen(colour, 2.5))
                line.setZValue(4)
                ends = (_Grip(self, colour), _Grip(self, colour))
                for g in ends:
                    self.scene.addItem(g)
                self.lines[key, i], self.grips[key, i] = line, ends
        self.grips["length", 0][0].setBrush(QtGui.QColor("#ffd60a"))  # the corner that is known
        lay = QtWidgets.QHBoxLayout(self)
        lay.addWidget(self.sheet, 1)
        form = QtWidgets.QFormLayout()
        steps = QtWidgets.QLabel(
            "1. Lay the two <b>red</b> lines on two level edges of one wall.<br>"
            "2. Lay the two <b>green</b> lines on two level edges of the wall beside it.<br>"
            "3. Put the <b>yellow</b> dot on a corner you know and the blue end along an edge of known length.<br>"
            "The design's edges show in yellow where the photo says they are. Use a whole photo, not one that was "
            "cut. Turn the wheel to zoom.")
        steps.setWordWrap(True)
        steps.setMaximumWidth(330)
        form.addRow(steps)
        self.place_box = QtWidgets.QComboBox(editable=True)
        self.place_box.setToolTip("Where the yellow dot is in the design. Pick a corner or type x, y, z in metres")
        bids = self.win._selection()[0]
        rows, size = [("Zero point", (0.0, 0.0, 0.0))], None
        angles = [("the red axis of the design", math.degrees(self._axes_angle()))]
        prj = self.win.project
        for bid in [*bids, *(b.id for b in prj.buildings if b.id not in bids)][:8]:
            b = prj.building(bid)
            ring = np.asarray(b.polygon.exterior.coords)[:-1, :2]
            size = size or b.roof_z - b.base_z
            for i, (x, y) in enumerate(ring[:12]):
                rows.append((f"Building {bid}, corner {i + 1}", (x, y, b.base_z)))
            step = np.roll(ring, -1, axis=0) - ring
            x, y = step[np.argmax(np.hypot(*step.T))]
            angles.append((f"the long side of building {bid}", math.degrees(math.atan2(y, x)) % 360))
        for name, p in rows:
            self.place_box.addItem(f"{name}: {p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}", [float(v) for v in p])
        self.place_box.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        if len(rows) > 1:
            self.place_box.setCurrentIndex(1)
        form.addRow("The yellow corner is", self.place_box)
        self.length_box = QtWidgets.QDoubleSpinBox(minimum=0.01, maximum=100000, decimals=3, suffix=" m",
                                                   value=float(size or 3.0))
        form.addRow("The blue length is", self.length_box)
        self.along_box = QtWidgets.QComboBox()
        for text, key in (("Up", "up"), ("Along the red lines", "first"), ("Along the green lines", "second")):
            self.along_box.addItem(text, key)
        form.addRow("It runs", self.along_box)
        self.angle_box = QtWidgets.QComboBox()
        for text, a in angles:
            self.angle_box.addItem(text, float(a))
        if len(angles) > 1:
            self.angle_box.setCurrentIndex(1)
        form.addRow("The red lines follow", self.angle_box)
        self.turn = 0
        turn = QtWidgets.QPushButton("Turn the design by 90°")
        turn.setToolTip("Press until the yellow edges lie on the building in the photo")
        turn.setAutoDefault(False)
        turn.clicked.connect(self.turn_on)
        form.addRow("", turn)
        self.said = QtWidgets.QLabel()
        self.said.setWordWrap(True)
        self.said.setMinimumHeight(64)
        form.addRow(self.said)
        self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)
        lay.addLayout(form)
        self.place_box.currentTextChanged.connect(self.moved)
        self.length_box.valueChanged.connect(self.moved)
        self.along_box.currentIndexChanged.connect(self.moved)
        self.angle_box.currentIndexChanged.connect(self.moved)

    def _axes_angle(self) -> float:
        ax = getattr(self.win.project, "axes", None)
        return math.radians(float(ax.get("angle", 0.0))) if isinstance(ax, dict) else 0.0

    def _wheel(self, e):
        k = 1.2 ** (e.angleDelta().y() / 120)
        now = self.sheet.transform().m11()
        if 0.02 < now * k < 40:
            self.sheet.scale(k, k)

    def showEvent(self, e):
        super().showEvent(e)
        self.sheet.fitInView(self.area, Qt.KeepAspectRatio)

    def turn_on(self):
        self.turn = (self.turn + 90) % 360
        self.moved()

    # ---- the marks as plain numbers
    def put_marks(self, m):
        w, h = self.area.width(), self.area.height()
        rows = {("first", 0): m["first"][:4], ("first", 1): m["first"][4:], ("second", 0): m["second"][:4],
                ("second", 1): m["second"][4:], ("length", 0): [*m["corner"], *m["end"]]}
        for key, (a, b, c, d) in rows.items():
            self.grips[key][0].setPos(a * w, b * h)
            self.grips[key][1].setPos(c * w, d * h)
        if "place" in m:
            self.place_box.setCurrentIndex(-1)
            self.place_box.setEditText(", ".join(f"{v:.4f}" for v in m["place"]))
            self.length_box.setValue(m["length"][0])
            self.along_box.setCurrentIndex(max(0, self.along_box.findData(m.get("along", "up"))))
            self.angle_box.addItem("as before", float(m["angle"][0]))
            self.angle_box.setCurrentIndex(self.angle_box.count() - 1)
            self.turn = 0

    def _place(self):
        i = self.place_box.currentIndex()
        if i >= 0 and self.place_box.currentText() == self.place_box.itemText(i):
            return self.place_box.itemData(i)
        return mp.three_numbers(self.place_box.currentText().split(":")[-1])

    def marks(self) -> dict:
        w, h = self.area.width(), self.area.height()

        def four(key):
            a, b = (g.pos() for g in self.grips[key])
            return [a.x() / w, a.y() / h, b.x() / w, b.y() / h]

        blue = four(("length", 0))
        return {"first": four(("first", 0)) + four(("first", 1)), "second": four(("second", 0)) + four(("second", 1)),
                "corner": blue[:2], "end": blue[2:], "place": self._place() or [], "length": [self.length_box.value()],
                "along": self.along_box.currentData(),
                "angle": [(float(self.angle_box.currentData() or 0.0) + self.turn) % 360]}

    def moved(self, *_):
        for key, line in self.lines.items():
            a, b = self.grips[key]
            line.setLine(QtCore.QLineF(a.pos(), b.pos()))
        if not self.ready:
            return
        m = self.marks()
        path = QtGui.QPainterPath()
        try:
            if len(m["place"]) != 3:
                raise mp.PhotoError("Type the yellow corner as three numbers: x, y, z.")
            got = mp.solve(self.photo["size"], m["first"], m["second"], m["corner"], m["end"], m["place"],
                           m["length"][0], m["along"], m["angle"][0], self.photo.get("fov"))
            self.camera = {k: got[k] for k in ("position", "focal_point", "up", "view_angle")}
            x, y, z = got["position"]
            self.said.setText(f"Found: the camera stood at {x:.2f}, {y:.2f}, {z:.2f} and saw "
                              f"{got['view_angle']:.0f}° from top to bottom."
                              + (" How wide it saw is from the photo file's own note." if got["guessed"] else ""))
            w, h = self.area.width(), self.area.height()
            for a, b, c, d in mp.edges_on_photo(self.camera, self.photo["size"], *self.edges):
                path.moveTo(a * w, b * h)
                path.lineTo(c * w, d * h)
        except mp.PhotoError as e:
            self.camera = None
            self.said.setText(str(e))
        self.over.setPath(path)
        self.buttons.button(QtWidgets.QDialogButtonBox.Ok).setEnabled(self.camera is not None)
