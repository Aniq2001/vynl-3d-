"""Sun study… (View menu): pictures of the design's shadows at chosen clock times, on one page, as PNG or PDF. The sun,
the pictures and the page are sun_study.py's; here are the box that asks for days, hours and place, the making in small
steps with a Cancel, and the box that shows the page and saves it.

Each picture is drawn off the screen on the window's thread (a few hundredths of a second) and worked out on a helper
thread, so the window keeps answering."""
from __future__ import annotations

import datetime as _dt
import threading
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import sun_study
from . import store

SIZES = (("Small (480 x 320)", (480, 320)), ("Medium (720 x 480)", (720, 480)), ("Large (1080 x 720)", (1080, 720)))
STEPS = ((0.5, "every half hour"), (1.0, "every hour"), (2.0, "every 2 hours"), (3.0, "every 3 hours"))


def _pc_zone(day: _dt.date) -> float | None:
    """This computer's time zone on a day, in hours from UTC."""
    try:
        return _dt.datetime(day.year, day.month, day.day, 12).astimezone().utcoffset().total_seconds() / 3600.0
    except (OSError, OverflowError, ValueError, AttributeError):
        return None


class StudyMaker(QtCore.QObject):
    """Makes the pictures one after the other. *finished* gives the page (a PIL picture), *failed* why not, *stopped*
    comes after :meth:`stop`."""

    progress = QtCore.Signal(int)
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    stopped = QtCore.Signal()

    def __init__(self, study, objects, ground_z, camera, size, parent=None):
        super().__init__(parent)
        self.study, self._camera, self._size = study.check(), camera, size
        self._objects, self._ground = objects, ground_z
        self.shots = study.shots()
        self.pictures: list = []
        self.page = None
        self._renderer = self._job = None
        self._out: dict = {}
        self._timer = QtCore.QTimer(self, interval=5)
        self._timer.timeout.connect(self._step)

    def start(self):
        self._timer.start()

    def run(self):
        """All at once, without giving the window a turn (tests, scripts). Returns the page."""
        try:
            while self.page is None:
                self._one()
        finally:
            self._close()
        return self.page

    def stop(self):
        if self._timer.isActive():
            self._timer.stop()
            self._close()
            self.stopped.emit()

    def _close(self):
        if self._job is not None:
            self._job.join()
            self._job = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _one(self):
        """Make the renderer, or the next picture, or the page."""
        if self._renderer is None:
            self._renderer = sun_study.StudyRenderer(self._objects, self._ground, self._camera, self._size,
                                                     self.study.north)
            self._objects = None
        elif len(self.pictures) < len(self.shots):
            self.pictures.append(self._renderer.prepare(self.shots[len(self.pictures)]["sun"])())
        else:
            self.page = sun_study.lay_out(self.study, self.shots, self.pictures,
                                          self._renderer.north_on_picture(self.study.north))

    def _step(self):
        try:
            if self._job is not None:
                if self._job.is_alive():
                    return
                self._job = None
                if "error" in self._out:
                    raise self._out.pop("error")
                self.pictures.append(self._out.pop("picture"))
                self.progress.emit(len(self.pictures))
                return
            if self._renderer is None or len(self.pictures) >= len(self.shots):
                self._one()
                if self.page is None:
                    return
                self._timer.stop()
                self._close()
                self.finished.emit(self.page)
                return
            work = self._renderer.prepare(self.shots[len(self.pictures)]["sun"])

            def run():
                try:
                    self._out["picture"] = work()
                except Exception as e:  # noqa: BLE001 - told on the window's thread
                    self._out["error"] = e

            self._job = threading.Thread(target=run, daemon=True)
            self._job.start()
        except Exception as e:  # noqa: BLE001 - graphics and memory troubles included: said plainly, the window goes on
            self._timer.stop()
            self._close()
            self.failed.emit(str(e) or type(e).__name__)


class SunStudyPart:
    """Part of MoreLooks (ui/more_looks.py)."""

    _ml_study = None  # the StudyMaker at work

    def _ml_place(self) -> dict:
        """The design's place: lat, lon (None when not set), north and where that comes from."""
        prj = self.project
        out = {"lat": float(self.sun_lat.value()), "lon": None, "north": 0.0, "from": ""}
        if prj.location is not None and prj.location.is_set:
            try:
                b = np.asarray(self._content_bounds(), float)
                mid = [(b[0] + b[1]) / 2, (b[2] + b[3]) / 2] if b.size == 6 and np.all(np.isfinite(b)) else [0.0, 0.0]
                frame = prj.geo_frame()
                lon, lat, _z = frame.lonlat([[*mid, 0.0]])[0]
                if np.isfinite(lon) and np.isfinite(lat):
                    out.update(lat=float(lat), lon=float(lon), north=frame.north_azimuth(mid),
                               **{"from": "the design's place on Earth"})
            except Exception:  # noqa: BLE001 - a place that cannot be worked out: the box asks for it
                pass
        return out

    def _ml_study_objects(self) -> list:
        """What throws and catches the shadows: the design as the view shows it, hidden things left out."""
        return list(self.project.model_objects(hidden=set(self.hidden_ids), hidden_models=set(self.hidden_models),
                                               hidden_roofs=set(self.hidden_roof_ids)))

    def _ml_study_ground(self, objects) -> float:
        z = float(self.project.base_ground_z())
        if not np.isfinite(z):
            z = 0.0
        if not objects:
            return z
        lo = np.min([np.min(o.vertices, axis=0) for o in objects if len(o.vertices)], axis=0)
        hi = np.max([np.max(o.vertices, axis=0) for o in objects if len(o.vertices)], axis=0)
        for o in objects:  # a terrain under the design: the flat ground goes below it
            a, b = np.min(o.vertices, axis=0), np.max(o.vertices, axis=0)
            wide = b[:2] - a[:2]
            if np.all(wide >= 0.8 * (hi - lo)[:2]) and b[2] - a[2] < 0.3 * float(min(wide)) and a[2] < z:
                z = float(a[2])
        return z

    def sun_study(self, text=""):
        """Ask what to study, make it, and show the page."""
        if self._ml_study is not None:
            return self._ml_say("A sun study is being made already.")
        if not self._ml_study_objects():
            self._ml_say("There is nothing to cast a shadow yet: draw a building or place a model first.")
            return None
        box = StudyBox(self, self._ml_place())
        if box.exec() == QtWidgets.QDialog.Accepted:
            self.make_sun_study(*box.wanted())
        box.deleteLater()
        return None

    def make_sun_study(self, study, above=False, size=(720, 480), done=None):
        """Make *study* (sun_study.Study); *above*: from above with north up, else as the view looks now. *done*(page)
        gets the page; without it a box shows it. In ``synchronous`` mode the page is returned."""
        objects = self._ml_study_objects()
        if not objects:
            raise sun_study.StudyError("There is nothing to cast a shadow yet: draw a building or place a model first.")
        camera = None
        if not above:
            cam = self.main_view.renderer.GetActiveCamera()
            camera = sun_study.StudyCamera(cam.GetPosition(), cam.GetFocalPoint(), cam.GetViewUp(), cam.GetViewAngle(),
                                           bool(cam.GetParallelProjection()), cam.GetParallelScale())
        maker = StudyMaker(study, objects, self._ml_study_ground(objects), camera, size, self)
        if self.synchronous:
            page = maker.run()
            maker.deleteLater()
            if done is not None:
                done(page)
            return page
        wait = QtWidgets.QProgressDialog("Making the sun study…", "Cancel", 0, len(maker.shots) + 1, self)
        wait.setWindowTitle("Sun study")
        wait.setWindowModality(Qt.WindowModal)
        wait.setAutoClose(False)
        wait.setAutoReset(False)
        wait.setMinimumDuration(0)
        wait.setValue(0)
        self._ml_study = maker

        def over():
            self._ml_study = None
            wait.canceled.disconnect()
            wait.close()
            wait.deleteLater()
            maker.deleteLater()

        def finished(page):
            over()
            (done or self._ml_show_study)(page)

        def failed(why):
            over()
            self.error(f"The sun study could not be made: {why}")

        def stopped():
            over()
            self._ml_say("The sun study was cancelled")

        maker.progress.connect(lambda n: (wait.setValue(n), wait.setLabelText(
            f"Picture {min(n + 1, len(maker.shots))} of {len(maker.shots)}")))
        maker.finished.connect(finished)
        maker.failed.connect(failed)
        maker.stopped.connect(stopped)
        wait.canceled.connect(maker.stop)
        maker.start()
        return None

    def _ml_show_study(self, page):
        box = PageBox(self, page)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.show()
        self._ml_page_box = box


class StudyBox(QtWidgets.QDialog):
    """What to study: the days, the hours, the place and the view."""

    def __init__(self, win, place):
        super().__init__(win)
        self.setWindowTitle("Sun study")
        self.win, self.place = win, place
        today = win.sun_date.date()
        form = QtWidgets.QFormLayout(self)
        days = QtWidgets.QVBoxLayout()
        self.seasons = {}
        for s in sun_study.SEASONS:
            b = self.seasons[s] = QtWidgets.QCheckBox(s)
            b.setChecked(s in ("June solstice", "December solstice"))
            b.toggled.connect(self._check)
            days.addWidget(b)
        row = QtWidgets.QHBoxLayout()
        self.own = QtWidgets.QCheckBox("This day")
        self.date = QtWidgets.QDateEdit(today, calendarPopup=True, displayFormat="d MMMM yyyy")
        self.date.dateChanged.connect(lambda *_: (self.own.setChecked(True), self._check()))
        self.own.toggled.connect(self._check)
        row.addWidget(self.own)
        row.addWidget(self.date, 1)
        days.addLayout(row)
        form.addRow("Days", days)
        self.year = QtWidgets.QSpinBox(minimum=1950, maximum=2100, value=QtCore.QDate.currentDate().year())
        form.addRow("Year of the solstices", self.year)
        hours = QtWidgets.QHBoxLayout()
        self.first = QtWidgets.QTimeEdit(QtCore.QTime(8, 0), displayFormat="HH:mm")
        self.last = QtWidgets.QTimeEdit(QtCore.QTime(18, 0), displayFormat="HH:mm")
        self.step = QtWidgets.QComboBox()
        for v, t in STEPS:
            self.step.addItem(t, v)
        self.step.setCurrentIndex(2)
        for w in (self.first, QtWidgets.QLabel("to"), self.last, self.step):
            hours.addWidget(w)
        for sig in (self.first.timeChanged, self.last.timeChanged, self.step.currentIndexChanged):
            sig.connect(self._check)
        form.addRow("Clock times", hours)
        where = QtWidgets.QHBoxLayout()
        known = place["lon"] is not None
        self.lat = QtWidgets.QDoubleSpinBox(minimum=-90, maximum=90, decimals=4, value=place["lat"], suffix="° N")
        self.lon = QtWidgets.QDoubleSpinBox(minimum=-180, maximum=180, decimals=4, suffix="° E")
        day = _dt.date(today.year(), today.month(), today.day())
        here = _pc_zone(day)
        # no longitude known: the middle of this computer's time zone, to be corrected by hand
        self.lon.setValue(place["lon"] if known else (here or 0.0) * 15.0)
        self.zone = QtWidgets.QDoubleSpinBox(minimum=-12, maximum=14, decimals=2, singleStep=0.5, prefix="UTC ")
        self.zone.setValue(sun_study.guess_zone(self.lat.value(), self.lon.value(), day, here))
        where.addWidget(self.lat)
        where.addWidget(self.lon)
        form.addRow("Place", where)
        form.addRow("Time zone", self.zone)
        self.zone.setToolTip("The clock's hours ahead of UTC (Malaysia: 8). In summer time add the extra hour.")
        tip = ("From " + place["from"] + (f"; the drawing is turned {place['north']:.1f}° from north"
                                          if abs(place["north"]) > 0.05 else "") + "."
               if known else "The design has no place on Earth yet (Map > Location on Earth…), so check these numbers. "
                             "Up in the drawing is taken as north.")
        note = QtWidgets.QLabel(tip)
        note.setWordWrap(True)
        form.addRow(note)
        self.view = QtWidgets.QComboBox()
        self.view.addItem("As the 3D view looks now", False)
        self.view.addItem("From above, north up", True)
        form.addRow("Pictures", self.view)
        self.big = QtWidgets.QComboBox()
        for t, s in SIZES:
            self.big.addItem(t, s)
        self.big.setCurrentIndex(1)
        form.addRow("Size", self.big)
        self.title = QtWidgets.QLineEdit(str(win.project.display_title or ""), maxLength=80)
        form.addRow("Title", self.title)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        form.addRow(self.note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.make = buttons.addButton("Make the pictures", QtWidgets.QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self._check()

    def study(self) -> sun_study.Study:
        days = [(sun_study.season_day(self.year.value(), s), s) for s, b in self.seasons.items() if b.isChecked()]
        if self.own.isChecked():
            d = self.date.date()
            days.append((_dt.date(d.year(), d.month(), d.day()), ""))
        clock = [t.hour() + t.minute() / 60.0 for t in (self.first.time(), self.last.time())]
        hours = sun_study.hours_between(*clock, self.step.currentData())
        return sun_study.Study(self.lat.value(), self.lon.value(), self.zone.value(), self.place["north"], days, hours,
                               self.title.text().strip()).check()

    def _check(self, *_):
        if not hasattr(self, "make"):
            return
        try:
            s = self.study()
        except sun_study.StudyError as e:
            self.note.setText(str(e))
            self.make.setEnabled(False)
            return
        n = len(s.days) * len(s.hours)
        self.note.setText(f"{n} picture{'s' if n != 1 else ''}")
        self.make.setEnabled(True)

    def wanted(self):
        return self.study(), self.view.currentData(), tuple(self.big.currentData())


class PageBox(QtWidgets.QDialog):
    """The finished page, with Save."""

    def __init__(self, win, page):
        super().__init__(win)
        self.page = page
        self.setWindowTitle("Sun study")
        self.resize(1000, 680)
        lay = QtWidgets.QVBoxLayout(self)
        data = np.ascontiguousarray(np.asarray(page.convert("RGB")))
        h, w = data.shape[:2]
        image = QtGui.QImage(data.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        self._pix = QtGui.QPixmap.fromImage(image)
        self.label = QtWidgets.QLabel(alignment=Qt.AlignCenter)
        self.label.setMinimumSize(200, 150)
        self.label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        lay.addWidget(self.label, 1)
        self.note = QtWidgets.QLabel()
        lay.addWidget(self.note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        save = buttons.addButton("Save as PNG or PDF…", QtWidgets.QDialogButtonBox.ActionRole)
        save.clicked.connect(lambda *_: self.save())
        buttons.rejected.connect(self.close)
        lay.addWidget(buttons)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.label.setPixmap(self._pix.scaled(self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def save(self, path=None):
        if path is None:
            folder = store.settings().value("sunstudy/folder", "", type=str)
            path, kind = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save the sun study", str(Path(folder) / "Sun study.pdf"), "PDF (*.pdf);;Picture (*.png)")
            if not path:
                return None
            if Path(path).suffix.lower() not in (".pdf", ".png"):
                path += ".png" if "png" in kind else ".pdf"
        try:
            path = sun_study.save_page(self.page, path)
        except sun_study.StudyError as e:
            self.note.setText(str(e))
            return None
        store.settings().setValue("sunstudy/folder", str(path.parent))
        self.note.setText(f"Saved: {path}")
        return path
