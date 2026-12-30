"""Command scripts in the main window (Tools > Command scripts): record what is done as lines of text, and play such lines
back. The lines themselves are command_scripts.py's.

* :class:`Recorder` writes down typed commands with their values (a click in the view becomes the point's coordinates),
  shapes drawn with Rectangle, Polygon and Circle, menu commands, and what was selected before each. What cannot be
  written so (a drag with the mouse, a panel, a box) leaves a remark in the script.
* :class:`Player` carries the lines out with the app's own commands, and stops at the first one that does not work. The
  design's changes are one undo step. Nothing in a script is ever run as code; lines that touch files or the internet
  are refused unless allowed, and a box that opens is closed and counts as an error.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import cad, command_scripts as cs, own_keys
from . import store

# commands that take the rest of the typed line themselves (ui/cadtools.py's run_command)
WHOLE = {"copytex", "sampletex", "pastetex", "dormer", "cupola", "multitier", "roofwing", "manualroof", "roofextrude",
         "roofsplit", "outliner", "fog", "twopoint", "2pp", "hide", "unhide", "unhideall", "tagfolder", "sketchup",
         "sketchupmode", "postex", "texpos", "freehand", "arc", "arccenter", "pie", "maptex", "tiffstudio",
         "photoshop", "importimg", "placeimg"}
DRAWN = {"rect": "rectangle", "poly": "polygon", "circle": "circle", "ngon": "ngon"}
NO_PICK = {"rectangle", "polygon", "circle", "ngon", "box", "undo", "redo", "distance", "area", "grid", "ortho",
           "layer", "style", "line", "text"}  # the selection does not matter to these


def _things(win) -> dict:
    """{("building" | "model", id)} of the design now, in order."""
    return dict.fromkeys([("building", b.id) for b in sorted(win.project.buildings, key=lambda b: b.id)]
                         + [("model", m.id) for m in sorted(win.project.models, key=lambda m: m.id)])


def _picked(win) -> tuple:
    return tuple(sorted(win._selected_building_ids())), tuple(sorted(win.selected_models))


def _menu_actions(win) -> dict:
    """{menu path as command_scripts.menu_key writes it: (action, [its texts])}; the first of two alike."""
    out: dict = {}

    def walk(menu, path):
        for act in menu.actions():
            if act.isSeparator():
                continue
            here = [*path, act.text()]
            if act.menu() is not None:
                walk(act.menu(), here)
            elif own_keys.plain_name(act.text()):
                out.setdefault(own_keys.command_id(here), (act, here))

    walk(win.main_menu, [])
    return out


def _opens_box(act) -> bool:
    text = act.text()
    return "…" in text or "..." in text


# ====================================================================== recording
class Recorder(QtCore.QObject):
    def __init__(self, win):
        super().__init__(win)
        self.win, self.lines, self.made = win, [], []
        self._hooks, self._inside, self._pending, self._moded = {}, False, None, False
        self._fresh = False  # a line was written in this turn of the event loop: the menu entry behind it stays out
        self._round = self._height = None
        self._acts = []
        self._known = _things(win)
        self._settle()
        for name, mine in (("run_command", self._command), ("_cmd_step", self._step), ("cancel_command", self._cancel),
                           ("_create_building", self._shape), ("_circle_radius", self._circle),
                           ("set_mode", self._mode)):
            self._hook(name, mine)
        tools = {id(a) for a in win.tool_actions.values()}
        for key, (act, path) in _menu_actions(win).items():
            if id(act) in tools or any(key == n or key.startswith(n + " >") for n in cs.NEVER_MENUS):
                continue
            slot = (lambda _=False, a=act, k=key, p=path: self._menu(a, k, p))
            act.triggered.connect(slot)
            self._acts.append((act, slot))
        QtWidgets.QApplication.instance().installEventFilter(self)

    def _hook(self, name, mine):
        usual = getattr(self.win, name)
        self._hooks[name] = self.win.__dict__.get(name)
        setattr(self.win, name, lambda *a, **k: mine(usual, *a, **k))

    def stop(self) -> list[str]:
        """End the recording and give its lines."""
        if self._pending is not None:
            self.win.cancel_command(quiet=True)
        self._catch_up()
        QtWidgets.QApplication.instance().removeEventFilter(self)
        for act, slot in self._acts:
            try:
                act.triggered.disconnect(slot)
            except (RuntimeError, TypeError):
                pass  # the entry is gone
        for name, old in self._hooks.items():
            if old is None:
                self.win.__dict__.pop(name, None)
            else:
                setattr(self.win, name, old)
        self._acts, self._hooks = [], {}
        return self.lines

    # ---- what the design was like
    def eventFilter(self, _obj, e):
        if e.type() in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.KeyPress, QtCore.QEvent.ShortcutOverride):
            self.look()
        return False

    def look(self):
        """Note the selection and the design before something is done (a menu command tells only afterwards)."""
        self._before = (_picked(self.win), self.win.project._rev)

    def _settle(self):
        """The script has caught up with the design as it is now."""
        new = [t for t in _things(self.win) if t not in self._known]
        self.made += new
        self._known.update(dict.fromkeys(new))
        self._sel, self._rev = _picked(self.win), self.win.project._rev
        self._heights = {b.id: (b.height, b.base_z, b.polygon.wkb, id(b.solid), id(b.roof))
                         for b in self.win.project.buildings}
        self.look()

    def _wrote(self):
        self._fresh = True
        QtCore.QTimer.singleShot(0, self, self._stale)

    def _stale(self):
        self._fresh = False

    def _catch_up(self):
        """A change since the last line that no command made: a pulled roof becomes HEIGHT, the rest a remark."""
        win = self.win
        if win.project._rev == self._rev:
            return
        now = {b.id: (b.height, b.base_z, b.polygon.wkb, id(b.solid), id(b.roof)) for b in win.project.buildings}
        other = [b for b in now if now[b] != self._heights.get(b)]
        if (now.keys() == self._heights.keys() and len(other) == 1 and _things(win).keys() == self._known.keys()
                and now[other[0]][1:] == self._heights[other[0]][1:]):
            self._pick((tuple(other), ()))
            self.lines.append(cs.command_line("height", [cs.number_text(now[other[0]][0])]))
        else:
            self.lines.append("# here something was changed with the mouse or a panel; a script cannot repeat that")
            self._known.update(_things(win))  # not made by a line: not counted as "new"
        sel = self._sel
        self._settle()
        self._sel = sel if _picked(win) != sel else self._sel

    def _pick(self, sel):
        if sel != self._sel:
            self.lines.append(cs.pick_line(*sel, self.made))
            self._sel = sel

    # ---- typed commands
    def _command(self, usual, text):
        if self._inside:
            return usual(text)
        win, text = self.win, str(text).strip()
        if self._pending is not None:
            win.cancel_command(quiet=True)
        self._catch_up()
        head, _sp, rest = text.partition(" ")
        spec = cad.resolve_command(text)
        if spec is not None:
            head, rest = spec.name, ""
        elif cad.resolve_command(head) is not None:
            head = cad.resolve_command(head).name
        cur = {"name": head.lower(), "values": [rest.strip()] if rest.strip() else [], "sel": _picked(win),
               "rev": win.project._rev, "last": None}
        self._inside, self._moded = True, False
        try:
            done = usual(text)
        finally:
            self._inside = False
        if not done:
            return done
        if win._cmd is not None:
            self._pending = cur
        else:
            self._finish(cur, tool=self._moded and win.project._rev == cur["rev"])
        return done

    def _step(self, usual, value, first=False):
        cur, ask = self._pending, self.win._ask
        if cur is not None and not first and ask is not None:
            cur["values"].append(self._said(cur, ask, value))
            if ask.kind == "select":
                cur["sel"] = _picked(self.win)
        out = usual(value, first)
        if cur is not None and self.win._cmd is None:
            self._pending = None
            self._finish(cur)
        return out

    def _said(self, cur, ask, value) -> str:
        if value is None:
            return cs.ENTER
        if ask.kind in ("point", "points"):
            p = tuple(float(c) for c in value)
            text = cs.point_text(p, cur["last"], self.win.project.ground_z())
            cur["last"] = p if len(p) > 2 else (*p, self.win.project.ground_z())
            return text
        return value if isinstance(value, str) else cs.number_text(value)

    def _cancel(self, usual, *args, **kwargs):
        cur, self._pending = self._pending, None
        out = usual(*args, **kwargs)
        if cur is not None and self.win.project._rev != cur["rev"]:  # Esc after two copies: they stay
            cur["values"].append(cs.ENTER)
            self._finish(cur)
        return out

    def _finish(self, cur, tool=False):
        name, values = cur["name"], cur["values"]
        if name in cs.NEVER or tool:
            return
        if name not in NO_PICK and values[:1] != [cs.ENTER]:
            self._pick(cur["sel"])
        elif name not in NO_PICK:  # what was clicked when the command asked is selected beforehand
            self._pick(cur["sel"])
            values = values[1:]
        while values and values[-1] == cs.ENTER and name != "area":
            values = values[:-1]  # an Enter at the end comes by itself
        self.lines.append(cs.command_line(name, values) if name not in WHOLE else " ".join([name, *values]))
        self._settle()
        self._wrote()

    def _mode(self, usual, *args, **kwargs):
        self._moded = True
        return usual(*args, **kwargs)

    # ---- shapes drawn on the ground
    def _circle(self, usual, radius, *args, **kwargs):
        win = self.win
        self._round = ((tuple(float(c) for c in win._circle_center[:2]), float(radius))
                       if win.click_mode == "circle" and win._circle_center is not None else None)
        try:
            return usual(radius, *args, **kwargs)
        finally:
            self._round = None

    def _shape(self, usual, poly, *args, **kwargs):
        if self._inside or self._pending is not None:
            return usual(poly, *args, **kwargs)
        self._catch_up()
        tall = self.win.new_h.value()
        made = usual(poly, *args, **kwargs)
        if made is False:
            return made
        if tall != self._height:
            self.lines.append(f"set: new height = {cs.number_text(tall)}")
            self._height = tall
        if self._round is not None:
            (x, y), r = self._round
            self.lines.append(cs.command_line("circle", [cs.point_text((x, y)), cs.number_text(r)]))
        else:
            self.lines.append(cs.shape_line(poly.exterior.coords))
            if len(poly.interiors):
                self.lines.append("# the shape above had holes; a script draws it without them")
        self._settle()
        self._wrote()
        return made

    # ---- menu commands
    def _menu(self, act, key, path):
        win = self.win
        if self._fresh or self._inside:
            return  # the command behind this entry has its line already
        before, after_rev = self._before, win.project._rev
        if before[1] != self._rev:  # changed with the mouse first, then this
            self.lines.append("# here something was changed with the mouse or a panel; a script cannot repeat that")
            self._known.update(_things(win))
        if key in ("edit > undo", "edit > redo"):
            self.lines.append(key[7:])
        elif _opens_box(act):
            self.lines.append("# " + cs.menu_line(path) + "  (opens a box, which a script cannot fill in)")
            self._known.update(_things(win))
        else:
            if after_rev != before[1] or _picked(win) != before[0]:
                self._pick(before[0])
            self.lines.append(cs.menu_line(path, act.isChecked() if act.isCheckable() else None))
        self._settle()


# ====================================================================== playing
class _Stop(Exception):
    """Cancel was pressed."""


class Player(QtCore.QObject):
    """Plays lines of a script on *win*. *allow*: lines that touch files or the internet may run (their boxes open for
    the user to fill in). *turn*(lines done) is called before each line; False stops there. *own*: boxes of the
    player's caller, which may stay open."""

    def __init__(self, win, lines, allow=False, turn=None, own=()):
        super().__init__(win)
        self.win, self.script, self.allow, self._turn, self._own = win, list(lines), allow, turn, tuple(own)
        self.said: list[tuple[int, str]] = []  # (line, what the command line answered)
        self.made: list = []
        self.done = 0
        self.stopped = False
        self._line = None
        self._box = ""
        self._errors: list[str] = []

    # ---- all of it
    def run(self) -> int:
        """Carry out every line; returns how many were. Raises ScriptError at the first that does not work (the ones
        before it stay done)."""
        win, prj = self.win, self.win.project
        for line in self.script:
            self._check(line)
        if win.is_presenting:
            raise cs.ScriptError("Leave Present first, then play the script.")
        win.cancel_command(quiet=True)
        win._cancel_drawing()
        mode = win.click_mode
        rev0, before, redo = prj._rev, list(prj._undo), list(prj._redo)
        prj.checkpoint()
        start, rev1 = prj._undo[-1], prj._rev
        prj._undo[:] = []
        self._known = _things(win)
        sync, win.synchronous = win.synchronous, True
        old_error, win.error = win.__dict__.get("error"), self._error
        hook, sys.excepthook = sys.excepthook, lambda _t, e, _tb: self._errors.append(str(e).split("\n")[0])
        win.cmd_bar.logged.connect(self._heard)
        app = QtWidgets.QApplication.instance()
        app.installEventFilter(self)
        try:
            for line in self.script:
                if self._turn is not None and self._turn(self.done) is False:
                    self.stopped = True
                    break
                self._line, rev = line, prj._rev
                try:
                    self._play(line)
                except cs.ScriptError:
                    self._take_back(prj, rev)
                    raise
                new = [t for t in _things(win) if t not in self._known]
                self.made += new
                self._known.update(dict.fromkeys(new))
                self.done += 1
        finally:
            app.removeEventFilter(self)
            win.cmd_bar.logged.disconnect(self._heard)
            sys.excepthook = hook
            if old_error is None:
                win.__dict__.pop("error", None)
            else:
                win.error = old_error
            win.cancel_command(quiet=True)
            win._cancel_drawing()
            win._circle_center = None
            if win.click_mode != mode:
                win.set_mode(mode)
            win.synchronous = sync
            if win.project is prj:
                if prj._rev == rev1:  # nothing changed: no undo step
                    prj._undo[:], prj._redo[:], prj._rev = before, redo, rev0
                else:  # one step for the whole script
                    from ..project import UNDO_LIMIT

                    prj._undo[:] = [*before, start][-UNDO_LIMIT:]
                    prj._redo.clear()
            win._update_edit_actions()
        return self.done

    def _take_back(self, prj, rev):
        """Undo what the line that failed did before it failed."""
        if self.win.project is not prj or prj._rev == rev:
            return
        self.win.cancel_command(quiet=True)
        while prj._rev != rev and prj.undo():
            pass
        self.win._after_model_change(select=[])

    def _check(self, line):
        if line.kind == "command" and line.name not in self._own_commands() and cad.resolve_command(line.name) is None:
            if line.name in WHOLE:
                pass
            elif self._plugin(line.name):
                line.outside = True
            else:
                raise cs.ScriptError(f"There is no command “{line.name}”. Type HELP on the command line for the list.",
                                     line.number)
        name = self._full(line.name) if line.kind == "command" else line.name
        if name in cs.NEVER:
            raise cs.ScriptError(f"{name.upper()} cannot be used in a script.", line.number)
        if line.kind == "command" and name in cs.OUTSIDE:
            line.outside = True
        if line.outside and not self.allow:
            raise cs.ScriptError(f"“{line.text}” opens, saves or fetches something, which a script may only do when you "
                                 "tick the box for it.", line.number)

    def _own_commands(self) -> dict:
        return getattr(self.win, "_ml_commands", {})

    def _full(self, name) -> str:
        spec = cad.resolve_command(name)
        name = spec.name if spec is not None else name
        return getattr(self.win, "_ml_aliases", {}).get(name, name)

    def _plugin(self, name) -> bool:
        has = getattr(self.win, "_em_has_plugin_command", None)
        return bool(has is not None and has(name))

    def _error(self, msg, details=""):
        self._errors.append(str(msg))
        raise RuntimeError(str(msg))

    def _heard(self, text):
        if self._line is not None:
            self.said.append((self._line.number, text))

    def eventFilter(self, obj, e):
        if (e.type() == QtCore.QEvent.Show and isinstance(obj, QtWidgets.QDialog) and obj.isModal()
                and not any(obj is o for o in self._own)
                and not (self.allow and self._line is not None and self._line.outside)):
            self._box = obj.windowTitle() or "a box"
            QtCore.QTimer.singleShot(0, obj, obj.reject)
        return False

    # ---- one line
    def _fail(self, text):
        raise cs.ScriptError(text, self._line.number)

    def _last_said(self) -> str:
        n = self._line.number
        return next((t for k, t in reversed(self.said) if k == n and not t.startswith("Command:")), "")

    def _play(self, line):
        self._box, self._errors = "", []
        try:
            getattr(self, f"_do_{line.kind}")(line)
        except cs.ScriptError:
            raise
        except Exception as e:  # noqa: BLE001 - whatever a command trips over ends the script with its line
            if not self._box:
                self._fail(str(e).split("\n")[0] or type(e).__name__)
        if self._box:
            self._fail(f"It opens a box (“{self._box}”), which a script cannot fill in.")
        if self._errors:
            self._fail(self._errors[0])

    def _do_set(self, line):
        if line.name != "new height":
            self._fail(f"There is no setting “{line.name}”. A script can set: new height.")
        box, h = self.win.new_h, cad.parse_length(line.values[0])
        if not box.minimum() <= h <= box.maximum():
            self._fail(f"The new height goes from {box.minimum():g} to {box.maximum():g} m.")
        box.setValue(h)

    def _do_pick(self, line):
        win, now, want = self.win, _things(self.win), {"building": set(), "model": set()}
        if line.everything:
            return win._select_everything()
        for kind, n, new in line.picks:
            if new:
                mine = [i for k, i in self.made if k == kind]
                if not 1 <= n <= len(mine):
                    self._fail(f"This script has made {len(mine)} {kind}s so far, so there is no new {kind} {n}.")
                n = mine[n - 1]
            if (kind, n) not in now:
                self._fail(f"There is no {kind} {n} in this design.")
            want[kind].add(n)
        win._set_selection(want["building"], want["model"])
        return None

    def _do_menu(self, line):
        act, _path = _menu_actions(self.win).get(line.name, (None, None))
        if act is None:
            self._fail("There is no such menu command.")
        if not act.isEnabled():
            self._fail("That menu command is greyed out: it cannot be used now.")
        if _opens_box(act) and not line.outside:
            self._fail("That menu command opens a box, which a script cannot fill in.")
        if line.state is not None:
            if not act.isCheckable():
                self._fail("That menu command is not something to turn on or off.")
            if act.isChecked() == line.state:
                return
        act.trigger()
        if line.state is not None and act.isChecked() != line.state:
            self._fail(f"It did not turn {'on' if line.state else 'off'}.")

    def _do_command(self, line):
        win, name, values = self.win, self._full(line.name), [self._value(v) for v in line.values]
        rev = win.project._rev
        own = self._own_commands().get(name)
        if own is not None:
            return own(" ".join(line.values))
        if cad.resolve_command(line.name) is None or cad.takes_text(name):  # takes the rest of the line itself
            if not win.run_command(" ".join([line.name, *line.values])):
                self._fail(self._last_said() or "That command does not work now.")
        else:
            drawn = win.click_mode if win.click_mode in DRAWN else None
            if drawn:
                win._cancel_drawing()
                win._circle_center = None
            if not win.run_command(line.name):
                self._fail(self._last_said() or "That command does not work now.")
            if DRAWN.get(win.click_mode) == name:
                if values:
                    self._draw(name, values)
            else:
                self._answer(values)
        if name in cs.MUST_CHANGE and win.project._rev == rev:
            self._fail(self._last_said() or "Nothing was changed. Is the right thing selected?")
        return None

    @staticmethod
    def _value(text):
        return "" if text.lower() == cs.ENTER else text

    def _answer(self, values):
        """Give the running command its values; what it asks beyond them gets an Enter, when an Enter will do."""
        win, left = self.win, list(values)
        ended = "The command was over before"
        for _ in range(cs.MAX_LINES):
            ask = win._ask
            if win._cmd is None:
                if any(left):
                    self._fail(f"{ended} “{left[0] or cs.ENTER}” could be used. " + self._last_said())
                return
            if not left and not (ask.default is not None or ask.optional or ask.kind in ("select", "points")):
                self._fail(f"It also asks for: {ask.full_prompt()}. Add that value to the line.")
            if ask.kind == "select" and not win._has_selection() and not (left and left[0].lower() in ("all", "a")):
                self._fail("Nothing is selected for it. Put a line like “pick new building 1” before it.")
            # what was selected beforehand answers this, so a value for something else is kept
            text = left.pop(0) if left and (ask.kind != "select" or left[0].lower() in ("", "all", "a")) else ""
            value = win._parse_answer(ask, text)  # a CadInputError says what is wrong with it
            if ask.kind in ("point", "points") and value is not None:
                win._last_pt = tuple(float(c) for c in value)
            win._cmd = _Watched(win._cmd, self._errors)
            win._cmd_step(value)
            if self._errors:
                return
        self._fail("The command never ended.")

    def _draw(self, name, values):
        """The corners or the radius for Rectangle, Polygon, Circle and Equal-sided Polygon."""
        win = self.win
        for i, text in enumerate(values):
            if not text:
                if name != "polygon" or i != len(values) - 1:
                    self._fail(f"{name.capitalize()} cannot use an Enter there.")
                break
            if win._draw_pts or win._circle_center is not None or i == 0:
                win._last_hint = ""  # what is said now is why, not the size the command line repeated before it
                if win._tool_typed(text) is False:
                    self._fail(win._last_hint or self._last_said() or "That value does not fit.")
            else:
                self._fail(f"The shape was finished before “{text}” could be used.")
        if name == "polygon" and win._draw_pts and not win.finish_polygon():
            self._fail("The corners make no shape: it needs at least three, and its sides must not cross.")
        if win._draw_pts or win._circle_center is not None:
            win._cancel_drawing()
            win._circle_center = None
            self._fail("The shape is not finished: " + ("add the opposite corner." if name == "rectangle" else
                                                        "add the radius."))


class _Watched:
    """A running command (a generator) that tells what it stopped over: the app only writes that on its command line."""

    def __init__(self, gen, errors):
        self._gen, self._errors = (gen._gen if isinstance(gen, _Watched) else gen), errors

    def send(self, value):
        try:
            return self._gen.send(value)
        except StopIteration:
            raise
        except Exception as e:
            self._errors.append(str(e).split("\n")[0])
            raise

    def __next__(self):
        return self.send(None)

    def close(self):
        self._gen.close()


# ====================================================================== the window's part
class ScriptsPart:
    """Part of MoreLooks (ui/more_looks.py)."""

    _ml_recorder = None
    _ml_script_box = None

    def _ml_scripts_menu(self, menu):
        self._ml_record_act = QtGui.QAction("Record what I do", self, checkable=True,
                                            toolTip="Writes your commands down until you turn this off")
        self._ml_record_act.triggered.connect(lambda on: self.record_script(on))
        menu.addAction(self._ml_record_act)
        act = QtGui.QAction("Write or play a script…", self, toolTip="Open, change, save and play a command script")
        act.triggered.connect(lambda *_: self.open_scripts())
        menu.addAction(act)

    def record_script(self, on=True):
        """Start or stop recording. Stopping gives the script's text and shows it in the script box."""
        self._ml_record_act.setChecked(bool(on))
        if on:
            if self._ml_recorder is None:
                self._ml_recorder = Recorder(self)
                self._ml_say("Recording your commands. Turn off Tools > Command scripts > Record what I do to stop")
            return None
        if self._ml_recorder is None:
            return None
        recorder, self._ml_recorder = self._ml_recorder, None
        lines = recorder.stop()
        recorder.deleteLater()
        text = cs.script_text(lines)
        self._ml_say(f"Recorded {sum(not t.startswith('#') for t in lines)} commands")
        if not self.synchronous:
            self.open_scripts(text)
        return text

    def open_scripts(self, text=None):
        """The box to write, open, save and play scripts."""
        box = self._ml_script_box
        if box is None:
            box = self._ml_script_box = ScriptBox(self)
        if text is not None:
            box.put(text)
        box.show()
        box.raise_()
        return box

    def play_script(self, text, allow=False, turn=None, own=()) -> Player:
        """Play a script's text. Raises ScriptError (with the line's number) when a line does not work."""
        if self._ml_recorder is not None:
            raise cs.ScriptError("Stop recording first (Tools > Command scripts > Record what I do).")
        player = Player(self, cs.parse_script(text), allow, turn, own)
        try:
            player.run()
        finally:
            player.deleteLater()
        return player

    def _ml_cmd_script(self, text=""):
        box = self.open_scripts()
        if str(text).strip():
            box.open_file(str(text).strip().strip('"'))

    def _ml_cmd_recordscript(self, text=""):
        word = str(text).strip().lower()
        self.record_script(word == "on" if word in ("on", "off") else self._ml_recorder is None)


class ScriptBox(QtWidgets.QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Command scripts")
        self.resize(620, 560)
        lay = QtWidgets.QVBoxLayout(self)
        head = QtWidgets.QLabel("One command a line, as you type it on the command line, with ; between its values. "
                                "Lines that start with # are remarks.")
        head.setWordWrap(True)
        lay.addWidget(head)
        self.body = QtWidgets.QPlainTextEdit(lineWrapMode=QtWidgets.QPlainTextEdit.NoWrap)
        self.body.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.body.setPlaceholderText("set: new height = 6\nrectangle ; 0,0 ; @10,8\npick new building 1\n"
                                     "copy ; 0,0 ; @15,0")
        lay.addWidget(self.body, 1)
        self.allow = QtWidgets.QCheckBox("This script may open, save, import and export files and use the internet")
        self.allow.setToolTip("Tick this only for a script you trust")
        lay.addWidget(self.allow)
        self.note = QtWidgets.QLabel(" ")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        self.play_btn = buttons.addButton("Play", QtWidgets.QDialogButtonBox.ActionRole)
        for b, fn in ((buttons.addButton("Open…", QtWidgets.QDialogButtonBox.ActionRole), self.open_file),
                      (buttons.addButton("Save as…", QtWidgets.QDialogButtonBox.ActionRole), self.save_file),
                      (self.play_btn, self.play)):
            b.setAutoDefault(False)
            b.clicked.connect(lambda *_, f=fn: f())
        buttons.rejected.connect(self.close)
        lay.addWidget(buttons)

    def put(self, text):
        self.body.setPlainText(text)
        self.allow.setChecked(False)  # asked again for every script
        self.note.setText(" ")

    def _folder(self) -> str:
        return store.settings().value("scripts/folder", "", type=str)

    def open_file(self, path=None):
        if path is None:
            path, _f = QtWidgets.QFileDialog.getOpenFileName(self, "Open a script", self._folder(),
                                                             "Scripts (*.txt);;All files (*)")
        if not path:
            return
        try:
            text = cs.read_script_file(path)
        except cs.ScriptError as e:
            self.note.setText(str(e))
            return
        self.put(text)
        store.settings().setValue("scripts/folder", str(Path(path).parent))

    def save_file(self, path=None):
        if path is None:
            path, _f = QtWidgets.QFileDialog.getSaveFileName(self, "Save the script",
                                                             str(Path(self._folder()) / "My script.txt"),
                                                             "Scripts (*.txt)")
        if not path:
            return
        try:
            Path(path).write_text(self.body.toPlainText(), encoding="utf-8")
        except OSError as e:
            self.note.setText(f"Could not write the file: {e.strerror or e}.")
            return
        store.settings().setValue("scripts/folder", str(Path(path).parent))
        self.note.setText(f"Saved: {path}")

    def play(self):
        """Play the text in the box; a line that does not work is shown and selected."""
        text = self.body.toPlainText()
        try:
            count = len(cs.parse_script(text))
        except cs.ScriptError as e:
            return self._trouble(e, 0)
        if not count:
            self.note.setText("There is nothing to play yet.")
            return None
        wait = QtWidgets.QProgressDialog("Playing the script…", "Cancel", 0, count, self)
        wait.setWindowTitle("Command scripts")
        wait.setWindowModality(Qt.ApplicationModal)
        wait.setMinimumDuration(600)
        done = [0]

        def turn(n):
            done[0] = n
            wait.setValue(n)  # lets the window draw, and Cancel be pressed
            return not wait.wasCanceled()

        self.play_btn.setEnabled(False)
        try:
            player = self.win.play_script(text, self.allow.isChecked(), turn, (wait, self))
        except cs.ScriptError as e:
            return self._trouble(e, done[0])
        finally:
            self.play_btn.setEnabled(True)
            wait.reset()
            wait.deleteLater()
        self.note.setText(f"Cancelled after {player.done} of {count} commands. Ctrl+Z takes them back."
                          if player.stopped else f"Done: {player.done} commands. Ctrl+Z takes it all back.")
        return None

    def _trouble(self, e, done):
        self.note.setText(e.told() + (" What the lines before it did stays; Ctrl+Z takes it back." if done else ""))
        if e.line:
            block = self.body.document().findBlockByNumber(e.line - 1)
            cursor = QtGui.QTextCursor(block)
            cursor.movePosition(QtGui.QTextCursor.EndOfBlock, QtGui.QTextCursor.KeepAnchor)
            self.body.setTextCursor(cursor)
