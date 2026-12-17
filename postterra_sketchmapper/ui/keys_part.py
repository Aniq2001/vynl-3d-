"""Shortcut keys… (Edit menu): every menu command with its key, to be searched, changed, cleared and put back. The rules
(one key never on two commands, keys that stay the app's own, SketchUp's exported lists) are own_keys.py's.

The keys are plain QAction shortcuts as before, so a single letter still types itself in a text field: the field takes
the key first. Kept per user in the settings ("shortcuts/own": only what was changed) and put on at the start.
"""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import own_keys
from . import store

SETTING = "shortcuts/own"
OTHER = "Other keys"
# menus whose entries come and go, or run things a key should not
SKIP = ("view > looks > saved looks",)


def _keys_of(act) -> list[str]:
    out = []
    for seq in act.shortcuts():
        text = seq.toString(QtGui.QKeySequence.PortableText)
        try:
            text = own_keys.clean_keys(text)
        except own_keys.KeysError:
            pass
        if text and text not in out:
            out.append(text)
    return out


class KeysPart:
    """Part of MoreLooks (ui/more_looks.py)."""

    def _ml_keys_setup(self):
        self._ml_key_items: list = []  # (the action, its own_keys.Command), in the menus' order
        self._ml_apply_keys()
        # what other parts add to the menus while the window is still being made
        QtCore.QTimer.singleShot(0, self, self._ml_apply_keys)

    def _ml_collect_keys(self):
        """Note menu commands not seen yet, with the keys they come with."""
        known = {id(a) for a, _c in self._ml_key_items}
        taken = {c.id for _a, c in self._ml_key_items}

        def add(act, path):
            name = own_keys.plain_name(path[-1])
            if not name or id(act) in known:
                return
            cid = base = own_keys.command_id(path)
            n = 2
            while cid in taken:
                cid, n = f"{base} #{n}", n + 1
            known.add(id(act))
            taken.add(cid)
            where = " > ".join(own_keys.plain_name(p) for p in path[:-1])
            self._ml_key_items.append((act, own_keys.Command(cid, name, where, _keys_of(act))))

        def walk(menu, path):
            for act in menu.actions():
                if act.isSeparator():
                    continue
                sub = act.menu()
                here = [*path, act.text()]
                if sub is None:
                    add(act, here)
                elif own_keys.command_id(here) not in SKIP:
                    walk(sub, here)

        walk(self.main_menu, [])
        for act in self.actions():  # SNAP, GRID, ORTHO ...: keys without a menu entry
            keys = _keys_of(act)
            if keys and act.text().strip() and not any(own_keys.why_not(k) for k in keys):
                add(act, [OTHER, act.text()])

    def _ml_key_book(self, saved=None) -> own_keys.KeyBook:
        self._ml_collect_keys()
        if saved is None:
            saved = store.settings().value(SETTING, "", type=str)
        return own_keys.KeyBook([c for _a, c in self._ml_key_items], saved)

    def _ml_reserved_keys(self) -> set:
        """Keys that run something which is not in the list, so cannot be given away."""
        mine = {id(a) for a, _c in self._ml_key_items}
        out = {k for a in self.actions() if id(a) not in mine for k in _keys_of(a)}
        for s in self.findChildren(QtGui.QShortcut):
            if s.parent() is self:
                out.add(s.key().toString(QtGui.QKeySequence.PortableText))
        return out

    def _ml_apply_keys(self, book=None):
        """Put the user's keys on the menu commands. Returns the book used."""
        book = book or self._ml_key_book()
        for act, cmd in self._ml_key_items:
            want, has = book.keys(cmd.id), _keys_of(act)
            if want == has:
                continue
            act.setShortcuts([QtGui.QKeySequence(k) for k in want])
            tip = act.toolTip()
            old = next((k for k in has if f"({k})" in tip), None)  # "Push/Pull (P)": the tip tells the new key
            if old is not None:
                tip = tip.replace(f" ({old})", f" ({want[0]})" if want else "", 1)
                act.setToolTip(tip)
            elif want and own_keys.plain_name(act.text()) == own_keys.plain_name(tip.split(" · ")[0]):
                act.setToolTip(tip.replace(" · ", f" ({want[0]}) · ", 1) if " · " in tip else f"{tip} ({want[0]})")
            if want and act not in self.actions():
                self.addAction(act)  # the menu itself is never shown: the key must live on the window
        return book

    def _ml_keep_keys(self, book):
        s = store.settings()
        s.setValue(SETTING, book.text())
        s.sync()
        self._ml_apply_keys(book)

    def open_own_keys(self, *_):
        """The box with every command and its key."""
        box = KeysBox(self)
        if box.exec() == QtWidgets.QDialog.Accepted:
            self._ml_keep_keys(box.book)
            self._ml_say("Your shortcut keys are saved")
        box.deleteLater()


class KeysBox(QtWidgets.QDialog):
    """Works on a copy: OK keeps and uses it, Cancel forgets it."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.book = win._ml_key_book()
        self.reserved = win._ml_reserved_keys()
        self.setWindowTitle("Shortcut keys")
        self.resize(640, 600)
        lay = QtWidgets.QVBoxLayout(self)
        self.find = QtWidgets.QLineEdit(clearButtonEnabled=True)
        self.find.setPlaceholderText("Search a command, a menu or a key")
        self.find.textChanged.connect(self._filter)
        lay.addWidget(self.find)
        self.tree = QtWidgets.QTreeWidget(rootIsDecorated=False, alternatingRowColors=True, uniformRowHeights=True)
        self.tree.setHeaderLabels(["Command", "Menu", "Key"])
        self.tree.setColumnWidth(0, 250)
        self.tree.setColumnWidth(1, 220)
        self.tree.currentItemChanged.connect(lambda *_: self._chosen())
        lay.addWidget(self.tree, 1)
        self.rows = {}
        for c in self.book.commands.values():
            item = QtWidgets.QTreeWidgetItem([c.name, c.where, ""])
            item.setData(0, Qt.UserRole, c.id)
            self.tree.addTopLevelItem(item)
            self.rows[c.id] = item
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("New key:"))
        self.edit = QtWidgets.QKeySequenceEdit()
        if hasattr(self.edit, "setMaximumSequenceLength"):
            self.edit.setMaximumSequenceLength(1)
        self.edit.setToolTip("Click here and press the key")
        self.edit.keySequenceChanged.connect(lambda *_: self._warn())
        row.addWidget(self.edit, 1)
        self.give_btn = QtWidgets.QPushButton("Change", autoDefault=False)
        self.give_btn.clicked.connect(lambda *_: self.give())
        self.clear_btn = QtWidgets.QPushButton("Clear", autoDefault=False, toolTip="The command gets no key")
        self.clear_btn.clicked.connect(lambda *_: self.clear())
        self.reset_btn = QtWidgets.QPushButton("Reset", autoDefault=False, toolTip="The key it came with")
        self.reset_btn.clicked.connect(lambda *_: self.reset())
        for b in (self.give_btn, self.clear_btn, self.reset_btn):
            row.addWidget(b)
        lay.addLayout(row)
        self.note = QtWidgets.QLabel(" ")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        for text, tip, fn in (("Reset all", "Every command gets the key it came with", self.reset_all),
                              ("Import…", "Keys from SketchUp's exported preferences or from a list saved here",
                               self.import_file),
                              ("Export…", "Save this list to a file", self.export_file)):
            b = buttons.addButton(text, QtWidgets.QDialogButtonBox.ActionRole)
            b.setAutoDefault(False)
            b.setToolTip(tip)
            b.clicked.connect(lambda *_, f=fn: f())
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setAutoDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self._show()
        self.tree.setCurrentItem(self.tree.topLevelItem(0))

    # ---- the list
    def _show(self):
        clashes = self.book.clashes()
        for cid, item in self.rows.items():
            keys = self.book.keys(cid)
            item.setText(2, ", ".join(keys))
            font = item.font(2)
            font.setBold(self.book.changed(cid))
            item.setFont(2, font)
            bad = [k for k in keys if k in clashes]
            item.setToolTip(2, f"{bad[0]} is on more than one command, so it works for none of them" if bad else "")
        self._filter()

    def _filter(self, *_):
        words = self.find.text().lower().split()
        for item in self.rows.values():
            hay = " ".join(item.text(i) for i in range(3)).lower()
            item.setHidden(not all(w in hay for w in words))

    @property
    def cid(self) -> str:
        item = self.tree.currentItem()
        return item.data(0, Qt.UserRole) if item is not None and not item.isHidden() else ""

    def _chosen(self):
        self.edit.clear()
        for b in (self.give_btn, self.clear_btn, self.reset_btn):
            b.setEnabled(bool(self.cid))
        self.note.setText(" ")

    # ---- changing
    def _typed(self) -> str:
        text = self.edit.keySequence().toString(QtGui.QKeySequence.PortableText)
        return own_keys.clean_keys(text.split(", ")[0] if len(text) > 1 else text)

    def _problem(self, key) -> tuple[str, bool]:
        """(what to say about *key* for the chosen command, whether it cannot be given at all)."""
        if not key:
            return " ", True
        no = own_keys.why_not(key)
        if no:
            return no, True
        if key in self.reserved:
            return f"The app needs {key} itself.", True
        names = [self.book.commands[c].name for c in self.book.taken(key, self.cid)]
        if names:
            return (f"{key} already runs “{names[0]}”. A key on two commands works for neither, so Change takes it "
                    "from there."), False
        return f"{key} is free.", False

    def _warn(self):
        try:
            text, _no = self._problem(self._typed())
        except own_keys.KeysError as e:
            text = str(e)
        self.note.setText(text)

    def give(self, key=None, ask=True) -> bool:
        """Give the chosen command the key typed (or *key*); one that is taken only after a yes."""
        cid = self.cid
        if not cid:
            return False
        try:
            key = self._typed() if key is None else own_keys.clean_keys(key)
            if not key:
                raise own_keys.KeysError("Click the field and press a key first.")
            text, no = self._problem(key)
            if no:
                raise own_keys.KeysError(text)
            others = self.book.taken(key, cid)
            if others and ask:
                name = self.book.commands[others[0]].name
                if QtWidgets.QMessageBox.question(
                        self, "Shortcut keys", f"{key} already runs “{name}”. Take it from there? "
                        f"“{name}” is left without it.") != QtWidgets.QMessageBox.Yes:
                    return False
            lost = self.book.give(cid, key, take=True)
        except own_keys.KeysError as e:
            self.note.setText(str(e))
            return False
        self._show()
        self.edit.clear()
        self.note.setText(f"{key} now runs “{self.book.commands[cid].name}”"
                          + (f" and no longer “{self.book.commands[lost[0]].name}”." if lost else "."))
        return True

    def clear(self):
        if self.cid:
            self.book.clear(self.cid)
            self._show()

    def reset(self):
        if self.cid:
            gone = self.book.reset(self.cid)
            self._show()
            self.note.setText(f"{gone[0]} stays with the command you gave it to." if gone else " ")

    def reset_all(self):
        self.book.reset_all()
        self._show()
        self.note.setText("Every command has the key it came with. Press OK to keep that.")

    # ---- files
    def export_file(self, path=None):
        if path is None:
            path, _f = QtWidgets.QFileDialog.getSaveFileName(self, "Save the list of keys", "SketchMapper keys.json",
                                                             "List of keys (*.json)")
        if not path:
            return
        try:
            Path(path).write_text(self.book.export_text(), encoding="utf-8")
        except OSError as e:
            self.note.setText(f"Could not write the file: {e.strerror or e}.")
            return
        self.note.setText(f"Saved: {path}")

    def import_file(self, path=None) -> tuple | None:
        """Keys from a file. Shows what was matched and what was not; returns (matched, not matched)."""
        ask = path is None
        if ask:
            path, _f = QtWidgets.QFileDialog.getOpenFileName(
                self, "Import shortcut keys", "", "Preferences and key lists (*.dat *.json *.xml *.txt);;All files (*)")
        if not path:
            return None
        try:
            file = Path(path)
            if file.stat().st_size > own_keys.MAX_FILE:
                raise own_keys.KeysError("That file is too big to be a list of shortcut keys.")
            pairs = own_keys.read_shortcut_file(file.read_bytes())
        except OSError as e:
            self.note.setText(f"Could not read the file: {e.strerror or e}.")
            return None
        except own_keys.KeysError as e:
            self.note.setText(str(e))
            return None
        good, bad = own_keys.match_commands(pairs, self.book.commands.values())
        fine = []
        for name, keys, cid in good:
            free = [k for k in keys if k not in self.reserved]
            (fine.append((name, free, cid)) if free else bad.append((name, keys, "this app needs that key itself")))
        lost = own_keys.take_in(self.book, fine)
        self._show()
        self.note.setText(f"{len(fine)} keys taken in, {len(bad)} not. Press OK to keep them.")
        if ask:
            lines = [f"{', '.join(k)}\t{self.book.commands[c].name}" + ("" if n == c else f"   (was: {n})")
                     for n, k, c in fine]
            text = "Taken in:\n" + ("\n".join(lines) or "nothing")
            if bad:
                text += "\n\nNot taken in:\n" + "\n".join(f"{', '.join(k)}\t{n}   ({why})" for n, k, why in bad)
            if lost:
                text += "\n\nWithout a key now:\n" + "\n".join(f"{n}   (had {k})" for n, k in lost)
            TextBox(self, "Import shortcut keys", self.note.text(), text).exec()
        return fine, bad


class TextBox(QtWidgets.QDialog):
    """A short message over a long text to read."""

    def __init__(self, parent, title, message, text):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(560, 460)
        lay = QtWidgets.QVBoxLayout(self)
        head = QtWidgets.QLabel(message)
        head.setWordWrap(True)
        lay.addWidget(head)
        self.body = QtWidgets.QPlainTextEdit(text, readOnly=True)
        lay.addWidget(self.body, 1)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
