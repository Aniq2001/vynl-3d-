"""☰ Edit › Component options… and Set up component options…: components whose copies can differ in size, number of
parts, colour and more (component_options.py). A part of ui/more_materials.py, which puts them in the menu."""
from __future__ import annotations

from PySide6 import QtWidgets

from .. import component_options as co
from .option_boxes import OptionSetupBox, OptionValuesBox


class OptionTools:
    """Main window mixin: the co_* methods."""

    def _co_install(self) -> None:
        """Copies made from a component follow when the component itself is edited."""
        plain = self._components_after_change

        def after_change():
            plain()
            if any(d.attributes.get("options_of") for d in self.project.definitions):
                co.follow(self.project)

        self._components_after_change = after_change

    def _co_copies(self) -> list:
        """The selected component copies (Groups), [] after saying what to select."""
        prj = self.project
        got = [g for g in map(prj.group, self.selected_group_ids()) if g is not None and g.is_component]
        if not got:
            self._hint("Select a copy of a component first")
        return got

    def co_options(self, values: dict | None = None) -> bool:
        """Fill in the options of the selected component copies (*values*: without the box)."""
        groups = self._co_copies()
        if not groups:
            return False
        prj, ids = self.project, [g.id for g in groups]
        co._rekey(prj)
        original = co.original_of(prj, prj.definition(groups[0].definition))
        if co.spec_of(original) is None:
            self._mt_say(f"'{groups[0].definition}' has no options yet: Edit › Set up component options… makes them")
            return False

        def apply(v):
            co.set_values(prj, ids, v)
            self._after_model_change()
            for k, gid in enumerate(ids):
                self.select_group(gid, toggle=k > 0)
            n = len(ids)
            self._mt_say(f"Options set on {n} cop{'y' if n == 1 else 'ies'} (Ctrl+Z to undo)")

        if values is not None:
            apply(values)
            return True
        dlg = OptionValuesBox(self, prj, original, co.values_of(prj.definition(groups[0].definition)), len(ids), apply)
        return dlg.exec() == QtWidgets.QDialog.Accepted

    def co_setup(self, spec: dict | None = None) -> bool:
        """Set up the options of the selected component (*spec*: without the box)."""
        groups = self._co_copies()
        if not groups:
            return False
        prj, gid = self.project, groups[0].id
        co._rekey(prj)
        original = co.original_of(prj, prj.definition(groups[0].definition))
        if original is None:
            self.error("The component this copy was made from is no longer in the design.")
            return False
        if spec is None:
            dlg = OptionSetupBox(self, prj, original)
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return False
            spec = dlg.spec()
        n = co.set_spec(prj, original.name, spec)
        self._after_model_change()
        if prj.group(gid) is not None:
            self.select_group(gid)
        self._mt_say(f"Options of '{original.name}' set up for {n} cop{'y' if n == 1 else 'ies'} (Ctrl+Z to undo)")
        return True

    def _co_typed(self, arg: str = "") -> None:
        """width=1.2 m, colour=RAL 7016 (or nothing: the box)"""
        rows = [r.partition("=") for r in str(arg or "").replace(";", ",").split(",") if r.strip()]
        if not rows:
            return self.co_options() and None
        groups = self._co_copies()
        if not groups:
            return
        d = self.project.definition(groups[0].definition)
        spec = co.spec_of(co.original_of(self.project, d))
        names = {}
        for o in (spec or {"options": []})["options"]:
            names.update({o["name"]: o["name"], o["label"].lower(): o["name"]})
        values = dict(co.values_of(d))
        for name, eq, v in rows:
            if not eq or name.strip().lower() not in names:
                return self.error(f"There is no option “{name.strip()}” (type width=1.2 m, for example).")
            values[names[name.strip().lower()]] = v.strip()
        try:
            self.co_options(values)
        except ValueError as e:
            self.error(str(e))
