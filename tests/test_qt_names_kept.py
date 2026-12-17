"""No window or widget keeps something of its own under a name Qt uses: with ``self.size = QSpinBox()`` a dialog takes
the whole app down as soon as anything asks for its size (the decorations do, on every top window)."""
import ast
from pathlib import Path

from PySide6 import QtWidgets

NAMES = {"size", "width", "height", "pos", "x", "y", "rect", "font", "palette", "layout", "parent", "show", "hide",
         "update", "close", "window", "mask", "cursor", "actions", "geometry", "frameGeometry", "children", "style",
         "isVisible", "grab", "open", "exec", "metaObject", "mapToGlobal", "mapFromGlobal", "devicePixelRatioF"}
MAY = {("def", "show"), ("def", "hide"), ("def", "update"), ("def", "close"), ("def", "open"), ("def", "exec")}


def found(folder) -> list:
    out = []
    for path in sorted(Path(folder).rglob("*.py")):
        for c in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if not isinstance(c, ast.ClassDef):
                continue
            bases = [getattr(b, "attr", getattr(b, "id", "")) for b in c.bases]
            kinds = [k for k in (getattr(QtWidgets, b, None) for b in bases) if isinstance(k, type)]
            if not any(issubclass(k, QtWidgets.QWidget) for k in kinds):
                continue
            for n in ast.walk(c):
                if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and n.attr in NAMES \
                        and getattr(n.value, "id", "") == "self":
                    out.append(f"{path.name}:{n.lineno} {c.name}.{n.attr}")
            out += [f"{path.name}:{n.lineno} {c.name}.{n.name}()" for n in c.body
                    if isinstance(n, ast.FunctionDef) and n.name in NAMES and ("def", n.name) not in MAY]
    return out


def test_no_widget_hides_a_name_of_qt(qapp):
    import postterra_sketchmapper

    assert found(Path(postterra_sketchmapper.__file__).parent) == []
