"""The four steps shown across the top of the window, and which of them are done."""
from __future__ import annotations

STEPS = ("Start", "Model", "Stickers", "Export")


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def done_steps(project) -> set[int]:
    """Steps that have something in them. Export is never "done": it can always be run again."""
    done = set()
    models = getattr(project, "models", [])
    if project.data is not None or project.building_mesh is not None or models:
        done.add(0)
    if project.buildings or models or project.mesh_data is not None:
        done.add(1)
    if project.stickers or project.textures or project.building_textures:
        done.add(2)
    return done


def buildings_summary(project) -> tuple[str, str]:
    """One line for the Model step, and whether it is good to go ("ok") or still needs work ("todo")."""
    n, m = len(project.buildings), len(getattr(project, "models", []))
    if project.data is None and project.building_mesh is None and not m:
        return "Start a new scene, import a 3D model or open a project first.", "todo"
    if n or m:
        parts = ([_plural(n, "building")] if n else []) + ([_plural(m, "model")] if m else [])
        return " · ".join(parts), "ok"
    return "Nothing here yet: draw a building with Rectangle or Polygon, or import a 3D model.", "todo"
