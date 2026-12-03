"""Save light and dark screenshots of every step (and of Present mode, once it exists) to compare with the
approved mockups in docs/superpowers/specs/2026-12-03-ui-redesign/.

    python tools/ui_screens.py OUT_FOLDER

Uses the demo outline file and a throw-away settings folder, so the user's own settings are not touched.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def main(out: str) -> int:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["POSTTERRA_HOME"] = tempfile.mkdtemp(prefix="postterra_home_")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import numpy as np
    from PySide6 import QtWidgets

    from postterra_sketchmapper import demo_data
    from postterra_sketchmapper.gui import MainWindow
    from postterra_sketchmapper.steps import STEPS
    from postterra_sketchmapper.texturing import text_image
    from postterra_sketchmapper.ui import theme as th

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    th.apply_theme(app, "light")
    win = MainWindow()
    win.synchronous = True
    win.resize(1560, 940)
    win.show()
    app.processEvents()

    # the demo outline file, with one sticker on the biggest building, which is selected
    files = demo_data.write_demo_files(Path(tempfile.mkdtemp(prefix="postterra_screens_")))
    win.open_data(str(files["outlines"]))
    prj = win.project
    b = max(prj.buildings, key=lambda b: b.area)
    from shapely.geometry import Point

    def outward(a, c):
        d = (c - a) / np.linalg.norm(c - a)
        n2 = np.array([d[1], -d[0]])
        return -n2 if b.polygon.contains(Point(*((a + c) / 2 + 0.5 * n2))) else n2

    ring = np.asarray(b.polygon.exterior.coords)[:, :2]
    # the wall that faces the default 3D camera (which looks from +X +Y) the most
    a, c = max(zip(ring[:-1], ring[1:]), key=lambda e: float(outward(*e) @ np.array([1.0, 1.0])))
    n2 = outward(a, c)
    mid = (a + c) / 2
    normal = (*n2, 0.0)
    centre = (*(mid + 0.05 * n2), b.base_z + 0.6 * b.height)
    img = text_image("OPEN 24/7", color=(255, 255, 255), background=(200, 30, 45))
    win.add_library_image("OPEN", img)
    prj.add_sticker(img, center=centre, normal=normal, width=float(min(6.0, 0.6 * np.linalg.norm(c - a))),
                    name="OPEN")
    win.render_stickers()
    win._refresh_placed_list()
    win._select_building(b.id)
    win.reset_view()

    shots = []
    for theme in ("light", "dark"):
        win.set_theme(theme)
        for i, name in enumerate(STEPS):
            win.go_to_step(i)
            if hasattr(win, "view_bar_widget"):  # Stickers in Plan + 3D, as in mockup 1
                win.set_view_count(2 if i == 2 else 1)
                win.reset_view()
            if i == 2:  # Stickers: the placed sticker is selected with its handles, as in mockup 1
                win.bld_list.clearSelection()
                win.placed_list.setCurrentRow(0)
                win.set_mode("select")
            else:  # the other steps: the biggest building is selected, as in mockup 3
                win.placed_list.setCurrentRow(-1)
                win._select_building(b.id)
            app.processEvents()
            win.plotter.render()
            app.processEvents()
            path = out_dir / f"{theme}_{i + 1}_{name.lower().replace(' ', '_')}.png"
            win.grab().save(str(path))
            shots.append(path)
        if hasattr(win, "enter_present"):
            win.enter_present()
            app.processEvents()
            path = out_dir / f"{theme}_present.png"
            win.grab().save(str(path))
            shots.append(path)
            win.leave_present()
    win.close()
    for path in shots:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "postterra_screens"))
