"""How smoothly the real window follows the mouse while drawing, and while orbiting a big design.

    python tools/bench_drawing.py                     # a made-up town of 400 buildings
    python tools/bench_drawing.py --buildings 1200
    python tools/bench_drawing.py --project "C:/path/to/design.ptsm"
    python tools/bench_drawing.py --profile           # and the 25 slowest functions of the Polygon moves (cProfile)
    python tools/bench_drawing.py --profile orbit     # ... of the orbit moves

It drives the app's own MainWindow, kept off the screen (Qt's WA_DontShowOnScreen: the 3D view draws on the graphics
card as usual, nothing is shown and nothing is read from the screen), through the mouse moves of Line, Polygon and
Rectangle on the ground, Line on a wall, the mouse just moving in Select, and a middle-button orbit. Each move goes
through the view's own event handlers, then Qt's events are run and the graphics card is waited for, so the time is
what one mouse move really costs. It prints, per case, the mean and the slowest-tenth time per move, the frames per
second that allows, and how many times the 3D view was drawn per move (more than 1 is wasted work).

A throw-away settings folder is used (POSTTERRA_HOME), so the user's settings are not touched; nothing is downloaded.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

MOVES = 60


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--buildings", type=int, default=400, help="buildings in the made-up town (default 400)")
    ap.add_argument("--project", help="open this saved project (.ptsm) instead of the made-up town")
    ap.add_argument("--moves", type=int, default=MOVES, help=f"mouse moves per case (default {MOVES})")
    ap.add_argument("--profile", nargs="?", const="draw", choices=("draw", "orbit", "zoom"),
                    help="also profile the Polygon moves (draw, the default) or the orbit with cProfile")
    args = ap.parse_args(argv)

    os.environ["POSTTERRA_HOME"] = tempfile.mkdtemp(prefix="postterra_home_")
    os.environ.setdefault("POSTTERRA_TODAY", "2027-07-15")  # no festival look: the same scene every run
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import numpy as np
    from PySide6 import QtCore, QtWidgets
    from shapely.geometry import box

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    from postterra_sketchmapper import gui
    from postterra_sketchmapper.project import Project

    win = gui.MainWindow()
    win.synchronous = True
    win._may_close = lambda: True
    win.setAttribute(QtCore.Qt.WA_DontShowOnScreen, True)  # drawn on the graphics card, never shown on screen
    win.resize(1280, 800)
    win.show()
    app.processEvents()
    win.plotter.grabFramebuffer()  # makes the view's OpenGL context (it has none until it is first painted)

    if args.project:
        prj = Project.open(args.project)
        win._project_opened(prj, args.project)
        what = Path(args.project).name
    else:
        side = max(1, int(round(args.buildings ** 0.5)))
        made = 0
        for i in range(side + 4):
            for j in range(side + 4):
                if made >= args.buildings:
                    break
                if side // 2 <= i < side // 2 + 4 and side // 2 <= j < side // 2 + 4:
                    continue  # an empty square in the middle to draw on
                x, y = i * 15.0, j * 15.0
                win.project.add_building(box(x, y, x + 10, y + 10), 6.0 + (i * 7 + j * 3) % 12)
                made += 1
        win.render_model()
        what = f"made-up town of {made} buildings"
    app.processEvents()

    ren = win.plotter.renderer
    rw = win.plotter.ren_win
    iren = win.plotter.iren.interactor
    renders = [0]
    ren.AddObserver("StartEvent", lambda *_: renders.__setitem__(0, renders[0] + 1))
    prj = win.project
    lo = np.array([min(b.polygon.bounds[0] for b in prj.buildings), min(b.polygon.bounds[1] for b in prj.buildings)])
    hi = np.array([max(b.polygon.bounds[2] for b in prj.buildings), max(b.polygon.bounds[3] for b in prj.buildings)])
    gz = prj.ground_z()
    if args.project:  # draw on open ground just south-west of the design
        plaza = lo - 12.0
    else:
        side = max(1, int(round(args.buildings ** 0.5)))
        plaza = np.array([(side // 2 + 2) * 15.0 - 2.5, (side // 2 + 2) * 15.0 - 2.5])
    size = float(np.linalg.norm(hi - lo))

    def look(eye, at):
        cam = ren.GetActiveCamera()
        cam.SetPosition(*eye)
        cam.SetFocalPoint(*at)
        cam.SetViewUp(0, 0, 1)
        ren.ResetCameraClippingRange()
        win.plotter.render()
        app.processEvents()

    def overview():
        c = np.array([*plaza, gz])
        look(c + np.array([-0.25, -0.6, 0.45]) * max(size, 60.0), c)

    def disp(p):
        ren.SetWorldPoint(float(p[0]), float(p[1]), float(p[2]), 1.0)
        ren.WorldToDisplay()
        x, y, _z = ren.GetDisplayPoint()
        return int(round(x)), int(round(y))

    def move_to(x, y):
        iren.SetEventInformation(int(x), int(y), 0, 0, "\0", 0)
        iren.MouseMoveEvent()

    def timed(label, path, step=move_to):
        """ms per move: the event, Qt's events after it, and the graphics card finishing the frame."""
        app.processEvents()
        rw.WaitForCompletion()
        renders[0] = 0
        times = []
        for x, y in path:
            t = time.perf_counter()
            step(x, y)
            app.processEvents()
            rw.WaitForCompletion()
            times.append((time.perf_counter() - t) * 1000.0)
        times.sort()
        mean = sum(times) / len(times)
        slow = times[int(len(times) * 0.9)]
        rows.append((label, mean, slow, renders[0] / len(path)))

    def ground_path(start):
        return [disp([start[0] + 0.12 * k, start[1] + 0.07 * k + 0.002 * k * k, gz]) for k in range(1, args.moves + 1)]

    rows = []
    n = args.moves
    overview()
    a = np.array([plaza[0] - 6.0, plaza[1] - 6.0])
    timed("Select: mouse just moving", ground_path(a))

    win.set_mode("line")
    win.click_at(*disp([*a, gz]))
    timed("Line on the ground", ground_path(a))
    win.escape_pressed()

    def start_polygon():
        win.set_mode("poly")
        win.click_at(*disp([a[0], a[1] - 4.0, gz]))
        win.click_at(*disp([*a, gz]))

    start_polygon()
    timed("Polygon on the ground", ground_path(a))
    win.escape_pressed()

    win.set_mode("rect")
    win.click_at(*disp([*a, gz]))
    timed("Rectangle on the ground", ground_path(a))
    win.escape_pressed()

    b = prj.buildings[0]  # Line on a wall: the first wall of the first building, seen square on from 25 m
    ring = np.asarray(b.polygon.exterior.coords)[:, :2]
    p0, p1 = ring[0], ring[1]
    mid = (p0 + p1) / 2
    along = (p1 - p0) / np.linalg.norm(p1 - p0)
    out = np.array([along[1], -along[0]])
    if b.polygon.contains(__import__("shapely").Point(*(mid + 0.1 * out))):
        out = -out
    wz = b.base_z + 1.0
    look([*(mid + 25.0 * out), wz + 3.0], [*mid, wz + 2.0])
    win.set_mode("line")
    win.click_at(*disp([*(mid - along * 1.5), wz]))
    wall_ok = win._face_draw is not None
    timed("Line on a wall" + ("" if wall_ok else " (missed the wall!)"),
          [disp([*(mid - along * 1.5 + along * 0.05 * k), wz + 0.06 * k]) for k in range(1, n + 1)])
    win.escape_pressed()
    win.escape_pressed()

    overview()  # orbit: middle button held, the mouse sweeping across the view
    w, h = ren.GetSize()
    cx, cy = w // 2, h // 2
    iren.SetEventInformation(cx, cy, 0, 0, "\0", 0)
    iren.MiddleButtonPressEvent()
    timed("Orbit (middle button)", [(cx + 6 * k, cy + (k % 7)) for k in range(1, n + 1)])
    iren.MiddleButtonReleaseEvent()

    def notch(x, y, sign):
        win.zoom_at(x, y, sign)

    zoom_path = [(cx + 3 * (k % 5), cy + 2 * (k % 3)) for k in range(1, n + 1)]
    overview()  # the wheel turned notch by notch near the middle of the view: in, then back out
    timed("Zoom: wheel in", zoom_path[: n // 2], lambda x, y: notch(x, y, 1.0))
    timed("Zoom: wheel out", zoom_path[n // 2:], lambda x, y: notch(x, y, -1.0))
    overview()  # the Zoom tool: left button held, the mouse going up
    win.set_mode("zoom")
    iren.SetEventInformation(cx, cy, 0, 0, "\0", 0)
    iren.LeftButtonPressEvent()
    timed("Zoom tool drag", [(cx, cy + 3 * k) for k in range(1, n + 1)])
    iren.LeftButtonReleaseEvent()
    win.set_mode("select")

    tris = sum(int(getattr(o, "faces", np.empty((0, 3))).shape[0]) for o in getattr(win, "model_objs", []))
    print(f"{what}: {len(prj.buildings)} buildings, {tris:,} triangles, "
          f"{ren.GetActors().GetNumberOfItems()} actors, view {w} x {h}, glass {win.glass.mode}")
    print(f"{'case':<34}{'ms/move':>9}{'slow 10%':>10}{'fps':>7}{'draws/move':>12}")
    for label, mean, slow, per in rows:
        print(f"{label:<34}{mean:>9.1f}{slow:>10.1f}{1000.0 / mean:>7.0f}{per:>12.2f}")

    if args.profile:
        import cProfile
        import pstats

        overview()
        if args.profile == "orbit":
            iren.SetEventInformation(cx, cy, 0, 0, "\0", 0)
            iren.MiddleButtonPressEvent()
            path = [(cx + 6 * k, cy + (k % 7)) for k in range(1, n + 1)]
        elif args.profile == "zoom":
            path = [(x, y) for x, y in zoom_path]
            move_to = lambda x, y, _k=iter(range(10 ** 6)): notch(x, y, 1.0 if next(_k) < n // 2 else -1.0)  # noqa: E731
        else:
            start_polygon()
            path = ground_path(a)
        prof = cProfile.Profile()
        prof.enable()
        for x, y in path:
            move_to(x, y)
            app.processEvents()
            rw.WaitForCompletion()
        prof.disable()
        if args.profile == "orbit":
            iren.MiddleButtonReleaseEvent()
        win.escape_pressed()
        pstats.Stats(prof).sort_stats("cumulative").print_stats(25)

    win.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
