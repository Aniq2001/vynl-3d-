"""Time a big scene: opening, the first frame, orbiting as during a real drag, one still frame, memory and reopening.

    python tools/speed_bench.py --scene stpeter|city|copies|empty --work DIR [--out FILE.json] [--profile]

The window runs on a hidden desktop (tools/hidden_desktop.py): nothing shows on the screen. Features come from the
environment (``POSTTERRA_FEATURES=speed``). The app's settings and data go under DIR (the user's are not touched),
Balanced graphics, a 1600 x 1000 window, no waiting for the screen. No map is fetched: the map under a design with a
Location is drawn from made-up tiles. The scene is opened in one process and then again in a second one (reopen_s);
--profile opens it once more under cProfile and writes the top 30 next to the JSON.
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pstats
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "tools")) if p not in sys.path]

import hidden_desktop  # noqa: E402

SCENES = ("stpeter", "city", "copies", "empty")
NO_MESH = 3  # the child's exit code: this file holds no mesh, try the next
FRAMES, STEP, STILLS = 120, 3.0, 20
SIZE = (1600, 1000)
GDBS = ("175_LIVING_HOUSE_with_LAS_project.gdb", "212_Flat_Bomba.gdb", "115.gdb",
        "265_St_Peter_s_Columbarium_2.gdb")


def summarise(frame_ms: list[float]) -> dict:
    """The median and the 95th percentile of frame times in milliseconds."""
    import numpy as np

    return {"median_ms": round(float(np.median(frame_ms)), 2), "p95_ms": round(float(np.percentile(frame_ms, 95)), 2)}


# --------------------------------------------------------------------------- the copies scene
def _component_parts() -> list:
    """Three parts of about 3,000 triangles together, one textured: a textured drum, a ball on it, a ring round it."""
    import numpy as np
    import pyvista as pv

    from postterra_sketchmapper.loaders import MeshPart

    def part(mesh, name, **kw):
        mesh = mesh.triangulate()
        return MeshPart(vertices=np.asarray(mesh.points, float),
                        faces=np.asarray(mesh.faces, np.int64).reshape(-1, 4)[:, 1:], name=name, **kw)

    drum = part(pv.Cylinder(center=(0, 0, 0.9), direction=(0, 0, 1), radius=0.6, height=1.8, resolution=50,
                            capping=True), "drum")
    n = 24  # the drum's sides, unrolled for its picture
    ang = np.linspace(0.0, 2 * np.pi, n * 5 + 1)
    zs = np.linspace(0.0, 1.8, 5)
    v = np.array([(0.62 * np.cos(a), 0.62 * np.sin(a), z) for z in zs for a in ang])
    uv = np.array([(a / (2 * np.pi), z / 1.8) for z in zs for a in ang])
    w = len(ang)
    f = np.array([t for j in range(len(zs) - 1) for i in range(w - 1)
                  for t in ((j * w + i, j * w + i + 1, (j + 1) * w + i + 1),
                            (j * w + i, (j + 1) * w + i + 1, (j + 1) * w + i))], np.int64)
    yy, xx = np.mgrid[0:256, 0:256]
    image = np.zeros((256, 256, 3), np.uint8)
    image[:] = (168, 92, 60)
    image[(yy % 32 < 3) | ((xx + 32 * ((yy // 32) % 2)) % 64 < 3)] = (220, 214, 200)  # bricks
    skin = MeshPart(vertices=v, faces=f, uv=uv, image=image, name="skin")
    ball = part(pv.Sphere(radius=0.55, center=(0, 0, 2.3), theta_resolution=24, phi_resolution=23), "ball",
                color=(90, 140, 190))
    drum_faces = np.concatenate([drum.faces, skin.faces + len(drum.vertices)])
    body = MeshPart(vertices=np.concatenate([drum.vertices, v]), faces=drum_faces,
                    uv=np.concatenate([np.zeros((len(drum.vertices), 2)), uv]), image=image, name="body")
    base = part(pv.ParametricTorus(ringradius=0.8, crosssectionradius=0.1, u_res=25, v_res=18, w_res=18)
                .translate((0, 0, 0.1), inplace=False), "ring", color=(120, 120, 110))
    return [body, ball, base]


def build_copies(path, copies: int = 500) -> Path:
    """A project with one component placed *copies* times on a 25-wide grid, saved at *path*."""
    import numpy as np

    from postterra_sketchmapper.groups import Group
    from postterra_sketchmapper.project import ModelObject, Project

    prj = Project()
    mid = prj._next_model_id()
    prj.models.append(ModelObject(id=mid, name="Post", parts=_component_parts(), matrix=np.eye(4)))
    d, first = prj.make_component([], [mid], name="Post")
    for i in range(1, copies):  # as place_component does, without an undo step for each copy
        a = np.eye(4)
        a[:3, 3] = ((i % 25) * 4.0, (i // 25) * 4.0, 0.0)
        g = Group(id=prj._next_group_id(), definition=d.name, matrix=a @ first.matrix, glue_axis=first.glue_axis)
        prj.groups.append(g)
        prj._unpack_into(g, d.content)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prj.save(path)
    return path


def scene_files(scene: str, work: Path) -> list[Path]:
    profile = Path(os.environ.get("USERPROFILE") or Path.home())
    if scene == "stpeter":
        return [profile / "Documents" / "PostTerra SketchMapper Projects" / "St Peter Church Kuching"
                / "St Peter Church Kuching.ptsm"]
    if scene == "city":
        return [profile / "Desktop" / "100 Testing" / "100 gdb" / n for n in GDBS]
    return [work / f"{scene}.ptsm"]


def build_empty(path) -> Path:
    """An empty design: what memory the window itself takes."""
    from postterra_sketchmapper.project import Project

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Project().save(path)
    return path


# --------------------------------------------------------------------------- measuring (on the hidden desktop)
def _memory_mb() -> float:
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "a", "b", "c", "d", "e", "f")]

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.WorkingSetSize / 2**20, 1)


def _gpu_mb() -> float | None:
    """The process's GPU memory (shared + dedicated) from Windows' counters; None when they can't be read."""
    pid = os.getpid()
    script = (f"$s = (Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Shared Usage',"
              f"'\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage').CounterSamples; "
              "($s | Measure-Object CookedValue -Sum).Sum")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True,
                             timeout=120, creationflags=subprocess.CREATE_NO_WINDOW).stdout.strip()
        return round(float(out.replace(",", ".")) / 2**20, 1)
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return None


def measure(scene: str, path: Path, phase: str, result: Path, profile_out: Path | None) -> int:
    """One process of the run. *phase*: "first" (everything), "reopen" (open only) or "profile"."""
    if not hidden_desktop.current_desktop().startswith(hidden_desktop.PREFIX):
        raise SystemExit("speed_bench: the window part only runs on a hidden desktop")
    from PySide6 import QtCore, QtWidgets

    from postterra_sketchmapper import features
    from postterra_sketchmapper.gui import MainWindow
    from postterra_sketchmapper.project import Project
    from postterra_sketchmapper.selftest_more import FakeTiles
    from postterra_sketchmapper.ui import appearance, graphics
    from postterra_sketchmapper.ui import theme as th

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    th.apply(app, appearance.theme_now()[0])
    graphics.start()
    win = MainWindow()
    win.synchronous = True
    win._map_opener = FakeTiles()  # the map is drawn, but never fetched
    win.resize(*SIZE)
    win.show()
    ren_win = win.plotter.ren_win
    ren_win.SetSwapControl(0)

    def settle(seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            app.processEvents()
            QtCore.QThread.msleep(10)

    def frame() -> float:
        t = time.perf_counter()
        win.plotter.render()
        ren_win.WaitForCompletion()  # the graphics card's work is part of the frame
        return (time.perf_counter() - t) * 1000.0

    win.new_scene()
    win.set_mode("select")
    settle(2.0)

    spent = {"load": 0.0}
    loader = "import_gdb" if scene == "city" else "open"
    original = Project.__dict__[loader]
    inner = getattr(original, "__func__", original)

    def timed(*args, **kwargs):
        t = time.perf_counter()
        try:
            return inner(*args, **kwargs)
        finally:
            spent["load"] += time.perf_counter() - t

    setattr(Project, loader, classmethod(timed) if isinstance(original, classmethod) else timed)
    profiler = cProfile.Profile() if phase == "profile" else None
    t0 = time.perf_counter()
    if profiler:
        profiler.enable()
    win.open_data(str(path))
    if profiler:
        profiler.disable()
    open_s = time.perf_counter() - t0
    setattr(Project, loader, original)
    if profiler:
        text = io.StringIO()
        stats = pstats.Stats(profiler, stream=text)
        text.write(f"cProfile of reopening {path.name} (open_s under the profiler {open_s:.2f})\n")
        for order in ("cumulative", "tottime"):
            stats.sort_stats(order).print_stats(30)
        profile_out.write_text(text.getvalue(), encoding="utf-8")
        result.write_text("{}", encoding="utf-8")
        win.close()
        settle(0.3)
        return 0
    first_frame_ms = frame()
    if not win.model_objs and scene != "empty":
        return NO_MESH
    out = {"scene": scene, "file": path.name, "features": sorted(n for n in features.NAMES if features.enabled(n)),
           "open_s": round(open_s, 3), "load_s": round(spent["load"], 3),
           "draw_s": round(open_s - spent["load"], 3), "first_frame_ms": round(first_frame_ms, 1)}
    if phase == "first":
        out.update(_orbit(win, app, settle, frame))
        caps = ren_win.ReportCapabilities() or ""
        out["renderer"] = next((ln.split(":", 1)[1].strip() for ln in caps.splitlines()
                                if ln.startswith("OpenGL renderer string")), "")
        out["graphics"] = graphics.current().level
        out["view_px"] = list(ren_win.GetSize())
    result.write_text(json.dumps(out, indent=1), encoding="utf-8")
    win.close()  # nothing to save (synchronous): closed now, not while Python shuts down
    settle(0.3)
    return 0


def _visible_actors(renderer) -> int:
    actors = renderer.GetActors()
    return sum(bool(actors.GetItemAsObject(i).GetVisibility()) for i in range(actors.GetNumberOfItems()))


def _orbit(win, app, settle, frame) -> dict:
    """120 camera steps of 3 degrees with the moving stand-ins on, as during a drag (MainWindow._view_moving)."""
    settle(3.0)  # the map and the deferred updates after opening
    renderer = win.plotter.renderer
    frame(), frame()
    glass = getattr(win, "glass", None)
    lod = getattr(win, "lod", None)
    if lod is not None:
        lod.moving()
    start = time.perf_counter()
    win.batch.moving(win.model_actors)
    batch_build_ms = (time.perf_counter() - start) * 1000.0
    if glass is not None:
        glass.camera_moving(True)
    times, walls, drawn = [], [], 0
    for i in range(FRAMES):
        t = time.perf_counter()
        renderer.GetActiveCamera().Azimuth(STEP)
        renderer.ResetCameraClippingRange()
        times.append(frame())
        app.processEvents()
        walls.append((time.perf_counter() - t) * 1000.0)
        if i == 0:
            drawn = _visible_actors(renderer)
    win.batch.stopped()
    if lod is not None:
        lod.stopped()
    if glass is not None:
        glass.camera_moving(False)
    settle(1.0)
    stills = [frame() for _ in range(STILLS)]
    stats, wall = summarise(times), summarise(walls)
    import numpy as np

    return {"orbit_median_ms": stats["median_ms"], "orbit_p95_ms": stats["p95_ms"],
            "orbit_wall_median_ms": wall["median_ms"], "orbit_wall_p95_ms": wall["p95_ms"],
            "batch_build_ms": round(batch_build_ms, 1), "still_ms": round(float(np.median(stills)), 2),
            "memory_mb": _memory_mb(), "gpu_mb": _gpu_mb(), "actors": len(win.model_actors),
            "drawn_actors_moving": drawn, "drawn_actors_still": _visible_actors(renderer),
            "triangles": int(sum(len(o.faces) for o in win.model_objs))}


# --------------------------------------------------------------------------- the run
def _child(args, path: Path, phase: str, env: dict) -> tuple[int, Path]:
    result = args.work / f"{args.scene}.{phase}.json"
    log = args.work / f"{args.scene}.{phase}.log"
    result.unlink(missing_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--scene", args.scene, "--work", str(args.work),
           "--phase", phase, "--file", str(path)]
    if args.profile_out:
        cmd += ["--profile-out", str(args.profile_out)]
    code = hidden_desktop.run(cmd, timeout_s=args.timeout, env=env, log=log)
    if code not in (0, NO_MESH) or (code == 0 and not result.exists()):
        sys.stderr.write(log.read_text(encoding="utf-8", errors="replace")[-6000:])
        raise SystemExit(f"speed_bench: the {phase} run of {path.name} failed (exit {code}); see {log}")
    return code, result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", required=True, choices=SCENES)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--phase", choices=("first", "reopen", "profile"), help=argparse.SUPPRESS)
    ap.add_argument("--file", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--profile-out", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    args.work = args.work.resolve()
    if args.phase:
        return measure(args.scene, args.file, args.phase, args.work / f"{args.scene}.{args.phase}.json",
                       args.profile_out)

    args.work.mkdir(parents=True, exist_ok=True)
    home = args.work / "home"
    shutil.rmtree(home / "data" / "mesh_cache", ignore_errors=True)  # the first open is a cold one
    env = dict(os.environ, POSTTERRA_HOME=str(home), POSTTERRA_GRAPHICS="balanced", POSTTERRA_TODAY="2027-07-15")
    files = scene_files(args.scene, args.work)
    if args.scene == "copies" and not files[0].exists():
        build_copies(files[0])
    if args.scene == "empty":
        build_empty(files[0])
    for path in files:
        if not path.exists():
            continue
        out_path = args.out or path.with_name(path.name + ".bench.json")
        args.profile_out = out_path.with_name(out_path.stem + ".profile.txt") if args.profile else None
        code, first = _child(args, path, "first", env)
        if code == NO_MESH:
            print(f"{path.name}: no mesh, trying the next")
            continue
        out = json.loads(first.read_text(encoding="utf-8"))
        again = json.loads(_child(args, path, "reopen", env)[1].read_text(encoding="utf-8"))
        out["reopen_s"] = again["open_s"]
        out["reopen_load_s"], out["reopen_draw_s"] = again["load_s"], again["draw_s"]
        if args.profile:
            _child(args, path, "profile", env)
        out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out, indent=1))
        return 0
    raise SystemExit(f"speed_bench: no file with a mesh for {args.scene}: {', '.join(str(f) for f in files)}")


if __name__ == "__main__":
    raise SystemExit(main())
