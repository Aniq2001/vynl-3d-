"""How fast the 3D view turns on a huge scene, at full detail and with the light copies used while the camera moves.

    python tools/bench_orbit.py

Off screen at 1280 x 800, on a made-up scene: 3 million coloured scan points and four spheres of about 500 000
triangles each (one textured). It turns the camera 3° at a time for 60 frames, first at full detail and then with
the light copies (ui/lod.py) in place, and prints the time per frame of each, and how long the light copies took to
make. Nothing is read from or written to the user's settings.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

FRAMES = 60


def main() -> int:
    os.environ["POSTTERRA_HOME"] = tempfile.mkdtemp(prefix="postterra_home_")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import numpy as np
    import pyvista as pv

    from postterra_sketchmapper.ui.lod import light_mesh, light_points

    rng = np.random.default_rng(0)
    pl = pv.Plotter(off_screen=True, window_size=(1280, 800))
    cloud = pv.PolyData(rng.random((3_000_000, 3)) * [200, 200, 20])
    cloud["rgb"] = rng.integers(0, 255, (3_000_000, 3), dtype=np.uint8)
    points = pl.add_mesh(cloud, style="points", point_size=2, scalars="rgb", rgb=True)
    spheres = []
    for i in range(4):
        s = pv.Sphere(radius=15, center=(40 + 40 * i, 100, 30), theta_resolution=500, phi_resolution=500)
        if i == 0:
            s = s.texture_map_to_sphere(inplace=False)
            tex = pv.Texture((rng.random((256, 256, 3)) * 255).astype(np.uint8))
            actor = pl.add_mesh(s, texture=tex, smooth_shading=True)
        else:
            actor = pl.add_mesh(s, color="tan", smooth_shading=True)
        spheres.append((actor, actor.GetMapper().GetInput()))
    pl.camera_position = [(-150, -150, 160), (100, 100, 10), (0, 0, 1)]
    rw = pl.ren_win
    wait = getattr(rw, "WaitForCompletion", lambda: None)

    def frame():  # the render window's own Render (the plotter's draws nothing off screen before a screenshot)
        rw.Render()
        wait()  # until the graphics card has finished the frame

    def orbit() -> float:
        frame()
        start = time.perf_counter()
        for _ in range(FRAMES):
            pl.camera.Azimuth(3)
            frame()
        return (time.perf_counter() - start) / FRAMES * 1000

    full = orbit()
    start = time.perf_counter()
    lite_cloud = light_points(cloud)
    lites = [light_mesh(pv.wrap(mesh)) for _a, mesh in spheres]
    built = time.perf_counter() - start
    points.GetMapper().SetInputData(lite_cloud)
    for (actor, _mesh), lite in zip(spheres, lites):
        actor.GetMapper().SetInputData(lite)
    light = orbit()
    tris = sum(pv.wrap(m).n_cells for _a, m in spheres)
    lite_tris = sum(m.n_cells for m in lites)
    print(f"scene: {cloud.n_points:,} points, {tris:,} triangles; light: {lite_cloud.n_points:,} points, "
          f"{lite_tris:,} triangles")
    print(f"full: {full:.1f} ms/frame, light: {light:.1f} ms/frame")
    print(f"light copies built in {built:.1f} s")
    pl.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
