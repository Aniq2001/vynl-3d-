"""The buildings' edges as one mesh, quickly: each building's lines are kept as one block of points, and the blocks
are only joined when something changes (gui._render_outlines_now). Joining thousands of separate short lines took
most of the time of a click in a big design.

A building's outline (shapely) and its solid (solid.py) never change in place: an edit makes new ones. A kept block
holds the very objects it was made from, so ``is`` tells whether it still fits."""
from __future__ import annotations

import numpy as np
import pyvista as pv


class EdgeBlocks:
    """One block of lines for each building, kept while its shape, heights and the Soften angle are the same."""

    def __init__(self):
        self._kept = {}  # building id -> (shape, base, roof, soft, points, points in each line)

    def clear(self) -> None:
        self._kept.clear()

    def get(self, b, solid, soft: float, lines) -> tuple:
        """(points, points in each line) of building *b*; *lines*() gives its polylines when they are not kept."""
        shape = b.polygon if solid is None else solid
        key = (float(b.base_z), float(b.roof_z), float(soft))
        hit = self._kept.get(b.id)
        if hit is not None and hit[0] is shape and hit[1] == key:
            return hit[2], hit[3]
        made = lines()
        P = np.vstack(made).astype(float) if len(made) else np.zeros((0, 3))
        n = np.array([len(x) for x in made], np.int64)
        self._kept[b.id] = (shape, key, P, n)
        return P, n

    def keep_only(self, ids) -> None:
        """Forget the buildings that are gone."""
        if len(self._kept) > 2 * len(ids) + 100:
            self._kept = {i: v for i, v in self._kept.items() if i in ids}


def joined(blocks, colours) -> pv.PolyData | None:
    """One mesh of all the *blocks* ((points, points in each line)), each in its colour (0..1 RGB), or None."""
    blocks = list(blocks)
    used = [k for k, (P, _n) in enumerate(blocks) if len(P)]
    if not used:
        return None
    P = np.concatenate([blocks[k][0] for k in used])
    n = np.concatenate([blocks[k][1] for k in used])
    starts = np.concatenate([[0], np.cumsum(n)[:-1]])
    mesh = pv.PolyData(P, lines=np.insert(np.arange(len(P)), starts, n))
    rgb = (np.array([colours[k] for k in used], float).reshape(-1, 3) * 255).astype(np.uint8)
    mesh["rgb"] = np.repeat(rgb, [len(blocks[k][0]) for k in used], axis=0)
    return mesh
