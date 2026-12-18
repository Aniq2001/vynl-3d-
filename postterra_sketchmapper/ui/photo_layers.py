"""Ground photos lying on each other (a city GeoTIFF under a sharper 2 km orthophoto, map plates) at the same height
fought for the same pixels: zooming made one flicker through the other. Each one now has a layer of its own (a part
of the main window, in ui/more_tools.PARTS): the biggest at the back, smaller (sharper) ones in front of it, all of
them just behind what is drawn on them and in front of the online map (ui/maplayer.py, offset 2, 8)."""
from __future__ import annotations

import numpy as np

BACK_MOST = 7.0  # depth units of the biggest photo: in front of the map (8) and the ground plane (12)
FRONT_MOST = 1.0  # the smallest: still behind faces drawn on the photo


class PhotoLayers:
    def _install_photo_layers(self) -> tuple:
        return [], {}

    def _sketch_after_render(self):
        super()._sketch_after_render()
        self.order_ground_photos()

    def order_ground_photos(self) -> list:
        """Give every ground photo's surfaces a depth layer by size; returns the model ids, back to front."""
        mids = getattr(self, "_model_mids", None)
        actors = getattr(self, "model_actors", None)
        if not mids or not actors:  # 3D lines' actors come after the surfaces' (ui/more_drawing.py): zip pairs these
            return []
        prj = self.project
        test = getattr(self, "_is_ground_model", None)
        photos = {}
        for a, mid in zip(actors, mids):
            if mid is None:
                continue
            m = prj.model(mid)
            if m is None or test is None or not test(m):
                continue
            photos.setdefault(int(mid), []).append(a)
        if not photos:
            return []

        def area(mid):
            lo = np.full(2, np.inf)
            hi = np.full(2, -np.inf)
            for a in photos[mid]:
                b = a.GetBounds()
                lo = np.minimum(lo, (b[0], b[2]))
                hi = np.maximum(hi, (b[1], b[3]))
            return float(np.prod(np.maximum(hi - lo, 0.0)))

        order = sorted(photos, key=lambda mid: (-area(mid), mid))  # the biggest first; a later one over an equal one
        n = len(order)
        for r, mid in enumerate(order):
            back = FRONT_MOST + (BACK_MOST - FRONT_MOST) * (n - 1 - r) / max(n - 1, 1)
            for a in photos[mid]:
                mapper = a.GetMapper()
                mapper.SetResolveCoincidentTopologyToPolygonOffset()
                mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(back / 4.0, back)
        return order
