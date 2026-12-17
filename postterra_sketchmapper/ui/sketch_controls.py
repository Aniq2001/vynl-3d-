"""SketchControls: the tools act as people know them from SketchUp. One window part made of:

* ui/erase_edges.py: the Eraser takes an edge, a line or a label, never a whole building by a click on its face;
* ui/click_drags.py: Move, Rotate and Push/Pull by two clicks, Ctrl copying that stays on, Rotate round a point;
* ui/edge_drags.py: Move on an edge or a corner takes it any way;
* ui/line_ways.py: the Line's Up and Down arrows;
* ui/paste_hang.py: Paste hangs on the mouse until a click;
* ui/flip_planes.py: Flip by clicking one of three planes;
* ui/offset_more.py: Offset outside a face and beside lines;
* ui/plane_draw.py, ui/arc_two.py: shapes on a plane an arrow key chooses, flat faces, the 2 Point Arc.

It stands before MoreTools in MainWindow's bases (it hands on with super()), and its entry point is
_install_sketch_controls."""
from __future__ import annotations

from .click_drags import ClickDrags
from .edge_drags import EdgeDrags
from .erase_edges import EraseEdges
from .flip_planes import FlipPlanes
from .line_ways import LineWays
from .offset_more import OffsetMore
from .paste_hang import PasteHang
from .plane_draw import PlaneDraw

PARTS = (EraseEdges, PasteHang, ClickDrags, EdgeDrags, LineWays, OffsetMore, FlipPlanes, PlaneDraw)


class SketchControls(*PARTS):
    def _install_sketch_controls(self) -> tuple:
        specs, runners = [], {}
        for part in PARTS:
            start = part.__dict__.get(part.__dict__.get("START"))
            if start is not None:
                s, r = start(self)
                specs += s
                runners.update(r)
        return specs, runners
