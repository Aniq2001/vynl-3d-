"""Drawing sheets: plans, sections, elevations and site plans on paper, as vector PDF, layered DXF and PNG (no Qt
in this package apart from the painter, paint.py). Plan: docs/superpowers/plans/2026-12-11-sheets.md.

How a view is made
------------------
``kinds.build_view(prj, spec)`` gathers the design (``scene.gather``), asks the view's kind for its projection and
clip plane (``setup``), cuts the design with that plane when there is one (``section.cut``, doors left out), lets the
kind draw (``build``), then runs every contributor registered for the kind. The result is a ``drawing.Drawing`` in
*view mm*: the view's own paper millimetres, x right, y up, (0, 0) at the projection's anchor. World coordinates
are project metres with Z up. A view of a kind this copy does not know is kept in the file and shows
"This view (<kind>) needs a newer SketchMapper."; a view with nothing drawn shows "Nothing to draw in this view.".

Line classes (``drawing.CLASSES``) pick the pen, the DXF layer and the dash: ``cut`` 0.50 mm, ``outline`` 0.25,
``detail`` 0.13, ``hidden`` 0.13 (dashed), ``dim`` 0.13 (dimensions), ``text`` 0.18, ``hatch`` 0.09, ``sheet`` 0.35
(frame and title block). Colours are RGB tuples: ``INK`` black, ``RED`` for sizes and labels, ``POCHE`` dark grey.
Draw with ``ctx.drawing.line(cls, pts (N, 2), closed=False, rgb=INK)``, ``.fill(cls, rings, rgb)`` (even-odd) and
``.text(cls, pos, text, cap_height_mm, angle=0.0, align="center", valign="middle", rgb=INK, bold=False)``; turn
world points into view mm with ``ctx.to_view(pts)`` ((N, 3), or world XY (N, 2) taken at z = 0). Primitives are drawn
in the order they are added.

Extending it (for the Survey and Rooms features)
------------------------------------------------
Every register call returns its own unregister function; calling it twice is harmless. Register when your feature
loads; unregister when it is switched off. An extension that raises (a source, contributor, chain-point source or
hook) is left out of that drawing with one line on stderr ("PostTerra sheets: ..."); the view still draws.

* A new view kind, e.g. a *Long profile* (``profile``)::

      from postterra_sketchmapper.sheets import kinds, linework
      def setup(prj, spec, scene):          # -> (Projection, clip (origin, normal) | None)
          return linework.Projection.side(anchor, look_xy, spec.scale), None
      def build(ctx):                       # draw into ctx.drawing (view mm); ctx.spec.options are yours
          ctx.drawing.line("outline", ctx.to_view(chainage_points))
      kinds.register_view_kind(kinds.ViewKind("profile", "Long profile", setup, build,
                                              title=lambda ctx: "LONG PROFILE",
                                              available=lambda prj: has_a_survey_line(prj),
                                              new_options=lambda prj, items: {"profile": first_id(prj)},
                                              extent=lambda prj, spec: (length_m, height_m)))

  ``available`` decides whether the kind is offered for a project. ``build`` runs even when the design has no
  buildings or models, so a profile drawn from survey data still draws. A clip plane makes ``ctx.cut`` (cut lines
  and regions); ``None`` makes none. ``Projection.side`` only suits a straight alignment: a *Long profile* along a
  winding line maps chainage and height to view mm itself (x = chainage * ctx.proj.k, y = (height - datum) *
  ctx.proj.k, both relative to the anchor it chooses) and draws those points straight into ``ctx.drawing``; its
  ``setup`` still returns a Projection (for ``k`` and ``to_view``) and ``None`` for the clip.

  The Projection's anchor must sit near the geometry the view draws (e.g. the middle of the design or of the
  path), never at a far origin: the hidden-line engine works relative to the anchor (it subtracts it before its
  tests), and an anchor kilometres away brings back the rounding errors that make walls hide themselves.

  Two optional hooks serve the Drawing sheets window. ``new_options(prj, items) -> dict``: the options a view of
  the kind starts with when the owner adds one (``items`` is the selection, as below, or ``None``), e.g. which
  profile; without it a new view's options are ``{}``. ``extent(prj, spec) -> (width_m, height_m) | None``: the
  world size the view covers (width along the paper's x), used for the suggested scale of a new view and by Fit
  before the gathered design's size; ``None`` (or no hook) falls back to that size. Both are called on the GUI
  thread: keep them quick. ``kinds.view_extent(prj, spec)`` and ``kinds.new_options(prj, kind, items)`` call them
  safely.

* Drawing on site plans (survey points, contours): ``kinds.register_contributor(("site",), fn, extent=None)``;
  ``fn(ctx)`` runs after the site plan's own drawing. Survey points: a small cross (two ``detail`` lines about
  1.2 mm long) and the label ``"ID height"`` (e.g. ``"P12 23.45"``) on ``text``, about 1.8 mm high, beside it.
  Contours: ``detail`` lines; index contours on ``outline`` with their height as ``text`` along them. Use ``"*"``
  for every kind, or a tuple of kind names. Contributors run in registration order; one that raises is skipped.
  ``extent(prj, spec) -> (x0, y0, x1, y1) | None`` (world XY), optional, says what ``fn`` draws: the site plan's
  suggested scale and Fit then cover it as well as the design and its ground (terrain).

* Geometry (e.g. room walls): ``scene.register_geometry_source(fn)``; ``fn(prj, items) -> list[GeomItem]`` with
  ``GeomItem(key=("x", "rooms:12"), name, tris (T, 3, 3) world, edges=edges.feature_edges(V, F), base_z,
  footprint=None)``. ``footprint`` is an optional shapely Polygon (world XY) of what the item stands on: plans
  measure an uncut item by it and open door swings into it (a level of rooms gives its outer wall outline).
  ``items`` is the view's selection or ``None`` for the whole design: ``{"buildings": [ids], "models": [ids]}``,
  and it may carry other keys (the window adds ``"rooms": [ids]``, the rooms selected when the view was added); a
  source reads its own key and ignores the rest. ``gather`` freezes the arrays of what it returns (read-only) and
  caches scenes, so hand it fresh arrays, never shared mutable state, and never change ``ctx.scene`` in a build or
  contributor. ``scene.lowest_base`` (the floor level: every view's ±0.00, the sheet note's datum, a plan's cut at
  floor + ``cut_above``, the ground line) is the lowest ``base_z`` of the typed buildings (key ``("b", id)``) and
  room levels (key ``("x", "rooms:...")``); only without any, of the other items (never the trees Auto 3D model
  makes, source ``"auto:trees"``, which are drawn but never measured). So give a room level its floor (the slab's
  top), not something below it. ``GeomItem(..., door={"design": ...})`` marks a door: its geometry is kept out of
  every section cut and out of the plan's lines and occluders (plans draw a swing symbol instead; elevations still
  draw the door). ``source`` is a model's source string (gather fills it; a source may leave it "").

* Room labels on plans: ``kinds.register_contributor(("plan",), fn)`` calling
  ``annotate.room_label(ctx.drawing, centre_mm, name, area_m2, size)`` (``size`` (L, W) in m or ``None``), the same
  red block the plan uses for buildings. A plan contributor finds the plan's cut height (world z) at
  ``ctx.clip[0][2]``, e.g. to label only the rooms on the floor the plan cuts through. Typed buildings' cut faces are
  drawn as their outline only (they are massing solids), so room walls inside them show with their own poché.

* Dimension chain stops: ``kinds.register_chain_points(fn)``; ``fn(ctx) -> (N, 2)`` world XY points the plan's
  dimension chains also stop at (e.g. room wall corners). ``kinds.chain_points(ctx)`` stacks every source's points.

* Door swings: ``annotate.door_swing(drawing, hinge (2,), closed_dir (2,), open_dir (2,), width_mm)`` draws an open
  leaf (``outline``) and its quarter-circle swing (``detail``) in view mm.

``kinds.visible_segments(prj, spec)`` lists the world segments ``(cls, a, b)`` of every drawn span of a built-in
view, for checks against a brute-force hidden-line oracle.
"""
from .drawing import INK, POCHE, RED, Drawing, Fill, Line, Logo, Picture, Text  # noqa: F401
from .kinds import (VIEW_KINDS, ViewContext, ViewKind, ViewResult, build_view, chain_points,  # noqa: F401
                    register_chain_points, register_contributor, register_view_kind, visible_segments)
from .model import Sheet, ViewSpec  # noqa: F401
from .scene import GeomItem, register_geometry_source  # noqa: F401
from . import views  # noqa: F401,E402  (registers the built-in view kinds)
from . import notes, pictures, tables, view3d  # noqa: F401,E402  (what else a sheet can hold)
from . import details, handdims, marks, shapes  # noqa: F401,E402  (details, dimensions, marks, things drawn)
