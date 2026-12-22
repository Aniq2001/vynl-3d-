"""Which of two surfaces in exactly the same place is seen: a block drawn against a painted wall has a wall of its own
where the painted one is, and the graphics card drew a speckle of both that changed with every camera move (the
owner's video of 19 December, a block opened with the Eraser). The design keeps both walls; the view draws the plain
one a hair further back, so the paint is what is seen. Two different paints keep an order too: the later one wins.

Only the depth the card compares is moved, never a point of the surface. It stays in front of the ground, which is
drawn (2, 12) back (gui.render_ground).

So small a step only holds when the card has the places right. Its numbers are too coarse for coordinates of
kilometres: 1 km from 0,0 and more the paint was lost again, and outlines came out broken. So it is given every surface
and line measured from the middle of that surface (:func:`from_its_middle`). No Qt."""
from __future__ import annotations

PAINTS = 4  # paints take turns at this many depths, nearest first
PLAIN = PAINTS  # a surface with no paint: behind every paint
# One step back: this much of the depth the surface gains in a pixel, and of VTK's depth unit. That unit is 1/65000 of
# the whole depth, 258 times the smallest the card can tell: 2.5 of them drew a plain roof half a metre and more behind
# from 40 m, and the painted walls under it showed through (the owner's video of 22 December). 0.01 is 2 to 3 of the
# card's own steps: enough on Intel and NVIDIA from 8 to 80 m, and a few cm at most from there.
FACTOR, UNITS = 0.05, 0.01

# VTK draws every line 4 of its units nearer the eye than it is: 1.6 m at 110 m, and edges under a roof were drawn on it
# ("fix the thin outline on the roof too"). The edges of buildings and models take this many back: 0.04 is left, 2 cm at
# 110 m, and the lines are whole on their own faces (measured from 15 to 250 m on Intel and NVIDIA).
LINE_BACK = 3.96
CHOSEN = 0.01  # and a selected building's this much less: its lines are the ones seen where another's are the same
NOTHING = 1e-6  # units: moves no depth, but the card then compares one depth a pixel, as for a surface drawn back


def from_its_middle(actor) -> None:
    """Have the card work out *actor* from the middle of its own points, not from 0,0. The points themselves stay as
    they are, for picking and everything else. Only VTK's mapper for surfaces can do this, and pyvista gives an actor
    the one for any data: it is changed for the other, with the same data and the same look."""
    from vtkmodules.vtkCommonDataModel import vtkPolyData
    from vtkmodules.vtkRenderingCore import vtkPolyDataMapper

    mapper = actor.GetMapper()
    if not isinstance(mapper, vtkPolyDataMapper):
        if not isinstance(mapper.GetInput(), vtkPolyData):
            return
        was, back = mapper, offset(actor)
        mapper = vtkPolyDataMapper()
        mapper.ShallowCopy(was)  # (its colours and cuts, not its data)
        mapper.SetInputConnection(was.GetInputConnection(0, 0))
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(*back)
        actor.SetMapper(mapper)
    if mapper.GetVBOShiftScaleMethod() != mapper.ALWAYS_AUTO_SHIFT_SCALE:
        mapper.SetVBOShiftScaleMethod(mapper.ALWAYS_AUTO_SHIFT_SCALE)


def line_on_face(actor, chosen: bool = False) -> None:
    """Draw the lines of *actor* only just in front of the faces they are the edges of. *chosen*: a selected building's."""
    from_its_middle(actor)
    actor.GetMapper().SetRelativeCoincidentTopologyLineOffsetParameters(0.0, LINE_BACK - CHOSEN * chosen)


def steps_back(i: int, n: int) -> int:
    """How many steps back the paint number *i* of *n* (in the order they were put on) is drawn: the last is nearest."""
    return (n - 1 - i) % PAINTS


def place(actor, back: int, by_pixel: bool = False) -> None:
    """Draw *actor* *back* steps behind a surface in the same place. *by_pixel*: for every surface of a view that takes
    several samples a pixel, also the ones not drawn back. The card then compares one depth a pixel for all of them, not
    one a sample for some, which mixed the paint with the wall behind it."""
    from_its_middle(actor)
    want = [FACTOR * back, UNITS * back or (NOTHING if by_pixel else 0.0)]
    if offset(actor) != want:
        actor.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(*want)


def offset(actor) -> list:
    """[factor, units] *actor* is drawn back by."""
    from vtkmodules.vtkCommonCore import reference

    f, u = reference(0.0), reference(0.0)
    actor.GetMapper().GetRelativeCoincidentTopologyPolygonOffsetParameters(f, u)
    return [float(f), float(u)]


SAME = 1e-4  # m: hits this near each other are in the same place


def seen_first(picker):
    """The actor *picker* should have found: of the ones hit in the same place as its first, the one drawn nearest
    (a painted wall, not the plain one behind it). None when that is the one it has."""
    actor = picker.GetActor()
    props, at = picker.GetProp3Ds(), picker.GetPickedPositions()
    if actor is None or props.GetNumberOfItems() < 2 or offset(actor)[1] <= 0:
        return None
    p = picker.GetPickPosition()
    best, back = None, offset(actor)[1]
    for i in range(min(props.GetNumberOfItems(), at.GetNumberOfPoints())):
        a, q = props.GetItemAsObject(i), at.GetPoint(i)
        if a is actor or a.GetMapper() is None or sum((u - v) ** 2 for u, v in zip(p, q)) > SAME ** 2:
            continue
        b = offset(a)[1]
        if b < back:
            best, back = a, b
    return best
