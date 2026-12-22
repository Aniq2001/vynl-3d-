"""Which of two surfaces in exactly the same place is seen: a block drawn against a painted wall has a wall of its own
where the painted one is, and the graphics card drew a speckle of both that changed with every camera move (the
owner's video of 19 December, a block opened with the Eraser). The design keeps both walls; the view draws the plain
one a hair further back, so the paint is what is seen. Two different paints keep an order too: the later one wins.

Only the depth the card compares is moved, never a point of the surface. It stays in front of the ground, which is
drawn (2, 12) back (gui.render_ground).

A step back is a fraction of a millimetre near the eye, and further away as little as the card can still tell apart.
VTK's own offset is a step of the card's depth number instead, and that is metres of the design when the eye is far
away and the near clipping plane is close to it: the windows on the far walls of a house were drawn over its roof (the
owner's video of 22 December). So :func:`fix` changes the line of VTK's program that adds the offset. The two numbers
VTK hands to that line for each surface carry ours, so it also works where many surfaces share one program
(view_shade.py). No Qt."""
from __future__ import annotations

PAINTS = 4  # paints take turns at this many depths, nearest first
PLAIN = PAINTS  # a surface with no paint: behind every paint
UNITS = 0.01  # VTK's second number for one step back
ROUND_OFF = 1e-7  # how much of a coordinate the card's 32-bit numbers lose (6e-8), and some to spare
SMALLEST = 2.4e-7  # and never less than four of the smallest steps of a 24-bit depth
OURS = 0.01  # VTK's first number is under this (and over 0) for ours alone: everyone else's is 0, or 0.25 and more
_VTK = "gl_FragDepth = gl_FragCoord.z + cFactor*cscale + 1.0*cOffset/65000.0;"
# metres to depth: at d metres from the eye one metre is (1 - depth) / d. gl_FragCoord.w is 1 / d.
_METRES = f"""if (cFactor > 0.0 && cFactor < {OURS})
  {{
    float ptStep = cameraParallel == 1 ? 5.0e-7 + 0.1*cFactor
      : (1.0 - gl_FragCoord.z)*(2.5e-4*gl_FragCoord.w + 5.0e-5) + cFactor*gl_FragCoord.w + {SMALLEST};
    gl_FragDepth = gl_FragCoord.z + cOffset/{UNITS}*ptStep;
  }}"""

# VTK draws every line 4 of its units nearer the eye than it is: 1.6 m at 110 m, and edges under a roof were drawn on it
# ("fix the thin outline on the roof too"). The edges of buildings and models take this many back: 0.02 is left, 1 cm at
# 110 m, and the lines are whole on their own faces (measured from 15 to 250 m on Intel and NVIDIA).
LINE_BACK = 3.98  # (with 3.96 they showed again from 250 m, over a plain roof that is itself drawn back)


def line_on_face(actor) -> None:
    """Draw the lines of *actor* only just in front of the faces they are the edges of."""
    actor.GetMapper().SetRelativeCoincidentTopologyLineOffsetParameters(0.0, LINE_BACK)


def steps_back(i: int, n: int) -> int:
    """How many steps back the paint number *i* of *n* (in the order they were put on) is drawn: the last is nearest."""
    return (n - 1 - i) % PAINTS


def fix(prop) -> None:
    """Make the shader property *prop* read :func:`place`'s numbers as millimetres (once)."""
    from vtkmodules.vtkCommonCore import reference

    name, first, text, every = reference(""), reference(False), reference(""), reference(False)
    for i in range(prop.GetNumberOfShaderReplacements()):
        prop.GetNthShaderReplacement(i, name, first, text, every)
        if str(name) == _VTK:
            return
    prop.AddFragmentShaderReplacement(_VTK, False, f"{_VTK}\n  {_METRES}", True)


def place(actor, back: int, reach: float = 0.0, by_pixel: bool = False) -> None:
    """Draw *actor* *back* steps behind a surface in the same place. *reach*: how far from 0,0 the design goes, one
    number for everything in it, so that a step is as big for each. *by_pixel*: for all surfaces of a view that takes
    several samples a pixel, also the ones not drawn back: the card then compares one depth a pixel, not one a sample
    for some and one a pixel for others, which mixed the two walls."""
    mapper = actor.GetMapper()
    want = [min(ROUND_OFF * max(1.0, reach), 0.9 * OURS), UNITS * back] if back or by_pixel else [0.0, 0.0]
    if offset(actor) != want:
        fix(actor.GetShaderProperty())
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(*want)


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
