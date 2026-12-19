"""Lines stay as thin as they were asked for, however near the eye they pass. No Qt here.

The 3D view sits in a Qt widget, where the graphics card draws lines one pixel wide only, so VTK makes every wider line
itself: a little program on the card turns each piece of line into a strip. That program goes wrong when one end is
behind the eye: the strip folds over itself and a line of 2 pixels covers a band of 50 or more. The line of an axis
held while moving (it runs far past the design both ways) showed it best, but any edge does it seen from close by.

:func:`fix` adds the missing step to that program: the part of the line that is not in front of the eye is cut off
before the strip is made (what the line carries - colour, section cuts - is worked out at the cut). :class:`WideLines`
gives it to everything in a window, new things too, before they are first drawn.
"""
from __future__ import annotations

_FRONT = """layout(lines) in;
#define PT_ENDS
// PostTerra: how far along the line end k is, once the part not in front of the eye is cut off
float ptCut(int k)
{
  float a = gl_in[ 0 ].gl_Position.z + gl_in[ 0 ].gl_Position.w;
  float b = gl_in[ 1 ].gl_Position.z + gl_in[ 1 ].gl_Position.w;
  if (k == 0) { return (a < 0.0 && b > 0.0) ? a / (a - b) : 0.0; }
  return (b < 0.0 && a > 0.0) ? a / (a - b) : 1.0;
}
vec4 ptEnd(int k)
{
  return mix(gl_in[ 0 ].gl_Position, gl_in[ 1 ].gl_Position, ptCut(k));
}
"""
MARK = "layout(lines) in;"  # only VTK's program for wide lines has it: nothing else changes
# (text in VTK's program, whether it is changed before VTK fills the program in, what it becomes)
_CHANGES = [
    (MARK, True, _FRONT),
    ("gl_in[1].gl_Position.xy/gl_in[1].gl_Position.w -", True, "ptEnd(1).xy/ptEnd(1).w -"),
    ("gl_in[0].gl_Position.xy/gl_in[0].gl_Position.w;", True, "ptEnd(0).xy/ptEnd(0).w;"),
    ("_lineVertices[0] = gl_in[0].gl_Position.xy;", True, "_lineVertices[0] = ptEnd(0).xy;"),
    ("_lineVertices[1] = gl_in[1].gl_Position.xy;", True, "_lineVertices[1] = ptEnd(1).xy;"),
    ("screenDelta * gl_in[1].gl_Position.w;", True, "screenDelta * ptEnd(1).w;"),
    ("((j + 1) % 2 - 0.5) * gl_in[i].gl_Position.w,", True, "((j + 1) % 2 - 0.5) * ptEnd(i).w,"),
    ("gl_in[i].gl_Position.z,", True, "ptEnd(i).z,"),
    ("gl_in[i].gl_Position.w);", True, "ptEnd(i).w);"),
    # (VTK's program for a surface with its edges drawn has these names too: there they stay as they are)
    *((f"{name}[i]", False, f"\n#ifdef PT_ENDS\nmix({name}[0], {name}[1], ptCut(i))\n#else\n{name}[i]\n#endif\n")
      for name in ("vertexVCVSOutput", "vertexColorVSOutput", "fcolorVSOutput", "normalVCVSOutput",
                   "tangentVCVSOutput", "tcoordVCVSOutput", "clipVertexMC")),
]


def fixed(prop) -> bool:
    """Whether the shader property *prop* has the fix already."""
    return any(prop.GetNthShaderReplacementTypeAsString(i) == "Geometry" and MARK in _original(prop, i)
               for i in range(prop.GetNumberOfShaderReplacements()))


def _original(prop, i) -> str:
    from vtkmodules.vtkCommonCore import reference

    name, first, text, every = reference(""), reference(False), reference(""), reference(False)
    prop.GetNthShaderReplacement(i, name, first, text, every)
    return str(name)


def fix(prop) -> None:
    """Add the fix to the shader property *prop* (once)."""
    if fixed(prop):
        return
    for was, first, now in _CHANGES:
        prop.AddGeometryShaderReplacement(was, first, now, True)


class WideLines:
    """The fix for everything shown in *window*. It looks again only when a view got or lost something."""

    def __init__(self, window):
        self._window = window
        self._seen: dict = {}  # renderer's address -> when its list of things last changed
        self._done: dict = {}  # the shader properties that have the fix (held, so an address stays theirs)
        self._tag = window.AddObserver("StartEvent", self._before_frame, 30.0)  # before view_shade.py's, at 20

    def _before_frame(self, *_):
        rens = self._window.GetRenderers()
        seen, done = {}, {}
        for i in range(rens.GetNumberOfItems()):
            ren = rens.GetItemAsObject(i)
            props = ren.GetViewProps()
            key, when = ren.__this__, (props.__this__, props.GetMTime())
            if self._seen.get(key) != when:
                actors = ren.GetActors()
                for k in range(actors.GetNumberOfItems()):
                    actor = actors.GetItemAsObject(k)
                    if actor is None:
                        continue
                    prop = actor.GetShaderProperty()
                    if prop.__this__ not in self._done:
                        fix(prop)
                    done[prop.__this__] = prop
            seen[key] = when
        self._seen = seen
        if done:  # (a view not looked at again keeps its own)
            self._done = done if len(self._done) > 4 * max(256, len(done)) else {**self._done, **done}

    def off(self) -> None:
        if self._tag is not None:
            self._window.RemoveObserver(self._tag)
            self._tag = None
