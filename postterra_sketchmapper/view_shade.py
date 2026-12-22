"""Fog that grows with distance, and the sun's shadow on everything, in the 3D views. No Qt here.

Both are a few lines added to the little programs (shaders) that VTK gives the graphics card for every surface, so they
work on walls, models with pictures, the ground, the map and scan points alike, and cost next to nothing while the view
turns. All the surfaces of the design share ONE ``vtkShaderProperty``: one set of numbers to keep right, however many
surfaces there are. Turned off, every surface gets a plain shader property back and the picture is exactly the old one.

* Fog: a pixel nearer than *start* is untouched, farther than *end* it is the fog's colour, and in between it fades.
  The distance is from the eye to that very pixel. A parallel view has no eye, so it has no fog.
* Shadow: :class:`SunMap` draws the casters once as the sun sees them (a picture of depths, only made again when the
  sun or the design changes). A pixel is in the shade when something in that picture stands nearer the sun. This is the
  same sum as sun_study.py's, which draws its pictures slowly and exactly; tests compare the two.

Where a pixel is in space is worked out from ``gl_FragCoord``, which every surface, line and point has.
"""
from __future__ import annotations

import numpy as np

from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkRenderingCore import vtkTexture
from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLShaderProperty

from . import depth_order, wide_lines

MAP = 2048  # pixels each way of the sun's picture
MAX_TRIANGLES = 2_500_000  # more than this: the simple ground shadow stays
CARRIER = "coatNormalTex"  # VTK hands a texture of this name to the program of every surface and does not draw it
SUN_LIGHT, FILL_LIGHT, AMBIENT, DIFFUSE = 0.85, 0.35, 0.25, 0.85  # as gui.apply_sun lights the design

_PLACE = """
  vec2 ptN = (gl_FragCoord.xy - ptView.xy) / ptView.zw * 2.0 - 1.0;
  float ptW = ptLens.w > 0.5 ? 1.0 : 1.0 / gl_FragCoord.w;
  float ptZ = ptLens.w > 0.5 ? -mix(ptLens.y, ptLens.z, gl_FragCoord.z) : -ptW;
  vec3 ptP = vec3((ptN.x * ptW - ptProj.y * ptZ - ptProjB.x) / ptProj.x,
                  (ptN.y * ptW - ptProj.w * ptZ - ptProjB.y) / ptProj.z, ptZ);
"""
_SHADE = """
  if (ptSun.w > 0.0) {
    vec3 ptF = cross(dFdx(ptP), dFdy(ptP));
    float ptFl = length(ptF);
    float ptSunny = ptFl > 0.0 ? max(0.0, dot(ptF / ptFl, ptSun.xyz) * (dot(ptF, ptP) > 0.0 ? -1.0 : 1.0)) : 1.0;
    float ptEye = ptFl > 0.0 ? abs(dot(ptF / ptFl, normalize(ptP))) : 1.0;
    vec4 ptS = ptToSun * vec4(ptP, 1.0);
    float ptDark = 0.0;
    if (ptSunny > 0.0 && ptS.x > 0.0 && ptS.y > 0.0 && ptS.x < 1.0 && ptS.y < 1.0) {
      for (int i = 0; i < 4; ++i) {
        vec2 ptO = vec2(i == 0 || i == 2 ? -0.375 : 0.375, i < 2 ? -0.375 : 0.375) / ptMap.x;
        float ptQ = dot(texture(CARRIER, ptS.xy + ptO).rgb, vec3(1.0, 1.0 / 255.0, 1.0 / 65025.0));
        ptDark += ptS.z - ptMap.y > (ptQ > 1.0039 ? 2.0 : ptQ) ? 0.25 : 0.0;  // 2: nothing there (white)
      }
      float ptBase = ptMap.z + ptMap.w * ptEye;
      ptDark *= ptSun.w * (1.0 - ptBase / (ptBase + ptLit * ptSunny));
      gl_FragData[0].rgb *= 1.0 - ptDark;
    }
  }
"""
_FOG = """
  if (ptFog.z > 0.0) {
    float ptFar = clamp((length(ptP) - ptFog.x) / max(ptFog.y - ptFog.x, 1e-6), 0.0, 1.0) * ptFog.z;
    gl_FragData[0].rgb = mix(gl_FragData[0].rgb, mix(ptFogLow.rgb, ptFogTop.rgb, ptN.y * 0.5 + 0.5), ptFar);
  }
"""


def _rows(m) -> np.ndarray:
    return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])


class SunMap:
    """The depths the sun sees. ``make`` draws them; *texture* and *to_sun* (world -> x, y, depth, each 0 to 1) are
    what the shading reads."""

    def __init__(self, size: int = MAP):
        self.size = int(size)
        self.texture = None
        self.to_sun = np.eye(4)
        self.bias = 0.0
        self._plotter = None

    def make(self, V, F, sun) -> bool:
        """The triangles (V, F) seen from direction *sun*. False when there is nothing to draw."""
        import pyvista as pv

        from .sun_study import _depth_actor, _pixels

        V, F = np.asarray(V, float).reshape(-1, 3), np.asarray(F, np.int64).reshape(-1, 3)
        s = np.asarray(sun, float)
        s = s / max(float(np.linalg.norm(s)), 1e-12)
        if not len(F) or not np.all(np.isfinite(V)):
            return False
        side = np.cross((0.0, 1.0, 0.0) if abs(s[2]) > 0.95 else (0.0, 0.0, 1.0), s)
        side /= np.linalg.norm(side)
        up = np.cross(s, side)
        turn = np.vstack([side, up, -s])  # x, y on the sun's picture, and how far from the sun
        used = np.zeros(len(V), bool)
        used[F.ravel()] = True
        P = V @ turn.T
        lo, hi = P[used].min(0), P[used].max(0)
        span = np.maximum(hi - lo, 1e-3)
        room = 4.0 / self.size  # a lit rim round the casters
        scale = np.array([(1 - 2 * room) / span[0], (1 - 2 * room) / span[1], 0.98 / span[2]])
        shift = np.array([room, room, 0.01]) - lo * scale
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = turn * scale[:, None], shift
        P = P * scale + shift
        if self._plotter is None:
            p = pv.Plotter(off_screen=True, window_size=(self.size, self.size), lighting="none")
            p.render_window.SetMultiSamples(0)
            p.set_background("white")
            cam = p.camera
            cam.SetParallelProjection(True)
            cam.SetFocalPoint(0.5, 0.5, 0.0)
            cam.SetPosition(0.5, 0.5, -1.0)
            cam.SetViewUp(0.0, 1.0, 0.0)
            cam.SetParallelScale(0.5)
            self._plotter = p
        p = self._plotter
        p.clear_actors()
        # the camera looks along +z with y up, so its right is -x: the picture is turned round below
        _depth_actor(p, pv.PolyData.from_regular_faces(P, F))
        p.camera.SetClippingRange(1.0, 2.0)
        p.render_window.Render()
        z = _depths(_pixels(p))
        p.clear_actors()  # the design in one piece, here and on the graphics card: not needed any more
        # in the shade = farther than everything the sun sees round it (3 x 3), as in sun_study: a slanted wall never
        # shades itself, however low the sun
        for axis in (0, 1):
            a = np.moveaxis(z.copy(), axis, 0)
            b = np.moveaxis(z, axis, 0)
            np.maximum(b[1:], a[:-1], out=b[1:])
            np.maximum(b[:-1], a[1:], out=b[:-1])
        self.to_sun = m
        self.bias = 0.01 * scale[2] + 2e-6  # 1 cm
        self._hand_over(z)
        return True

    def _hand_over(self, z):
        from vtkmodules.util.numpy_support import numpy_to_vtk

        n = self.size
        data = vtkImageData()
        data.SetDimensions(n, n, 1)
        # the depth in red, green and blue again, a byte for each, as it was drawn: a quarter of what numbers take
        k = z.ravel()
        r = np.minimum(k // 65025, 255)
        k = k - r * 65025
        g = np.minimum(k // 255, 255)
        rgb = np.empty((n * n, 3), np.uint8)
        rgb[:, 0], rgb[:, 1], rgb[:, 2] = r, g, k - g * 255
        data.GetPointData().SetScalars(numpy_to_vtk(rgb, deep=True))
        if self.texture is None:
            t = vtkTexture()
            t.SetColorModeToDirectScalars()
            t.RepeatOff()
            t.InterpolateOff()
            t.MipmapOff()
            self.texture = t
        self.texture.SetInputData(data)

    def close(self):
        if self._plotter is not None:
            try:
                self._plotter.close()
            except Exception:  # noqa: BLE001
                pass
            self._plotter = None
        self.texture = None


def _depths(rgb) -> np.ndarray:
    """sun_study._depths in whole steps of 1 / 16581375, turned left to right; white (nothing there) is the most."""
    a = rgb[:, ::-1]
    k = a[..., 0].astype(np.int32)
    for i in (1, 2):
        k *= 255
        k += a[..., i]
    return k


def actor_mesh(actor, cut: bool = True):
    """(vertices in the drawing, triangles) of a drawn surface, without what a section takes off it (*cut*); or None."""
    from vtkmodules.util.numpy_support import vtk_to_numpy

    mapper = actor.GetMapper()
    data = mapper.GetInput() if mapper is not None else None
    if data is None or not hasattr(data, "GetPolys") or not data.GetNumberOfPolys():
        return None
    polys = data.GetPolys()
    off, con = vtk_to_numpy(polys.GetOffsetsArray()), vtk_to_numpy(polys.GetConnectivityArray())
    if len(con) != 3 * (len(off) - 1) or not np.all(np.diff(off) == 3):
        return None
    V = vtk_to_numpy(data.GetPoints().GetData()).astype(float)
    F = con.reshape(-1, 3).astype(np.int64)
    m = actor.GetMatrix()
    if not m.IsIdentity():
        m = _rows(m)
        V = V @ m[:3, :3].T + m[:3, 3]
    planes = mapper.GetClippingPlanes()
    if planes is not None and cut:
        for i in range(planes.GetNumberOfItems()):
            pl = planes.GetItem(i)
            away = (V - np.array(pl.GetOrigin())) @ np.array(pl.GetNormal()) < 0
            F = F[~away[F].all(axis=1)]
    return V, F


class ViewShade:
    """Fog and sun shadow on the renderers of one render window. Set :attr:`fog`, call :meth:`set_shadow`, then
    :meth:`sync`; after that it looks after itself before every frame (new surfaces get it too)."""

    def __init__(self, window, wanted=lambda ren: True):
        self._window = window
        self._wanted = wanted  # which renderers show the design with an eye (not the plan views, not the axes)
        self.fog = None  # {"start", "end" (metres), "low", "top" (colours 0..1 at the bottom and top of the view)}
        self.sun_map = None
        self.sun = None
        self.strength = 1.0
        self.skip: set = set()  # addresses of props that are never shaded (the sky, a photo behind the design)
        self.no_receive: set = set()  # actors that stay out of the shade
        self._prop = self._fog_prop = None
        self._key = None
        self._tag = None
        self._tags: dict = {}  # renderer's address -> (renderer, tag)
        self._held: dict = {}  # actor's address -> (actor, its own shader property, only lines)
        self._room = 64  # with more than this many held, those that are gone are looked for

    # ---- what is on
    @property
    def active(self) -> bool:
        return self.fog is not None or self.sun_map is not None

    def set_fog(self, start=None, end=None, low=(1, 1, 1), top=None, sky: bool = False) -> None:
        """None: no fog. *sky*: things fade into the background that each view has behind them."""
        if start is None:
            self.fog = None
        else:
            self.fog = {"start": float(start), "end": max(float(end), float(start) + 1e-3), "low": tuple(low),
                        "top": tuple(low if top is None else top), "sky": bool(sky)}
        self.sync()

    def set_shadow(self, sun_map=None, sun=None, strength: float = 1.0) -> None:
        """Shade by *sun_map* with the sun in direction *sun*; None: no shadow."""
        self.sun_map = sun_map if sun_map is not None and sun_map.texture is not None else None
        if sun is not None:
            s = np.asarray(sun, float)
            self.sun = s / np.linalg.norm(s)
        self.strength = min(1.0, max(0.0, float(strength)))
        self.sync()

    def sync(self) -> None:
        key = (self.fog is not None, self.sun_map is not None)
        if key != self._key:
            self._let_go()
            self._key = key
            if self.active:
                self._prop, self._fog_prop = self._program(*key), self._program(key[0], False)
        if self.active and self._tag is None:
            self._tag = self._window.AddObserver("StartEvent", self._watch, 20.0)
        elif not self.active and self._tag is not None:
            self._window.RemoveObserver(self._tag)
            self._tag = None
        if self.active:
            self._watch()

    def off(self) -> None:
        self.fog = self.sun_map = None
        self.sync()

    def _program(self, fog: bool, shade: bool):
        prop = vtkOpenGLShaderProperty()
        wide_lines.fix(prop)  # the lines that share it stay thin near the eye
        depth_order.fix(prop)  # and a plain wall stays behind a painted one in the same place
        if fog or shade:
            code = "//VTK::TCoord::Impl\n" + _PLACE + (_SHADE.replace("CARRIER", CARRIER) if shade else "") \
                + (_FOG if fog else "")
            prop.AddFragmentShaderReplacement("//VTK::TCoord::Impl", True, code, False)
            u = prop.GetFragmentCustomUniforms()
            for name in self._names(fog, shade):
                u.SetUniform4f(name, [0.0, 0.0, 0.0, 0.0])
            if shade:
                u.SetUniformf("ptLit", SUN_LIGHT * DIFFUSE)
                u.SetUniformMatrix4x4("ptToSun", [0.0] * 16)
        return prop

    @staticmethod
    def _names(fog, shade):
        return ("ptView", "ptLens", "ptProj", "ptProjB", *(("ptFog", "ptFogLow", "ptFogTop") if fog else ()),
                *(("ptSun", "ptMap") if shade else ()))

    # ---- before each frame
    def _renderers(self):
        rens = self._window.GetRenderers()
        return [rens.GetItemAsObject(i) for i in range(rens.GetNumberOfItems())]

    def _watch(self, *_):
        there = {r.__this__: r for r in self._renderers()}
        for key in [k for k in self._tags if k not in there]:
            ren, tag = self._tags.pop(key)
            ren.RemoveObserver(tag)
        for key, ren in there.items():
            if key not in self._tags:
                self._tags[key] = (ren, ren.AddObserver("StartEvent", self._before_frame, 1.0))
            if self._wanted(ren):
                self._hold(ren)

    def _hold(self, ren):
        """Every surface in *ren* shares the program."""
        again = False
        for actor in _actors(ren):
            key = actor.__this__
            if key in self.skip:
                continue
            held = self._held.get(key)
            lines = _only_lines(actor) if held is None else held[2]
            mine = self._fog_prop if lines or key in self.no_receive else self._prop
            now = actor.GetShaderProperty()
            if now is mine:
                continue
            if now is not self._prop and now is not self._fog_prop:
                wide_lines.fix(now)  # its own again when this is off
                depth_order.fix(now)
                self._held[key] = (actor, now, lines)
            else:
                again = True
            actor.SetShaderProperty(mine)
            if self.sun_map is not None and mine is self._prop:
                actor.GetProperty().SetTexture(CARRIER, self.sun_map.texture)
            elif self.sun_map is not None:
                actor.GetProperty().RemoveTexture(CARRIER)
        if again:  # it was drawn with the other program: see _let_go
            for prop in (self._prop, self._fog_prop):
                prop.Modified()
        if len(self._held) > self._room:
            self.forget_gone()

    def forget_gone(self) -> None:
        """Surfaces that are in no view any more go: each one held here keeps its mesh and its picture in memory."""
        there = {a.__this__ for ren in self._renderers() for a in _actors(ren)}
        for key in [k for k in self._held if k not in there]:
            self._give_back(self._held.pop(key))  # (it may be shown again)
        self._room = 2 * len(self._held) + 64

    @staticmethod
    def _give_back(held) -> None:
        actor, own, _lines = held
        actor.SetShaderProperty(own)
        own.Modified()  # else VTK keeps the program it has: it only looks at the property's time
        actor.GetProperty().RemoveTexture(CARRIER)

    def _let_go(self):
        for held in self._held.values():
            self._give_back(held)
        self._held = {}
        for ren, tag in self._tags.values():
            ren.RemoveObserver(tag)
        self._tags = {}

    def _before_frame(self, ren, _event):
        on = self._wanted(ren)
        cam = ren.GetActiveCamera()
        size, origin = ren.GetSize(), ren.GetOrigin()
        near, far = cam.GetClippingRange()
        P = _rows(cam.GetProjectionTransformMatrix(ren.GetTiledAspectRatio(), -1.0, 1.0))
        flat = bool(cam.GetParallelProjection())
        values = {"ptView": (origin[0], origin[1], max(1, size[0]), max(1, size[1])),
                  "ptLens": (0.0, near, far, 1.0 if flat else 0.0),
                  "ptProj": (P[0, 0], P[0, 2], P[1, 1], P[1, 2]), "ptProjB": (P[0, 3], P[1, 3], 0.0, 0.0)}
        if self.fog is not None:
            f = self.fog
            values["ptFog"] = (f["start"], f["end"], 1.0 if on and not flat else 0.0, 0.0)
            low, top = f["low"], f["top"]
            if f["sky"]:
                low = ren.GetBackground()
                top = ren.GetBackground2() if ren.GetGradientBackground() else low
            values["ptFogLow"], values["ptFogTop"] = (*low, 1.0), (*top, 1.0)
        to_sun = None
        if self.sun_map is not None:
            view = _rows(cam.GetViewTransformMatrix())
            values["ptSun"] = (*(view[:3, :3] @ self.sun), self.strength if on else 0.0)
            values["ptMap"] = (float(self.sun_map.size), self.sun_map.bias, AMBIENT, FILL_LIGHT * DIFFUSE)
            to_sun = self.sun_map.to_sun @ np.linalg.inv(view)
        for prop, shade in ((self._prop, self.sun_map is not None), (self._fog_prop, False)):
            if prop is None or not (shade or self.fog is not None):
                continue
            u = prop.GetFragmentCustomUniforms()
            for name in self._names(self.fog is not None, shade):
                u.SetUniform4f(name, [float(v) for v in values[name]])
            if shade and to_sun is not None:
                u.SetUniformMatrix4x4("ptToSun", [float(v) for v in to_sun.T.ravel()])


def _only_lines(actor) -> bool:
    """A grid or the edges: the shade on the surface under a line is enough."""
    mapper = actor.GetMapper()
    data = mapper.GetInputDataObject(0, 0) if mapper is not None and mapper.GetNumberOfInputConnections(0) else None
    return data is not None and hasattr(data, "GetLines") and data.GetNumberOfLines() > 0 \
        and not data.GetNumberOfPolys() and not data.GetNumberOfStrips()


def _actors(ren) -> list:
    coll = ren.GetActors()
    return [a for a in (coll.GetItemAsObject(i) for i in range(coll.GetNumberOfItems())) if a is not None]


_works = None


def works(again: bool = False) -> tuple[bool, str]:
    """(True, "") when this computer's graphics draws both as it should, else (False, why): tried once on a small
    picture that is never shown."""
    global _works
    if _works is None or again:
        _works = _try()
    return _works


def _try() -> tuple[bool, str]:
    import pyvista as pv

    p = sun = None
    try:
        p = pv.Plotter(off_screen=True, window_size=(120, 90), lighting="none")
        p.set_background("white")
        box = pv.Box((-1, 1, -1, 1, 0, 4)).triangulate()
        p.add_mesh(box, color="white", lighting=False)
        p.add_mesh(pv.Plane(i_size=60, j_size=60), color="white", lighting=False)
        p.camera_position = [(0, -14, 14), (0, 0, 0), (0, 0, 1)]
        shade, sun = ViewShade(p.render_window), SunMap(256)
        if not sun.make(box.points, box.faces.reshape(-1, 4)[:, 1:], (-1.0, 0.0, 1.0)):
            return False, "the test shadow could not be drawn"
        shade.set_shadow(sun, (-1.0, 0.0, 1.0), 1.0)
        p.render()
        img = np.asarray(p.screenshot(return_img=True))[..., :3].astype(int)
        left, right = img[40:50, 20:40].mean(), img[40:50, 66:74].mean()
        shade.set_shadow(None)
        shade.set_fog(1.0, 2.0, (1.0, 0.0, 0.0))
        p.render()
        red = np.asarray(p.screenshot(return_img=True))[60, 60, :3].astype(int)
        shade.off()
    except Exception as e:  # noqa: BLE001 - any failure means "this computer cannot"
        return False, str(e).strip().split("\n")[0] or type(e).__name__
    finally:
        if sun is not None:
            sun.close()
        if p is not None:
            p.close()
    if left < 250 or right > 0.8 * left:
        return False, "the test shadow came out wrong"
    if red[0] < 250 or red[1] > 5:
        return False, "the test fog came out wrong"
    return True, ""


def merge(meshes) -> tuple:
    """One (V, F) of many."""
    V, F, n = [], [], 0
    for mesh in meshes:
        if mesh is None:
            continue
        v, f = mesh
        if len(f):
            V.append(v)
            F.append(f + n)
            n += len(v)
    return (np.vstack(V), np.vstack(F)) if V else (np.zeros((0, 3)), np.zeros((0, 3), np.int64))


def light_share(sunny: float, eye: float = 1.0) -> float:
    """How much of a surface's light is left in the shade (what the shading works out for each pixel): *sunny* is the
    cosine between the surface and the sun, *eye* between it and the view. For tests."""
    base = AMBIENT + FILL_LIGHT * DIFFUSE * eye
    return base / (base + SUN_LIGHT * DIFFUSE * max(0.0, sunny))


def copy_to(shade: ViewShade | None, window) -> ViewShade | None:
    """The same fog and shadow in another window that shows the same surfaces; end with its ``off()``."""
    if shade is None or not shade.active:
        return None
    new = ViewShade(window)
    new.fog, new.sun_map, new.sun, new.strength = shade.fog, shade.sun_map, shade.sun, shade.strength
    new.skip, new.no_receive = shade.skip, shade.no_receive
    new.sync()
    return new


def of(win) -> ViewShade:
    """The main window's one ViewShade (made when first asked for): the 3D views and the left side of Compare, never
    the plan views."""
    shade = getattr(win, "_view_shade", None)
    if shade is None:
        def wanted(ren):
            at = ren.__this__
            if any(v.renderer.__this__ == at and not win._is_plan(v) for v in win.order):
                return True
            compare = getattr(win, "compare", None)
            return compare is not None and compare.active and compare.renderer.__this__ == at

        shade = win._view_shade = ViewShade(win.plotter.ren_win, wanted)
        soft = getattr(win, "_ml_shade", None)
        if soft is not None:
            shade.skip.add(soft.sky.actor.__this__)
    return shade
