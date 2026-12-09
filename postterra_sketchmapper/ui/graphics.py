"""Graphics quality: how heavily the 3D view and the glass panels are drawn, so the app runs on any PC or laptop.

Three levels, and Automatic (the default), which picks one from the computer at each start:

* **High**: everything as designed. The glass panels follow the 3D view live while it moves (20 times a second),
  smooth edges (FXAA), see-through things sorted exactly (depth peeling, 6 layers), textures up to 8192 px.
* **Balanced**: as High, but the glass panels measure what reading the view costs; where that is slow (most built-in
  graphics: on an Intel UHD 770 it was 88 % of a frame), they keep their picture while the view moves and read it
  again as soon as it stops. 4 depth-peeling layers, textures up to 4096 px. The festive snow and lights stand still:
  moving them kept a whole core busy on built-in graphics, and every click waited for them (only High moves them).
* **Low**, for old or weak graphics, remote desktops, virtual machines and 4 GB computers: solid panels (no glass
  reading the view at all), no FXAA, see-through things simply blended (no depth peeling), textures up to 2048 px,
  at most 1 million scan points drawn, and no festive animation.

Automatic picks Low for software drawing, a remote desktop, a virtual machine, under 6 GB of memory or older Intel HD
graphics; Balanced for built-in graphics or under 10 GB of memory; High for a graphics card. On under 10 GB of memory
textures stay at most 2048 px whatever the level. The choice is in View › Graphics quality, saved as
``graphics/quality``; the environment variable ``POSTTERRA_GRAPHICS`` (high / balanced / low) wins over it, for a
shortcut or a test.

Before the main window is made, :func:`probe` makes one small OpenGL 3.2 context and reads what the driver says
(vendor, renderer, version, largest texture). When no such context can be made, the 3D view could not draw at all:
the window says so instead of crashing (:func:`unsupported_message`).
"""
from __future__ import annotations

import ctypes
import os
import re
import sys
from dataclasses import dataclass, field, replace

LEVELS = ("auto", "high", "balanced", "low")
LABELS = {"auto": "Automatic", "high": "High", "balanced": "Balanced", "low": "Low (old or weak graphics)"}
SETTING = "graphics/quality"
ENV = "POSTTERRA_GRAPHICS"

# what a renderer's name says about it (lower case)
SOFTWARE = ("llvmpipe", "softpipe", "gdi generic", "basic render", "swiftshader", "lavapipe", "software")
VIRTUAL = ("vmware", "svga3d", "virtualbox", "parallels", "hyper-v", "virgl", "qxl", "red hat", "remotefx",
           "microsoft remote", "citrix")
VIRTUAL_MAKERS = ("vmware", "innotek", "virtualbox", "qemu", "xen", "parallels", "bochs", "kvm")


@dataclass(frozen=True)
class Profile:
    """How the 3D view is drawn at one quality level."""
    level: str  # "high" | "balanced" | "low"
    glass: str  # "live" | "adaptive" (live unless reading the view is slow) | "still" | "off" (solid panels)
    fxaa: bool  # smooth edges in one pass over the finished picture
    peels: int  # depth peeling layers for see-through things; 0 = simply blended
    max_texture: int  # px: the longest side of a picture on a model, a sticker or the map in the 3D view
    max_points: int  # scan points drawn at most
    animations: bool  # festive snow and lights
    reason: str = ""  # why Automatic picked it, in plain words ("" when chosen by hand)


PROFILES = {
    "high": Profile("high", "live", True, 6, 8192, 3_000_000, True),
    "balanced": Profile("balanced", "adaptive", True, 4, 4096, 3_000_000, False),
    "low": Profile("low", "off", False, 0, 2048, 1_000_000, False),
}


@dataclass
class Facts:
    """What the computer is: memory, remote desktop, virtual machine and what the OpenGL driver says."""
    ram_gb: float = 0.0
    remote: bool = False
    virtual: bool = False
    gl_ok: bool = True  # an OpenGL 3.2 core context could be made
    vendor: str = ""
    renderer: str = ""
    version: str = ""
    max_texture: int = 0
    notes: list = field(default_factory=list)

    def gpu(self) -> str:
        return " ".join(s for s in (self.renderer or self.vendor, f"(OpenGL {self.version})" if self.version else "")
                        if s)


# ------------------------------------------------------------------ facts about the computer
def memory_gb() -> float:
    """Installed memory in GB (0 when it can't be told)."""
    try:
        if sys.platform == "win32":
            class _Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = _Status()
            st.dwLength = ctypes.sizeof(_Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.ullTotalPhys / 2 ** 30
            return 0.0
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except Exception:
        return 0.0


def remote_session() -> bool:
    """True in a Remote Desktop session (its OpenGL is usually software, and every frame goes over the network)."""
    try:
        return sys.platform == "win32" and bool(ctypes.windll.user32.GetSystemMetrics(0x1000))  # SM_REMOTESESSION
    except Exception:
        return False


def virtual_machine() -> bool:
    """True when the computer's maker says it is a virtual machine (VMware, VirtualBox, QEMU, Hyper-V ...)."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\BIOS") as k:
            maker = str(winreg.QueryValueEx(k, "SystemManufacturer")[0]).lower()
            try:
                product = str(winreg.QueryValueEx(k, "SystemProductName")[0]).lower()
            except OSError:
                product = ""
    except OSError:
        return False
    return any(m in maker for m in VIRTUAL_MAKERS) or "virtual machine" in product


def probe() -> dict:
    """Make one small OpenGL 3.2 core context (as the 3D view will) and read what the driver says. Needs a
    QGuiApplication. Returns {"ok", "vendor", "renderer", "version", "max_texture"}; "ok" is False when no such
    context could be made (no driver, or only OpenGL 1.1 / 2.x)."""
    from PySide6 import QtGui

    out = {"ok": False, "vendor": "", "renderer": "", "version": "", "max_texture": 0}
    try:
        app = QtGui.QGuiApplication.instance()
        if app is None or app.platformName() in ("offscreen", "minimal"):
            out["ok"] = True  # tests and the off-screen self-test draw with whatever there is
            return out
        fmt = QtGui.QSurfaceFormat()
        fmt.setRenderableType(QtGui.QSurfaceFormat.OpenGL)
        fmt.setProfile(QtGui.QSurfaceFormat.CoreProfile)
        fmt.setVersion(3, 2)
        ctx = QtGui.QOpenGLContext()
        ctx.setFormat(fmt)
        if not ctx.create():
            return out
        surface = QtGui.QOffscreenSurface()
        surface.setFormat(ctx.format())
        surface.create()
        if not surface.isValid() or not ctx.makeCurrent(surface):
            return out
        try:
            f = ctx.functions()
            out["vendor"] = str(f.glGetString(0x1F00) or "")
            out["renderer"] = str(f.glGetString(0x1F01) or "")
            out["version"] = str(f.glGetString(0x1F02) or "")
            try:
                out["max_texture"] = int(f.glGetIntegerv(0x0D33))  # GL_MAX_TEXTURE_SIZE
            except Exception:
                pass
            got = ctx.format()
            out["ok"] = (got.majorVersion(), got.minorVersion()) >= (3, 2) and bool(out["version"])
        finally:
            ctx.doneCurrent()
            surface.destroy()
    except Exception:
        pass
    return out


def gather(gl: dict | None = None) -> Facts:
    """The facts for :func:`judge`; *gl* is :func:`probe`'s answer (probed now when not given)."""
    gl = probe() if gl is None else gl
    return Facts(ram_gb=memory_gb(), remote=remote_session(), virtual=virtual_machine(), gl_ok=bool(gl.get("ok")),
                 vendor=gl.get("vendor", ""), renderer=gl.get("renderer", ""), version=gl.get("version", ""),
                 max_texture=int(gl.get("max_texture") or 0))


# ------------------------------------------------------------------ choosing
def _old_intel(name: str) -> bool:
    """Intel HD Graphics before UHD / Iris Xe (2010-2016): OpenGL 3.2 works, but slowly at today's screen sizes."""
    return "intel" in name and "hd graphics" in name and not any(w in name for w in ("uhd", "iris", "arc"))


def _built_in(name: str) -> bool:
    """Graphics built into the processor (sharing the computer's memory) rather than a graphics card. Intel's Arc
    A- and B-series are cards; plain "Arc Graphics" is built into Core Ultra processors."""
    if "intel" in name:
        return re.search(r"\barc(\(tm\))? [ab]\d", name) is None
    return any(w in name for w in ("radeon(tm) graphics", "radeon graphics", "vega", "adreno", "mali", "apple"))


def judge(facts: Facts) -> tuple[str, str]:
    """(level, reason in plain words) that Automatic picks for *facts*."""
    name = f"{facts.vendor} {facts.renderer}".lower()
    if not facts.gl_ok:
        return "low", "the graphics driver offers no OpenGL 3.2"
    if facts.remote:
        return "low", "this is a Remote Desktop session"
    if any(w in name for w in SOFTWARE):
        return "low", "the 3D view is drawn in software (no graphics driver)"
    if facts.virtual or any(w in name for w in VIRTUAL):
        return "low", "this is a virtual machine"
    if 0 < facts.ram_gb < 6:
        return "low", f"the computer has {facts.ram_gb:.0f} GB of memory"
    if _old_intel(name):
        return "low", f"older Intel graphics ({facts.renderer})"
    if _built_in(name):
        return "balanced", f"built-in graphics ({facts.renderer})"
    if 0 < facts.ram_gb < 10:
        return "balanced", f"the computer has {facts.ram_gb:.0f} GB of memory"
    return "high", f"a graphics card ({facts.renderer})" if facts.renderer else "a graphics card"


def choose(level: str, facts: Facts) -> Profile:
    """The profile for a level ("auto" judges *facts*). Textures are also kept within what the driver can hold and,
    on under 10 GB of memory, within 2048 px."""
    level = level if level in LEVELS else "auto"
    reason = ""
    if level == "auto":
        level, reason = judge(facts)
    p = replace(PROFILES[level], reason=reason)
    cap = p.max_texture
    if 0 < facts.ram_gb < 10:
        cap = min(cap, 2048)
    if facts.max_texture > 0:
        cap = min(cap, facts.max_texture)
    return replace(p, max_texture=max(256, cap))


# ------------------------------------------------------------------ the level in use
_facts: Facts | None = None
_current: Profile | None = None


def saved_level() -> str:
    """The level set by hand in View › Graphics quality ("auto" until then); POSTTERRA_GRAPHICS wins."""
    env = os.environ.get(ENV, "").strip().lower()
    if env in LEVELS:
        return env
    try:
        from .store import settings

        value = str(settings().value(SETTING, "auto")).lower()
    except Exception:
        value = "auto"
    return value if value in LEVELS else "auto"


def start(gl: dict | None = None) -> Profile:
    """Find the facts (probing OpenGL once) and the profile in use. Called once before the window is made."""
    global _facts, _current
    _facts = gather(gl)
    _current = choose(saved_level(), _facts)
    return _current


def started() -> bool:
    """True once :func:`start` found the facts (the app's own start; not a test that just makes a window)."""
    return _facts is not None


def facts() -> Facts:
    if _facts is None:
        start()
    return _facts


def current() -> Profile:
    """The profile in use (High until :func:`start` ran, so code used without the window is unchanged)."""
    return _current if _current is not None else PROFILES["high"]


def set_level(level: str) -> Profile:
    """Use and save *level* ("auto", "high", "balanced" or "low")."""
    global _current
    level = level if level in LEVELS else "auto"
    try:
        from .store import settings

        s = settings()
        s.setValue(SETTING, level)
        s.sync()
    except Exception:
        pass
    _current = choose(level, facts() if _facts is not None else Facts())
    return _current


def describe(p: Profile | None = None) -> str:
    """One line for the menu and the status bar: the level and, for Automatic, why."""
    p = p or current()
    name = LABELS[p.level].split(" (")[0]
    return f"{name}: {p.reason}" if p.reason else name


def unsupported_message(f: Facts) -> str:
    """What the window says when the graphics can't draw the 3D view at all."""
    gpu = f.gpu() or "no OpenGL driver was found"
    return ("PostTerra SketchMapper needs graphics with OpenGL 3.2 or newer to draw the 3D view, and this computer's "
            f"graphics offer less ({gpu}).\n\n"
            "• Update the graphics driver from the maker's site (Intel, AMD or NVIDIA), then start the app again.\n"
            "• On a Remote Desktop or a virtual machine, start the app on the computer itself, or turn on its "
            "graphics card for the virtual machine.\n"
            "• Or start \"PostTerra SketchMapper (safe graphics)\", which draws in software: slower, but it works "
            "on any computer.")


# ------------------------------------------------------------------ pictures
def fit_texture(img, limit: int | None = None):
    """*img* (an (h, w, c) uint8 array) made small enough for the profile's texture limit: averaged down by a whole
    factor (sharp and quick), so the texture coordinates still fit. Returned as given when it already fits."""
    import numpy as np

    limit = int(limit or current().max_texture)
    a = np.asarray(img)
    if a.ndim < 2 or max(a.shape[:2]) <= limit:
        return img
    k = -(-max(a.shape[:2]) // limit)  # ceil
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    if h == 0 or w == 0:
        return img
    rest = a.shape[2:]
    small = a[:h, :w].reshape(h // k, k, w // k, k, *rest).mean(axis=(1, 3))
    return np.ascontiguousarray(np.rint(small).astype(a.dtype))


# ------------------------------------------------------------------ the 3D view
def apply_to_renderer(renderer, p: Profile | None = None) -> None:
    """Depth peeling and FXAA on a VTK renderer as the profile says."""
    p = p or current()
    renderer.SetUseFXAA(bool(p.fxaa))
    if p.peels > 0:
        renderer.SetUseDepthPeeling(True)
        renderer.SetMaximumNumberOfPeels(int(p.peels))
        renderer.SetOcclusionRatio(0.0)
    else:
        renderer.SetUseDepthPeeling(False)
