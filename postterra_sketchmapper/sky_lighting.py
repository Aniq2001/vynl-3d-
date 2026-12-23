"""Zero-AI deterministic 24-hour sky gradient and sun/fill lighting engine.

Pure offline math and smooth circular keyframe interpolation across Night,
Dawn, Morning, Midday, Golden Hour, and Twilight — no external services, no AI,
and no extra dependencies beyond the Python standard library.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

RGB = tuple[float, float, float]

# Quarter-hour presets matching PresentBar's sun slider (q = hour * 4):
# 08:00 (32), 13:00 (52), 18:00 (72), 21:30 (86).
TIME_PRESETS: tuple[tuple[str, int], ...] = (
    ("Morning", 8 * 4),
    ("Noon", 13 * 4),
    ("Sunset", 18 * 4),
    ("Night", 21 * 4 + 2),
)

_MOONLIGHT_INTENSITY = 0.22
_LOW_SUN_ELEVATION_DEG = 12.0


@dataclass(frozen=True)
class SkyState:
    """Interpolated sky backdrop and sun/fill light colours for a time of day."""

    hour: float
    phase: str
    label: str
    sky_top: RGB
    sky_bottom: RGB
    sun_color: RGB
    sun_intensity: float
    fill_color: RGB
    fill_intensity: float
    is_night: bool


@dataclass(frozen=True)
class _Keyframe:
    hour: float
    sky_top: RGB
    sky_bottom: RGB
    sun_color: RGB
    sun_intensity: float
    fill_color: RGB
    fill_intensity: float


_NIGHT_FRAME = dict(
    sky_top=(0.04, 0.06, 0.14),
    sky_bottom=(0.09, 0.12, 0.22),
    sun_color=(0.65, 0.78, 1.00),
    sun_intensity=0.22,
    fill_color=(0.45, 0.55, 0.75),
    fill_intensity=0.28,
)
_DAWN_FRAME = dict(
    sky_top=(0.22, 0.28, 0.48),
    sky_bottom=(0.94, 0.62, 0.44),
    sun_color=(1.00, 0.78, 0.56),
    sun_intensity=0.62,
    fill_color=(0.88, 0.78, 0.82),
    fill_intensity=0.34,
)
_MORNING_FRAME = dict(
    sky_top=(0.32, 0.60, 0.90),
    sky_bottom=(0.76, 0.88, 0.97),
    sun_color=(1.00, 0.97, 0.91),
    sun_intensity=0.85,
    fill_color=(0.82, 0.89, 0.98),
    fill_intensity=0.36,
)
_DAY_FRAME = dict(
    sky_top=(0.26, 0.54, 0.88),
    sky_bottom=(0.78, 0.89, 0.98),
    sun_color=(1.00, 1.00, 1.00),
    sun_intensity=0.95,
    fill_color=(0.80, 0.88, 0.98),
    fill_intensity=0.38,
)
_GOLDEN_FRAME = dict(
    sky_top=(0.24, 0.27, 0.50),
    sky_bottom=(0.96, 0.52, 0.28),
    sun_color=(1.00, 0.68, 0.36),
    sun_intensity=0.78,
    fill_color=(0.95, 0.78, 0.68),
    fill_intensity=0.34,
)
_DUSK_FRAME = dict(
    sky_top=(0.08, 0.12, 0.26),
    sky_bottom=(0.24, 0.22, 0.40),
    sun_color=(0.62, 0.66, 0.88),
    sun_intensity=0.30,
    fill_color=(0.52, 0.54, 0.76),
    fill_intensity=0.28,
)

# Strictly ascending hours on [0.0, 24.0); wraps circularly from 21.0 back to 0.0.
_KEYFRAMES: tuple[_Keyframe, ...] = (
    _Keyframe(0.0, **_NIGHT_FRAME),
    _Keyframe(4.5, **_NIGHT_FRAME),
    _Keyframe(5.5, **_DAWN_FRAME),
    _Keyframe(6.75, **_DAWN_FRAME),
    _Keyframe(8.0, **_MORNING_FRAME),
    _Keyframe(12.5, **_DAY_FRAME),
    _Keyframe(14.5, **_DAY_FRAME),
    _Keyframe(17.75, **_GOLDEN_FRAME),
    _Keyframe(18.5, **_GOLDEN_FRAME),
    _Keyframe(19.5, **_DUSK_FRAME),
    _Keyframe(21.0, **_NIGHT_FRAME),
)


def _clamp01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


def _cosine_blend(t: float) -> float:
    u = _clamp01(t)
    return 0.5 - 0.5 * math.cos(math.pi * u)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_rgb(a: RGB, b: RGB, t: float) -> RGB:
    return (
        _clamp01(_lerp(a[0], b[0], t)),
        _clamp01(_lerp(a[1], b[1], t)),
        _clamp01(_lerp(a[2], b[2], t)),
    )


def _phase_for_hour(hour: float) -> tuple[str, str, bool]:
    """Return ``(phase, label, is_night)`` for a wrapped hour in ``[0, 24)``."""
    if hour < 5.0 or hour >= 20.5:
        return ("night", "Night", True)
    if hour < 7.25:
        return ("dawn", "Dawn", False)
    if hour < 11.0:
        return ("morning", "Morning", False)
    if hour < 16.5:
        return ("day", "Midday", False)
    if hour < 19.0:
        return ("golden", "Golden Hour", False)
    return ("dusk", "Twilight", True)


def _bracket_keyframes(hour: float) -> tuple[_Keyframe, _Keyframe, float]:
    """Find bracketing keyframes around *hour* on the 24-hour circle."""
    frames = _KEYFRAMES
    if hour >= frames[-1].hour:
        k0 = frames[-1]
        k1 = frames[0]
        span = (24.0 - k0.hour) + k1.hour
        t = (hour - k0.hour) / span if span > 0.0 else 0.0
        return k0, k1, t
    for idx in range(len(frames) - 1):
        k0 = frames[idx]
        k1 = frames[idx + 1]
        if k0.hour <= hour < k1.hour:
            span = k1.hour - k0.hour
            t = (hour - k0.hour) / span if span > 0.0 else 0.0
            return k0, k1, t
    return frames[0], frames[0], 0.0


def sky_and_sun_for_time(hour: float, elevation_deg: float | None = None) -> SkyState:
    """Compute the deterministic sky gradient and sun/fill lighting for *hour*.

    *hour* wraps modulo 24.0 smoothly across midnight. When *elevation_deg* is
    provided, ``sun_intensity`` gently attenuates toward moonlight intensity as
    the sun approaches and drops below the horizon (``elevation_deg <= 0``).
    """
    h = float(hour) % 24.0
    k0, k1, raw_t = _bracket_keyframes(h)
    w = _cosine_blend(raw_t)

    sky_top = _lerp_rgb(k0.sky_top, k1.sky_top, w)
    sky_bottom = _lerp_rgb(k0.sky_bottom, k1.sky_bottom, w)
    sun_color = _lerp_rgb(k0.sun_color, k1.sun_color, w)
    sun_intensity = _clamp01(_lerp(k0.sun_intensity, k1.sun_intensity, w))
    fill_color = _lerp_rgb(k0.fill_color, k1.fill_color, w)
    fill_intensity = _clamp01(_lerp(k0.fill_intensity, k1.fill_intensity, w))

    if elevation_deg is not None:
        elev = float(elevation_deg)
        moon_floor = min(sun_intensity, _MOONLIGHT_INTENSITY)
        if elev <= 0.0:
            sun_intensity = moon_floor
        elif elev < _LOW_SUN_ELEVATION_DEG:
            elev_blend = _cosine_blend(elev / _LOW_SUN_ELEVATION_DEG)
            sun_intensity = _clamp01(_lerp(moon_floor, sun_intensity, elev_blend))

    phase, label, is_night = _phase_for_hour(h)
    return SkyState(
        hour=h,
        phase=phase,
        label=label,
        sky_top=sky_top,
        sky_bottom=sky_bottom,
        sun_color=sun_color,
        sun_intensity=sun_intensity,
        fill_color=fill_color,
        fill_intensity=fill_intensity,
        is_night=is_night,
    )


def apply_sky_to_renderer(renderer, state: SkyState) -> None:
    """Apply *state*'s vertical gradient sky directly to a VTK renderer."""
    if renderer is None:
        return
    renderer.SetGradientBackground(True)
    renderer.SetBackground(*state.sky_bottom)
    renderer.SetBackground2(*state.sky_top)


# Scales VTK LightKit intensities (default key=0.75 -> 0.80) so pure white
# (255, 255, 255) roofs/faces render crisp pure white while shaded side walls
# retain balanced neutral light-grey 3D depth with zero yellow/cream cast.
NEUTRAL_LIGHTKIT_SCALE = 0.80 / 0.75


def _iter_renderer_lights(renderer) -> list:
    """Return every light currently attached to a PyVista or raw VTK renderer."""
    if renderer is None:
        return []
    pyvista_lights = getattr(renderer, "lights", None)
    if pyvista_lights is not None:
        try:
            return list(pyvista_lights)
        except TypeError:
            pass
    get_lights = getattr(renderer, "GetLights", None)
    if callable(get_lights):
        collection = get_lights()
        if collection is not None:
            out = []
            collection.InitTraversal()
            while True:
                light = collection.GetNextItem()
                if light is None:
                    break
                out.append(light)
            return out
    return []


def apply_neutral_lightkit(plotter, *, intensity_scale: float = NEUTRAL_LIGHTKIT_SCALE) -> list:
    """Install a pure neutral-white LightKit on *plotter* (zero warm/yellow cast).

    VTK's default LightKit sets ``KeyLightWarmth=0.6`` (diffuse RGB
    ``(1.0, 0.973, 0.902)``) and a cool-tinted fill light, which makes pure
    white ``(255, 255, 255)`` models look creamy yellow. This helper resets
    the plotter to LightKit and forces every light's diffuse, specular, and
    ambient color to ``(1.0, 1.0, 1.0)`` with balanced neutral intensities.
    """
    if plotter is None:
        return []
    remove_all = getattr(plotter, "remove_all_lights", None)
    if callable(remove_all):
        remove_all()
    enable_kit = getattr(plotter, "enable_lightkit", None)
    if callable(enable_kit):
        enable_kit()

    renderer = getattr(plotter, "renderer", None)
    lights = _iter_renderer_lights(renderer)
    scale = float(intensity_scale)
    for light in lights:
        set_color = getattr(light, "SetColor", None)
        if callable(set_color):
            set_color(1.0, 1.0, 1.0)
        set_diffuse = getattr(light, "SetDiffuseColor", None)
        if callable(set_diffuse):
            set_diffuse(1.0, 1.0, 1.0)
        set_specular = getattr(light, "SetSpecularColor", None)
        if callable(set_specular):
            set_specular(1.0, 1.0, 1.0)
        set_ambient = getattr(light, "SetAmbientColor", None)
        if callable(set_ambient):
            set_ambient(1.0, 1.0, 1.0)
        get_int = getattr(light, "GetIntensity", None)
        set_int = getattr(light, "SetIntensity", None)
        if callable(get_int) and callable(set_int) and scale != 1.0:
            set_int(float(get_int()) * scale)
    return lights
