"""Pure-Python architectural 3D light fixtures, Kelvin color temperature, and atmosphere presets.

Zero Qt dependencies and 100% offline. Uses Tanner Helland's blackbody
approximation for physically believable warm/neutral/cool Kelvin lamp colors
and configures native VTK ``vtkLight`` instances for real-time architectural
lighting (Point, Spot, Area/Panel, and LED Strip fixtures).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

RGBFloat = tuple[float, float, float]
RGB255 = tuple[int, int, int]

LIGHT_KINDS: tuple[str, ...] = ("point", "spot", "area", "strip")
LIGHT_KIND_LABELS: dict[str, str] = {
    "point": "Point Light",
    "spot": "Spot Light",
    "area": "Area Panel",
    "strip": "LED Strip",
}

KELVIN_RANGE = (1800.0, 10000.0)
INTENSITY_RANGE = (0.0, 5.0)
CONE_ANGLE_RANGE = (5.0, 120.0)
RANGE_M_RANGE = (1.0, 100.0)

DEFAULT_LIGHTING_PRESET = "Daylight"


def _clamp(value: Any, lo: float, hi: float, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(v):
        return float(default)
    if v < lo:
        return float(lo)
    if v > hi:
        return float(hi)
    return v


def _vec3(value: Any, default: tuple[float, float, float]) -> list[float]:
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        out: list[float] = []
        for i in range(3):
            try:
                v = float(value[i])
            except (TypeError, ValueError):
                v = default[i]
            out.append(v if math.isfinite(v) else default[i])
        return out
    return [float(default[0]), float(default[1]), float(default[2])]


def kelvin_to_rgb255(kelvin: float) -> RGB255:
    """Convert color temperature in Kelvin to ``(R, G, B)`` ints in ``0..255``.

    Uses Tanner Helland's blackbody approximation (accurate across 1000K..40000K).
    """
    k = _clamp(kelvin, 1000.0, 40000.0, 3000.0)
    temp = k / 100.0

    if temp <= 66.0:
        red = 255.0
        green = 99.4708025861 * math.log(max(temp, 1.0)) - 161.1195681661
        if temp <= 19.0:
            blue = 0.0
        else:
            blue = 138.5177312231 * math.log(temp - 10.0) - 305.0447927307
    else:
        red = 329.698727446 * ((temp - 60.0) ** -0.1332047592)
        green = 288.1221695283 * ((temp - 60.0) ** -0.0755148492)
        blue = 255.0

    r = int(round(max(0.0, min(255.0, red))))
    g = int(round(max(0.0, min(255.0, green))))
    b = int(round(max(0.0, min(255.0, blue))))
    return (r, g, b)


def kelvin_to_rgb(kelvin: float) -> RGBFloat:
    """Convert color temperature in Kelvin to normalized ``(r, g, b)`` floats in ``0.0..1.0``."""
    r, g, b = kelvin_to_rgb255(kelvin)
    return (r / 255.0, g / 255.0, b / 255.0)


def kelvin_to_hex(kelvin: float) -> str:
    """Convert color temperature in Kelvin to a ``#rrggbb`` hex string."""
    r, g, b = kelvin_to_rgb255(kelvin)
    return f"#{r:02x}{g:02x}{b:02x}"


@dataclass
class SceneLight:
    """An architectural 3D light fixture placed in the scene."""

    id: str
    name: str
    kind: str = "point"
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 3.0])
    target: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    kelvin: float = 3000.0
    intensity: float = 1.5
    cone_angle: float = 45.0
    range_m: float = 15.0
    enabled: bool = True

    def __post_init__(self) -> None:
        self.id = str(self.id or "").strip() or "light_1"
        raw_kind = str(self.kind or "point").strip().lower()
        self.kind = raw_kind if raw_kind in LIGHT_KINDS else "point"
        self.name = str(self.name or "").strip() or LIGHT_KIND_LABELS[self.kind]
        self.position = _vec3(self.position, (0.0, 0.0, 3.0))
        self.target = _vec3(self.target, (self.position[0], self.position[1], self.position[2] - 3.0))
        self.kelvin = _clamp(self.kelvin, *KELVIN_RANGE, 3000.0)
        self.intensity = _clamp(self.intensity, *INTENSITY_RANGE, 1.5)
        self.cone_angle = _clamp(self.cone_angle, *CONE_ANGLE_RANGE, 45.0)
        self.range_m = _clamp(self.range_m, *RANGE_M_RANGE, 15.0)
        self.enabled = bool(self.enabled)

    @property
    def rgb(self) -> RGBFloat:
        return kelvin_to_rgb(self.kelvin)

    @property
    def rgb255(self) -> RGB255:
        return kelvin_to_rgb255(self.kelvin)

    @property
    def hex_color(self) -> str:
        return kelvin_to_hex(self.kelvin)

    def attenuation_values(self) -> tuple[float, float, float]:
        """Return ``(constant, linear, quadratic)`` VTK attenuation coefficients for ``range_m``."""
        r = max(1.0, float(self.range_m))
        return (1.0, 1.6 / r, 2.5 / (r * r))

    def strip_endpoints(self) -> tuple[list[float], list[float]]:
        """Return ``(start, end)`` endpoints for a linear LED strip fixture."""
        p0 = list(self.position)
        p1 = list(self.target)
        dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        if math.sqrt(dx * dx + dy * dy + dz * dz) < 0.05:
            return ([p0[0] - 1.5, p0[1], p0[2]], [p0[0] + 1.5, p0[1], p0[2]])
        return (p0, p1)

    def copy(self) -> "SceneLight":
        return SceneLight(
            id=self.id,
            name=self.name,
            kind=self.kind,
            position=list(self.position),
            target=list(self.target),
            kelvin=self.kelvin,
            intensity=self.intensity,
            cone_angle=self.cone_angle,
            range_m=self.range_m,
            enabled=self.enabled,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "position": [round(float(c), 4) for c in self.position],
            "target": [round(float(c), 4) for c in self.target],
            "kelvin": round(float(self.kelvin), 1),
            "intensity": round(float(self.intensity), 4),
            "cone_angle": round(float(self.cone_angle), 2),
            "range_m": round(float(self.range_m), 3),
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "SceneLight | None":
        if isinstance(data, cls):
            return data.copy()
        if not isinstance(data, dict):
            return None
        lid = str(data.get("id", "") or "").strip()
        if not lid:
            return None
        kind = str(data.get("kind", "point") or "point").strip().lower()
        name = str(data.get("name", "") or "").strip() or LIGHT_KIND_LABELS.get(kind, "Light")
        return cls(
            id=lid,
            name=name,
            kind=kind,
            position=data.get("position", [0.0, 0.0, 3.0]),
            target=data.get("target", [0.0, 0.0, 0.0]),
            kelvin=data.get("kelvin", 3000.0),
            intensity=data.get("intensity", 1.5),
            cone_angle=data.get("cone_angle", 45.0),
            range_m=data.get("range_m", 15.0),
            enabled=data.get("enabled", True),
        )


@dataclass(frozen=True)
class LightingPreset:
    """Quick architectural atmosphere & lighting environment preset."""

    name: str
    description: str
    sky_top: RGBFloat
    sky_bottom: RGBFloat
    key_color: RGBFloat
    key_intensity: float
    key_direction: tuple[float, float, float]
    fill_color: RGBFloat
    fill_intensity: float
    ambient_brightness: float
    fixture_scale: float
    enables_fixtures: bool


LIGHTING_PRESETS: dict[str, LightingPreset] = {
    "Daylight": LightingPreset(
        name="Daylight",
        description="Bright neutral midday daylight with balanced sky fill",
        sky_top=(0.26, 0.54, 0.88),
        sky_bottom=(0.78, 0.89, 0.98),
        key_color=(1.00, 0.99, 0.96),
        key_intensity=0.95,
        key_direction=(0.60, -0.50, 1.00),
        fill_color=(0.82, 0.89, 0.98),
        fill_intensity=0.42,
        ambient_brightness=1.00,
        fixture_scale=0.80,
        enables_fixtures=True,
    ),
    "Golden Hour": LightingPreset(
        name="Golden Hour",
        description="Warm low-angle afternoon sun with interior lamps glowing",
        sky_top=(0.24, 0.27, 0.50),
        sky_bottom=(0.96, 0.52, 0.28),
        key_color=(1.00, 0.72, 0.42),
        key_intensity=0.76,
        key_direction=(1.00, -0.35, 0.28),
        fill_color=(0.90, 0.72, 0.62),
        fill_intensity=0.28,
        ambient_brightness=0.75,
        fixture_scale=1.15,
        enables_fixtures=True,
    ),
    "Evening Dusk": LightingPreset(
        name="Evening Dusk",
        description="Twilight blue-hour atmosphere where exterior and interior lamps pop",
        sky_top=(0.07, 0.11, 0.24),
        sky_bottom=(0.22, 0.20, 0.38),
        key_color=(0.62, 0.68, 0.90),
        key_intensity=0.26,
        key_direction=(-0.50, 0.60, 0.55),
        fill_color=(0.45, 0.50, 0.72),
        fill_intensity=0.18,
        ambient_brightness=0.42,
        fixture_scale=1.45,
        enables_fixtures=True,
    ),
    "Night Interior": LightingPreset(
        name="Night Interior",
        description="Dark night environment showcasing interior lamps, spots, and LED strips",
        sky_top=(0.03, 0.04, 0.10),
        sky_bottom=(0.07, 0.09, 0.16),
        key_color=(0.55, 0.68, 0.92),
        key_intensity=0.12,
        key_direction=(-0.40, 0.50, 0.80),
        fill_color=(0.35, 0.42, 0.58),
        fill_intensity=0.10,
        ambient_brightness=0.20,
        fixture_scale=1.75,
        enables_fixtures=True,
    ),
}

LIGHTING_PRESET_NAMES: tuple[str, ...] = tuple(LIGHTING_PRESETS.keys())


def normalize_lighting_preset(name: Any) -> str:
    """Resolve *name* to a canonical preset key (defaults to ``'Daylight'``)."""
    raw = str(name or "").strip()
    if raw in LIGHTING_PRESETS:
        return raw
    low = raw.lower()
    for key in LIGHTING_PRESETS:
        if key.lower() == low:
            return key
    return DEFAULT_LIGHTING_PRESET


def _call_if(obj: Any, method: str, *args: Any) -> bool:
    fn = getattr(obj, method, None)
    if callable(fn):
        fn(*args)
        return True
    return False


def configure_vtk_light(
    vtk_light: Any,
    light: SceneLight,
    *,
    intensity_scale: float = 1.0,
    position_override: tuple[float, float, float] | list[float] | None = None,
    focal_override: tuple[float, float, float] | list[float] | None = None,
) -> Any:
    """Apply *light*'s position, target, Kelvin color, cone angle, and attenuation to a ``vtkLight``."""
    pos = position_override if position_override is not None else light.position
    focal = focal_override if focal_override is not None else light.target
    r, g, b = light.rgb
    eff_intensity = max(0.0, float(light.intensity) * max(0.0, float(intensity_scale)))

    _call_if(vtk_light, "SetLightTypeToSceneLight")
    _call_if(vtk_light, "SetPositional", True)
    _call_if(vtk_light, "SetPosition", float(pos[0]), float(pos[1]), float(pos[2]))
    _call_if(vtk_light, "SetFocalPoint", float(focal[0]), float(focal[1]), float(focal[2]))
    _call_if(vtk_light, "SetColor", r, g, b)
    _call_if(vtk_light, "SetIntensity", eff_intensity)
    _call_if(vtk_light, "SetAttenuationValues", *light.attenuation_values())

    if light.kind == "spot":
        _call_if(vtk_light, "SetConeAngle", float(light.cone_angle))
        _call_if(vtk_light, "SetExponent", 8.0)
    elif light.kind == "area":
        _call_if(vtk_light, "SetConeAngle", 82.0)
        _call_if(vtk_light, "SetExponent", 1.5)
    elif light.kind == "strip":
        _call_if(vtk_light, "SetConeAngle", 88.0)
        _call_if(vtk_light, "SetExponent", 1.0)
    else:
        _call_if(vtk_light, "SetConeAngle", 180.0)
        _call_if(vtk_light, "SetExponent", 1.0)

    _call_if(vtk_light, "SetSwitch", 1 if light.enabled else 0)
    return vtk_light


def build_vtk_lights_for_fixture(
    light: SceneLight,
    light_factory: Any,
    *,
    intensity_scale: float = 1.0,
) -> list[Any]:
    """Create and configure one (or three, for linear LED strips) VTK lights for *light*.

    *light_factory* is a zero-arg callable such as ``vtk.vtkLight``.
    """
    if not light.enabled or light.intensity <= 0.0:
        return []
    if light.kind == "strip":
        p0, p1 = light.strip_endpoints()
        out = []
        sub_scale = intensity_scale * 0.45
        for frac in (0.15, 0.50, 0.85):
            px = p0[0] + (p1[0] - p0[0]) * frac
            py = p0[1] + (p1[1] - p0[1]) * frac
            pz = p0[2] + (p1[2] - p0[2]) * frac
            vl = light_factory()
            configure_vtk_light(
                vl,
                light,
                intensity_scale=sub_scale,
                position_override=(px, py, pz),
                focal_override=(px, py, pz - 3.0),
            )
            out.append(vl)
        return out
    vl = light_factory()
    configure_vtk_light(vl, light, intensity_scale=intensity_scale)
    return [vl]
