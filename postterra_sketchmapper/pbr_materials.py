"""Pure-Python PBR material properties, presets, and VTK property application.

Zero Qt dependencies and 100% offline. Supports physically based rendering
(roughness, metallic, specular, opacity, bump strength) plus crisp
self-illumination / emissive glow for cove ceilings, LED strips, and lamps,
with clean Phong fallback when a VTK property does not expose PBR methods.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

RGB255 = tuple[int, int, int]
RGBFloat = tuple[float, float, float]

DEFAULT_EMISSIVE_HEX = "#fff2d6"
DEFAULT_EMISSIVE_RGB: RGB255 = (255, 242, 214)

ROUGHNESS_RANGE = (0.0, 1.0)
METALLIC_RANGE = (0.0, 1.0)
SPECULAR_RANGE = (0.0, 1.0)
BUMP_RANGE = (0.0, 1.0)
EMISSIVE_RANGE = (0.0, 2.0)
OPACITY_RANGE = (0.05, 1.0)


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


def parse_rgb255(value: Any, default: RGB255 = DEFAULT_EMISSIVE_RGB) -> RGB255:
    """Parse a hex string ``'#rrggbb'`` or 3-sequence (0..255 or 0..1) into ``(r, g, b)`` ints."""
    if isinstance(value, str):
        s = value.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) == 6:
            try:
                return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
            except ValueError:
                return default
        return default
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            vals = [float(value[i]) for i in range(3)]
        except (TypeError, ValueError):
            return default
        if not all(math.isfinite(v) for v in vals):
            return default
        # Treat all-float values in [0, 1] with at least one fractional entry (or all <= 1.0 floats) carefully:
        # integers are always 0..255; floats strictly <= 1.0 with any float type and max <= 1.0 are 0..1 unless all ints.
        if all(isinstance(value[i], float) for i in range(3)) and max(vals) <= 1.0 and min(vals) >= 0.0:
            return tuple(int(round(max(0.0, min(1.0, v)) * 255.0)) for v in vals)  # type: ignore[return-value]
        return tuple(int(round(max(0.0, min(255.0, v)))) for v in vals)  # type: ignore[return-value]
    return default


def rgb255_to_hex(rgb: RGB255) -> str:
    r, g, b = parse_rgb255(rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb255_to_float(rgb: RGB255) -> RGBFloat:
    r, g, b = parse_rgb255(rgb)
    return (r / 255.0, g / 255.0, b / 255.0)


@dataclass
class PBRProperties:
    """Physically based material finish and self-illumination properties."""

    roughness: float = 0.55
    metallic: float = 0.0
    specular: float = 0.25
    bump_strength: float = 0.0
    emissive_strength: float = 0.0
    emissive_color: RGB255 = DEFAULT_EMISSIVE_RGB
    opacity: float = 1.0
    preset: str = ""

    def __post_init__(self) -> None:
        self.roughness = _clamp(self.roughness, *ROUGHNESS_RANGE, 0.55)
        self.metallic = _clamp(self.metallic, *METALLIC_RANGE, 0.0)
        self.specular = _clamp(self.specular, *SPECULAR_RANGE, 0.25)
        self.bump_strength = _clamp(self.bump_strength, *BUMP_RANGE, 0.0)
        self.emissive_strength = _clamp(self.emissive_strength, *EMISSIVE_RANGE, 0.0)
        self.emissive_color = parse_rgb255(self.emissive_color, DEFAULT_EMISSIVE_RGB)
        self.opacity = _clamp(self.opacity, *OPACITY_RANGE, 1.0)
        self.preset = str(self.preset or "").strip()

    @property
    def emissive_rgb_float(self) -> RGBFloat:
        return rgb255_to_float(self.emissive_color)

    @property
    def emissive_hex(self) -> str:
        return rgb255_to_hex(self.emissive_color)

    def is_default(self) -> bool:
        return (
            abs(self.roughness - 0.55) < 1e-4
            and abs(self.metallic - 0.0) < 1e-4
            and abs(self.specular - 0.25) < 1e-4
            and abs(self.bump_strength - 0.0) < 1e-4
            and abs(self.emissive_strength - 0.0) < 1e-4
            and abs(self.opacity - 1.0) < 1e-4
        )

    def key_tuple(self) -> tuple:
        """Hashable signature for viewport actor cache invalidation."""
        return (
            round(self.roughness, 4),
            round(self.metallic, 4),
            round(self.specular, 4),
            round(self.bump_strength, 4),
            round(self.emissive_strength, 4),
            self.emissive_color,
            round(self.opacity, 4),
        )

    def copy(self) -> "PBRProperties":
        return PBRProperties(
            roughness=self.roughness,
            metallic=self.metallic,
            specular=self.specular,
            bump_strength=self.bump_strength,
            emissive_strength=self.emissive_strength,
            emissive_color=self.emissive_color,
            opacity=self.opacity,
            preset=self.preset,
        )

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "roughness": round(self.roughness, 4),
            "metallic": round(self.metallic, 4),
            "specular": round(self.specular, 4),
            "bump_strength": round(self.bump_strength, 4),
            "emissive_strength": round(self.emissive_strength, 4),
            "emissive_color": list(self.emissive_color),
            "opacity": round(self.opacity, 4),
        }
        if self.preset:
            doc["preset"] = self.preset
        return doc

    @classmethod
    def from_dict(cls, data: Any) -> "PBRProperties":
        if isinstance(data, cls):
            return data.copy()
        if not isinstance(data, dict):
            return cls()
        return cls(
            roughness=data.get("roughness", 0.55),
            metallic=data.get("metallic", 0.0),
            specular=data.get("specular", 0.25),
            bump_strength=data.get("bump_strength", 0.0),
            emissive_strength=data.get("emissive_strength", 0.0),
            emissive_color=data.get("emissive_color", DEFAULT_EMISSIVE_RGB),
            opacity=data.get("opacity", 1.0),
            preset=data.get("preset", ""),
        )


PBR_PRESETS: dict[str, PBRProperties] = {
    "Default Matte": PBRProperties(
        roughness=0.55,
        metallic=0.0,
        specular=0.25,
        bump_strength=0.0,
        emissive_strength=0.0,
        emissive_color=DEFAULT_EMISSIVE_RGB,
        opacity=1.0,
        preset="Default Matte",
    ),
    "Plaster / Stucco": PBRProperties(
        roughness=0.88,
        metallic=0.0,
        specular=0.08,
        bump_strength=0.45,
        emissive_strength=0.0,
        emissive_color=DEFAULT_EMISSIVE_RGB,
        opacity=1.0,
        preset="Plaster / Stucco",
    ),
    "Polished Tile": PBRProperties(
        roughness=0.14,
        metallic=0.05,
        specular=0.75,
        bump_strength=0.10,
        emissive_strength=0.0,
        emissive_color=DEFAULT_EMISSIVE_RGB,
        opacity=1.0,
        preset="Polished Tile",
    ),
    "Glossy Wood": PBRProperties(
        roughness=0.22,
        metallic=0.0,
        specular=0.55,
        bump_strength=0.25,
        emissive_strength=0.0,
        emissive_color=DEFAULT_EMISSIVE_RGB,
        opacity=1.0,
        preset="Glossy Wood",
    ),
    "Brushed Metal": PBRProperties(
        roughness=0.35,
        metallic=0.88,
        specular=0.70,
        bump_strength=0.20,
        emissive_strength=0.0,
        emissive_color=DEFAULT_EMISSIVE_RGB,
        opacity=1.0,
        preset="Brushed Metal",
    ),
    "Chrome / Mirror": PBRProperties(
        roughness=0.05,
        metallic=0.98,
        specular=0.95,
        bump_strength=0.0,
        emissive_strength=0.0,
        emissive_color=DEFAULT_EMISSIVE_RGB,
        opacity=1.0,
        preset="Chrome / Mirror",
    ),
    "Clear Glass": PBRProperties(
        roughness=0.06,
        metallic=0.05,
        specular=0.90,
        bump_strength=0.0,
        emissive_strength=0.0,
        emissive_color=DEFAULT_EMISSIVE_RGB,
        opacity=0.28,
        preset="Clear Glass",
    ),
    "Frosted Glass": PBRProperties(
        roughness=0.42,
        metallic=0.02,
        specular=0.45,
        bump_strength=0.20,
        emissive_strength=0.0,
        emissive_color=DEFAULT_EMISSIVE_RGB,
        opacity=0.58,
        preset="Frosted Glass",
    ),
    "Warm LED Glow (3000K)": PBRProperties(
        roughness=0.30,
        metallic=0.0,
        specular=0.20,
        bump_strength=0.0,
        emissive_strength=1.50,
        emissive_color=(255, 214, 158),
        opacity=1.0,
        preset="Warm LED Glow (3000K)",
    ),
    "Cool LED Glow (6000K)": PBRProperties(
        roughness=0.30,
        metallic=0.0,
        specular=0.20,
        bump_strength=0.0,
        emissive_strength=1.50,
        emissive_color=(232, 244, 255),
        opacity=1.0,
        preset="Cool LED Glow (6000K)",
    ),
}

PBR_PRESET_NAMES: tuple[str, ...] = tuple(PBR_PRESETS.keys())


def get_pbr_preset(name: str) -> PBRProperties:
    """Return a mutable copy of the named preset (falls back to Default Matte)."""
    if name in PBR_PRESETS:
        return PBR_PRESETS[name].copy()
    low = str(name or "").strip().lower()
    for k, v in PBR_PRESETS.items():
        if k.lower() == low:
            return v.copy()
    return PBR_PRESETS["Default Matte"].copy()


def pbr_key_surface(kind: str) -> str:
    return f"surface:{str(kind).strip().lower()}"


def pbr_key_building(bid: int, kind: str | None = None, face_key: str | None = None) -> str:
    if face_key:
        return f"building:{int(bid)}:face:{face_key}"
    if kind:
        return f"building:{int(bid)}:{str(kind).strip().lower()}"
    return f"building:{int(bid)}"


def pbr_key_model(mid: int) -> str:
    return f"model:{int(mid)}"


def _call_if(obj: Any, method: str, *args: Any) -> bool:
    fn = getattr(obj, method, None)
    if callable(fn):
        fn(*args)
        return True
    return False


def apply_pbr_to_vtk_property(
    prop: Any,
    pbr: PBRProperties | dict[str, Any] | None,
    *,
    use_pbr_interpolation: bool = True,
) -> dict[str, Any]:
    """Configure a VTK ``vtkProperty`` (or mock) from *pbr*.

    Uses VTK PBR interpolation (``SetInterpolationToPBR``, ``SetMetallic``,
    ``SetRoughness``) when available, with a clean Phong specular/diffuse/ambient
    fallback, and applies crisp self-illumination / emissive glow when
    ``emissive_strength > 0`` so cove ceilings, LED strips, and lamps visibly glow.
    """
    mat = PBRProperties.from_dict(pbr) if pbr is not None else PBRProperties()
    if prop is None:
        return {"mode": "none", "roughness": mat.roughness, "metallic": mat.metallic,
                "emissive_strength": mat.emissive_strength, "opacity": mat.opacity}

    _call_if(prop, "SetOpacity", float(mat.opacity))

    has_pbr = bool(
        use_pbr_interpolation
        and callable(getattr(prop, "SetInterpolationToPBR", None))
        and callable(getattr(prop, "SetMetallic", None))
        and callable(getattr(prop, "SetRoughness", None))
    )

    # Effective roughness incorporates subtle micro-roughness from bump_strength when no normal map is bound.
    eff_roughness = _clamp(mat.roughness + 0.12 * mat.bump_strength * (1.0 - mat.roughness), 0.0, 1.0, mat.roughness)
    spec_power = max(2.0, 2.0 + ((1.0 - eff_roughness) ** 2) * 126.0)
    spec_coef = _clamp(mat.specular + 0.35 * mat.metallic, 0.0, 1.0, mat.specular)
    diffuse_coef = _clamp(0.85 - 0.30 * mat.metallic, 0.25, 0.95, 0.85)
    ambient_coef = _clamp(0.25 + 0.10 * (1.0 - eff_roughness) * mat.metallic, 0.12, 0.45, 0.25)

    if mat.emissive_strength > 0.0:
        er, eg, eb = mat.emissive_rgb_float
        strength = float(mat.emissive_strength)
        # Boost glow color gently toward bright self-lit tone at higher strengths.
        boost = min(1.0, 0.65 + 0.35 * min(strength, 2.0) / 2.0)
        glow_rgb = (
            min(1.0, er * boost + (1.0 - boost) * 0.25 * min(strength, 1.0)),
            min(1.0, eg * boost + (1.0 - boost) * 0.25 * min(strength, 1.0)),
            min(1.0, eb * boost + (1.0 - boost) * 0.25 * min(strength, 1.0)),
        )
        if has_pbr:
            _call_if(prop, "SetInterpolationToPBR")
            _call_if(prop, "SetMetallic", float(mat.metallic))
            _call_if(prop, "SetRoughness", float(eff_roughness))
            _call_if(prop, "SetEmissiveFactor", er * strength, eg * strength, eb * strength)
        else:
            _call_if(prop, "SetInterpolationToPhong")

        # Ambient + unlit glow ensures cove lights, LED strips, and lamp shades visibly glow in dark scenes.
        em_ambient = min(1.0, 0.45 + 0.55 * min(strength, 1.0))
        _call_if(prop, "SetAmbient", em_ambient)
        _call_if(prop, "SetAmbientColor", *glow_rgb)
        _call_if(prop, "SetDiffuse", max(0.05, 0.45 * max(0.0, 1.0 - 0.5 * strength)))
        _call_if(prop, "SetSpecular", spec_coef * 0.3)
        if strength >= 0.85:
            # Self-lit surface: immune to dark ambient/night dimming
            _call_if(prop, "SetColor", *glow_rgb)
            _call_if(prop, "SetLighting", False)
            mode = "emissive_unlit"
        else:
            _call_if(prop, "SetLighting", True)
            mode = "emissive_lit"
        return {
            "mode": mode,
            "roughness": eff_roughness,
            "metallic": mat.metallic,
            "specular": spec_coef,
            "emissive_strength": strength,
            "emissive_rgb": glow_rgb,
            "opacity": mat.opacity,
        }

    # Standard (non-emissive) PBR or Phong material
    _call_if(prop, "SetLighting", True)
    _call_if(prop, "SetAmbientColor", 1.0, 1.0, 1.0)
    _call_if(prop, "SetEmissiveFactor", 0.0, 0.0, 0.0)

    if has_pbr:
        _call_if(prop, "SetInterpolationToPBR")
        _call_if(prop, "SetMetallic", float(mat.metallic))
        _call_if(prop, "SetRoughness", float(eff_roughness))
        # Also populate Phong coefficients cleanly for consistent fallback / shading
        _call_if(prop, "SetAmbient", ambient_coef)
        _call_if(prop, "SetDiffuse", diffuse_coef)
        _call_if(prop, "SetSpecular", spec_coef)
        _call_if(prop, "SetSpecularPower", spec_power)
        mode = "pbr"
    else:
        _call_if(prop, "SetInterpolationToPhong")
        _call_if(prop, "SetAmbient", ambient_coef)
        _call_if(prop, "SetDiffuse", diffuse_coef)
        _call_if(prop, "SetSpecular", spec_coef)
        _call_if(prop, "SetSpecularPower", spec_power)
        mode = "phong"

    return {
        "mode": mode,
        "roughness": eff_roughness,
        "metallic": mat.metallic,
        "specular": spec_coef,
        "emissive_strength": 0.0,
        "opacity": mat.opacity,
    }


def reset_vtk_property_default(prop: Any) -> None:
    """Restore SketchMapper's default non-PBR actor lighting properties."""
    if prop is None:
        return
    _call_if(prop, "SetLighting", True)
    _call_if(prop, "SetInterpolationToGouraud")
    _call_if(prop, "SetEmissiveFactor", 0.0, 0.0, 0.0)
    _call_if(prop, "SetAmbientColor", 1.0, 1.0, 1.0)
    _call_if(prop, "SetAmbient", 0.25)
    _call_if(prop, "SetDiffuse", 0.85)
    _call_if(prop, "SetSpecular", 0.0)
    _call_if(prop, "SetOpacity", 1.0)
