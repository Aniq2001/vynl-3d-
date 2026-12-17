"""Model display units: pure-Python length and area formatting and conversion.

Internal coordinates across SketchMapper are always metres (Z-up). This module formats
metres and square metres into the project's chosen display unit mode without altering
any stored geometry.
"""
from __future__ import annotations

import math

FOOT_M = 0.3048
INCH_M = 0.0254
SQFT_PER_SQM = 1.0 / (FOOT_M * FOOT_M)

DEFAULT_UNIT = "m"
UNIT_MODES: tuple[str, ...] = ("m", "cm", "mm", "ft_in", "ft")
UNIT_LABELS: dict[str, str] = {
    "m": "Metres (m)",
    "cm": "Centimetres (cm)",
    "mm": "Millimetres (mm)",
    "ft_in": "Architectural (ft-in)",
    "ft": "Decimal Feet (ft)",
}


def normalize_unit(unit: str | None) -> str:
    """Return a canonical display unit code from UNIT_MODES, defaulting to 'm'."""
    if not isinstance(unit, str):
        return DEFAULT_UNIT
    key = unit.strip().lower()
    if key in UNIT_MODES:
        return key
    aliases = {
        "meter": "m",
        "meters": "m",
        "metre": "m",
        "metres": "m",
        "centimeter": "cm",
        "centimeters": "cm",
        "centimetre": "cm",
        "centimetres": "cm",
        "millimeter": "mm",
        "millimeters": "mm",
        "millimetre": "mm",
        "millimetres": "mm",
        "feet": "ft",
        "foot": "ft",
        "architectural": "ft_in",
        "imperial": "ft_in",
        "ft-in": "ft_in",
        "ft/in": "ft_in",
    }
    return aliases.get(key, DEFAULT_UNIT)


def to_unit(metres: float, unit: str = DEFAULT_UNIT) -> float:
    """Convert a length in metres to a float in *unit* (feet for 'ft' and 'ft_in')."""
    mode = normalize_unit(unit)
    val = float(metres)
    if mode == "cm":
        return val * 100.0
    if mode == "mm":
        return val * 1000.0
    if mode in ("ft", "ft_in"):
        return val / FOOT_M
    return val


def from_unit(value: float, unit: str = DEFAULT_UNIT) -> float:
    """Convert a float in *unit* (feet for 'ft' and 'ft_in') back to metres."""
    mode = normalize_unit(unit)
    val = float(value)
    if mode == "cm":
        return val / 100.0
    if mode == "mm":
        return val / 1000.0
    if mode in ("ft", "ft_in"):
        return val * FOOT_M
    return val


def _fixed(value: float, decimals: int) -> str:
    return f"{round(float(value), decimals) + 0.0:.{decimals}f}"


def _format_ft_in(metres: float, precision_in: int = 16) -> str:
    """Format *metres* as Architectural Feet & Inches, e.g. 30'-0\", 10'-6\", 9\", 4 1/2\"."""
    prec = max(1, int(precision_in))
    val = float(metres)
    sign = "-" if val < 0 else ""
    ticks = int(round(abs(val) / INCH_M * prec))
    if ticks == 0:
        return '0"'
    feet, rem = divmod(ticks, 12 * prec)
    whole_in, frac_num = divmod(rem, prec)
    if frac_num == 0:
        in_part = f'{whole_in}"'
    else:
        g = math.gcd(frac_num, prec)
        fn, fd = frac_num // g, prec // g
        in_part = f'{fn}/{fd}"' if whole_in == 0 else f'{whole_in} {fn}/{fd}"'
    if feet > 0:
        return f"{sign}{feet}'-{in_part}"
    return f"{sign}{in_part}"


def format_length(
    metres: float,
    unit: str = DEFAULT_UNIT,
    decimals: int | None = None,
    precision_in: int = 16,
) -> str:
    """Format a length in metres for display in *unit*."""
    mode = normalize_unit(unit)
    val = float(metres)
    if mode == "ft_in":
        return _format_ft_in(val, precision_in=precision_in)
    if mode == "cm":
        d = 1 if decimals is None else int(decimals)
        return f"{_fixed(val * 100.0, d)} cm"
    if mode == "mm":
        d = 0 if decimals is None else int(decimals)
        return f"{_fixed(val * 1000.0, d)} mm"
    if mode == "ft":
        d = 2 if decimals is None else int(decimals)
        return f"{_fixed(val / FOOT_M, d)} ft"
    d = 2 if decimals is None else int(decimals)
    return f"{_fixed(val, d)} m"


def format_area(
    m2: float,
    unit: str = DEFAULT_UNIT,
    decimals: int | None = None,
) -> str:
    """Format an area in square metres for display in *unit* (m², cm², mm², or sq ft)."""
    mode = normalize_unit(unit)
    val = float(m2)
    if mode in ("ft_in", "ft"):
        d = 1 if decimals is None else int(decimals)
        sqft = round(val * SQFT_PER_SQM, d) + 0.0
        return f"{sqft:,.{d}f} sq ft"
    if mode == "cm":
        d = 0 if decimals is None else int(decimals)
        cm2 = round(val * 10_000.0, d) + 0.0
        return f"{cm2:,.{d}f} cm²"
    if mode == "mm":
        d = 0 if decimals is None else int(decimals)
        mm2 = round(val * 1_000_000.0, d) + 0.0
        return f"{mm2:,.{d}f} mm²"
    d = 2 if decimals is None else int(decimals)
    sqm = round(val, d) + 0.0
    return f"{sqm:,.{d}f} m²"


def format_point(p, unit: str = DEFAULT_UNIT, decimals: int | None = None) -> str:
    """Format a 2D or 3D point in *unit*."""
    values = [p[0], p[1]] + ([p[2]] if len(p) > 2 and p[2] is not None else [])
    mode = normalize_unit(unit)
    if mode == "m":
        d = 2 if decimals is None else int(decimals)
        return ", ".join(_fixed(v, d) for v in values)
    return ", ".join(format_length(v, unit=mode, decimals=decimals) for v in values)
