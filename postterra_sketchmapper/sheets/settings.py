"""What holds while a sheet is being drawn: how sizes are written and how pictures of the model are made (no Qt).

``use(...)`` sets them for the drawing made inside it; outside it they are the defaults, which draw exactly what
sheets have always drawn (metres, two decimals).
"""
from __future__ import annotations

import contextlib
import contextvars
import math
from dataclasses import dataclass, replace

from .. import units

UNITS = {"m": "Metres", "mm": "Millimetres", "cm": "Centimetres", "ft_in": "Feet and inches", "ft": "Feet"}
DECIMALS = {"m": 2, "mm": 0, "cm": 1, "ft": 2, "ft_in": 4}  # feet and inches: 2 ** decimals parts of an inch
MAX_DECIMALS = {"m": 4, "mm": 1, "cm": 2, "ft": 4, "ft_in": 6}
_PER_M = {"m": 1.0, "mm": 1000.0, "cm": 100.0, "ft": 1.0 / units.FOOT_M, "ft_in": 12.0 / units.FOOT_M}
NOTES = {"m": "Dimensions in metres.", "mm": "Dimensions in millimetres.", "cm": "Dimensions in centimetres.",
         "ft": "Dimensions in feet.", "ft_in": "Dimensions in feet and inches."}


@dataclass(frozen=True)
class DimStyle:
    """How sizes are written on a sheet: the unit, its decimals, and whether the unit is written behind each size."""
    unit: str = "m"
    decimals: int = 2
    suffix: bool = False

    @classmethod
    def from_dict(cls, d) -> DimStyle:
        if not isinstance(d, dict) or d.get("unit") not in UNITS:
            return cls()
        unit = d["unit"]
        n = d.get("decimals")
        n = DECIMALS[unit] if isinstance(n, bool) or not isinstance(n, int) else min(max(n, 0), MAX_DECIMALS[unit])
        return cls(unit, n, d.get("suffix") is True)

    def to_dict(self) -> dict:
        return {"unit": self.unit, "decimals": self.decimals, "suffix": self.suffix}

    @property
    def per_m(self) -> float:
        """The smallest steps shown in a metre: sizes are rounded to whole steps, so a row of them adds up."""
        return _PER_M[self.unit] * (2 ** self.decimals if self.unit == "ft_in" else 10 ** self.decimals)

    def steps(self, metres: float) -> int:
        return round(metres * self.per_m)

    def of_steps(self, n: int) -> str:
        return self.text(n / self.per_m)

    def text(self, metres: float, sign: bool = False) -> str:
        """A length as it is written: "3.20", "3200", "10'-6\\""; with *sign* always with + or -."""
        v = float(metres)
        if self.unit == "ft_in":
            s = units.format_length(abs(v), "ft_in", precision_in=2 ** self.decimals)
            neg = v < 0 and s != '0"'
        else:
            s = f"{abs(v) * _PER_M[self.unit]:.{self.decimals}f}"
            neg = v < 0 and float(s) != 0
            if self.suffix:
                s += " " + self.unit
        return ("-" if neg else "+" if sign else "") + s

    def area(self, m2: float) -> str:
        if self.unit in ("ft", "ft_in"):
            return units.format_area(m2, "ft")
        return f"{m2:.2f} m²"

    @property
    def note(self) -> str:
        return NOTES[self.unit]

    @property
    def is_default(self) -> bool:
        return self == DimStyle()


@dataclass(frozen=True)
class Settings:
    dims: DimStyle = DimStyle()
    picture_dpi: float = 200.0  # of pictures of the model made for the sheet
    k: float | None = None  # mm on paper per metre, of the view being drawn
    lines_only: bool = False  # a 3D view set to a picture is drawn with lines (DXF)
    sheets: tuple | None = None  # all the sheets, for what a view says about the others (marks.py)
    hatches: object | None = None  # the sheet's hatchrules.HatchSet


_CURRENT: contextvars.ContextVar = contextvars.ContextVar("sheet_settings", default=Settings())


def current() -> Settings:
    return _CURRENT.get()


def dims() -> DimStyle:
    return _CURRENT.get().dims


@contextlib.contextmanager
def use(**changes):
    token = _CURRENT.set(replace(_CURRENT.get(), **changes))
    try:
        yield
    finally:
        _CURRENT.reset(token)


def finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
