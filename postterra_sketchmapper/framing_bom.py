"""Structural Framing & Bill of Materials (BOM) / Cost Estimator.

Pure Python + NumPy calculation engine (zero Qt dependency) inspired by
Malaysian light-gauge galvanized steel A-frame cabin framing takeoffs:
  - 2"x4" galvanized C-purlin primary beams, rafters, ridge & collar ties
  - 1.5"x3" hollow steel floor/deck joists & roof/wall battens on a 2-ft grid
  - Concrete piers / footing blocks under primary beams
  - Architectural finishes ("Archi"): Wall + Roof lining, Atap roofing sheets,
    and Lantai flooring/decking
  - Customizable currency (default RM), unit rates, waste allowance & labour
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

M_TO_FT = 3.280839895013123
FT_TO_M = 0.3048
M2_TO_SQFT = 10.763910416709722
SQFT_TO_M2 = 1.0 / M2_TO_SQFT

CATEGORIES = (
    "Foundation",
    "Structure",
    "Roofing & Cladding",
    "Flooring",
    "Labour",
)


def m_to_ft(metres: float) -> float:
    return float(metres) * M_TO_FT


def ft_to_m(feet: float) -> float:
    return float(feet) * FT_TO_M


def m2_to_sqft(m2: float) -> float:
    return float(m2) * M2_TO_SQFT


def sqft_to_m2(sqft: float) -> float:
    return float(sqft) * SQFT_TO_M2


@dataclass
class AFrameBomSpec:
    """Parametric dimensions, framing grid settings and unit rates."""

    width_m: float = 6.1              # ~20 ft cabin base width
    length_m: float = 6.1             # ~20 ft enclosed cabin length
    peak_height_m: float = 7.4        # A-frame ridge peak height
    deck_depth_m: float = 2.6         # front timber deck extension (0 = no deck)
    joist_spacing_m: float = 0.61     # ~2 ft framing grid spacing
    stock_length_m: float = 6.1       # 20 ft standard Malaysian steel bar length
    waste_pct: float = 10.0           # cutting / offcut waste percentage
    currency: str = "RM"
    cpurlin_2x4_rate: float = 100.0   # RM per 20-ft bar of 2"x4" C-purlin
    hollow_15x3_rate: float = 65.0    # RM per 20-ft bar of 1.5"x3" hollow steel
    wall_lining_rate_sqft: float = 2.0  # RM / sqft for interior wall+roof lining
    atap_rate_sqft: float = 4.0       # RM / sqft for standing-seam / metal roofing
    lantai_rate_sqft: float = 6.0     # RM / sqft for cabin flooring & decking
    pier_rate: float = 45.0           # RM per concrete pier / footing block
    labour_lump: float = 0.0          # optional lump-sum labour & preliminaries

    def validate(self) -> None:
        for name in ("width_m", "length_m", "peak_height_m", "joist_spacing_m", "stock_length_m"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be a positive finite number, got {val!r}.")
        for name in (
            "deck_depth_m",
            "waste_pct",
            "cpurlin_2x4_rate",
            "hollow_15x3_rate",
            "wall_lining_rate_sqft",
            "atap_rate_sqft",
            "lantai_rate_sqft",
            "pier_rate",
            "labour_lump",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be a non-negative finite number, got {val!r}.")


@dataclass(frozen=True)
class BomLine:
    """One itemized row in a Bill of Materials / Cost Estimate."""

    category: str
    item: str
    spec: str
    qty: float
    unit: str
    unit_rate: float
    subtotal: float
    notes: str = ""


def _fmt_qty(qty: float) -> str:
    if abs(qty - round(qty)) < 1e-6:
        return f"{int(round(qty)):,}"
    return f"{qty:,.1f}"


def _fmt_money(amount: float, currency: str) -> str:
    cur = currency.strip()
    return f"{cur} {amount:,.2f}" if cur else f"{amount:,.2f}"


@dataclass(frozen=True)
class BomReport:
    """Complete Bill of Materials, geometry summary, and 2D framing grid."""

    title: str
    currency: str
    lines: tuple[BomLine, ...]
    summary: dict[str, Any]
    grid: dict[str, Any]

    @property
    def grand_total(self) -> float:
        return round(sum(line.subtotal for line in self.lines), 2)

    @property
    def category_totals(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for line in self.lines:
            totals[line.category] = round(totals.get(line.category, 0.0) + line.subtotal, 2)
        return totals

    def to_csv(self) -> str:
        buf = io.StringIO()
        cur = self.currency.strip() or "RM"
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow([
            "Category",
            "Item",
            "Spec",
            "Qty",
            "Unit",
            f"Unit Rate ({cur})",
            f"Subtotal ({cur})",
            "Notes",
        ])
        for line in self.lines:
            qty_str = str(int(round(line.qty))) if abs(line.qty - round(line.qty)) < 1e-6 else f"{line.qty:.2f}"
            writer.writerow([
                line.category,
                line.item,
                line.spec,
                qty_str,
                line.unit,
                f"{line.unit_rate:.2f}",
                f"{line.subtotal:.2f}",
                line.notes,
            ])
        writer.writerow([
            "TOTAL",
            "Grand Total",
            "",
            "",
            "",
            "",
            f"{self.grand_total:.2f}",
            self.title,
        ])
        return buf.getvalue()

    def write_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_csv(), encoding="utf-8")
        return out

    def to_text(self) -> str:
        cur = self.currency.strip() or "RM"
        s = self.summary
        out: list[str] = [
            f"=== {self.title} ===",
            "",
        ]
        if s.get("width_m") and s.get("length_m"):
            w_m = float(s["width_m"])
            l_m = float(s["length_m"])
            h_m = float(s.get("peak_height_m", 0.0))
            d_m = float(s.get("deck_depth_m", 0.0))
            out.append(
                f"Dimensions : {w_m:.2f} m ({m_to_ft(w_m):.1f} ft) W x "
                f"{l_m:.2f} m ({m_to_ft(l_m):.1f} ft) L"
                + (f", Peak {h_m:.2f} m ({m_to_ft(h_m):.1f} ft)" if h_m > 0 else "")
                + (f", Front Deck {d_m:.2f} m ({m_to_ft(d_m):.1f} ft)" if d_m > 0 else "")
            )
        out.append(
            f"Areas      : Cabin Floor {s.get('footprint_m2', 0.0):.2f} m² ({s.get('footprint_sqft', 0.0):.1f} sqft) | "
            f"Deck {s.get('deck_area_m2', 0.0):.2f} m² | "
            f"Roof/Wall Slope {s.get('roof_area_m2', 0.0):.2f} m² ({s.get('roof_area_sqft', 0.0):.1f} sqft)"
        )
        out.append(
            f"Framing    : {int(s.get('pier_count', 0))} piers | "
            f"{int(s.get('cpurlin_2x4_pcs', 0))} pcs 2\"x4\" C-Purlin | "
            f"{int(s.get('hollow_15x3_pcs', 0))} pcs 1.5\"x3\" Hollow | "
            f"{int(s.get('rafter_pairs', 0))} rafter pairs | "
            f"{int(s.get('joist_count', 0))} joists"
        )
        out.append("")
        header = f"{'Category':<20} {'Item':<34} {'Qty':>9} {'Unit':<8} {'Rate':>11} {'Subtotal':>13}"
        rule = "-" * len(header)
        out.append(header)
        out.append(rule)
        for line in self.lines:
            rate_s = f"{cur} {line.unit_rate:,.2f}"
            sub_s = f"{cur} {line.subtotal:,.2f}"
            out.append(
                f"{line.category:<20} {line.item[:34]:<34} {_fmt_qty(line.qty):>9} "
                f"{line.unit:<8} {rate_s:>11} {sub_s:>13}"
            )
            if line.spec or line.notes:
                detail = " — ".join(p for p in (line.spec, line.notes) if p)
                out.append(f"  {detail}")
        out.append(rule)
        for cat, amt in self.category_totals.items():
            out.append(f"  Subtotal ({cat}): {_fmt_money(amt, cur)}")
        out.append(f"GRAND TOTAL: {_fmt_money(self.grand_total, cur)}")
        return "\n".join(out) + "\n"

    def write_text(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_text(), encoding="utf-8")
        return out


def _pick_pier_positions(coords: list[float], max_span: float) -> list[float]:
    """Select pier coordinates along an axis from candidate beam coordinates."""
    if len(coords) <= 2:
        return list(coords)
    span = coords[-1] - coords[0]
    n_cols = max(2, int(math.ceil(span / max_span)) + 1)
    if n_cols >= len(coords):
        return list(coords)
    idx = np.unique(np.round(np.linspace(0, len(coords) - 1, n_cols)).astype(int))
    return [coords[int(i)] for i in idx]


def _build_framing_grid(
    width_m: float,
    length_m: float,
    deck_depth_m: float,
    joist_spacing_m: float,
) -> dict[str, Any]:
    """Build deterministic 2D framing grid coordinates matching Malaysian 2-ft framing plans."""
    total_length_m = length_m + deck_depth_m
    beam_spacing_target = max(joist_spacing_m * 2.0, 0.5)
    n_beam_bays = max(2, int(round(width_m / beam_spacing_target)))
    primary_beam_count = n_beam_bays + 1
    beam_xs = [round(float(x), 4) for x in np.linspace(0.0, width_m, primary_beam_count)]

    # Secondary joists along Y at joist_spacing_m; always include cabin front threshold y = deck_depth_m.
    deck_ys: list[float] = []
    if deck_depth_m > 1e-6:
        deck_bays = max(1, int(round(deck_depth_m / joist_spacing_m)))
        deck_ys = [round(float(y), 4) for y in np.linspace(0.0, deck_depth_m, deck_bays + 1)[:-1]]
    cabin_bays = max(1, int(round(length_m / joist_spacing_m)))
    cabin_ys = [round(float(y), 4) for y in np.linspace(deck_depth_m, total_length_m, cabin_bays + 1)]
    joist_ys = deck_ys + cabin_ys

    # Piers sit directly under primary beams at regular longitudinal spans (~1.85 m cabin, ~2.6 m deck).
    pier_xs = _pick_pier_positions(beam_xs, max_span=2.1)
    pier_ys_deck: list[float] = []
    if deck_depth_m > 1e-6:
        n_deck_spans = max(1, int(math.ceil(deck_depth_m / 2.6)))
        pier_ys_deck = [round(float(y), 4) for y in np.linspace(0.0, deck_depth_m, n_deck_spans + 1)[:-1]]
    n_cabin_spans = max(1, int(math.ceil(length_m / 1.85)))
    pier_ys_cabin = [round(float(y), 4) for y in np.linspace(deck_depth_m, total_length_m, n_cabin_spans + 1)]
    pier_ys = pier_ys_deck + pier_ys_cabin

    pier_xy = [(x, y) for y in pier_ys for x in pier_xs]

    primary_beams = [
        {
            "index": i + 1,
            "label": str(i + 1),
            "p1": (x, 0.0),
            "p2": (x, round(total_length_m, 4)),
            "length_m": round(total_length_m, 4),
            "spec": '2"x4" C-Purlin',
        }
        for i, x in enumerate(beam_xs)
    ]
    secondary_joists = [
        {
            "index": j + 1,
            "label": str(j + 1),
            "p1": (0.0, y),
            "p2": (round(width_m, 4), y),
            "length_m": round(width_m, 4),
            "in_deck": bool(deck_depth_m > 1e-6 and y < deck_depth_m - 1e-6),
            "spec": '1.5"x3" Hollow',
        }
        for j, y in enumerate(joist_ys)
    ]
    return {
        "width_m": round(width_m, 4),
        "cabin_length_m": round(length_m, 4),
        "deck_depth_m": round(deck_depth_m, 4),
        "total_length_m": round(total_length_m, 4),
        "spacing_m": round(joist_spacing_m, 4),
        "beam_xs": beam_xs,
        "joist_ys": joist_ys,
        "pier_xs": pier_xs,
        "pier_ys": pier_ys,
        "pier_xy": pier_xy,
        "primary_beams": primary_beams,
        "secondary_joists": secondary_joists,
    }


def calculate_aframe_bom(spec: AFrameBomSpec) -> BomReport:
    """Compute structural framing piece counts, architectural areas, and cost estimate."""
    spec.validate()

    waste_factor = 1.0 + spec.waste_pct / 100.0
    footprint_m2 = spec.width_m * spec.length_m
    footprint_sqft = m2_to_sqft(footprint_m2)
    deck_area_m2 = spec.width_m * spec.deck_depth_m
    deck_area_sqft = m2_to_sqft(deck_area_m2)
    total_length_m = spec.length_m + spec.deck_depth_m
    total_floor_m2 = footprint_m2 + deck_area_m2
    total_floor_sqft = m2_to_sqft(total_floor_m2)

    slope_length_m = math.hypot(spec.width_m / 2.0, spec.peak_height_m)
    roof_area_m2 = 2.0 * slope_length_m * spec.length_m
    roof_area_sqft = m2_to_sqft(roof_area_m2)
    gable_area_m2 = spec.width_m * spec.peak_height_m  # 2 * (0.5 * W * H)

    grid = _build_framing_grid(
        width_m=spec.width_m,
        length_m=spec.length_m,
        deck_depth_m=spec.deck_depth_m,
        joist_spacing_m=spec.joist_spacing_m,
    )
    primary_beam_count = len(grid["primary_beams"])
    joist_count = len(grid["secondary_joists"])
    pier_count = len(grid["pier_xy"])

    # Rafter pairs spaced on the primary structural bay (~2x joist spacing, min 2 pairs)
    beam_spacing_target = max(spec.joist_spacing_m * 2.0, 0.5)
    rafter_pairs = max(2, int(round(spec.length_m / beam_spacing_target)) + 1)

    # 2"x4" Galvanized C-Purlin linear metres:
    #   - base primary beams along total platform length
    #   - front & rear rim beams across width
    #   - A-frame paired roof rafters (2 slopes)
    #   - ridge beam along cabin length
    #   - mid-height collar ties (approx. half width at mid-elevation)
    base_beams_m = primary_beam_count * total_length_m
    rim_beams_m = 2.0 * spec.width_m
    rafters_m = rafter_pairs * 2.0 * slope_length_m
    ridge_m = spec.length_m
    collar_ties_m = rafter_pairs * (0.5 * spec.width_m)
    cpurlin_linear_m = base_beams_m + rim_beams_m + rafters_m + ridge_m + collar_ties_m
    cpurlin_2x4_pcs = max(1, int(math.ceil(cpurlin_linear_m * waste_factor / spec.stock_length_m)))

    # 1.5"x3" Hollow Steel linear metres:
    #   - floor & deck joists across width at joist_spacing_m
    #   - horizontal roof/wall purlins on BOTH slopes at joist_spacing_m
    floor_joists_m = joist_count * spec.width_m
    purlins_per_slope = max(2, int(round(slope_length_m / spec.joist_spacing_m)) + 1)
    roof_purlins_m = 2.0 * purlins_per_slope * spec.length_m
    hollow_linear_m = floor_joists_m + roof_purlins_m
    hollow_15x3_pcs = max(1, int(math.ceil(hollow_linear_m * waste_factor / spec.stock_length_m)))

    # Architectural sheet/decking quantities (sqft incl. waste)
    lining_sqft = round(roof_area_sqft * waste_factor, 1)
    atap_sqft = round(roof_area_sqft * waste_factor, 1)
    lantai_sqft = round(total_floor_sqft * waste_factor, 1)

    stock_ft = m_to_ft(spec.stock_length_m)
    lines: list[BomLine] = [
        BomLine(
            category="Foundation",
            item="Concrete Piers / Footing Blocks",
            spec=f"{len(grid['pier_xs'])} cols x {len(grid['pier_ys'])} rows on grid",
            qty=float(pier_count),
            unit="pcs",
            unit_rate=spec.pier_rate,
            subtotal=round(pier_count * spec.pier_rate, 2),
            notes="Precast/cast-in-situ piers under primary 2\"x4\" beams",
        ),
        BomLine(
            category="Structure",
            item='2"x4" Galvanized C-Purlin',
            spec=f"50x100 mm x {spec.stock_length_m:.2f} m ({stock_ft:.0f} ft) bar",
            qty=float(cpurlin_2x4_pcs),
            unit="pcs",
            unit_rate=spec.cpurlin_2x4_rate,
            subtotal=round(cpurlin_2x4_pcs * spec.cpurlin_2x4_rate, 2),
            notes=(
                f"{primary_beam_count} base beams + {rafter_pairs} rafter pairs + ridge & collars "
                f"({cpurlin_linear_m:.1f} m net, +{spec.waste_pct:g}% waste)"
            ),
        ),
        BomLine(
            category="Structure",
            item='1.5"x3" Hollow Steel Section',
            spec=f"38x75 mm x {spec.stock_length_m:.2f} m ({stock_ft:.0f} ft) bar",
            qty=float(hollow_15x3_pcs),
            unit="pcs",
            unit_rate=spec.hollow_15x3_rate,
            subtotal=round(hollow_15x3_pcs * spec.hollow_15x3_rate, 2),
            notes=(
                f"{joist_count} lantai joists + {2 * purlins_per_slope} wall/roof purlins "
                f"({hollow_linear_m:.1f} m net, +{spec.waste_pct:g}% waste)"
            ),
        ),
        BomLine(
            category="Roofing & Cladding",
            item="Wall + Roof Interior Lining",
            spec=f"2 slopes x {slope_length_m:.2f} m x {spec.length_m:.2f} m",
            qty=lining_sqft,
            unit="sqft",
            unit_rate=spec.wall_lining_rate_sqft,
            subtotal=round(lining_sqft * spec.wall_lining_rate_sqft, 2),
            notes=f"Net {roof_area_sqft:.1f} sqft ({roof_area_m2:.2f} m²), +{spec.waste_pct:g}% waste",
        ),
        BomLine(
            category="Roofing & Cladding",
            item="Atap — Metal Roofing Sheets",
            spec=f"Standing-seam / metal deck, 2 slopes ({roof_area_m2:.2f} m² net)",
            qty=atap_sqft,
            unit="sqft",
            unit_rate=spec.atap_rate_sqft,
            subtotal=round(atap_sqft * spec.atap_rate_sqft, 2),
            notes=f"Net {roof_area_sqft:.1f} sqft, +{spec.waste_pct:g}% waste",
        ),
        BomLine(
            category="Flooring",
            item="Lantai — Flooring & Decking",
            spec=(
                f"Cabin {footprint_m2:.2f} m² + Deck {deck_area_m2:.2f} m²"
                if deck_area_m2 > 0
                else f"Cabin floor {footprint_m2:.2f} m²"
            ),
            qty=lantai_sqft,
            unit="sqft",
            unit_rate=spec.lantai_rate_sqft,
            subtotal=round(lantai_sqft * spec.lantai_rate_sqft, 2),
            notes=f"Net {total_floor_sqft:.1f} sqft ({total_floor_m2:.2f} m²), +{spec.waste_pct:g}% waste",
        ),
    ]

    if spec.labour_lump > 0:
        lines.append(
            BomLine(
                category="Labour",
                item="Labour & Preliminaries",
                spec="Steel fabrication, erection, roofing & finishing",
                qty=1.0,
                unit="lump sum",
                unit_rate=spec.labour_lump,
                subtotal=round(spec.labour_lump, 2),
                notes="Customizable contractor lump sum",
            )
        )

    material_total = round(sum(ln.subtotal for ln in lines if ln.category != "Labour"), 2)
    labour_total = round(sum(ln.subtotal for ln in lines if ln.category == "Labour"), 2)

    summary = {
        "width_m": round(spec.width_m, 4),
        "length_m": round(spec.length_m, 4),
        "peak_height_m": round(spec.peak_height_m, 4),
        "deck_depth_m": round(spec.deck_depth_m, 4),
        "total_length_m": round(total_length_m, 4),
        "joist_spacing_m": round(spec.joist_spacing_m, 4),
        "stock_length_m": round(spec.stock_length_m, 4),
        "waste_pct": round(spec.waste_pct, 2),
        "footprint_m2": round(footprint_m2, 3),
        "footprint_sqft": round(footprint_sqft, 2),
        "deck_area_m2": round(deck_area_m2, 3),
        "deck_area_sqft": round(deck_area_sqft, 2),
        "total_floor_m2": round(total_floor_m2, 3),
        "total_floor_sqft": round(total_floor_sqft, 2),
        "slope_length_m": round(slope_length_m, 4),
        "roof_area_m2": round(roof_area_m2, 3),
        "roof_area_sqft": round(roof_area_sqft, 2),
        "gable_area_m2": round(gable_area_m2, 3),
        "pier_count": pier_count,
        "primary_beam_count": primary_beam_count,
        "rafter_pairs": rafter_pairs,
        "joist_count": joist_count,
        "purlins_per_slope": purlins_per_slope,
        "cpurlin_linear_m": round(cpurlin_linear_m, 2),
        "hollow_linear_m": round(hollow_linear_m, 2),
        "cpurlin_2x4_pcs": cpurlin_2x4_pcs,
        "hollow_15x3_pcs": hollow_15x3_pcs,
        "material_total": material_total,
        "labour_total": labour_total,
    }

    title = (
        f"A-Frame Cabin Framing & BOM ({spec.width_m:.2f}m x {spec.length_m:.2f}m"
        + (f" + {spec.deck_depth_m:.2f}m deck" if spec.deck_depth_m > 0 else "")
        + ")"
    )
    return BomReport(
        title=title,
        currency=spec.currency,
        lines=tuple(lines),
        summary=summary,
        grid=grid,
    )


# --------------------------------------------------------------------------- project-wide takeoff
def _building_areas(b: Any) -> tuple[float, float, float]:
    """Return (floor_m2, wall_m2, roof_m2) for a SketchMapper Building."""
    poly = getattr(b, "polygon", None)
    floor_m2 = float(poly.area) if poly is not None and not poly.is_empty else 0.0
    height = max(0.0, float(getattr(b, "roof_z", 0.0)) - float(getattr(b, "base_z", 0.0)))

    wall_m2 = 0.0
    roof_m2 = 0.0
    solid = getattr(b, "solid", None)
    if solid is not None and hasattr(solid, "faces") and hasattr(solid, "normal") and hasattr(solid, "area"):
        try:
            for f in range(len(solid.faces)):
                n = solid.normal(f)
                a = float(solid.area(f))
                if n[2] > 0.25:
                    roof_m2 += a
                elif abs(n[2]) <= 0.25:
                    wall_m2 += a
        except Exception:
            wall_m2 = 0.0
            roof_m2 = 0.0

    if wall_m2 <= 0.0 and poly is not None and not poly.is_empty:
        perim = float(poly.exterior.length) + sum(float(r.length) for r in poly.interiors)
        wall_m2 = perim * height

    roof_piece = getattr(b, "roof", None)
    if roof_piece is not None and getattr(roof_piece, "solid", None) is not None:
        rs = roof_piece.solid
        try:
            rp_roof = 0.0
            for f in range(len(rs.faces)):
                n = rs.normal(f)
                if n[2] > 0.15:
                    rp_roof += float(rs.area(f))
            if rp_roof > 0.0:
                roof_m2 = rp_roof
        except Exception:
            pass

    if roof_m2 <= 0.0:
        roof_m2 = floor_m2

    return floor_m2, wall_m2, roof_m2


def _model_design_values(prj: Any, model: Any) -> dict[str, float]:
    """Extract stored design parameter values from ComponentDef attributes if present."""
    mid = getattr(model, "id", None)
    groups = getattr(prj, "groups", None) or []
    defs_by_name = {getattr(d, "name", ""): d for d in (getattr(prj, "definitions", None) or [])}
    for g in groups:
        if mid in (getattr(g, "models", None) or ()):
            dname = getattr(g, "definition", "")
            cdef = defs_by_name.get(dname)
            if cdef is not None:
                raw = (getattr(cdef, "attributes", None) or {}).get("values", "")
                if raw:
                    out: dict[str, float] = {}
                    for chunk in str(raw).split(";"):
                        k, _, v = chunk.partition("=")
                        try:
                            out[k.strip()] = float(v)
                        except ValueError:
                            pass
                    if out:
                        return out
    return {}


def _model_size_xyz(model: Any) -> tuple[float, float, float]:
    """Fallback (dx, dy, dz) world bounding box size for a ModelObject."""
    if hasattr(model, "bounds"):
        try:
            lo, hi = model.bounds()
            d = np.asarray(hi, float) - np.asarray(lo, float)
            return max(0.0, float(d[0])), max(0.0, float(d[1])), max(0.0, float(d[2]))
        except Exception:
            pass
    return 0.0, 0.0, 0.0


def _visible_models(prj: Any) -> list[Any]:
    models = list(getattr(prj, "models", None) or [])
    if not models or not hasattr(prj, "layer"):
        return models
    out = []
    for m in models:
        lay = prj.layer(getattr(m, "layer", "0"))
        if lay is None or getattr(lay, "visible", True):
            out.append(m)
    return out


def calculate_project_bom(prj: Any, spec: AFrameBomSpec | None = None) -> BomReport:
    """Inspect a SketchMapper Project and generate a live project-wide Bill of Materials.

    Inspects:
      - Visible buildings (floor area, exterior wall area, roof area)
      - Placed structural & A-frame design components (`design:aframe_frame`,
        `design:aframe_cabin`, `design:aframe_truss`, `design:steel_cpurlin`,
        `design:steel_hollow`, `design:pier_deck_grid`) and counts other designs.
    """
    base = spec if spec is not None else AFrameBomSpec()
    base.validate()
    waste_factor = 1.0 + base.waste_pct / 100.0

    if prj is None:
        empty_summary = {
            "building_count": 0,
            "design_model_count": 0,
            "footprint_m2": 0.0,
            "footprint_sqft": 0.0,
            "wall_area_m2": 0.0,
            "wall_area_sqft": 0.0,
            "slope_length_m": 0.0,
            "roof_area_m2": 0.0,
            "roof_area_sqft": 0.0,
            "deck_area_m2": 0.0,
            "pier_count": 0,
            "rafter_pairs": 0,
            "joist_count": 0,
            "cpurlin_2x4_pcs": 0,
            "hollow_15x3_pcs": 0,
            "material_total": 0.0,
            "labour_total": 0.0,
        }
        return BomReport(
            title="Current Project Takeoff (No Project Open)",
            currency=base.currency,
            lines=(),
            summary=empty_summary,
            grid={"pier_xy": [], "primary_beams": [], "secondary_joists": []},
        )

    # 1) Buildings
    if hasattr(prj, "visible_buildings"):
        buildings = list(prj.visible_buildings())
    else:
        buildings = list(getattr(prj, "buildings", None) or [])

    bld_floor_m2 = 0.0
    bld_wall_m2 = 0.0
    bld_roof_m2 = 0.0
    largest_bld_dims: tuple[float, float] | None = None
    largest_bld_area = 0.0
    for b in buildings:
        fl, wl, rf = _building_areas(b)
        bld_floor_m2 += fl
        bld_wall_m2 += wl
        bld_roof_m2 += rf
        poly = getattr(b, "polygon", None)
        if poly is not None and not poly.is_empty and fl > largest_bld_area:
            minx, miny, maxx, maxy = poly.bounds
            largest_bld_dims = (max(0.5, maxx - minx), max(0.5, maxy - miny))
            largest_bld_area = fl

    # 2) Placed Models / Designs
    models = _visible_models(prj)
    total_piers = 0
    total_cpurlin_pcs = 0
    total_hollow_pcs = 0
    total_rafter_pairs = 0
    total_joists = 0
    design_floor_m2 = 0.0
    design_deck_m2 = 0.0
    design_roof_m2 = 0.0
    design_lining_m2 = 0.0
    slope_length_m = 0.0

    aframe_frame_count = 0
    aframe_cabin_count = 0
    truss_count = 0
    cpurlin_model_count = 0
    hollow_model_count = 0
    pier_deck_count = 0
    other_design_count = 0
    representative_grid: dict[str, Any] | None = None

    for m in models:
        source = str(getattr(m, "source", "") or "")
        if not source.startswith("design:"):
            continue
        key = source[len("design:"):]
        vals = _model_design_values(prj, m)
        dx, dy, dz = _model_size_xyz(m)

        if key in ("aframe_frame", "aframe_cabin"):
            w = float(vals.get("width", dx or base.width_m))
            l = float(vals.get("length", max(1.0, (dy - float(vals.get("deck_depth", 0.0))) if dy > 0 else base.length_m)))
            h = float(vals.get("peak_height", dz or base.peak_height_m))
            d = float(vals.get("deck_depth", 0.0 if vals and "deck_depth" not in vals else base.deck_depth_m))
            sp = float(vals.get("spacing", base.joist_spacing_m))
            sub_spec = replace(
                base,
                width_m=max(1.0, w),
                length_m=max(1.0, l),
                peak_height_m=max(1.0, h),
                deck_depth_m=max(0.0, d),
                joist_spacing_m=max(0.25, sp),
                labour_lump=0.0,
            )
            sub_rep = calculate_aframe_bom(sub_spec)
            s = sub_rep.summary
            total_piers += int(s["pier_count"])
            total_cpurlin_pcs += int(s["cpurlin_2x4_pcs"])
            total_hollow_pcs += int(s["hollow_15x3_pcs"])
            total_rafter_pairs += int(s["rafter_pairs"])
            total_joists += int(s["joist_count"])
            design_floor_m2 += float(s["footprint_m2"])
            design_deck_m2 += float(s["deck_area_m2"])
            slope_length_m = max(slope_length_m, float(s["slope_length_m"]))
            if representative_grid is None:
                representative_grid = sub_rep.grid
            if key == "aframe_cabin":
                aframe_cabin_count += 1
                design_roof_m2 += float(s["roof_area_m2"])
                design_lining_m2 += float(s["roof_area_m2"])
            else:
                aframe_frame_count += 1

        elif key == "aframe_truss":
            truss_count += 1
            w = float(vals.get("width", dx or base.width_m))
            h = float(vals.get("peak_height", dz or base.peak_height_m))
            sl = math.hypot(w / 2.0, h)
            slope_length_m = max(slope_length_m, sl)
            linear = 2.0 * sl + w + 0.5 * w  # 2 rafters + bottom chord + collar tie
            total_cpurlin_pcs += max(1, int(math.ceil(linear * waste_factor / base.stock_length_m)))
            total_rafter_pairs += 1

        elif key == "steel_cpurlin":
            cpurlin_model_count += 1
            length = float(vals.get("length", max(dx, dy, dz) or base.stock_length_m))
            total_cpurlin_pcs += max(1, int(math.ceil(length / base.stock_length_m)))

        elif key == "steel_hollow":
            hollow_model_count += 1
            length = float(vals.get("length", max(dx, dy, dz) or base.stock_length_m))
            total_hollow_pcs += max(1, int(math.ceil(length / base.stock_length_m)))

        elif key == "pier_deck_grid":
            pier_deck_count += 1
            w = max(1.0, float(vals.get("width", dx or base.width_m)))
            l = max(1.0, float(vals.get("length", dy or base.length_m)))
            sp = max(0.25, float(vals.get("spacing", base.joist_spacing_m)))
            g = _build_framing_grid(w, l, 0.0, sp)
            total_piers += len(g["pier_xy"])
            n_beams = len(g["primary_beams"])
            n_joists = len(g["secondary_joists"])
            total_joists += n_joists
            beam_linear = n_beams * l + 2.0 * w
            joist_linear = n_joists * w
            total_cpurlin_pcs += max(1, int(math.ceil(beam_linear * waste_factor / base.stock_length_m)))
            total_hollow_pcs += max(1, int(math.ceil(joist_linear * waste_factor / base.stock_length_m)))
            design_deck_m2 += w * l
            if representative_grid is None:
                representative_grid = g
        else:
            other_design_count += 1

    # Estimate roof steel framing for generic buildings if any exist
    bld_cpurlin_pcs = 0
    bld_hollow_pcs = 0
    if bld_roof_m2 > 0.0:
        # Roof rafters (~1.22 m centres) & purlins (~0.61 m centres) per m² of roof
        bld_cpurlin_linear = bld_roof_m2 / max(base.joist_spacing_m * 2.0, 0.5)
        bld_hollow_linear = bld_roof_m2 / base.joist_spacing_m
        bld_cpurlin_pcs = max(1, int(math.ceil(bld_cpurlin_linear * waste_factor / base.stock_length_m)))
        bld_hollow_pcs = max(1, int(math.ceil(bld_hollow_linear * waste_factor / base.stock_length_m)))
        total_cpurlin_pcs += bld_cpurlin_pcs
        total_hollow_pcs += bld_hollow_pcs

    if representative_grid is None and largest_bld_dims is not None:
        representative_grid = _build_framing_grid(
            largest_bld_dims[0], largest_bld_dims[1], 0.0, base.joist_spacing_m
        )
    if representative_grid is None:
        representative_grid = {"pier_xy": [], "primary_beams": [], "secondary_joists": []}

    # Build consolidated BOM lines
    lines: list[BomLine] = []
    stock_ft = m_to_ft(base.stock_length_m)

    if total_piers > 0:
        lines.append(
            BomLine(
                category="Foundation",
                item="Concrete Piers / Footing Blocks",
                spec="From placed A-Frame / Pier Deck models",
                qty=float(total_piers),
                unit="pcs",
                unit_rate=base.pier_rate,
                subtotal=round(total_piers * base.pier_rate, 2),
                notes=f"{aframe_frame_count + aframe_cabin_count} A-Frame(s), {pier_deck_count} deck frame(s)",
            )
        )

    if total_cpurlin_pcs > 0:
        parts = []
        if aframe_frame_count:
            parts.append(f"{aframe_frame_count} A-Frame stage-1")
        if aframe_cabin_count:
            parts.append(f"{aframe_cabin_count} A-Frame cabin")
        if truss_count:
            parts.append(f"{truss_count} truss(es)")
        if cpurlin_model_count:
            parts.append(f"{cpurlin_model_count} direct C-purlin(s)")
        if pier_deck_count:
            parts.append(f"{pier_deck_count} pier deck(s)")
        if bld_cpurlin_pcs:
            parts.append(f"{len(buildings)} building roof(s)")
        lines.append(
            BomLine(
                category="Structure",
                item='2"x4" Galvanized C-Purlin',
                spec=f"50x100 mm x {base.stock_length_m:.2f} m ({stock_ft:.0f} ft) bar",
                qty=float(total_cpurlin_pcs),
                unit="pcs",
                unit_rate=base.cpurlin_2x4_rate,
                subtotal=round(total_cpurlin_pcs * base.cpurlin_2x4_rate, 2),
                notes=", ".join(parts),
            )
        )

    if total_hollow_pcs > 0:
        lines.append(
            BomLine(
                category="Structure",
                item='1.5"x3" Hollow Steel Section',
                spec=f"38x75 mm x {base.stock_length_m:.2f} m ({stock_ft:.0f} ft) bar",
                qty=float(total_hollow_pcs),
                unit="pcs",
                unit_rate=base.hollow_15x3_rate,
                subtotal=round(total_hollow_pcs * base.hollow_15x3_rate, 2),
                notes=(
                    f"Joists & roof battens ({hollow_model_count} direct hollow bar(s), "
                    f"+{base.waste_pct:g}% waste)"
                ),
            )
        )

    total_lining_m2 = bld_wall_m2 + design_lining_m2
    if total_lining_m2 > 0.0:
        lining_sqft = round(m2_to_sqft(total_lining_m2) * waste_factor, 1)
        lines.append(
            BomLine(
                category="Roofing & Cladding",
                item="Wall + Roof Interior Lining / Cladding",
                spec=f"Buildings walls {bld_wall_m2:.1f} m² + A-Frame lining {design_lining_m2:.1f} m²",
                qty=lining_sqft,
                unit="sqft",
                unit_rate=base.wall_lining_rate_sqft,
                subtotal=round(lining_sqft * base.wall_lining_rate_sqft, 2),
                notes=f"Net {m2_to_sqft(total_lining_m2):.1f} sqft, +{base.waste_pct:g}% waste",
            )
        )

    total_roof_m2 = bld_roof_m2 + design_roof_m2
    if total_roof_m2 > 0.0:
        atap_sqft = round(m2_to_sqft(total_roof_m2) * waste_factor, 1)
        lines.append(
            BomLine(
                category="Roofing & Cladding",
                item="Atap — Roofing Sheets",
                spec=f"Buildings {bld_roof_m2:.1f} m² + A-Frame {design_roof_m2:.1f} m²",
                qty=atap_sqft,
                unit="sqft",
                unit_rate=base.atap_rate_sqft,
                subtotal=round(atap_sqft * base.atap_rate_sqft, 2),
                notes=f"Net {m2_to_sqft(total_roof_m2):.1f} sqft, +{base.waste_pct:g}% waste",
            )
        )

    total_floor_m2 = bld_floor_m2 + design_floor_m2 + design_deck_m2
    if total_floor_m2 > 0.0:
        lantai_sqft = round(m2_to_sqft(total_floor_m2) * waste_factor, 1)
        lines.append(
            BomLine(
                category="Flooring",
                item="Lantai — Flooring & Decking",
                spec=(
                    f"Buildings {bld_floor_m2:.1f} m² + Cabins {design_floor_m2:.1f} m² "
                    f"+ Decks {design_deck_m2:.1f} m²"
                ),
                qty=lantai_sqft,
                unit="sqft",
                unit_rate=base.lantai_rate_sqft,
                subtotal=round(lantai_sqft * base.lantai_rate_sqft, 2),
                notes=f"Net {m2_to_sqft(total_floor_m2):.1f} sqft, +{base.waste_pct:g}% waste",
            )
        )

    if base.labour_lump > 0.0 and lines:
        lines.append(
            BomLine(
                category="Labour",
                item="Labour & Preliminaries",
                spec="Project-wide fabrication & erection",
                qty=1.0,
                unit="lump sum",
                unit_rate=base.labour_lump,
                subtotal=round(base.labour_lump, 2),
                notes="User-configured lump sum",
            )
        )

    footprint_m2 = bld_floor_m2 + design_floor_m2
    material_total = round(sum(ln.subtotal for ln in lines if ln.category != "Labour"), 2)
    labour_total = round(sum(ln.subtotal for ln in lines if ln.category == "Labour"), 2)
    prj_name = getattr(prj, "title", "") or (Path(prj.source).stem if getattr(prj, "source", None) else "Untitled")

    summary = {
        "project_name": prj_name,
        "building_count": len(buildings),
        "design_model_count": (
            aframe_frame_count
            + aframe_cabin_count
            + truss_count
            + cpurlin_model_count
            + hollow_model_count
            + pier_deck_count
            + other_design_count
        ),
        "aframe_frame_count": aframe_frame_count,
        "aframe_cabin_count": aframe_cabin_count,
        "truss_count": truss_count,
        "cpurlin_model_count": cpurlin_model_count,
        "hollow_model_count": hollow_model_count,
        "pier_deck_count": pier_deck_count,
        "other_design_count": other_design_count,
        "footprint_m2": round(footprint_m2, 3),
        "footprint_sqft": round(m2_to_sqft(footprint_m2), 2),
        "wall_area_m2": round(bld_wall_m2, 3),
        "wall_area_sqft": round(m2_to_sqft(bld_wall_m2), 2),
        "slope_length_m": round(slope_length_m, 4),
        "roof_area_m2": round(total_roof_m2, 3),
        "roof_area_sqft": round(m2_to_sqft(total_roof_m2), 2),
        "deck_area_m2": round(design_deck_m2, 3),
        "deck_area_sqft": round(m2_to_sqft(design_deck_m2), 2),
        "pier_count": total_piers,
        "rafter_pairs": total_rafter_pairs,
        "joist_count": total_joists,
        "cpurlin_2x4_pcs": total_cpurlin_pcs,
        "hollow_15x3_pcs": total_hollow_pcs,
        "material_total": material_total,
        "labour_total": labour_total,
    }

    return BomReport(
        title=f"Project Takeoff — {prj_name}",
        currency=base.currency,
        lines=tuple(lines),
        summary=summary,
        grid=representative_grid,
    )
