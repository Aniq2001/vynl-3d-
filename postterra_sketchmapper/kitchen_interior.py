"""Click-to-Change Modular Kitchen & Interior Designer geometry engine.

100% offline pure Python / NumPy — zero Qt dependencies, zero AI.
Generates closed, outward-normal :class:`~postterra_sketchmapper.loaders.MeshPart`
assemblies for modern residential interiors:

- :func:`build_kitchen_assembly` — Modular straight, L-shape, or island kitchens with
  base cabinets, countertop overhang, sink & hob zones, backsplash, wall cabinets,
  tall pantry unit, and ``modern`` / ``shaker`` / ``handleless`` door profiles.
- :func:`add_kitchen_model` & :func:`restyled_kitchen_model` — Place and click-to-change
  style/finish swap in-place (preserving exact transform, ID, layer, and metadata in
  one undo step).
- :func:`build_wardrobe_mesh` — Modular multi-door wardrobe with optional top loft.
- :func:`build_false_ceiling_mesh` — POP / gypsum dropped perimeter false ceiling with
  recessed LED cove pocket.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np

from .loaders import MeshPart

__all__ = [
    "KITCHEN_LAYOUTS",
    "KITCHEN_STYLES",
    "KITCHEN_FINISHES",
    "WARDROBE_STYLES",
    "KITCHEN_SOURCE_PREFIX",
    "encode_kitchen_metadata",
    "parse_kitchen_metadata",
    "build_kitchen_assembly",
    "add_kitchen_model",
    "restyled_kitchen_model",
    "build_wardrobe_mesh",
    "build_false_ceiling_mesh",
]

KITCHEN_SOURCE_PREFIX = "kitchen:"

KITCHEN_LAYOUTS: tuple[str, ...] = ("straight", "l_shape", "island")
KITCHEN_STYLES: tuple[str, ...] = ("modern", "shaker", "handleless")
WARDROBE_STYLES: tuple[str, ...] = ("modern", "shaker")

KITCHEN_FINISHES: dict[str, dict[str, tuple[int, int, int]]] = {
    "warm_wood": {
        "carcass": (172, 134, 92),
        "door": (190, 148, 102),
        "panel": (176, 136, 92),
        "countertop": (236, 232, 224),
        "backsplash": (224, 219, 210),
        "plinth": (74, 62, 52),
        "hardware": (148, 150, 154),
        "channel": (64, 54, 46),
        "sink": (182, 188, 194),
        "hob": (38, 40, 44),
        "burner": (92, 96, 102),
    },
    "matte_white": {
        "carcass": (230, 229, 224),
        "door": (244, 243, 239),
        "panel": (234, 233, 228),
        "countertop": (208, 204, 198),
        "backsplash": (235, 235, 232),
        "plinth": (196, 194, 188),
        "hardware": (82, 86, 92),
        "channel": (162, 164, 168),
        "sink": (184, 190, 196),
        "hob": (36, 38, 42),
        "burner": (90, 94, 100),
    },
    "charcoal": {
        "carcass": (48, 52, 58),
        "door": (58, 62, 68),
        "panel": (46, 50, 56),
        "countertop": (234, 232, 228),
        "backsplash": (214, 216, 218),
        "plinth": (34, 36, 40),
        "hardware": (198, 168, 118),
        "channel": (28, 30, 34),
        "sink": (178, 184, 190),
        "hob": (26, 28, 32),
        "burner": (110, 114, 120),
    },
    "sage": {
        "carcass": (128, 146, 126),
        "door": (146, 166, 144),
        "panel": (132, 150, 130),
        "countertop": (238, 235, 228),
        "backsplash": (228, 226, 218),
        "plinth": (88, 98, 86),
        "hardware": (186, 154, 104),
        "channel": (80, 90, 78),
        "sink": (184, 190, 196),
        "hob": (38, 40, 44),
        "burner": (92, 96, 102),
    },
}


# =========================================================================== closed box mesh builder


def _box_vf(origin: np.ndarray, ax: np.ndarray, ay: np.ndarray, az: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed 8-vertex, 12-triangle rectangular prism with guaranteed outward-facing normals."""
    o = np.asarray(origin, dtype=np.float64)
    ax = np.asarray(ax, dtype=np.float64)
    ay = np.asarray(ay, dtype=np.float64)
    az = np.asarray(az, dtype=np.float64)
    if float(np.dot(np.cross(ax, ay), az)) < 0.0:
        o = o + ay
        ay = -ay
    verts = np.array(
        [
            o,
            o + ax,
            o + ax + ay,
            o + ay,
            o + az,
            o + ax + az,
            o + ax + ay + az,
            o + ay + az,
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [3, 7, 6], [3, 6, 2],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


class _PartBuilder:
    """Accumulates closed box meshes into named, color-coded :class:`MeshPart` objects."""

    def __init__(self) -> None:
        self._buckets: dict[str, tuple[tuple[int, int, int], list[np.ndarray], list[np.ndarray], int]] = {}

    def add_box(
        self,
        part_name: str,
        color: tuple[int, int, int],
        origin,
        ax,
        ay,
        az,
    ) -> None:
        v, f = _box_vf(
            np.asarray(origin, dtype=np.float64),
            np.asarray(ax, dtype=np.float64),
            np.asarray(ay, dtype=np.float64),
            np.asarray(az, dtype=np.float64),
        )
        entry = self._buckets.get(part_name)
        if entry is None:
            self._buckets[part_name] = (color, [v], [f], len(v))
        else:
            col, vs, fs, offset = entry
            vs.append(v)
            fs.append(f + offset)
            self._buckets[part_name] = (col, vs, fs, offset + len(v))

    def add_aabb(
        self,
        part_name: str,
        color: tuple[int, int, int],
        x0: float,
        y0: float,
        z0: float,
        x1: float,
        y1: float,
        z1: float,
    ) -> None:
        dx = float(x1) - float(x0)
        dy = float(y1) - float(y0)
        dz = float(z1) - float(z0)
        if dx <= 1e-6 or dy <= 1e-6 or dz <= 1e-6:
            return
        self.add_box(
            part_name,
            color,
            (x0, y0, z0),
            (dx, 0.0, 0.0),
            (0.0, dy, 0.0),
            (0.0, 0.0, dz),
        )

    def build(self) -> list[MeshPart]:
        out: list[MeshPart] = []
        for name, (color, vs, fs, _off) in self._buckets.items():
            out.append(
                MeshPart(
                    vertices=np.vstack(vs),
                    faces=np.vstack(fs).astype(np.int64),
                    color=tuple(int(c) for c in color),
                    name=name,
                )
            )
        return out


# =========================================================================== kitchen door profiling helper


def _add_styled_door(
    builder: _PartBuilder,
    origin: np.ndarray,
    u_dir: np.ndarray,
    n_dir: np.ndarray,
    width: float,
    height: float,
    style: str,
    palette: dict[str, tuple[int, int, int]],
    *,
    is_upper: bool = False,
    door_part: str = "Kitchen Doors",
    panel_part: str = "Kitchen Door Panels",
    hw_part: str = "Kitchen Hardware",
    handle_side: str = "right",
) -> None:
    """Emit a 3D door panel facing along *n_dir* (with width along *u_dir* and height along +Z)."""
    gap = 0.004
    w = width - 2.0 * gap
    h = height - 2.0 * gap
    if w <= 0.04 or h <= 0.04:
        return
    z_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    base = np.asarray(origin, dtype=np.float64) + gap * u_dir + gap * z_dir

    if style == "modern":
        thick = 0.020
        builder.add_box(door_part, palette["door"], base, w * u_dir, thick * n_dir, h * z_dir)
        # Sleek bar handle near top (base doors) or bottom (upper doors).
        hw_len = min(0.16, w * 0.45)
        hw_thick = 0.012
        hw_proj = 0.022
        if is_upper:
            hz = 0.06
        else:
            hz = max(0.06, h - 0.07)
        hu = (w - hw_len) * 0.5
        h_orig = base + hu * u_dir + thick * n_dir + hz * z_dir
        builder.add_box(hw_part, palette["hardware"], h_orig, hw_len * u_dir, hw_proj * n_dir, hw_thick * z_dir)

    elif style == "shaker":
        # Authentic 5-piece shaker door: recessed center panel + 4 proud perimeter stiles/rails.
        rail = min(0.060, w * 0.22, h * 0.22)
        panel_t = 0.012
        frame_t = 0.024
        # Recessed center panel
        p_orig = base + rail * u_dir + rail * z_dir
        builder.add_box(
            panel_part,
            palette["panel"],
            p_orig,
            (w - 2.0 * rail) * u_dir,
            panel_t * n_dir,
            (h - 2.0 * rail) * z_dir,
        )
        # Left & right stiles
        builder.add_box(door_part, palette["door"], base, rail * u_dir, frame_t * n_dir, h * z_dir)
        builder.add_box(
            door_part,
            palette["door"],
            base + (w - rail) * u_dir,
            rail * u_dir,
            frame_t * n_dir,
            h * z_dir,
        )
        # Bottom & top rails
        builder.add_box(
            door_part,
            palette["door"],
            base + rail * u_dir,
            (w - 2.0 * rail) * u_dir,
            frame_t * n_dir,
            rail * z_dir,
        )
        builder.add_box(
            door_part,
            palette["door"],
            base + rail * u_dir + (h - rail) * z_dir,
            (w - 2.0 * rail) * u_dir,
            frame_t * n_dir,
            rail * z_dir,
        )
        # Classic round-inspired square knob on stile
        knob = 0.022
        kx = (w - rail * 0.5 - knob * 0.5) if handle_side == "right" else (rail * 0.5 - knob * 0.5)
        kz = (rail + 0.04) if is_upper else max(rail, h - rail - 0.05)
        k_orig = base + max(0.01, kx) * u_dir + frame_t * n_dir + kz * z_dir
        builder.add_box(hw_part, palette["hardware"], k_orig, knob * u_dir, 0.022 * n_dir, knob * z_dir)

    elif style == "handleless":
        # Flush slab door with recessed horizontal Gola / J-pull finger channel strip (zero protruding handles).
        thick = 0.020
        channel_h = min(0.032, h * 0.12)
        door_h = h - channel_h
        if is_upper:
            # Finger channel at bottom of wall cabinet door
            builder.add_box(
                hw_part,
                palette["channel"],
                base,
                w * u_dir,
                (thick * 0.45) * n_dir,
                channel_h * z_dir,
            )
            builder.add_box(
                door_part,
                palette["door"],
                base + channel_h * z_dir,
                w * u_dir,
                thick * n_dir,
                door_h * z_dir,
            )
        else:
            # Finger channel recessed along top of base door
            builder.add_box(
                door_part,
                palette["door"],
                base,
                w * u_dir,
                thick * n_dir,
                door_h * z_dir,
            )
            builder.add_box(
                hw_part,
                palette["channel"],
                base + door_h * z_dir,
                w * u_dir,
                (thick * 0.45) * n_dir,
                channel_h * z_dir,
            )


def _add_cabinet_run(
    builder: _PartBuilder,
    origin: np.ndarray,
    u_dir: np.ndarray,
    n_dir: np.ndarray,
    run_length: float,
    style: str,
    palette: dict[str, tuple[int, int, int]],
    *,
    base_depth: float = 0.60,
    plinth_h: float = 0.10,
    base_h: float = 0.72,
    counter_t: float = 0.04,
    counter_overhang: float = 0.03,
    include_backsplash: bool = True,
    include_wall_cabinets: bool = True,
    add_sink: bool = False,
    add_hob: bool = False,
) -> None:
    """Add one straight cabinet run along *u_dir* facing outward along *n_dir*."""
    if run_length <= 0.25:
        return
    z_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    o = np.asarray(origin, dtype=np.float64)

    # 1. Recessed plinth / toe-kick
    plinth_depth = base_depth - 0.05
    builder.add_box("Kitchen Plinth", palette["plinth"], o, run_length * u_dir, plinth_depth * n_dir, plinth_h * z_dir)

    # 2. Base cabinet carcass
    carcass_orig = o + plinth_h * z_dir
    builder.add_box(
        "Kitchen Carcass",
        palette["carcass"],
        carcass_orig,
        run_length * u_dir,
        base_depth * n_dir,
        base_h * z_dir,
    )

    # 3. Base cabinet doors (nominal 0.60 m module width)
    n_modules = max(1, int(round(run_length / 0.60)))
    mod_w = run_length / float(n_modules)
    for i in range(n_modules):
        d_orig = carcass_orig + (i * mod_w) * u_dir + base_depth * n_dir
        _add_styled_door(
            builder,
            d_orig,
            u_dir,
            n_dir,
            mod_w,
            base_h,
            style,
            palette,
            is_upper=False,
            handle_side="right" if i % 2 == 0 else "left",
        )

    # 4. Countertop with front overhang
    z_counter = plinth_h + base_h
    c_depth = base_depth + counter_overhang
    builder.add_box(
        "Kitchen Countertop",
        palette["countertop"],
        o + z_counter * z_dir,
        run_length * u_dir,
        c_depth * n_dir,
        counter_t * z_dir,
    )
    z_top = z_counter + counter_t

    # 5. Sink & Hob zones on countertop
    if add_sink and run_length >= 0.85:
        sink_w = min(0.68, run_length * 0.30)
        sink_d = 0.44
        sink_u = run_length * (0.24 if add_hob else 0.50) - 0.5 * sink_w
        sink_u = max(0.08, min(run_length - sink_w - 0.08, sink_u))
        sink_n = 0.09
        # Rim & basin deck
        s_orig = o + sink_u * u_dir + sink_n * n_dir + z_top * z_dir
        rim = 0.035
        rim_h = 0.012
        builder.add_box("Kitchen Sink & Hob", palette["sink"], s_orig, sink_w * u_dir, rim * n_dir, rim_h * z_dir)
        builder.add_box(
            "Kitchen Sink & Hob",
            palette["sink"],
            s_orig + (sink_d - rim) * n_dir,
            sink_w * u_dir,
            rim * n_dir,
            rim_h * z_dir,
        )
        builder.add_box("Kitchen Sink & Hob", palette["sink"], s_orig, rim * u_dir, sink_d * n_dir, rim_h * z_dir)
        builder.add_box(
            "Kitchen Sink & Hob",
            palette["sink"],
            s_orig + (sink_w - rim) * u_dir,
            rim * u_dir,
            sink_d * n_dir,
            rim_h * z_dir,
        )
        # Gooseneck faucet behind sink center
        f_orig = o + (sink_u + 0.5 * sink_w - 0.015) * u_dir + (sink_n - 0.04) * n_dir + z_top * z_dir
        builder.add_box("Kitchen Hardware", palette["hardware"], f_orig, 0.03 * u_dir, 0.03 * n_dir, 0.24 * z_dir)
        builder.add_box(
            "Kitchen Hardware",
            palette["hardware"],
            f_orig + 0.21 * z_dir,
            0.03 * u_dir,
            0.14 * n_dir,
            0.03 * z_dir,
        )

    if add_hob and run_length >= 0.85:
        hob_w = min(0.62, run_length * 0.28)
        hob_d = 0.50
        hob_u = run_length * (0.74 if add_sink else 0.50) - 0.5 * hob_w
        hob_u = max(0.08, min(run_length - hob_w - 0.08, hob_u))
        hob_n = 0.06
        h_orig = o + hob_u * u_dir + hob_n * n_dir + z_top * z_dir
        builder.add_box("Kitchen Sink & Hob", palette["hob"], h_orig, hob_w * u_dir, hob_d * n_dir, 0.015 * z_dir)
        # 4 burner pads
        for bu in (0.27, 0.73):
            for bn in (0.28, 0.72):
                b_size = 0.11
                b_orig = (
                    h_orig
                    + (hob_w * bu - 0.5 * b_size) * u_dir
                    + (hob_d * bn - 0.5 * b_size) * n_dir
                    + 0.015 * z_dir
                )
                builder.add_box(
                    "Kitchen Burners",
                    palette["burner"],
                    b_orig,
                    b_size * u_dir,
                    b_size * n_dir,
                    0.008 * z_dir,
                )

    # 6. Backsplash
    backsplash_h = 0.60
    if include_backsplash:
        builder.add_box(
            "Kitchen Backsplash",
            palette["backsplash"],
            o + z_top * z_dir,
            run_length * u_dir,
            0.020 * n_dir,
            backsplash_h * z_dir,
        )

    # 7. Overhead wall cabinets
    if include_wall_cabinets:
        wall_z0 = z_top + backsplash_h
        wall_h = 0.80
        wall_d = 0.35
        w_orig = o + wall_z0 * z_dir
        builder.add_box(
            "Kitchen Wall Cabinets",
            palette["carcass"],
            w_orig,
            run_length * u_dir,
            wall_d * n_dir,
            wall_h * z_dir,
        )
        for i in range(n_modules):
            wd_orig = w_orig + (i * mod_w) * u_dir + wall_d * n_dir
            _add_styled_door(
                builder,
                wd_orig,
                u_dir,
                n_dir,
                mod_w,
                wall_h,
                style,
                palette,
                is_upper=True,
                handle_side="right" if i % 2 == 0 else "left",
            )


# =========================================================================== kitchen metadata & public builders


def _validate_kitchen_params(
    layout: str,
    length: float,
    return_length: float,
    style: str,
    finish: str,
    include_wall_cabinets: bool,
    include_tall_unit: bool,
    include_backsplash: bool,
) -> dict:
    lay = str(layout or "straight").strip().lower()
    if lay not in KITCHEN_LAYOUTS:
        raise ValueError(f"Unknown kitchen layout {layout!r}. Choose from {', '.join(KITCHEN_LAYOUTS)}.")
    sty = str(style or "modern").strip().lower()
    if sty not in KITCHEN_STYLES:
        raise ValueError(f"Unknown kitchen style {style!r}. Choose from {', '.join(KITCHEN_STYLES)}.")
    fin = str(finish or "warm_wood").strip().lower()
    if fin not in KITCHEN_FINISHES:
        raise ValueError(f"Unknown kitchen finish {finish!r}. Choose from {', '.join(KITCHEN_FINISHES)}.")
    L = float(length)
    R = float(return_length)
    if not (math.isfinite(L) and L >= 0.8):
        raise ValueError("Kitchen length must be at least 0.8 m.")
    if not (math.isfinite(R) and R >= 0.8):
        raise ValueError("Kitchen return_length must be at least 0.8 m.")
    return {
        "layout": lay,
        "length": round(L, 4),
        "return_length": round(R, 4),
        "style": sty,
        "finish": fin,
        "include_wall_cabinets": bool(include_wall_cabinets),
        "include_tall_unit": bool(include_tall_unit),
        "include_backsplash": bool(include_backsplash),
    }


def _kitchen_anchor(params: dict) -> np.ndarray:
    """Deterministic layout-only anchor point so style/finish swaps never shift world position."""
    L = float(params["length"])
    R = float(params["return_length"])
    lay = params["layout"]
    if lay == "straight":
        return np.array([0.5 * L, 0.315, 0.0], dtype=np.float64)
    if lay == "l_shape":
        return np.array([0.5 * L, 0.5 * R, 0.0], dtype=np.float64)
    # island: back run y in [0..0.63], walkway 1.10 m, island y in [1.73..2.63]
    return np.array([0.5 * L, 1.315, 0.0], dtype=np.float64)


def encode_kitchen_metadata(params: dict) -> str:
    """Encode kitchen parametric configuration into a ``ModelObject.source`` string."""
    return KITCHEN_SOURCE_PREFIX + json.dumps(params, sort_keys=True, separators=(",", ":"))


def parse_kitchen_metadata(model) -> dict | None:
    """Extract kitchen parametric metadata from a :class:`ModelObject` (or ``None`` if not a kitchen)."""
    src = str(getattr(model, "source", "") or "")
    if not src.startswith(KITCHEN_SOURCE_PREFIX):
        return None
    raw = src[len(KITCHEN_SOURCE_PREFIX):].strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return data


def build_kitchen_assembly(
    layout: str = "straight",
    length: float = 3.0,
    return_length: float = 2.2,
    style: str = "modern",
    finish: str = "warm_wood",
    include_wall_cabinets: bool = True,
    include_tall_unit: bool = True,
    include_backsplash: bool = True,
) -> list[MeshPart]:
    """Build a parametric modern modular kitchen assembly as closed :class:`MeshPart` objects.

    Args:
        layout: ``'straight'``, ``'l_shape'``, or ``'island'``.
        length: Total main run length along X in metres (default ``3.0``).
        return_length: Return wing length along Y for ``'l_shape'`` in metres (default ``2.2``).
        style: Door detailing profile — ``'modern'`` (slab + pulls), ``'shaker'`` (recessed
            5-piece rail & stile), or ``'handleless'`` (flush slab + recessed finger channel).
        finish: Palette preset — ``'warm_wood'``, ``'matte_white'``, ``'charcoal'``, or ``'sage'``.
        include_wall_cabinets: Add overhead wall cabinets along back/return wall.
        include_tall_unit: Add a full-height 0.60 m pantry / appliance tower at the end of the run.
        include_backsplash: Add a 0.60 m backsplash panel between countertop and wall cabinets.

    Returns:
        ``list[MeshPart]`` ready to add to a project via :func:`add_kitchen_model`.
    """
    params = _validate_kitchen_params(
        layout,
        length,
        return_length,
        style,
        finish,
        include_wall_cabinets,
        include_tall_unit,
        include_backsplash,
    )
    lay = params["layout"]
    L = params["length"]
    R = params["return_length"]
    sty = params["style"]
    pal = KITCHEN_FINISHES[params["finish"]]

    builder = _PartBuilder()
    u_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    n_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    z_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    tall_w = 0.60 if (params["include_tall_unit"] and L >= 1.5) else 0.0
    main_run_len = L - tall_w

    # 1. Main wall run along +X (back at y=0, facing +Y)
    _add_cabinet_run(
        builder,
        origin=np.array([0.0, 0.0, 0.0]),
        u_dir=u_x,
        n_dir=n_y,
        run_length=main_run_len,
        style=sty,
        palette=pal,
        include_backsplash=params["include_backsplash"],
        include_wall_cabinets=params["include_wall_cabinets"],
        add_sink=(lay != "island"),
        add_hob=True,
    )

    # 2. Optional full-height tall pantry / appliance unit at x = main_run_len..L
    if tall_w > 0.0:
        tall_h = 2.26
        plinth_h = 0.10
        depth = 0.60
        t_orig = np.array([main_run_len, 0.0, 0.0], dtype=np.float64)
        builder.add_box("Kitchen Plinth", pal["plinth"], t_orig, tall_w * u_x, (depth - 0.05) * n_y, plinth_h * z_dir)
        builder.add_box(
            "Kitchen Tall Unit",
            pal["carcass"],
            t_orig + plinth_h * z_dir,
            tall_w * u_x,
            depth * n_y,
            (tall_h - plinth_h) * z_dir,
        )
        # Split tall unit front into lower door (0.95 m) and upper pantry door (1.21 m)
        lower_h = 0.95
        upper_h = tall_h - plinth_h - lower_h
        _add_styled_door(
            builder,
            t_orig + plinth_h * z_dir + depth * n_y,
            u_x,
            n_y,
            tall_w,
            lower_h,
            sty,
            pal,
            is_upper=False,
        )
        _add_styled_door(
            builder,
            t_orig + (plinth_h + lower_h) * z_dir + depth * n_y,
            u_x,
            n_y,
            tall_w,
            upper_h,
            sty,
            pal,
            is_upper=True,
        )

    # 3. L-Shape return wing along +Y at x=0 (facing +X), starting cleanly past main base depth (0.63 m)
    if lay == "l_shape":
        corner_offset = 0.63
        ret_len = max(0.55, R - corner_offset)
        u_ret = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        n_ret = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        _add_cabinet_run(
            builder,
            origin=np.array([0.0, corner_offset, 0.0]),
            u_dir=u_ret,
            n_dir=n_ret,
            run_length=ret_len,
            style=sty,
            palette=pal,
            include_backsplash=params["include_backsplash"],
            include_wall_cabinets=params["include_wall_cabinets"],
            add_sink=False,
            add_hob=False,
        )

    # 4. Freestanding Kitchen Island in front of back run (1.10 m ergonomic walkway)
    if lay == "island":
        island_len = max(1.20, min(L * 0.72, L - 0.50))
        island_d = 0.90
        base_d = 0.65
        plinth_h = 0.10
        base_h = 0.72
        counter_t = 0.04
        ix0 = 0.5 * (L - island_len)
        iy0 = 1.73
        i_orig = np.array([ix0, iy0, 0.0], dtype=np.float64)

        # Island plinth & carcass (recessed overhang on +Y seating side)
        builder.add_box(
            "Kitchen Plinth",
            pal["plinth"],
            i_orig + 0.04 * n_y,
            island_len * u_x,
            (base_d - 0.08) * n_y,
            plinth_h * z_dir,
        )
        builder.add_box(
            "Kitchen Island",
            pal["carcass"],
            i_orig + plinth_h * z_dir,
            island_len * u_x,
            base_d * n_y,
            base_h * z_dir,
        )
        # Island doors facing the kitchen work aisle (-Y direction)
        n_mods = max(2, int(round(island_len / 0.60)))
        mod_w = island_len / float(n_mods)
        for i in range(n_mods):
            d_orig = i_orig + ((i + 1) * mod_w) * u_x + plinth_h * z_dir
            _add_styled_door(
                builder,
                d_orig,
                -u_x,
                -n_y,
                mod_w,
                base_h,
                sty,
                pal,
                is_upper=False,
                handle_side="right" if i % 2 == 0 else "left",
            )
        # Island countertop with 0.25 m seating breakfast overhang along +Y
        z_c = plinth_h + base_h
        builder.add_box(
            "Kitchen Countertop",
            pal["countertop"],
            i_orig + z_c * z_dir,
            island_len * u_x,
            island_d * n_y,
            counter_t * z_dir,
        )
        # Island prep sink centered on island countertop
        z_top = z_c + counter_t
        sw, sd = min(0.62, island_len * 0.35), 0.42
        s_orig = i_orig + (0.5 * (island_len - sw)) * u_x + 0.12 * n_y + z_top * z_dir
        rim, rh = 0.035, 0.012
        builder.add_box("Kitchen Sink & Hob", pal["sink"], s_orig, sw * u_x, rim * n_y, rh * z_dir)
        builder.add_box("Kitchen Sink & Hob", pal["sink"], s_orig + (sd - rim) * n_y, sw * u_x, rim * n_y, rh * z_dir)
        builder.add_box("Kitchen Sink & Hob", pal["sink"], s_orig, rim * u_x, sd * n_y, rh * z_dir)
        builder.add_box("Kitchen Sink & Hob", pal["sink"], s_orig + (sw - rim) * u_x, rim * u_x, sd * n_y, rh * z_dir)
        f_orig = i_orig + (0.5 * island_len - 0.015) * u_x + (0.12 + sd + 0.02) * n_y + z_top * z_dir
        builder.add_box("Kitchen Hardware", pal["hardware"], f_orig, 0.03 * u_x, 0.03 * n_y, 0.24 * z_dir)
        builder.add_box("Kitchen Hardware", pal["hardware"], f_orig - 0.11 * n_y + 0.21 * z_dir, 0.03 * u_x, 0.14 * n_y, 0.03 * z_dir)

    return builder.build()


def add_kitchen_model(
    project,
    *,
    layout: str = "straight",
    length: float = 3.0,
    return_length: float = 2.2,
    style: str = "modern",
    finish: str = "warm_wood",
    include_wall_cabinets: bool = True,
    include_tall_unit: bool = True,
    include_backsplash: bool = True,
    position=(0.0, 0.0, 0.0),
    name: str | None = None,
    checkpoint: bool = True,
):
    """Build and add a parametric modular kitchen to *project* with click-to-change metadata."""
    from .project import ModelObject, _translation

    params = _validate_kitchen_params(
        layout,
        length,
        return_length,
        style,
        finish,
        include_wall_cabinets,
        include_tall_unit,
        include_backsplash,
    )
    parts = build_kitchen_assembly(**params)
    anchor = _kitchen_anchor(params)
    local_parts = [
        replace(p, vertices=np.asarray(p.vertices, dtype=np.float64) - anchor)
        for p in parts
    ]
    pos = np.asarray(position, dtype=np.float64).reshape(-1)
    tx = float(pos[0]) if pos.size >= 1 else 0.0
    ty = float(pos[1]) if pos.size >= 2 else 0.0
    tz = float(pos[2]) if pos.size >= 3 else 0.0
    matrix = _translation(tx + float(anchor[0]), ty + float(anchor[1]), tz + float(anchor[2]))

    meta = dict(params)
    meta["anchor"] = [round(float(c), 6) for c in anchor]
    label = name or f"Kitchen ({params['layout'].replace('_', ' ').title()} · {params['style'].title()})"

    if checkpoint:
        project.checkpoint()
    m = ModelObject(
        id=project._next_model_id(),
        name=project._unique_model_name(label),
        parts=local_parts,
        matrix=matrix,
        layer=project.current_layer,
        source=encode_kitchen_metadata(meta),
    )
    project.models.append(m)
    return m


def restyled_kitchen_model(
    project,
    mid: int,
    *,
    style: str | None = None,
    finish: str | None = None,
    layout: str | None = None,
    length: float | None = None,
    return_length: float | None = None,
    include_wall_cabinets: bool | None = None,
    include_tall_unit: bool | None = None,
    include_backsplash: bool | None = None,
):
    """Click-to-Change style/finish swap for an existing modular kitchen model in-place.

    Preserves the model's ``id``, world transform ``matrix`` (position, rotation, scale),
    ``layer``, and parametric metadata in a single undoable checkpoint.
    """
    from .project import ModelObject

    target_id = int(mid)
    m = project.model(target_id)
    if m is None:
        raise ValueError(f"Kitchen model #{target_id} not found.")
    if target_id in project.locked_items()[1]:
        raise ValueError(f"Model '{m.name}' is locked: unlock it first.")

    meta = parse_kitchen_metadata(m)
    if meta is None:
        raise ValueError(f"Model '{m.name}' is not a parametric modular kitchen assembly.")

    merged = _validate_kitchen_params(
        layout=meta.get("layout", "straight") if layout is None else layout,
        length=meta.get("length", 3.0) if length is None else length,
        return_length=meta.get("return_length", 2.2) if return_length is None else return_length,
        style=meta.get("style", "modern") if style is None else style,
        finish=meta.get("finish", "warm_wood") if finish is None else finish,
        include_wall_cabinets=(
            meta.get("include_wall_cabinets", True)
            if include_wall_cabinets is None
            else include_wall_cabinets
        ),
        include_tall_unit=(
            meta.get("include_tall_unit", True)
            if include_tall_unit is None
            else include_tall_unit
        ),
        include_backsplash=(
            meta.get("include_backsplash", True)
            if include_backsplash is None
            else include_backsplash
        ),
    )

    parts = build_kitchen_assembly(**merged)
    old_anchor = meta.get("anchor")
    if old_anchor is not None and len(old_anchor) == 3 and merged["layout"] == meta.get("layout") and merged["length"] == meta.get("length") and merged["return_length"] == meta.get("return_length"):
        anchor = np.asarray(old_anchor, dtype=np.float64)
    else:
        anchor = _kitchen_anchor(merged)

    local_parts = [
        replace(p, vertices=np.asarray(p.vertices, dtype=np.float64) - anchor)
        for p in parts
    ]
    new_meta = dict(merged)
    new_meta["anchor"] = [round(float(c), 6) for c in anchor]

    project.checkpoint()
    updated = ModelObject(
        id=m.id,
        name=m.name,
        parts=local_parts,
        matrix=m.matrix.copy(),
        layer=m.layer,
        source=encode_kitchen_metadata(new_meta),
        color=None,
    )
    project.models = [updated if item.id == target_id else item for item in project.models]
    return updated


# =========================================================================== modular wardrobe builder


def build_wardrobe_mesh(
    width: float = 2.0,
    height: float = 2.4,
    depth: float = 0.60,
    doors: int = 3,
    style: str = "modern",
    loft: bool = True,
    finish: str = "warm_wood",
) -> list[MeshPart]:
    """Build a parametric modular wardrobe with optional overhead loft storage compartment.

    Args:
        width: Total width along X in metres (default ``2.0``).
        height: Total height along Z in metres (default ``2.4``).
        depth: Carcass depth along Y in metres (default ``0.60``).
        doors: Number of hinged door panels (default ``3``).
        style: ``'modern'`` (flat slab + vertical pulls) or ``'shaker'`` (recessed 5-piece panels).
        loft: Include an upper loft storage section when True.
        finish: Finish palette name from :data:`KITCHEN_FINISHES` (default ``'warm_wood'``).

    Returns:
        ``list[MeshPart]`` of closed, outward-normal meshes.
    """
    w = float(width)
    h = float(height)
    d = float(depth)
    n_doors = int(doors)
    sty = str(style or "modern").strip().lower()
    fin = str(finish or "warm_wood").strip().lower()

    if not (math.isfinite(w) and w >= 0.4):
        raise ValueError("Wardrobe width must be at least 0.4 m.")
    if not (math.isfinite(h) and h >= 1.0):
        raise ValueError("Wardrobe height must be at least 1.0 m.")
    if not (math.isfinite(d) and d >= 0.3):
        raise ValueError("Wardrobe depth must be at least 0.3 m.")
    if n_doors < 1 or n_doors > 12:
        raise ValueError("Wardrobe door count must be between 1 and 12.")
    if sty not in WARDROBE_STYLES:
        raise ValueError(f"Unknown wardrobe style {style!r}. Choose from {', '.join(WARDROBE_STYLES)}.")
    if fin not in KITCHEN_FINISHES:
        raise ValueError(f"Unknown finish {finish!r}. Choose from {', '.join(KITCHEN_FINISHES)}.")

    pal = KITCHEN_FINISHES[fin]
    builder = _PartBuilder()
    u_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    n_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    z_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    x0 = -0.5 * w
    plinth_h = 0.08
    loft_h = min(0.48, h * 0.22) if (loft and h >= 1.8) else 0.0
    main_h = h - plinth_h - loft_h

    # 1. Recessed plinth
    builder.add_aabb("Wardrobe Plinth", pal["plinth"], x0, 0.0, 0.0, x0 + w, d - 0.04, plinth_h)
    # 2. Main carcass
    builder.add_aabb("Wardrobe Carcass", pal["carcass"], x0, 0.0, plinth_h, x0 + w, d, plinth_h + main_h)
    # 3. Main doors
    door_w = w / float(n_doors)
    for i in range(n_doors):
        d_orig = np.array([x0 + i * door_w, d, plinth_h], dtype=np.float64)
        _add_styled_door(
            builder,
            d_orig,
            u_x,
            n_y,
            door_w,
            main_h,
            sty,
            pal,
            is_upper=False,
            door_part="Wardrobe Doors",
            panel_part="Wardrobe Panels",
            hw_part="Wardrobe Hardware",
            handle_side="right" if i % 2 == 0 else "left",
        )

    # 4. Optional top loft compartment
    if loft_h > 0.0:
        z_loft = plinth_h + main_h
        builder.add_aabb("Wardrobe Loft", pal["carcass"], x0, 0.0, z_loft, x0 + w, d, h)
        for i in range(n_doors):
            ld_orig = np.array([x0 + i * door_w, d, z_loft], dtype=np.float64)
            _add_styled_door(
                builder,
                ld_orig,
                u_x,
                n_y,
                door_w,
                loft_h,
                sty,
                pal,
                is_upper=True,
                door_part="Wardrobe Doors",
                panel_part="Wardrobe Panels",
                hw_part="Wardrobe Hardware",
                handle_side="right" if i % 2 == 0 else "left",
            )

    return builder.build()


# =========================================================================== POP / cove false ceiling builder


def build_false_ceiling_mesh(
    width: float = 5.0,
    depth: float = 4.0,
    drop: float = 0.18,
    border: float = 0.45,
    cove_recess: float = 0.10,
) -> list[MeshPart]:
    """Build a residential POP / gypsum dropped perimeter false ceiling with recessed LED cove pocket.

    Centered in XY (``[-width/2, +width/2] × [-depth/2, +depth/2]``) with bottom soffit
    at ``z = 0`` and upper ceiling slab at ``z = drop``.

    Args:
        width: Room ceiling width along X in metres (default ``5.0``).
        depth: Room ceiling depth along Y in metres (default ``4.0``).
        drop: Total drop depth of the perimeter soffit in metres (default ``0.18``).
        border: Width of the dropped perimeter soffit border in metres (default ``0.45``).
        cove_recess: Inward depth of the recessed LED cove light pocket in metres (default ``0.10``).

    Returns:
        ``list[MeshPart]`` of closed, outward-normal meshes.
    """
    w = float(width)
    d = float(depth)
    dr = float(drop)
    bd = float(border)
    cr = float(cove_recess)

    if not (math.isfinite(w) and w > 0.4):
        raise ValueError("Ceiling width must be greater than 0.4 m.")
    if not (math.isfinite(d) and d > 0.4):
        raise ValueError("Ceiling depth must be greater than 0.4 m.")
    if not (math.isfinite(dr) and dr > 0.04):
        raise ValueError("Ceiling drop must be greater than 0.04 m.")
    if not (math.isfinite(bd) and bd > 0.05):
        raise ValueError("Perimeter border width must be greater than 0.05 m.")
    if 2.0 * bd >= w - 0.10 or 2.0 * bd >= d - 0.10:
        raise ValueError("Perimeter border is too wide for the room ceiling dimensions.")
    if not (math.isfinite(cr) and cr >= 0.0):
        raise ValueError("Cove recess must be non-negative.")

    gypsum_col = (242, 240, 236)
    tray_col = (232, 230, 226)
    cove_led_col = (255, 242, 204)

    builder = _PartBuilder()
    hx = 0.5 * w
    hy = 0.5 * d
    slab_t = min(0.03, dr * 0.25)
    soffit_top = dr - slab_t

    # 1. Upper central ceiling backing slab
    builder.add_aabb("Ceiling Upper Slab", tray_col, -hx, -hy, soffit_top, hx, hy, dr)

    # 2. Four perimeter dropped soffit beams (South, North, West, East)
    builder.add_aabb("Ceiling Perimeter Soffit", gypsum_col, -hx, -hy, 0.0, hx, -hy + bd, soffit_top)
    builder.add_aabb("Ceiling Perimeter Soffit", gypsum_col, -hx, hy - bd, 0.0, hx, hy, soffit_top)
    builder.add_aabb("Ceiling Perimeter Soffit", gypsum_col, -hx, -hy + bd, 0.0, -hx + bd, hy - bd, soffit_top)
    builder.add_aabb("Ceiling Perimeter Soffit", gypsum_col, hx - bd, -hy + bd, 0.0, hx, hy - bd, soffit_top)

    # 3. Recessed LED cove lip & warm LED light strip around inner opening
    ix = hx - bd
    iy = hy - bd
    eff_cove = min(cr, ix * 0.45, iy * 0.45)
    if eff_cove > 0.01:
        lip_t = min(0.025, soffit_top * 0.25)
        baffle_t = 0.020
        baffle_h = min(0.055, soffit_top * 0.45)

        # Horizontal cove shelf projecting inward by eff_cove along all 4 sides
        builder.add_aabb("Ceiling Cove Pocket", gypsum_col, -ix, -iy, 0.0, ix, -iy + eff_cove, lip_t)
        builder.add_aabb("Ceiling Cove Pocket", gypsum_col, -ix, iy - eff_cove, 0.0, ix, iy, lip_t)
        builder.add_aabb("Ceiling Cove Pocket", gypsum_col, -ix, -iy + eff_cove, 0.0, -ix + eff_cove, iy - eff_cove, lip_t)
        builder.add_aabb("Ceiling Cove Pocket", gypsum_col, ix - eff_cove, -iy + eff_cove, 0.0, ix, iy - eff_cove, lip_t)

        # Upright front cove baffle edge concealing the LED strip
        bx = ix - eff_cove
        by = iy - eff_cove
        builder.add_aabb("Ceiling Cove Pocket", gypsum_col, -bx - baffle_t, -by - baffle_t, lip_t, bx + baffle_t, -by, baffle_h)
        builder.add_aabb("Ceiling Cove Pocket", gypsum_col, -bx - baffle_t, by, lip_t, bx + baffle_t, by + baffle_t, baffle_h)
        builder.add_aabb("Ceiling Cove Pocket", gypsum_col, -bx - baffle_t, -by, lip_t, -bx, by, baffle_h)
        builder.add_aabb("Ceiling Cove Pocket", gypsum_col, bx, -by, lip_t, bx + baffle_t, by, baffle_h)

        # Warm glowing LED strip tucked inside the cove pocket
        led_w = min(0.020, eff_cove * 0.4)
        led_h = 0.012
        lx0 = -ix + 0.01
        lx1 = ix - 0.01
        ly0 = -iy + 0.01
        ly1 = iy - 0.01
        if lx1 - lx0 > 2.0 * led_w and ly1 - ly0 > 2.0 * led_w:
            builder.add_aabb("Cove LED Strip", cove_led_col, lx0, ly0, lip_t, lx1, ly0 + led_w, lip_t + led_h)
            builder.add_aabb("Cove LED Strip", cove_led_col, lx0, ly1 - led_w, lip_t, lx1, ly1, lip_t + led_h)
            builder.add_aabb("Cove LED Strip", cove_led_col, lx0, ly0 + led_w, lip_t, lx0 + led_w, ly1 - led_w, lip_t + led_h)
            builder.add_aabb("Cove LED Strip", cove_led_col, lx1 - led_w, ly0 + led_w, lip_t, lx1, ly1 - led_w, lip_t + led_h)

    return builder.build()
