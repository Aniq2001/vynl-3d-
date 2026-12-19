"""Copy and paste textures/materials for 3D models (and between buildings and models).

Zero-AI, deterministic texture transfer supporting:
- Copying a model's texture (single part or whole multi-part model)
- Pasting onto one or more target models (1-to-1 per-part transfer when part counts match,
  or clean metric-tiled / fitted application across all parts of any target model)
- Pasting onto a specific clicked part of a multi-part model
- Copying a surface texture from a building (walls/roof) to paste onto 3D models
- Fast image fingerprinting so the UI knows when an external image was newly copied to the
  system clipboard (browser Copy image, Win+Shift+S screenshot, or copied image file)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from . import design_materials as dm

DEFAULT_TILE = (1.0, 1.0)


@dataclass(frozen=True)
class PartAppearance:
    """Captured look of a single MeshPart (textured or solid colour)."""
    image: np.ndarray | None = None
    color: tuple[int, int, int] | None = None
    tile: tuple[float, float] = DEFAULT_TILE
    fit: bool = False
    name: str = ""


@dataclass
class CopiedTexture:
    """A texture or material held in the texture clipboard."""
    name: str
    image: np.ndarray | None = None
    color: tuple[int, int, int] | None = None
    tile: tuple[float, float] = DEFAULT_TILE
    fit: bool = False
    per_part: list[PartAppearance] | None = None
    source_kind: str = "model"  # "model", "part", "building", "clipboard", "material", "file"

    def preview_image(self) -> np.ndarray:
        """RGB uint8 array suitable for displaying a UI swatch thumbnail."""
        if self.image is not None:
            arr = np.asarray(self.image)
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=2)
            if arr.ndim == 3 and arr.shape[2] >= 3:
                return np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
        rgb = self.color if self.color is not None else (200, 200, 200)
        return np.full((32, 32, 3), tuple(int(c) for c in rgb[:3]), dtype=np.uint8)

    def has_distinct_parts(self) -> bool:
        """True when per_part holds more than one part with genuinely distinct appearances."""
        if not self.per_part or len(self.per_part) <= 1:
            return False
        first = self.per_part[0]
        first_fp = image_fingerprint(first.image) if first.image is not None else None
        for p in self.per_part[1:]:
            p_fp = image_fingerprint(p.image) if p.image is not None else None
            if p_fp != first_fp or p.color != first.color:
                return True
        return False


def _to_rgb_uint8(image) -> np.ndarray:
    """Normalize an image array to contiguous RGB uint8 (composites RGBA over white if needed)."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        # Preserve RGB directly when opaque; blend transparent pixels over neutral light grey
        alpha = arr[..., 3:4].astype(np.float32) / 255.0
        if np.all(arr[..., 3] == 255):
            arr = arr[..., :3]
        else:
            rgb = arr[..., :3].astype(np.float32) * alpha + 240.0 * (1.0 - alpha)
            arr = np.clip(rgb, 0, 255).astype(np.uint8)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr, dtype=np.uint8)


def image_fingerprint(image) -> str:
    """Fast deterministic hash of an image array (shape + sampled/full bytes)."""
    if image is None:
        return ""
    arr = np.ascontiguousarray(np.asarray(image))
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{arr.shape}:{arr.dtype}".encode("ascii"))
    if arr.nbytes <= 262_144:
        h.update(memoryview(arr))
    else:
        # Downsample deterministically for huge photos so clipboard checks stay instant (<1 ms)
        step_y = max(1, arr.shape[0] // 128)
        step_x = max(1, arr.shape[1] // 128)
        h.update(np.ascontiguousarray(arr[::step_y, ::step_x]).tobytes())
    return h.hexdigest()


def _part_appearance(part, fallback_name: str = "") -> PartAppearance:
    """Extract appearance (image + tile, or plain colour) from a single MeshPart."""
    if part.image is not None:
        made = dm.made_here(part.image)
        if made is not None:
            mat_name, tile = made
            return PartAppearance(
                image=np.ascontiguousarray(np.asarray(part.image, dtype=np.uint8)),
                color=tuple(int(c) for c in part.color[:3]) if part.color is not None else None,
                tile=(float(tile[0]), float(tile[1])),
                fit=False,
                name=mat_name,
            )
        img = _to_rgb_uint8(part.image)
        flat = dm.plain_colour(img)
        if flat is not None:
            return PartAppearance(
                image=None,
                color=flat,
                tile=DEFAULT_TILE,
                fit=False,
                name="Colour #%02x%02x%02x" % flat,
            )
        mean = tuple(int(c) for c in img[..., :3].reshape(-1, 3).mean(axis=0))
        return PartAppearance(
            image=img,
            color=mean,
            tile=DEFAULT_TILE,
            fit=False,
            name=fallback_name or "Model texture",
        )
    rgb = tuple(int(c) for c in part.color[:3]) if part.color is not None else (200, 200, 200)
    return PartAppearance(
        image=None,
        color=rgb,
        tile=DEFAULT_TILE,
        fit=False,
        name="Colour #%02x%02x%02x" % rgb,
    )


def extract_model_texture(model, part_index: int | None = None) -> CopiedTexture:
    """Capture the texture/material of *model* (or of *part_index* alone when specified).

    When *part_index* is None on a multi-part model, captures both:
    - the dominant textured part as the primary `image`/`color` (so it pastes cleanly onto
      any unrelated model), AND
    - `per_part` appearances for every part (so pasting onto a model with the same number of
      parts transfers each part's texture 1-to-1).
    """
    if model is None:
        raise ValueError("No model provided.")
    label = str(getattr(model, "name", "") or f"Model #{getattr(model, 'id', '')}").strip()

    # Whole-model solid colour override takes precedence when set
    if getattr(model, "color", None) is not None and part_index is None:
        rgb = tuple(int(c) for c in model.color[:3])
        return CopiedTexture(
            name=f"{label} (#%02x%02x%02x)" % rgb,
            image=None,
            color=rgb,
            tile=DEFAULT_TILE,
            fit=False,
            per_part=None,
            source_kind="model",
        )

    parts = list(getattr(model, "parts", ()) or ())
    if not parts:
        rgb = tuple(int(c) for c in model.color[:3]) if getattr(model, "color", None) is not None else (200, 200, 200)
        return CopiedTexture(name=label, image=None, color=rgb, source_kind="model")

    if part_index is not None and 0 <= int(part_index) < len(parts):
        if getattr(model, "color", None) is not None:
            rgb = tuple(int(c) for c in model.color[:3])
            return CopiedTexture(
                name="Colour #%02x%02x%02x" % rgb,
                image=None,
                color=rgb,
                source_kind="part",
            )
        pa = _part_appearance(parts[int(part_index)], fallback_name=label)
        return CopiedTexture(
            name=pa.name or label,
            image=pa.image,
            color=pa.color,
            tile=pa.tile,
            fit=pa.fit,
            per_part=None,
            source_kind="part",
        )

    # Whole model: capture every part and pick the dominant textured part (by face count) as primary
    captured = [_part_appearance(p, fallback_name=label) for p in parts]
    textured_indices = [i for i, pa in enumerate(captured) if pa.image is not None]
    if textured_indices:
        best_i = max(textured_indices, key=lambda i: len(parts[i].faces))
    else:
        best_i = max(range(len(parts)), key=lambda i: len(parts[i].faces))
    primary = captured[best_i]
    name = primary.name if primary.name and primary.name != "Model texture" else label
    return CopiedTexture(
        name=name,
        image=primary.image,
        color=primary.color,
        tile=primary.tile,
        fit=primary.fit,
        per_part=captured if len(captured) > 1 else None,
        source_kind="model",
    )


def extract_building_texture(project, bid: int, kind: str = "walls") -> CopiedTexture | None:
    """Capture the surface texture or solid colour of building *bid* (*kind*: 'walls' or 'roof')."""
    from .project import KIND_NAMES

    b = project.building(int(bid))
    if b is None:
        return None
    tex = project.building_textures.get(int(bid), {}).get(kind)
    if tex is None:
        fov = getattr(project, "building_face_textures", {}).get(int(bid), {})
        if fov and hasattr(project, "_face_key_kind"):
            tex = next((t for fk, t in fov.items() if project._face_key_kind(int(bid), fk) == kind), None)
    if tex is None:
        tex = project.textures.get(kind)
    if tex is not None and getattr(tex, "image", None) is not None:
        img = _to_rgb_uint8(tex.image)
        return CopiedTexture(
            name=str(getattr(tex, "name", "") or f"Building #{bid} {kind}"),
            image=img,
            color=tuple(int(c) for c in img.reshape(-1, 3).mean(axis=0)),
            tile=(float(getattr(tex, "tile_w", 1.0)), float(getattr(tex, "tile_h", 1.0))),
            fit=False,
            per_part=None,
            source_kind="building",
        )
    code = next((k for k, v in KIND_NAMES.items() if v == kind), "walls")
    rgb = tuple(int(c) for c in project.colors.get(code, (200, 200, 200))[:3])
    return CopiedTexture(
        name=f"Building #{bid} {kind} (#%02x%02x%02x)" % rgb,
        image=None,
        color=rgb,
        tile=DEFAULT_TILE,
        fit=False,
        per_part=None,
        source_kind="building",
    )


def texture_from_image(image, name: str = "Pasted texture", tile: tuple[float, float] = DEFAULT_TILE,
                       fit: bool = False, source_kind: str = "clipboard") -> CopiedTexture:
    """Wrap any raw RGB/RGBA image array into a CopiedTexture."""
    img = _to_rgb_uint8(image)
    flat = dm.plain_colour(img)
    if flat is not None:
        return CopiedTexture(
            name=name or ("Colour #%02x%02x%02x" % flat),
            image=None,
            color=flat,
            tile=(float(tile[0]), float(tile[1])),
            fit=bool(fit),
            per_part=None,
            source_kind=source_kind,
        )
    mean = tuple(int(c) for c in img.reshape(-1, 3).mean(axis=0))
    return CopiedTexture(
        name=name or "Pasted texture",
        image=img,
        color=mean,
        tile=(float(tile[0]), float(tile[1])),
        fit=bool(fit),
        per_part=None,
        source_kind=source_kind,
    )


def apply_texture_to_models(
    project,
    mids,
    tex: CopiedTexture,
    *,
    part_index: int | None = None,
    tile_override: tuple[float, float] | None = None,
    fit_override: bool | None = None,
    checkpoint: bool = True,
) -> int:
    """Apply *tex* onto models *mids* (or a single *part_index* when given).

    - Respects locked layers (locked models are skipped).
    - Uses one single undo checkpoint when *checkpoint* is True.
    - When pasting a multi-part `CopiedTexture` onto a target model with the exact same
      number of parts (and *part_index* is None), transfers each part's texture/colour 1-to-1!
    - Otherwise applies the primary `image`/`color` cleanly across every part of each target model.
    Returns the number of models modified.
    """
    locked = project.locked_items()[1]
    models = [m for m in (project.model(int(i)) for i in mids) if m is not None and m.id not in locked]
    if not models:
        return 0

    fit = tex.fit if fit_override is None else bool(fit_override)
    tile = tex.tile if tile_override is None else (float(tile_override[0]), float(tile_override[1]))

    # Single-part mode (e.g. right-click "Paste texture to this part")
    if part_index is not None:
        idx = int(part_index)
        valid = [m for m in models if 0 <= idx < len(m.parts)]
        if not valid:
            return 0
        if checkpoint:
            project.checkpoint()
        for m in valid:
            base = list(m.parts) if m.color is None else [dm.painted(p, colour=m.color, remember=True) for p in m.parts]
            base[idx] = dm.painted(base[idx], image=tex.image, tile=tile, colour=tex.color, fit=fit, remember=True)
            m.parts = base
            m.color = None
            m._bounds_cache = None
        return len(valid)

    # Whole-model mode: partition models into 1-to-1 per-part matches vs uniform paint
    use_per_part = bool(tex.per_part) and tex.has_distinct_parts() and fit_override is None
    if checkpoint:
        project.checkpoint()

    changed = 0
    for m in models:
        if use_per_part and len(m.parts) == len(tex.per_part):
            new_parts = []
            for p, pa in zip(m.parts, tex.per_part):
                p_tile = pa.tile if tile_override is None else tile
                new_parts.append(dm.painted(p, image=pa.image, tile=p_tile, colour=pa.color, fit=pa.fit, remember=True))
            m.parts = new_parts
            m.color = None
            m._bounds_cache = None
            changed += 1
        else:
            m.parts = [dm.painted(p, image=tex.image, tile=tile, colour=tex.color, fit=fit, remember=True)
                       for p in m.parts]
            m.color = None
            m._bounds_cache = None
            changed += 1
    return changed
