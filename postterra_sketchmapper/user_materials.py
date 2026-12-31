"""Persistent user texture folder library for SketchMapper's Materials panel.

Pure Python (zero Qt): scans a user-selected local folder (optionally including
subfolders), copies valid texture images into SketchMapper's local
``user_materials`` directory, tracks them in ``index.json``, deduplicates
identical file contents by SHA-256 hash, handles duplicate filenames cleanly
without overwriting distinct textures, and decodes RGB / RGBA / grayscale /
16-bit TIFF images as contiguous ``(H, W, 3)`` ``uint8`` RGB NumPy arrays.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import weakref

import numpy as np

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
})
DEFAULT_TILE_SIZE: tuple[float, float] = (3.0, 3.0)
THUMB_SIZE = 128  # longest side of the small pictures shown in the lists
THUMB_DIR = "thumbs"
MANIFEST_NAME = "index.json"
MANIFEST_VERSION = 1

_SKIP_DIRS: frozenset[str] = frozenset({
    "__pycache__",
    "node_modules",
    "$recycle.bin",
    "system volume information",
    ".git",
    ".hg",
    ".svn",
    ".cache",
    ".thumbs",
    ".trashes",
    ".spotlight-v100",
    "thumbs.db",
})

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def default_root() -> Path:
    """Default on-disk directory matching ``store.app_data_dir() / 'user_materials'`` without importing Qt."""
    home = os.environ.get("POSTTERRA_HOME")
    if home:
        path = Path(home) / "data" / "user_materials"
        path.mkdir(parents=True, exist_ok=True)
        return path
    if os.name == "nt" and os.environ.get("APPDATA"):
        base = Path(os.environ["APPDATA"]) / "PostTerra SketchMapper"
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        base = (Path(xdg) if xdg else Path.home() / ".local" / "share") / "PostTerra SketchMapper"
    path = base / "user_materials"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _norm_path_key(path: str | Path) -> str:
    try:
        resolved = str(Path(path).resolve())
    except OSError:
        resolved = str(path)
    return os.path.normcase(resolved)


def _is_hidden_or_skipped_dir(name: str) -> bool:
    if not name or name.startswith("."):
        return True
    return name.lower() in _SKIP_DIRS


def _is_hidden_file(name: str) -> bool:
    return not name or name.startswith(".") or name.startswith("._")


def is_supported_image(path: Path) -> bool:
    """Return True if *path* is a non-hidden file with a supported texture extension."""
    return (
        path.is_file()
        and not _is_hidden_file(path.name)
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def file_sha256(path: Path) -> str:
    """Return hex SHA-256 digest of *path*'s raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _scale_numeric_array_to_uint8(arr: np.ndarray, *, is_16bit: bool = False) -> np.ndarray:
    """Convert a 16-bit, 32-bit integer, or floating-point image array cleanly to ``uint8``."""
    if arr.dtype == np.uint8:
        return arr
    if is_16bit or arr.dtype == np.uint16:
        scaled = np.clip(np.round(arr.astype(np.float32) / 257.0), 0.0, 255.0)
        return scaled.astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        vals = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        lo = float(vals.min()) if vals.size else 0.0
        hi = float(vals.max()) if vals.size else 0.0
        if 0.0 <= lo and hi <= 1.0:
            return np.clip(np.round(vals * 255.0), 0.0, 255.0).astype(np.uint8)
        if 0.0 <= lo and hi <= 255.0:
            return np.clip(np.round(vals), 0.0, 255.0).astype(np.uint8)
        if hi > lo:
            norm = (vals - lo) / (hi - lo)
            return np.clip(np.round(norm * 255.0), 0.0, 255.0).astype(np.uint8)
        return np.zeros(vals.shape, dtype=np.uint8)
    # Signed/unsigned 32-bit integer (e.g. PIL mode "I")
    vals = arr.astype(np.float32)
    lo = float(vals.min()) if vals.size else 0.0
    hi = float(vals.max()) if vals.size else 0.0
    if 0.0 <= lo and hi <= 255.0:
        return np.clip(np.round(vals), 0.0, 255.0).astype(np.uint8)
    if 0.0 <= lo and hi <= 65535.0:
        return np.clip(np.round(vals / 257.0), 0.0, 255.0).astype(np.uint8)
    if hi > lo:
        norm = (vals - lo) / (hi - lo)
        return np.clip(np.round(norm * 255.0), 0.0, 255.0).astype(np.uint8)
    return np.zeros(vals.shape, dtype=np.uint8)


def _to_rgb_3ch(u8: np.ndarray) -> np.ndarray:
    """Ensure a ``uint8`` array has shape ``(H, W, 3)`` and is C-contiguous."""
    if u8.ndim == 2:
        out = np.stack([u8, u8, u8], axis=-1)
    elif u8.ndim == 3 and u8.shape[2] == 1:
        out = np.repeat(u8, 3, axis=-1)
    elif u8.ndim == 3 and u8.shape[2] >= 3:
        out = u8[..., :3]
    else:
        raise ValueError(f"Unsupported image shape: {u8.shape}")
    if out.shape[0] < 1 or out.shape[1] < 1:
        raise ValueError(f"Empty image dimensions: {out.shape}")
    return np.ascontiguousarray(out, dtype=np.uint8)


def load_rgb_image(path: Path | str, *, see_through: bool = False) -> np.ndarray:
    """Load any supported texture image as a contiguous ``(H, W, 3)`` ``uint8`` RGB array.

    Handles RGB, RGBA/LA/palette-with-transparency, grayscale (L/1), CMYK,
    16-bit TIFF (``I;16*``), 32-bit integer (``I``), and float32 (``F``) TIFFs cleanly.
    With *see_through*, a picture with see-through places stays that way: ``(H, W, 4)``.
    """
    from PIL import Image, ImageOps

    p = Path(path)
    with Image.open(p) as im:
        im.load()
        mode = im.mode
        is_numeric = mode.startswith("I") or mode == "F"
        if not is_numeric:
            try:
                im = ImageOps.exif_transpose(im)
            except Exception:
                pass
            mode = im.mode

        if is_numeric:
            arr = np.asarray(im)
            u8 = _scale_numeric_array_to_uint8(arr, is_16bit=mode.startswith("I;16"))
            return _to_rgb_3ch(u8)

        has_alpha = mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in im.info)
        if has_alpha:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.shape[0] < 1 or rgba.shape[1] < 1:
                raise ValueError(f"Invalid RGBA image: {rgba.shape}")
            if np.all(rgba[..., 3] == 255):
                return np.ascontiguousarray(rgba[..., :3])
            if see_through:
                return rgba.copy()
            alpha = rgba[..., 3:4].astype(np.float32) / 255.0
            bg = np.full((rgba.shape[0], rgba.shape[1], 3), 255.0, dtype=np.float32)
            blended = rgba[..., :3].astype(np.float32) * alpha + bg * (1.0 - alpha)
            return np.ascontiguousarray(np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8))

        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return _to_rgb_3ch(rgb)


def _sanitize_stem(stem: str) -> str:
    cleaned = _SAFE_STEM_RE.sub("_", stem.strip()).strip("._-")
    if not cleaned:
        cleaned = "texture"
    return cleaned[:64]


@dataclass(frozen=True)
class UserMaterialItem:
    """One copied texture stored in the local user materials library."""

    key: str
    name: str
    filename: str
    source_path: str
    source_folder: str
    sha256: str
    tile_w: float = DEFAULT_TILE_SIZE[0]
    tile_h: float = DEFAULT_TILE_SIZE[1]
    added_at: str = ""
    picked: bool = False  # chosen by itself too, not only with its folder: its see-through places stay

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "filename": self.filename,
            "source_path": self.source_path,
            "source_folder": self.source_folder,
            "sha256": self.sha256,
            "tile_w": float(self.tile_w),
            "tile_h": float(self.tile_h),
            "added_at": self.added_at,
            **({"picked": True} if self.picked else {}),
        }

    @classmethod
    def from_dict(cls, data: dict) -> UserMaterialItem | None:
        if not isinstance(data, dict):
            return None
        key = str(data.get("key") or "").strip()
        filename = str(data.get("filename") or "").strip()
        if not key or not filename:
            return None
        name = str(data.get("name") or Path(filename).stem).strip() or key
        try:
            tile_w = float(data.get("tile_w", DEFAULT_TILE_SIZE[0]))
            tile_h = float(data.get("tile_h", DEFAULT_TILE_SIZE[1]))
        except (TypeError, ValueError):
            tile_w, tile_h = DEFAULT_TILE_SIZE
        if not 0 < tile_w < float("inf"):  # nor NaN: it is painted exactly so
            tile_w = DEFAULT_TILE_SIZE[0]
        if not 0 < tile_h < float("inf"):
            tile_h = DEFAULT_TILE_SIZE[1]
        return cls(
            key=key,
            name=name,
            filename=filename,
            source_path=str(data.get("source_path") or ""),
            source_folder=str(data.get("source_folder") or ""),
            sha256=str(data.get("sha256") or ""),
            tile_w=tile_w,
            tile_h=tile_h,
            added_at=str(data.get("added_at") or ""),
            picked=data.get("picked") is True,
        )


@dataclass
class ImportSummary:
    """Result summary returned by ``import_from_folder``, ``import_files`` and ``refresh_folders``."""

    added: int = 0
    skipped: int = 0
    failed: int = 0
    items: list[UserMaterialItem] = field(default_factory=list)
    source_folder: str = ""
    too_large: list[str] = field(default_factory=list)  # names of files with too many pixels (``failed`` too)
    not_kept: int = 0  # pictures that are fine, but could not be copied (``failed`` too)


class UserMaterialLibrary:
    """Persistent store of texture images copied from user-selected local folders."""

    def __init__(self, root: Path | str | None = None):
        self.root: Path = Path(root) if root is not None else default_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self._manifest_path: Path = self.root / MANIFEST_NAME
        self._items: list[UserMaterialItem] = []
        self._folders: list[dict] = []
        self._loaded = weakref.WeakValueDictionary()  # the pictures something still uses: load_picture
        self.reload()

    # ------------------------------------------------------------------ manifest persistence
    def reload(self) -> bool:
        """Read the list again: another window of the app may have changed it. Done before each change too, so that
        no window writes over what another one added. A list that cannot be read now leaves this one as it is.
        True when the list is another one than before."""
        before = self._items, self._folders
        try:
            raw = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(raw, dict):
            return False
        self._items, self._folders = [], []
        seen_keys: set[str] = set()
        for entry in raw.get("items") or []:
            item = UserMaterialItem.from_dict(entry)
            if item is not None and item.key not in seen_keys:
                seen_keys.add(item.key)
                self._items.append(item)
        seen_folders: set[str] = set()
        for fentry in raw.get("folders") or []:
            if isinstance(fentry, str):
                fpath, rec = fentry.strip(), True
            elif isinstance(fentry, dict):
                fpath = str(fentry.get("path") or "").strip()
                rec = bool(fentry.get("recursive", True))
            else:
                continue
            if not fpath:
                continue
            fkey = _norm_path_key(fpath)
            if fkey not in seen_folders:
                seen_folders.add(fkey)
                self._folders.append({"path": fpath, "recursive": rec})
        return (self._items, self._folders) != before

    def _save_manifest(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": MANIFEST_VERSION,
            "folders": list(self._folders),
            "items": [it.to_dict() for it in self._items],
        }
        tmp = self._manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._manifest_path)

    def _record_folder(self, folder: Path, recursive: bool) -> None:
        resolved = str(folder)
        fkey = _norm_path_key(resolved)
        for entry in self._folders:
            if _norm_path_key(entry["path"]) == fkey:
                entry["path"] = resolved
                entry["recursive"] = bool(recursive)
                return
        self._folders.append({"path": resolved, "recursive": bool(recursive)})

    # ------------------------------------------------------------------ inspection & loading
    def item_path(self, item_or_key: UserMaterialItem | str) -> Path:
        if isinstance(item_or_key, UserMaterialItem):
            return self.root / item_or_key.filename
        item = self.get(item_or_key)
        if item is None:
            raise KeyError(f"Unknown user material: {item_or_key!r}")
        return self.root / item.filename

    def get(self, key: str) -> UserMaterialItem | None:
        for it in self._items:
            if it.key == key:
                return it
        return None

    def list_materials(self) -> list[UserMaterialItem]:
        """Return all persisted materials whose copied texture file exists on disk."""
        return [it for it in self._items if (self.root / it.filename).is_file()]

    def list_folders(self) -> list[dict]:
        """Return previously imported folder records ``{'path': str, 'recursive': bool}``."""
        return [dict(f) for f in self._folders]

    def load_image(self, key: str) -> np.ndarray:
        """Load the copied texture image for *key* as a ``(H, W, 3)`` ``uint8`` RGB array."""
        item = self.get(key)
        if item is None:
            raise KeyError(f"Unknown user material: {key!r}")
        path = self.root / item.filename
        if not path.is_file():
            raise FileNotFoundError(f"Copied material file missing: {path}")
        return load_rgb_image(path)

    def load_picture(self, key: str) -> np.ndarray:
        """The picture to paint with: as ``load_image``, but a file picked by itself keeps its see-through places.
        The same array again while something still uses it: walls painted in turns with two photos share them."""
        item = self.get(key)
        path = self.item_path(item) if item is not None else None
        if path is None or not path.is_file():
            return self.load_image(key)  # says what is wrong
        see_through = item.picked or not item.source_folder
        stat = path.stat()  # a file changed by hand in the folder is another picture
        which = (item.sha256, see_through, stat.st_mtime_ns, stat.st_size)
        image = self._loaded.get(which) if item.sha256 else None
        if image is None:
            image = load_rgb_image(path, see_through=see_through)
            if item.sha256:
                self._loaded[which] = image
        return image

    def _thumb_path(self, item: UserMaterialItem) -> Path | None:
        """Named after the picture itself: never the one of another picture that had the same key before."""
        return self.root / THUMB_DIR / f"{item.sha256}.png" if re.fullmatch(r"[0-9a-f]{64}", item.sha256) else None

    def load_thumb(self, key: str) -> np.ndarray:
        """A small RGB copy of the texture for the lists (big photos are only read whole to paint with them)."""
        item = self.get(key)
        path = self._thumb_path(item) if item is not None else None
        if path is not None and path.is_file():
            try:
                return load_rgb_image(path)
            except Exception:  # damaged: made again
                pass
        return self._make_thumb(item, self.load_image(key))

    def _make_thumb(self, item: UserMaterialItem, image: np.ndarray) -> np.ndarray:
        from PIL import Image

        im = Image.fromarray(image)
        im.thumbnail((THUMB_SIZE, THUMB_SIZE))
        path = self._thumb_path(item)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                im.save(path)
            except OSError:  # it is made again next time
                pass
        return np.array(im)

    def set_size(self, key: str, tile_w: float, tile_h: float) -> UserMaterialItem | None:
        """Keep a new size (metres) for the material *key*."""
        self.reload()
        for i, it in enumerate(self._items):
            if it.key == key and tile_w > 0 and tile_h > 0:
                self._items[i] = replace(it, tile_w=float(tile_w), tile_h=float(tile_h))
                self._save_manifest()
                return self._items[i]
        return None

    # ------------------------------------------------------------------ scanning & importing
    def _scan_folder(self, folder: Path, *, recursive: bool) -> list[Path]:
        """Deterministically list candidate image files in *folder*, skipping hidden/cache dirs and ``self.root``."""
        root_key = _norm_path_key(self.root)
        candidates: list[Path] = []
        if not recursive:
            try:
                entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                return []
            for p in entries:
                if is_supported_image(p):
                    candidates.append(p)
            return candidates

        for dirpath, dirnames, filenames in os.walk(folder):
            cur = Path(dirpath)
            if _norm_path_key(cur) == root_key:
                dirnames[:] = []
                continue
            kept_dirs = []
            for d in sorted(dirnames, key=str.lower):
                if _is_hidden_or_skipped_dir(d):
                    continue
                if _norm_path_key(cur / d) == root_key:
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs
            for fname in sorted(filenames, key=str.lower):
                if _is_hidden_file(fname):
                    continue
                p = cur / fname
                if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.is_file():
                    candidates.append(p)
        return candidates

    def import_from_folder(
        self,
        folder_path: Path | str,
        *,
        recursive: bool = True,
        tile_w: float = DEFAULT_TILE_SIZE[0],
        tile_h: float = DEFAULT_TILE_SIZE[1],
    ) -> ImportSummary:
        """Scan *folder_path* and copy valid texture images into the local user materials library.

        - Non-image files are ignored silently.
        - Identical file contents (by SHA-256) already in the library are skipped.
        - Distinct images sharing the same filename are stored under a unique filename and
          display name without overwriting existing textures.
        - Corrupt/unreadable image files are counted in ``failed`` and never copied.
        """
        folder = Path(folder_path).resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"Texture folder not found: {folder_path}")

        self.root.mkdir(parents=True, exist_ok=True)
        return self._copy_in(self._scan_folder(folder, recursive=recursive), folder, (tile_w, tile_h),
                             recursive=recursive)

    def import_files(self, paths, size: tuple[float, float] | None = None) -> ImportSummary:
        """Copy the picture files *paths* into the library, each ``DEFAULT_TILE_SIZE`` wide in its own shape, or
        with *size* (metres). The folders they are in are not remembered or searched. ``items`` holds the materials of
        all of them, in order, those that were in the library already (``skipped``) too: these keep their size, but
        without *size* one of a folder that is still the square all of them start with gets its own shape."""
        self.root.mkdir(parents=True, exist_ok=True)
        return self._copy_in([Path(p) for p in paths], None, size)

    def _copy_in(self, files: list[Path], folder: Path | None, size: tuple[float, float] | None,
                 recursive: bool = True) -> ImportSummary:
        """Copy *files* in; *size* is their tile (None: the picture's own shape). *folder*: the one they came from
        (None: they were picked by themselves, and those that are known are listed too)."""
        from PIL import Image

        self.reload()
        active_items = self.list_materials()
        existing_hashes: dict[str, UserMaterialItem] = {it.sha256: it for it in active_items if it.sha256}
        existing_keys: set[str] = {it.key.lower() for it in self._items}
        existing_files: set[str] = {it.filename.lower() for it in self._items}
        existing_names: set[str] = {it.name.lower() for it in active_items}

        items: list[UserMaterialItem] = []
        new: list[UserMaterialItem] = []
        known: dict[str, UserMaterialItem] = {}  # key -> one that was there already, as it is now
        too_large: list[str] = []
        not_kept = 0
        added = 0
        skipped = 0
        failed = 0
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        for src in files:
            try:
                digest = file_sha256(src)
            except OSError:
                failed += 1
                continue

            if digest in existing_hashes:
                skipped += 1
                if folder is None:
                    item = existing_hashes[digest]
                    if item.source_folder:
                        item = existing_hashes[digest] = known[item.key] = self._picked(item, own_shape=size is None)
                    if item not in items:
                        items.append(item)
                continue

            # Validate that PIL/NumPy can decode this image cleanly before copying
            try:
                image = load_rgb_image(src)
            except Exception as exc:
                failed += 1
                if isinstance(exc, (Image.DecompressionBombError, MemoryError)):
                    too_large.append(src.name)
                continue

            base_key = _sanitize_stem(src.stem)
            ext = src.suffix.lower()
            key = base_key
            filename = f"{key}{ext}"
            suffix_idx = 2
            while (
                key.lower() in existing_keys
                or filename.lower() in existing_files
                or any(self.root.glob(f"{key}.*"))  # also one that another window is adding now
            ):
                key = f"{base_key}_{suffix_idx}"
                filename = f"{key}{ext}"
                suffix_idx += 1

            base_name = src.stem.strip() or base_key
            display_name = base_name
            name_idx = 2
            while display_name.lower() in existing_names:
                display_name = f"{base_name} ({name_idx})"
                name_idx += 1

            dst = self.root / filename
            try:
                shutil.copy2(src, dst)
            except OSError:
                failed += 1
                not_kept += 1
                continue

            tile_w, tile_h = size or (DEFAULT_TILE_SIZE[0], DEFAULT_TILE_SIZE[0] * image.shape[0] / image.shape[1])
            item = UserMaterialItem(
                key=key,
                name=display_name,
                filename=filename,
                source_path=str(src.resolve()),
                source_folder=str(folder or ""),
                sha256=digest,
                tile_w=float(tile_w),
                tile_h=float(tile_h),
                added_at=now_iso,
            )
            new.append(item)
            items.append(item)
            added += 1
            self._make_thumb(item, image)
            existing_hashes[digest] = item
            existing_keys.add(key.lower())
            existing_files.add(filename.lower())
            existing_names.add(display_name.lower())

        self.reload()  # copying many files takes a while: another window may have added some meanwhile
        if folder is not None:
            self._record_folder(folder, recursive)
        self._items = [known.get(it.key, it) for it in self._items] + new
        try:
            self._save_manifest()
        except OSError:  # nothing half kept
            for it in new:
                self._delete_files(it)
            self._items = [it for it in self._items if it not in new]
            self.reload()
            if new or known or folder is not None:
                raise
        return ImportSummary(
            added=added,
            skipped=skipped,
            failed=failed,
            items=items,
            source_folder=str(folder or ""),
            too_large=too_large,
            not_kept=not_kept,
        )

    def _picked(self, item: UserMaterialItem, own_shape: bool) -> UserMaterialItem:
        """*item* of a folder, now that its file was picked by itself: its see-through places stay, and with
        *own_shape* it is no longer the square that all pictures of a folder start as."""
        item = replace(item, picked=True)
        if own_shape and (item.tile_w, item.tile_h) == DEFAULT_TILE_SIZE:
            try:
                h, w = load_rgb_image(self.root / item.filename).shape[:2]
            except Exception:  # choosing it says what is wrong
                return item
            item = replace(item, tile_h=item.tile_w * h / w)
        return item

    def refresh_folders(self, folder_path: Path | str | None = None) -> ImportSummary:
        """Re-scan previously imported folders (or just *folder_path*) and copy newly added textures."""
        self.reload()
        if folder_path is not None:
            target = Path(folder_path)
            if not target.is_dir():
                return ImportSummary(source_folder=str(target))
            rec = True
            tkey = _norm_path_key(target)
            for entry in self._folders:
                if _norm_path_key(entry["path"]) == tkey:
                    rec = bool(entry.get("recursive", True))
                    break
            return self.import_from_folder(target, recursive=rec)

        targets: list[tuple[str, bool]] = []
        seen: set[str] = set()
        for entry in self._folders:
            p = str(entry.get("path") or "").strip()
            if not p:
                continue
            k = _norm_path_key(p)
            if k not in seen:
                seen.add(k)
                targets.append((p, bool(entry.get("recursive", True))))
        for it in self._items:
            p = it.source_folder.strip()
            if not p:
                continue
            k = _norm_path_key(p)
            if k not in seen:
                seen.add(k)
                targets.append((p, True))

        total = ImportSummary()
        for fpath, rec in targets:
            p = Path(fpath)
            if not p.is_dir():
                continue
            sub = self.import_from_folder(p, recursive=rec)
            total.added += sub.added
            total.skipped += sub.skipped
            total.failed += sub.failed
            total.items.extend(sub.items)
            total.too_large.extend(sub.too_large)
            total.not_kept += sub.not_kept
        return total

    # ------------------------------------------------------------------ removal
    def remove_material(self, key: str) -> bool:
        """Remove the material *key* from the manifest and delete its copied local file."""
        self.reload()
        idx = next((i for i, it in enumerate(self._items) if it.key == key), None)
        if idx is None:
            return False
        item = self._items.pop(idx)
        self._save_manifest()
        self._delete_files(item)  # last: a list that cannot be written keeps its picture
        return True

    def _delete_files(self, item: UserMaterialItem) -> None:
        for path in (self.root / item.filename, self._thumb_path(item)):
            try:
                if path is not None:
                    path.unlink(missing_ok=True)
            except OSError:
                pass

    def clear_all(self) -> int:
        """Delete all copied local material files and reset the manifest."""
        self.reload()
        count = len(self._items)
        for item in self._items:
            self._delete_files(item)
        self._items = []
        self._folders = []
        self._save_manifest()
        return count
