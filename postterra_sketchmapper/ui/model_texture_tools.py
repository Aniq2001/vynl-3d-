"""MainWindow mixin for one-click Copy & Paste Texture on 3D models.

Works seamlessly across:
- Model -> Model (single part or full multi-part 1-to-1 transfer)
- Building -> Model and Model -> Building
- System Clipboard -> Model (Right-click Copy image in browser, Win+Shift+S screenshot, or
  copied PNG/JPG/WebP file from File Explorer)
- Model -> System Clipboard (puts the copied texture image onto the OS clipboard too)
- Image File -> Model (1-click Texture file... picker)
- Materials Panel -> Model (Paste clipboard image as material + Apply to selected model)

Keyboard shortcuts:
- Ctrl+Shift+C: Copy texture
- Ctrl+Shift+V: Paste texture
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import model_texture as mt
from .paste_image import PastedPicture, picture_from


def _rgb_to_qimage(arr: np.ndarray) -> QtGui.QImage:
    rgb = np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
    h, w = rgb.shape[:2]
    return QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()


def _swatch_pixmap(arr: np.ndarray, size: int = 26) -> QtGui.QPixmap:
    qimg = _rgb_to_qimage(arr)
    pix = QtGui.QPixmap.fromImage(qimg)
    return pix.scaled(size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)


def _text_input_focused() -> bool:
    w = QtWidgets.QApplication.focusWidget()
    return isinstance(w, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit,
                          QtWidgets.QAbstractSpinBox))


class ModelTextureTools:
    """Mixed into MainWindow to provide effortless model texture copy/paste."""

    def _init_model_texture_tools(self):
        self._texture_clipboard: mt.CopiedTexture | None = None
        self._tex_clip_sys_fp: str | None = None
        self._ensure_model_texture_actions()

        main_menu = getattr(self, "main_menu", None)
        if main_menu is not None:
            edit = next(
                (a.menu() for a in main_menu.actions()
                 if a.menu() is not None and a.text().replace("&", "") == "Edit"),
                None,
            )
            if edit is not None:
                before = getattr(self, "delete_act", None)
                if before is not None and before in edit.actions():
                    edit.insertAction(before, self.copy_texture_act)
                    edit.insertAction(before, self.paste_texture_act)
                    edit.insertSeparator(before)
                else:
                    edit.addSeparator()
                    edit.addAction(self.copy_texture_act)
                    edit.addAction(self.paste_texture_act)

    def _ensure_model_texture_actions(self):
        if hasattr(self, "copy_texture_act"):
            return
        self.copy_texture_act = QtGui.QAction(
            "Copy texture",
            self,
            shortcut=QtGui.QKeySequence("Ctrl+Shift+C"),
            toolTip="Copy the texture/material from the selected model or building (Ctrl+Shift+C)",
            triggered=lambda: self.copy_model_texture(),
        )
        self.paste_texture_act = QtGui.QAction(
            "Paste texture",
            self,
            shortcut=QtGui.QKeySequence("Ctrl+Shift+V"),
            toolTip="Paste the copied texture (or an image from your clipboard) onto selected models (Ctrl+Shift+V)",
            triggered=lambda: self.paste_model_texture(),
        )
        for act in (self.copy_texture_act, self.paste_texture_act):
            act.setShortcutContext(Qt.WindowShortcut)
            self.addAction(act)

    # ------------------------------------------------------------------ helpers
    def _current_tile_size(self) -> tuple[float, float]:
        tw = float(self.t_w.value()) if hasattr(self, "t_w") else 1.0
        th = float(self.t_h.value()) if hasattr(self, "t_h") else 1.0
        return (max(tw, 0.001), max(th, 0.001))

    def _model_texture_fit_checked(self) -> bool:
        box = getattr(self, "mdl_tex_fit", None)
        return bool(box is not None and box.isChecked())

    def _put_texture_on_system_clipboard(self, tex: mt.CopiedTexture) -> None:
        try:
            rgb = tex.preview_image()
            self._tex_clip_sys_fp = mt.image_fingerprint(rgb)
            cb = QtWidgets.QApplication.clipboard()
            if cb is not None:
                cb.setImage(_rgb_to_qimage(rgb))
        except Exception:
            # Never fail a copy because an offscreen/headless clipboard backend is unavailable
            pass

    def _clipboard_image_texture(self, *, only_if_new: bool = False) -> tuple[mt.CopiedTexture | None, str]:
        """Read an image from the clipboard (or test mime source) as a CopiedTexture.

        Returns `(CopiedTexture | None, hint_text)`. When *only_if_new* is True, ignores the
        image if its fingerprint matches the one we ourselves put on the system clipboard.
        """
        mime = self._clipboard_mime() if hasattr(self, "_clipboard_mime") else None
        if mime is None:
            cb = QtWidgets.QApplication.clipboard()
            mime = cb.mimeData() if cb is not None else None
        if mime is None:
            return None, ""
        got = picture_from(mime)
        if not isinstance(got, PastedPicture):
            return None, str(got)
        rgb = mt._to_rgb_uint8(got.image)
        fp = mt.image_fingerprint(rgb)
        if only_if_new and self._tex_clip_sys_fp and fp == self._tex_clip_sys_fp:
            return None, ""
        tex = mt.texture_from_image(
            rgb,
            name=got.name or "Pasted texture",
            tile=self._current_tile_size(),
            fit=self._model_texture_fit_checked(),
            source_kind="clipboard",
        )
        return tex, ""

    def _sync_paint_bucket_to_texture(self, tex: mt.CopiedTexture) -> None:
        """Keep the Paint Bucket material in sync so clicking faces/parts paints with the same texture."""
        if not hasattr(self, "_set_material"):
            return
        if tex.image is not None:
            self._set_material(tex.name, tex.image, tex.tile, fit=tex.fit)
        elif tex.color is not None and hasattr(self, "_set_colour_material"):
            self._set_colour_material(tex.color)

    def _copied_texture_from_current_material(self) -> mt.CopiedTexture | None:
        if not hasattr(self, "_current_material"):
            return None
        mat = self._current_material()
        if mat is None:
            return None
        name, img = mat
        fit = bool(self._paint_fits()) if hasattr(self, "_paint_fits") else False
        return mt.texture_from_image(
            img,
            name=str(name),
            tile=self._current_tile_size(),
            fit=fit,
            source_kind="material",
        )

    def has_copied_texture(self) -> bool:
        """True if an in-app texture is stored or the system clipboard holds an image."""
        if getattr(self, "_texture_clipboard", None) is not None:
            return True
        tex, _ = self._clipboard_image_texture(only_if_new=False)
        return tex is not None

    def _sync_model_texture_ui(self) -> None:
        """Refresh the compact copied-texture preview chip and button states."""
        tex = getattr(self, "_texture_clipboard", None)
        thumb = getattr(self, "mdl_tex_thumb", None)
        label = getattr(self, "mdl_tex_label", None)
        if thumb is not None and label is not None:
            if tex is not None:
                thumb.setPixmap(_swatch_pixmap(tex.preview_image(), 24))
                thumb.setVisible(True)
                parts_note = (f" · {len(tex.per_part)} parts"
                              if tex.per_part and tex.has_distinct_parts() else "")
                label.setText(f"Copied: {tex.name}{parts_note}")
                label.setToolTip(f"Ready to paste '{tex.name}' onto any selected model (Ctrl+Shift+V)")
            else:
                thumb.clear()
                thumb.setVisible(False)
                label.setText("Tip: Copy texture, or paste any image (Win+Shift+S / Copy image)")
                label.setToolTip("Copy texture from a model (Ctrl+Shift+C), or copy any picture in your browser / "
                                 "File Explorer and click Paste texture (Ctrl+Shift+V).")
        apply_btn = getattr(self, "mat_apply_mdl_btn", None)
        if apply_btn is not None:
            n = len(getattr(self, "selected_models", ()))
            apply_btn.setEnabled(n > 0)
            apply_btn.setText(f"Apply to selected model ({n})" if n > 1 else "Apply to selected model")

    # ------------------------------------------------------------------ core actions
    def copy_model_texture(self, mid: int | None = None, part: int | None = None) -> bool:
        """Copy texture/material from a model (or selected building / active material) into the texture clipboard."""
        if _text_input_focused() and mid is None:
            return False
        prj = self.project
        tex = None
        if mid is not None:
            m = prj.model(int(mid))
            if m is not None:
                tex = mt.extract_model_texture(m, part_index=part)
        elif getattr(self, "selected_models", None):
            m = prj.model(sorted(self.selected_models)[0])
            if m is not None:
                tex = mt.extract_model_texture(m, part_index=part)
        else:
            bids = self._selected_building_ids() if hasattr(self, "_selected_building_ids") else []
            if bids:
                tex = mt.extract_building_texture(prj, bids[0], "walls")
            else:
                tex = self._copied_texture_from_current_material()

        if tex is None:
            msg = "Select a model or building first, then click Copy texture (Ctrl+Shift+C)"
            self.statusBar().showMessage(msg)
            return False

        self._texture_clipboard = tex
        self._sync_paint_bucket_to_texture(tex)
        self._put_texture_on_system_clipboard(tex)
        self._sync_model_texture_ui()
        if hasattr(self, "_tray_sig"):
            self._tray_sig.pop("entity", None)
        parts_note = (f" ({len(tex.per_part)} parts)"
                      if tex.per_part and tex.has_distinct_parts() else "")
        self.statusBar().showMessage(
            f"Copied texture '{tex.name}'{parts_note} · select any model and press Ctrl+Shift+V to paste"
        )
        return True

    def paste_model_texture(
        self,
        mids=None,
        *,
        part: int | None = None,
        fit: bool | None = None,
        prefer_current_material: bool = False,
    ) -> bool:
        """Paste the copied texture (or a newly copied clipboard image) onto selected model(s) or building(s)."""
        if _text_input_focused() and mids is None and not prefer_current_material:
            return False

        # 1. Pick which texture to apply
        tex: mt.CopiedTexture | None = None
        clip_hint = ""
        if prefer_current_material:
            tex = self._copied_texture_from_current_material()
        else:
            # Always prefer a newly copied external image (browser / screenshot / File Explorer)
            ext_tex, clip_hint = self._clipboard_image_texture(only_if_new=True)
            if ext_tex is not None:
                tex = ext_tex
                self._texture_clipboard = ext_tex
                self._tex_clip_sys_fp = mt.image_fingerprint(ext_tex.preview_image())
                self._sync_paint_bucket_to_texture(ext_tex)
            elif getattr(self, "_texture_clipboard", None) is not None:
                tex = self._texture_clipboard
            else:
                ext_tex, clip_hint = self._clipboard_image_texture(only_if_new=False)
                if ext_tex is not None:
                    tex = ext_tex
                    self._texture_clipboard = ext_tex
                    self._tex_clip_sys_fp = mt.image_fingerprint(ext_tex.preview_image())
                    self._sync_paint_bucket_to_texture(ext_tex)
                else:
                    tex = self._copied_texture_from_current_material()

        if tex is None:
            msg = clip_hint or ("No texture copied yet · click Copy texture (Ctrl+Shift+C) on a model, "
                                "or copy any image and press Ctrl+Shift+V")
            self.statusBar().showMessage(msg)
            return False

        # 2. Apply to models (primary target)
        target_mids = sorted(self.selected_models) if mids is None else [int(i) for i in mids]
        if target_mids:
            fit_arg = fit if fit is not None else (True if self._model_texture_fit_checked() else None)
            n = mt.apply_texture_to_models(
                self.project,
                target_mids,
                tex,
                part_index=part,
                fit_override=fit_arg,
                checkpoint=True,
            )
            if n == 0:
                self.statusBar().showMessage("Selected model is on a locked layer: unlock it to change its texture")
                return False
            self.render_model()
            self._sync_model_texture_ui()
            if hasattr(self, "_tray_sig"):
                self._tray_sig.pop("entity", None)
                if hasattr(self, "refresh"):
                    self.refresh()
            if part is not None and len(target_mids) == 1:
                m = self.project.model(target_mids[0])
                mname = m.name if m is not None else f"model #{target_mids[0]}"
                self.statusBar().showMessage(
                    f"Pasted texture '{tex.name}' onto part {int(part) + 1} of {mname} (Ctrl+Z to undo)"
                )
            else:
                noun = "model" if n == 1 else "models"
                self.statusBar().showMessage(
                    f"Pasted texture '{tex.name}' onto {n} {noun} (Ctrl+Z to undo)"
                )
            return True

        # 3. Bonus fallback: if no models are selected, paste onto selected buildings
        bids = self._selected_building_ids() if hasattr(self, "_selected_building_ids") else []
        if bids:
            img = tex.image if tex.image is not None else tex.preview_image()
            tw, th = tex.tile
            self.project.checkpoint()
            self.project.set_surface_texture("walls", img, tw, th, tex.name, building_ids=bids)
            self.project.set_surface_texture("roof", img, tw, th, tex.name, building_ids=bids)
            self.render_model()
            self._sync_model_texture_ui()
            noun = "building" if len(bids) == 1 else "buildings"
            self.statusBar().showMessage(
                f"Pasted texture '{tex.name}' onto {len(bids)} {noun} (Ctrl+Z to undo)"
            )
            return True

        self.statusBar().showMessage("Select a model first, then click Paste texture (Ctrl+Shift+V)")
        return False

    def paste_clipboard_into_materials(self) -> bool:
        """Load an image from the Windows clipboard directly into the Materials panel / Paint Bucket."""
        tex, hint = self._clipboard_image_texture(only_if_new=False)
        if tex is None:
            msg = hint or "Copy an image first (Right-click → Copy image, or Win+Shift+S), then click Paste"
            self.statusBar().showMessage(msg)
            if hasattr(self, "_hint"):
                self._hint(msg)
            return False
        self._texture_clipboard = tex
        self._tex_clip_sys_fp = mt.image_fingerprint(tex.preview_image())
        self._sync_paint_bucket_to_texture(tex)
        self._sync_model_texture_ui()
        if hasattr(self, "set_mode"):
            self.set_mode("paint")
        note = getattr(self, "mat_note", None)
        if note is not None:
            note.setText(f"Painting with {tex.name}: click any model part, wall, or roof — or click Apply to selected model.")
        self.statusBar().showMessage(
            f"Loaded '{tex.name}' from clipboard · click any model or click Paste texture (Ctrl+Shift+V)"
        )
        return True

    def pick_texture_file_for_models(self) -> bool:
        """Pick an image file and apply it immediately as a texture onto the selected model(s)."""
        if not getattr(self, "selected_models", None):
            self.statusBar().showMessage("Select a model first, then choose Texture file…")
            return False
        from ..texturing import load_image

        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Choose texture image for model",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)",
        )
        if not path:
            return False
        try:
            img = load_image(path)
        except Exception as exc:
            if hasattr(self, "error"):
                self.error(f"Could not open image: {exc}")
            return False
        name = Path(path).stem or "Texture"
        tex = mt.texture_from_image(
            img,
            name=name,
            tile=self._current_tile_size(),
            fit=self._model_texture_fit_checked(),
            source_kind="file",
        )
        self._texture_clipboard = tex
        self._sync_paint_bucket_to_texture(tex)
        self._put_texture_on_system_clipboard(tex)
        return self.paste_model_texture(sorted(self.selected_models))

    def apply_current_material_to_selected_models(self) -> bool:
        """Apply the Materials panel / Paint Bucket's active material to all selected models in one click."""
        if not getattr(self, "selected_models", None):
            self.statusBar().showMessage("Select a model first to apply the current material")
            return False
        return self.paste_model_texture(sorted(self.selected_models), prefer_current_material=True)


def add_model_texture_context_actions(menu: QtWidgets.QMenu, win, hit: dict | None = None) -> None:
    """Add Copy texture / Paste texture actions to the 3D right-click menu when models are selected."""
    mids = sorted(getattr(win, "selected_models", ()))
    if not mids:
        return
    hit_mid = hit.get("mid") if isinstance(hit, dict) else None
    hit_part = hit.get("part") if isinstance(hit, dict) else None
    hit_model = win.project.model(hit_mid) if hit_mid is not None else None

    if hit_model is not None and hit_part is not None and len(hit_model.parts) > 1:
        menu.addAction(
            "Copy texture (whole model)",
            lambda m=hit_model.id: win.copy_model_texture(mid=m, part=None),
        )
        menu.addAction(
            f"Copy texture (part {int(hit_part) + 1})",
            lambda m=hit_model.id, p=int(hit_part): win.copy_model_texture(mid=m, part=p),
        )
    else:
        menu.addAction(
            "Copy texture",
            lambda: win.copy_model_texture(mid=hit_mid),
        )

    paste_label = "Paste texture" if len(mids) == 1 else f"Paste texture ({len(mids)} models)"
    menu.addAction(paste_label, lambda: win.paste_model_texture(mids))

    if hit_model is not None and hit_part is not None and len(hit_model.parts) > 1:
        menu.addAction(
            f"Paste texture to part {int(hit_part) + 1}",
            lambda m=hit_model.id, p=int(hit_part): win.paste_model_texture([m], part=p),
        )
