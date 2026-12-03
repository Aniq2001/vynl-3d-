"""
PostTerra SketchMapper viewer - a small CAD-style 3D viewer with outline edges and decal / texture stickers.

Run:   python postterra_viewer.py
Needs: pip install pyvista pyvistaqt PyQt6 pillow numpy

What it does
  * 3D viewport (rotate / pan / zoom) built on VTK
  * Primitives (box, cylinder, sphere, cone, torus) or open STL / OBJ / PLY / VTP models
  * CAD-style outline: black silhouette + feature edges, wireframe, face edges
  * Decals: load any PNG/JPG (PNG transparency works), click on the model and the
    image is PROJECTED onto the surface (it follows curves, it is not a flat plane)
  * Select a decal in the list to move its size / rotation live, delete it, or
    texture the whole object with an image
  * Save screenshot, export the textured model, save/load the project (.ptview; older .vynl files still open)
"""
import json
import os
import sys

import numpy as np
import pyvista as pv
from PIL import Image
from shapely.ops import triangulate  # noqa: F401  (kept: added for upcoming work)


# ----------------------------------------------------------------------------
# geometry helpers (no Qt, so they can be tested headless)
# ----------------------------------------------------------------------------
def prepare_mesh(mesh, target_cells=20000):
    """triangulate, subdivide so decals have enough resolution, split hard edges."""
    mesh = mesh.extract_surface(algorithm="dataset_surface").triangulate().clean()
    if mesh.n_cells < target_cells:
        levels = int(np.ceil(np.log(target_cells / max(mesh.n_cells, 1)) / np.log(4)))
        levels = max(0, min(levels, 4))
        if levels:
            mesh = mesh.subdivide(levels, subfilter="linear")
    mesh = mesh.compute_normals(
        cell_normals=True, point_normals=True, split_vertices=True,
        feature_angle=40, consistent_normals=True, auto_orient_normals=False,
    )
    return mesh


def make_primitive(name):
    if name == "Box":
        m = pv.Box(bounds=(-1, 1, -0.7, 0.7, -0.5, 0.5))
    elif name == "Cylinder":
        m = pv.Cylinder(radius=0.8, height=1.6, direction=(0, 0, 1), resolution=96, capping=True)
    elif name == "Sphere":
        m = pv.Sphere(radius=1.0, theta_resolution=96, phi_resolution=96)
    elif name == "Cone":
        m = pv.Cone(radius=0.9, height=1.6, direction=(0, 0, 1), resolution=96)
    else:  # Torus
        m = pv.ParametricTorus(ringradius=1.0, crosssectionradius=0.35)
    return prepare_mesh(m)


def decal_frame(normal, rotation_deg):
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    up = np.array([0.0, 0.0, 1.0])
    if abs(n @ up) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    u = np.cross(up, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    a = np.radians(rotation_deg)
    u2 = np.cos(a) * u + np.sin(a) * v
    v2 = -np.sin(a) * u + np.cos(a) * v
    return u2, v2, n


def build_decal_mesh(mesh, center, normal, width, height, rotation=0.0, max_angle=80.0):
    """Project a width x height rectangle onto `mesh` along -normal.
    Returns a PolyData with texture coordinates, or None when nothing is hit."""
    center = np.asarray(center, float)
    u, v, n = decal_frame(normal, rotation)
    pts = mesh.points
    rel = pts - center
    s = rel @ u
    t = rel @ v
    d = rel @ n
    depth = max(width, height) * 0.75
    depth = max(width, height) * 0.75
    near = (np.abs(s) <= width * 0.75) & (np.abs(t) <= height * 0.75) & (np.abs(d) <= depth)
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    cand = np.nonzero(near[faces].any(axis=1))[0]
    if cand.size == 0:
        return None
    patch = mesh.extract_cells(cand).extract_surface(algorithm="dataset_surface").triangulate()
    patch.point_data["PN"] = patch.point_data["Normals"]
    # refine only this local patch so the decal edges and details stay sharp
    target = min(width, height) / 70.0
    for _ in range(6):
        f = patch.faces.reshape(-1, 4)[:, 1:]
        P = patch.points[f]
        edge = max(np.linalg.norm(P[:, 0] - P[:, 1], axis=1).max(),
                   np.linalg.norm(P[:, 1] - P[:, 2], axis=1).max(),
                   np.linalg.norm(P[:, 2] - P[:, 0], axis=1).max())
        if edge <= target or patch.n_cells > 400000:
            break
        patch = patch.subdivide(1, subfilter="linear")
    patch = patch.compute_normals(cell_normals=True, point_normals=False,
                                  split_vertices=False, auto_orient_normals=False)
    pts = patch.points
    rel = pts - center
    s = rel @ u
    t = rel @ v
    d = rel @ n
    ok = (np.abs(s) <= width / 2) & (np.abs(t) <= height / 2) & (np.abs(d) <= depth)
    faces = patch.faces.reshape(-1, 4)[:, 1:]
    cell_ok = ok[faces].all(axis=1)
    cell_ok &= (patch.cell_data["Normals"] @ n) > np.cos(np.radians(max_angle))
    ids = np.nonzero(cell_ok)[0]
    if ids.size == 0:
        return None
    sub = patch.extract_cells(ids).extract_surface(algorithm="dataset_surface")
    rel = sub.points - center
    s = rel @ u
    t = rel @ v
    sub.active_texture_coordinates = np.c_[s / width + 0.5, t / height + 0.5]
    pn = sub.point_data["PN"]
    pn = pn / np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-9)
    sub.points = sub.points + pn * (0.0015 * max(width, height) + 1e-4)
    return sub


def make_texture(path):
    img = Image.open(path).convert("RGBA")
    arr = np.array(img)
    tex = pv.Texture(arr)
    tex.repeat = False
    tex.interpolate = True
    return tex, img.width / img.height


# ----------------------------------------------------------------------------
# application
# ----------------------------------------------------------------------------
def run_app():
    from PyQt6 import QtCore, QtGui, QtWidgets
    from pyvistaqt import QtInteractor

    class Decal:
        def __init__(self, path, center, normal, width, rotation):
            self.path = path
            self.center = np.asarray(center, float)
            self.normal = np.asarray(normal, float)
            self.width = width
            self.rotation = rotation
            self.tex, self.aspect = make_texture(path)
            self.actor = None
            self.name = f"decal_{id(self)}"

        @property
        def height(self):
            return self.width / self.aspect

    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("PostTerra SketchMapper viewer - 3D outline & decal studio")
            self.resize(1300, 800)
            self.mesh = None
            self.model_tex = None
            self.decals = []
            self.image_path = None
            self.color = "#d8dde6"
            self.silhouette = None
            self._busy = False

            self.plotter = QtInteractor(self)
            self.setCentralWidget(self.plotter.interactor)
            self.plotter.set_background("#2b2f38", top="#4a5160")
            self.plotter.add_axes()
            self._build_panel()
            self.set_mesh(make_primitive("Cylinder"))
            self.statusBar().showMessage(
                "Load an image, tick 'Place decal', then click on the model.")

        # ---- UI -----------------------------------------------------------
        def _build_panel(self):
            dock = QtWidgets.QDockWidget("Tools", self)
            dock.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
            self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, dock)
            w = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(w)
            dock.setWidget(w)
            dock.setMinimumWidth(270)

            def group(title):
                g = QtWidgets.QGroupBox(title)
                gl = QtWidgets.QVBoxLayout(g)
                lay.addWidget(g)
                return gl

            def button(layout, text, fn):
                b = QtWidgets.QPushButton(text)
                b.clicked.connect(fn)
                layout.addWidget(b)
                return b

            def check(layout, text, fn, state=False):
                c = QtWidgets.QCheckBox(text)
                c.setChecked(state)
                c.toggled.connect(fn)
                layout.addWidget(c)
                return c

            # model
            g = group("1. Model")
            row = QtWidgets.QHBoxLayout()
            self.shape = QtWidgets.QComboBox()
            self.shape.addItems(["Cylinder", "Box", "Sphere", "Cone", "Torus"])
            row.addWidget(self.shape)
            b = QtWidgets.QPushButton("Add shape")
            b.clicked.connect(lambda: self.new_shape(self.shape.currentText()))
            row.addWidget(b)
            g.addLayout(row)
            button(g, "Open model (STL/OBJ/PLY)...", self.open_model)
            button(g, "Object color...", self.pick_color)

            # outline
            g = group("2. Outline / view")
            self.cb_outline = check(g, "CAD outline (silhouette + edges)", self.refresh_view, True)
            self.cb_edges = check(g, "Show mesh edges", self.refresh_view)
            self.cb_wire = check(g, "Wireframe", self.refresh_view)

            # decals
            g = group("3. Decal / sticker")
            button(g, "Load decal image...", self.load_image)
            self.lbl_img = QtWidgets.QLabel("(no image)")
            self.lbl_img.setWordWrap(True)
            g.addWidget(self.lbl_img)
            self.cb_place = check(g, "Place decal (click on model)", self.toggle_place)
            g.addWidget(QtWidgets.QLabel("Size"))
            self.sl_size = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            self.sl_size.setRange(5, 200)
            self.sl_size.setValue(60)
            self.sl_size.valueChanged.connect(self.decal_params_changed)
            g.addWidget(self.sl_size)
            g.addWidget(QtWidgets.QLabel("Rotation"))
            self.sl_rot = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            self.sl_rot.setRange(-180, 180)
            self.sl_rot.setValue(0)
            self.sl_rot.valueChanged.connect(self.decal_params_changed)
            g.addWidget(self.sl_rot)
            self.lst = QtWidgets.QListWidget()
            self.lst.setMaximumHeight(110)
            self.lst.currentRowChanged.connect(self.select_decal)
            g.addWidget(self.lst)
            row = QtWidgets.QHBoxLayout()
            b = QtWidgets.QPushButton("Delete")
            b.clicked.connect(self.delete_decal)
            row.addWidget(b)
            b = QtWidgets.QPushButton("Clear all")
            b.clicked.connect(self.clear_decals)
            row.addWidget(b)
            g.addLayout(row)
            button(g, "Texture whole object with image", self.texture_object)
            button(g, "Remove object texture", self.untexture_object)

            # output
            g = group("4. Output")
            button(g, "Save screenshot...", self.save_screenshot)
            button(g, "Export model STL/OBJ...", self.export_model)
            row = QtWidgets.QHBoxLayout()
            b = QtWidgets.QPushButton("Save project")
            b.clicked.connect(self.save_project)
            row.addWidget(b)
            b = QtWidgets.QPushButton("Open project")
            b.clicked.connect(self.open_project)
            row.addWidget(b)
            g.addLayout(row)
            lay.addStretch(1)

        # ---- scene --------------------------------------------------------
        def set_mesh(self, mesh, reset_camera=True):
            self.mesh = mesh
            self.clear_decals()
            self.model_tex = None
            self.refresh_view()
            if reset_camera:
                self.plotter.reset_camera()
                self.plotter.view_isometric()

        def refresh_view(self, *_):
            if self.mesh is None:
                return
            p = self.plotter
            kw = dict(name="main", show_edges=self.cb_edges.isChecked(),
                      edge_color="#222222", specular=0.25, smooth_shading=False)
            if self.cb_wire.isChecked():
                kw["style"] = "wireframe"
            if self.model_tex is not None:
                kw["texture"] = self.model_tex
            else:
                kw["color"] = self.color
            actor = p.add_mesh(self.mesh, **kw)
            actor.SetPickable(True)
            if self.silhouette is not None:
                p.remove_actor(self.silhouette)
                self.silhouette = None
            if self.cb_outline.isChecked():
                self.silhouette = p.add_silhouette(
                    self.mesh, color="black", line_width=3, feature_angle=40)
                self.silhouette.SetPickable(False)
            p.render()

        def new_shape(self, name):
            self.set_mesh(make_primitive(name))

        def open_model(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open model", "", "3D models (*.stl *.obj *.ply *.vtp *.vtk)")
            if not path:
                return
            try:
                m = pv.read(path)
                m = m.translate(-np.array(m.center))
                size = max(m.bounds[1] - m.bounds[0], m.bounds[3] - m.bounds[2],
                           m.bounds[5] - m.bounds[4])
                m = m.scale(2.0 / size, inplace=False)
                self.set_mesh(prepare_mesh(m))
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(self, "Open model", str(e))

        def pick_color(self):
            c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.color), self)
            if c.isValid():
                self.color = c.name()
                self.model_tex = None
                self.refresh_view()

        # ---- decals -------------------------------------------------------
        def load_image(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Decal image", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
            if path:
                self.image_path = path
                self.lbl_img.setText(os.path.basename(path))

        def scene_size(self):
            b = self.mesh.bounds
            return max(b[1] - b[0], b[3] - b[2], b[5] - b[4])

        def toggle_place(self, on):
            if on:
                if not self.image_path:
                    self.cb_place.setChecked(False)
                    self.statusBar().showMessage("Load a decal image first.")
                    return
                self.plotter.enable_surface_point_picking(
                    callback=self.on_pick, show_message=False, show_point=False,
                    left_clicking=True)
                self.statusBar().showMessage("Click on the model to stick the decal.")
            else:
                self.plotter.disable_picking()

        def on_pick(self, *args):
            point = np.asarray(args[0], float)
            cid = self.mesh.find_closest_cell(point)
            normal = self.mesh.cell_data["Normals"][cid]
            width = self.scene_size() * self.sl_size.value() / 100.0
            d = Decal(self.image_path, point, normal, width, self.sl_rot.value())
            if not self.build_decal(d):
                self.statusBar().showMessage("Decal did not hit the surface; try again.")
                return
            self.decals.append(d)
            self._busy = True
            self.lst.addItem(f"{len(self.decals)}: {os.path.basename(d.path)}")
            self.lst.setCurrentRow(self.lst.count() - 1)
            self._busy = False

        def build_decal(self, d):
            if d.actor is not None:
                self.plotter.remove_actor(d.actor)
                d.actor = None
            sub = build_decal_mesh(self.mesh, d.center, d.normal, d.width, d.height, d.rotation)
            if sub is None:
                return False
            d.actor = self.plotter.add_mesh(
                sub, texture=d.tex, name=d.name, lighting=True, specular=0.1,
                show_scalar_bar=False, smooth_shading=False)
            d.actor.SetPickable(False)
            self.plotter.render()
            return True

        def select_decal(self, row):
            if self._busy or row < 0 or row >= len(self.decals):
                return
            d = self.decals[row]
            self._busy = True
            self.sl_size.setValue(int(round(d.width / self.scene_size() * 100)))
            self.sl_rot.setValue(int(round(d.rotation)))
            self._busy = False

        def decal_params_changed(self, *_):
            if self._busy:
                return
            row = self.lst.currentRow()
            if 0 <= row < len(self.decals):
                d = self.decals[row]
                d.width = self.scene_size() * self.sl_size.value() / 100.0
                d.rotation = self.sl_rot.value()
                self.build_decal(d)

        def delete_decal(self):
            row = self.lst.currentRow()
            if 0 <= row < len(self.decals):
                d = self.decals.pop(row)
                if d.actor is not None:
                    self.plotter.remove_actor(d.actor)
                self._busy = True
                self.lst.takeItem(row)
                self._busy = False
                self.plotter.render()

        def clear_decals(self):
            for d in self.decals:
                if d.actor is not None:
                    self.plotter.remove_actor(d.actor)
            self.decals = []
            self._busy = True
            self.lst.clear()
            self._busy = False
            self.plotter.render()

        # ---- whole-object texture ----------------------------------------
        def texture_object(self):
            if not self.image_path:
                self.load_image()
            if not self.image_path:
                return
            tex, _ = make_texture(self.image_path)
            self.mesh = self.mesh.texture_map_to_plane(inplace=False)
            # keep the Normals arrays that texture_map_to_plane preserves
            self.model_tex = tex
            self.refresh_view()

        def untexture_object(self):
            self.model_tex = None
            self.refresh_view()

        # ---- output -------------------------------------------------------
        def save_screenshot(self):
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Screenshot", "postterra.png", "PNG (*.png)")
            if path:
                self.plotter.screenshot(path)

        def export_model(self):
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Export", "postterra_model.stl", "STL (*.stl);;OBJ (*.obj);;PLY (*.ply)")
            if path:
                try:
                    if path.lower().endswith(".stl"):
                        self.mesh.save(path)
                    else:
                        self.plotter.export_obj(path) if path.lower().endswith(".obj") \
                            else self.mesh.save(path)
                except Exception as e:  # noqa: BLE001
                    QtWidgets.QMessageBox.warning(self, "Export", str(e))

        def save_project(self):
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save project", "project.ptview", "PostTerra viewer project (*.ptview)")
            if not path:
                return
            base = os.path.splitext(path)[0]
            mesh_path = base + "_mesh.vtp"
            self.mesh.save(mesh_path)
            data = {
                "mesh": os.path.basename(mesh_path), "color": self.color,
                "decals": [dict(path=d.path, center=d.center.tolist(),
                                normal=d.normal.tolist(), width=d.width,
                                rotation=d.rotation) for d in self.decals],
            }
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            self.statusBar().showMessage(f"Saved {path}")

        def open_project(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open project", "", "PostTerra viewer project (*.ptview *.vynl)")
            if not path:
                return
            with open(path) as f:
                data = json.load(f)
            mesh = pv.read(os.path.join(os.path.dirname(path), data["mesh"]))
            self.color = data.get("color", self.color)
            self.set_mesh(mesh)
            for dd in data["decals"]:
                if not os.path.exists(dd["path"]):
                    continue
                d = Decal(dd["path"], dd["center"], dd["normal"], dd["width"], dd["rotation"])
                if self.build_decal(d):
                    self.decals.append(d)
                    self.lst.addItem(f"{len(self.decals)}: {os.path.basename(d.path)}")

        def closeEvent(self, e):
            self.plotter.close()
            super().closeEvent(e)

    app = QtWidgets.QApplication(sys.argv)
    win = Window()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    run_app()