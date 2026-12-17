"""The few VTK classes the app uses directly, as ``from . import _vtk as vtk``.

``import vtk`` loads every VTK module, which costs about half a second each time the app starts. These classes come
from modules PyVista loads anyway (PyVista also loads the OpenGL and font back ends that make them draw).
"""
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPlane, vtkPolyData
from vtkmodules.vtkRenderingAnnotation import vtkCornerAnnotation
from vtkmodules.vtkRenderingCore import (vtkActor, vtkActor2D, vtkCellPicker, vtkCoordinate, vtkLight, vtkMapper,
                                         vtkPolyDataMapper, vtkPolyDataMapper2D, vtkProperty, vtkRenderer, vtkTextActor)

__all__ = ["vtkActor", "vtkActor2D", "vtkCellArray", "vtkCellPicker", "vtkCoordinate", "vtkCornerAnnotation",
           "vtkLight", "vtkMapper", "vtkMatrix4x4", "vtkPlane", "vtkPoints", "vtkPolyData", "vtkPolyDataMapper",
           "vtkPolyDataMapper2D", "vtkProperty", "vtkRenderer", "vtkTextActor"]
