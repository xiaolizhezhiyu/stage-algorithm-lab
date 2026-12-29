"""算法实验的三维回放。场景只接受已经算完的内存数组。"""

import math

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints, vtkUnsignedCharArray
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkFiltersCore import vtkGlyph3D, vtkTubeFilter
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkPolyDataMapper,
    vtkWindowToImageFilter,
)

from .engine import CALIB, COLORS, MOTION, VISION
from .handeye import OUTLINE, SQUARE
from .rig import Scene, rgb
from .vision import CAMERAS, ORIGIN, world


def matrix(value):
    m = vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            m.SetElement(i, j, float(value[i, j]))
    return m


def color(actor, hexcode):
    actor.GetProperty().SetColor(*rgb(hexcode.lstrip("#")))


class Trace:
    """分段管线。缺失样本处断开；跳帧不改变完整轨迹。"""

    def __init__(self, renderer, shade, radius, opacity=1.0):
        self.data = vtkPolyData()
        self.points = vtkPoints()
        self.cells = vtkCellArray()
        self.data.SetPoints(self.points)
        self.data.SetLines(self.cells)
        self.tube = vtkTubeFilter()
        self.tube.SetInputData(self.data)
        self.tube.SetRadius(radius)
        self.tube.SetNumberOfSides(9)
        self.tube.CappingOn()
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(self.tube.GetOutputPort())
        self.actor = vtkActor()
        self.actor.SetMapper(mapper)
        self.actor.GetProperty().LightingOff()
        self.actor.GetProperty().SetOpacity(opacity)
        self.actor.PickableOff()
        color(self.actor, shade)
        renderer.AddActor(self.actor)
        self.show = False

    def set(self, values, dashes=False):
        self.points.Reset()
        self.cells.Reset()
        prev = None
        for i, p in enumerate(values):
            if p is None or not np.all(np.isfinite(p)):
                prev = None
                continue
            k = self.points.InsertNextPoint(*p)
            if prev is not None and (not dashes or i % 6 < 4):
                self.cells.InsertNextCell(2)
                self.cells.InsertCellPoint(prev)
                self.cells.InsertCellPoint(k)
            prev = k
        self.cells.Modified()
        self.points.Modified()
        self.data.Modified()
        self.show = self.cells.GetNumberOfCells() > 0
        self.actor.SetVisibility(self.show)


class Stage(Scene):
    def room(self):
        # 仅保留工作台本体与工程网格，摄像机图像由独立的合成模型产生。
        self.block((0, -5, 0), (334, 5, 276), "26394a")
        self.block((0, -2.35, 0), (331, 0.36, 273), "142534")
        for i in range(-8, 9):
            self.block((i * 18, -2, 0), (0.26, 0.12, 268), "32485b")
        for j in range(-7, 8):
            self.block((0, -2, j * 18), (327, 0.12, 0.26), "32485b")

    def platform(self):
        self.stage.Translate(0, 40.5, 0)
        self.block((0, 0.54, 0), (97, 0.95, 50), "203443", mobile=self.stage)
        for i in range(-5, 6):
            self.block((i * 8, 1.08, 0), (0.22, 0.1, 45), "617c8d", mobile=self.stage)
        for i in range(-3, 4):
            self.block((0, 1.08, i * 7), (88, 0.1, 0.22), "617c8d", mobile=self.stage)

    def __init__(self, parent=None):
        self.built = False
        super().__init__(parent)
        self.setMinimumSize(210, 155)
        self.setFocusPolicy(Qt.NoFocus)
        self.window3d.SetMultiSamples(0)
        self.renderer.SetUseFXAA(True)
        self.renderer.SetBackground(*rgb("091523"))
        self.renderer.SetBackground2(*rgb("253d51"))
        self.hardware = []
        actors = self.renderer.GetActors()
        actors.InitTraversal()
        for _ in range(actors.GetNumberOfItems()):
            item = actors.GetNextActor()
            if item.GetVisibility():
                self.hardware.append(item)
        self.samples = []
        for tint in ("86c7ec", "ffb757"):
            cloud = vtkPolyData()
            dots = vtkSphereSource()
            dots.SetRadius(0.95)
            dots.SetPhiResolution(12)
            dots.SetThetaResolution(12)
            glyph = vtkGlyph3D()
            glyph.SetInputData(cloud)
            glyph.SetSourceConnection(dots.GetOutputPort())
            glyph.ScalingOff()
            actor = self.part(glyph, tint)
            actor.GetProperty().SetAmbient(0.65)
            actor.SetVisibility(False)
            self.samples.append((cloud, actor))
        self.reference = Trace(self.renderer, "deedf6", 0.46, 0.85)
        self.estimate = Trace(self.renderer, "34d5c8", 0.58, 0.96)
        self.link = Trace(self.renderer, "ffcb69", 0.32)
        self.rays = Trace(self.renderer, "62cbe8", 0.28, 0.79)
        self.grid = Trace(self.renderer, "58758c", 0.085, 0.62)
        self.zero = Trace(self.renderer, "88c4d9", 0.16, 0.83)
        self.marker = self.ball(1.9, "ebf4f7")
        self.tracker = self.ball(1.5, "35d5cf")
        self.plate = self.board()
        self.camera = self.ball(2.3, "72dff4")
        self.axes = [Trace(self.renderer, c, 0.26) for c in ("ffac69", "4ce7c2", "75a7ff")]
        self.stations = [self.ball(1.55, "68e7fa") for _ in range(2)]
        self.built = True
        self.result = None
        self.index = self.algorithm = 0
        self.traces = True
        self.optical = True
        self.overview = True
        self.azimuth = -24.0
        self.elevation = 20.0
        self.zoom = 1.0
        self.paths = (None, None)
        self.update_scene_visibility()
        self.adjust()

    def ball(self, r, c):
        geom = vtkSphereSource()
        geom.SetRadius(r)
        geom.SetThetaResolution(24)
        geom.SetPhiResolution(20)
        obj = self.part(geom, c)
        obj.GetProperty().SetAmbient(0.7)
        obj.GetProperty().SetDiffuse(0.46)
        obj.PickableOff()
        return obj

    def board(self):
        data = vtkPolyData()
        pts = vtkPoints()
        faces = vtkCellArray()
        colors = vtkUnsignedCharArray()
        colors.SetNumberOfComponents(3)
        for i in range(-4, 4):
            for j in range(-3, 3):
                faces.InsertNextCell(4)
                for x, y in [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]:
                    faces.InsertCellPoint(pts.InsertNextPoint(x * SQUARE, y * SQUARE, 0.0))
                colors.InsertNextTuple3(*((20, 39, 54) if (i + j) % 2 else (238, 242, 236)))
        data.SetPoints(pts)
        data.SetPolys(faces)
        data.GetCellData().SetScalars(colors)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(data)
        mapper.SetScalarModeToUseCellData()
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().LightingOff()
        self.renderer.AddActor(actor)
        return actor

    def set_result(self, r, which, index):
        self.result = r
        self.algorithm = which
        self.index = index
        self.rebuild()
        self.seek(index)

    def rebuild(self):
        r = self.result
        col = COLORS[self.algorithm]
        color(self.estimate.actor, col)
        color(self.tracker, col)
        self.paths = (world(r.truth), world(r.positions[self.algorithm]))
        if r.cfg.mode == CALIB:
            self.reference.set([])
            self.estimate.set([])
            split = r.cfg.samples
            for (data, actor), points in zip(
                self.samples, (self.paths[0][:split], self.paths[0][split:])
            ):
                cloud = vtkPoints()
                for pt in points:
                    cloud.InsertNextPoint(*pt)
                data.SetPoints(cloud)
                data.Modified()
        else:
            self.reference.set(self.paths[0], dashes=True)
            self.estimate.set(self.paths[1])
        self.update_scene_visibility()

    def select(self, which):
        self.algorithm = which
        if self.result is not None:
            self.rebuild()
            self.seek(self.index)

    def update_scene_visibility(self):
        if not self.built:
            return
        mode = self.result.cfg.mode if self.result is not None else None
        for actor in self.hardware:
            actor.SetVisibility(self.overview)
        for index, trace in enumerate((self.reference, self.estimate)):
            trace.actor.SetVisibility(mode is not None and self.traces and trace.show)
        self.link.actor.SetVisibility(mode is not None and self.link.show)
        for _, actor in self.samples:
            actor.SetVisibility(mode == CALIB and self.traces)
        self.plate.SetVisibility(mode == CALIB and self.overview)
        self.camera.SetVisibility(mode == CALIB and self.optical and self.overview)
        for m in self.stations:
            m.SetVisibility(mode == VISION and self.optical and self.overview)
        self.marker.SetVisibility(mode is not None)
        self.tracker.SetVisibility(
            mode is not None and bool(self.result.valid[self.algorithm, self.index])
        )
        self.rays.actor.SetVisibility(
            self.optical and self.overview and self.rays.show and mode in (VISION, CALIB)
        )
        for line in self.axes:
            line.actor.SetVisibility(mode == CALIB and self.optical and self.overview)
        if not self.overview:
            grid = []
            for i in range(-4, 5):
                grid.extend([ORIGIN + [i * 9, -16, -24], ORIGIN + [i * 9, -16, 24], None])
            for j in range(-3, 4):
                grid.extend([ORIGIN + [-36, -16, j * 8], ORIGIN + [36, -16, j * 8], None])
            self.grid.set(grid)
            self.zero.set(
                [
                    ORIGIN + [-36, -16, 0],
                    ORIGIN + [36, -16, 0],
                    None,
                    ORIGIN + [0, -16, -24],
                    ORIGIN + [0, -16, 24],
                    None,
                    ORIGIN + [0, -16, 0],
                    ORIGIN + [0, 16, 0],
                ]
            )
        self.grid.actor.SetVisibility(not self.overview)
        self.zero.actor.SetVisibility(not self.overview)
        for ball, radius in [(self.marker, 1.0), (self.tracker, 1.0)]:
            ball.SetScale(radius if self.overview else 0.53)
        self.reference.tube.SetRadius(0.42 if self.overview else 0.17)
        self.estimate.tube.SetRadius(0.57 if self.overview else 0.22)

    def seek(self, index):
        if self.result is None or self.closed:
            return
        r = self.result
        self.index = index
        which = self.algorithm
        a, b = self.paths[0][index], self.paths[1][index]
        self.move(r.positions[which, index] if r.cfg.mode == MOTION else r.truth[index])
        self.marker.SetPosition(*a)
        valid = bool(r.valid[which, index])
        self.tracker.SetVisibility(valid)
        if valid:
            self.tracker.SetPosition(*b)
            self.link.set([a, b] if np.linalg.norm(a - b) > 0.04 else [])
        else:
            self.link.set([])
        if r.cfg.mode == CALIB:
            meta = r.calibration
            pose = meta["cameras"][index]
            plate = meta["boards"][index]
            self.plate.SetUserMatrix(matrix(plate))
            c = pose[:3, 3]
            self.camera.SetPosition(*c)
            frustum = []
            for p in OUTLINE @ plate[:3, :3].T + plate[:3, 3]:
                frustum.extend([c, p, None])
            self.rays.set(frustum)
            for line, vec in zip(self.axes, pose[:3, :3].T):
                line.set([c, c + vec * 8.0])
                line.actor.SetVisibility(self.optical and self.overview)
        elif r.cfg.mode == VISION:
            beams = []
            for cam, actor in zip(CAMERAS, self.stations):
                actor.SetPosition(*cam.center)
                beams.extend([cam.center, a, None])
            self.rays.set(beams)
        self.rays.actor.SetVisibility(
            r.cfg.mode in (VISION, CALIB) and self.rays.show and self.optical and self.overview
        )
        self.render()

    def display(self, overview=None, paths=None, rays=None):
        if paths is not None:
            self.traces = paths
        if rays is not None:
            self.optical = rays
        if overview is not None:
            self.overview = overview
            self.zoom = 1.0
            self.azimuth = -24.0 if overview else -33.0
            self.elevation = 20.0 if overview else 33.0
        self.update_scene_visibility()
        self.adjust()

    def angle(self, angle, elev):
        self.azimuth = angle
        self.elevation = elev
        self.zoom = 1.0
        self.adjust()

    def adjust(self):
        if not self.built or not self.ready or self.closed:
            return
        if self.width() < 2 or self.height() < 2:
            return
        az, el = map(math.radians, (self.azimuth, self.elevation))
        aspect = self.width() / self.height()
        if self.overview:
            center = np.array([3.0, 79.0, 0.0])
            distance = 580.0
            half = max(144.0, 169.0 / aspect)
        else:
            center = ORIGIN
            distance = 215.0
            half = max(28.0, 42.0 / aspect)
        cam = self.renderer.GetActiveCamera()
        eye = center + distance * np.array(
            [math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)]
        )
        cam.SetPosition(*eye)
        cam.SetFocalPoint(*center)
        cam.SetViewUp(0, 1, 0)
        cam.OrthogonalizeViewUp()
        cam.SetViewAngle(math.degrees(2 * math.atan(half / distance / self.zoom)))
        cam.SetClippingRange(2.0, 1400.0)
        self.render()

    def image(self):
        self.render()
        reader = vtkWindowToImageFilter()
        reader.SetInput(self.window3d)
        reader.ReadFrontBufferOff()
        reader.ShouldRerenderOff()
        reader.Update()
        target = reader.GetOutput()
        w, h, _ = target.GetDimensions()
        data = vtk_to_numpy(target.GetPointData().GetScalars())
        return QImage(data.data, w, h, w * 3, QImage.Format_RGB888).mirrored().copy()
