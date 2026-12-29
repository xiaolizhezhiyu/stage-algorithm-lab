"""用于离线回放的单视口滑台。全部零件由几何图元绘制。"""

import math

from PyQt5.QtCore import Qt
from vtkmodules import vtkInteractionStyle, vtkRenderingOpenGL2  # noqa: F401
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.vtkCommonComputationalGeometry import vtkParametricSpline
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersCore import vtkTubeFilter
from vtkmodules.vtkFiltersSources import (
    vtkCubeSource,
    vtkCylinderSource,
    vtkParametricFunctionSource,
)
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkLight,
    vtkPolyDataMapper,
    vtkRenderer,
)
from vtkmodules.vtkRenderingFreeType import vtkVectorText

STEEL = "aabacb"
GRAPHITE = "25384c"
DARK = "101e2e"
MINT = "28d5ba"
BLUE = "62acff"


def rgb(hexcode):
    return tuple(int(hexcode[i : i + 2], 16) / 255 for i in (0, 2, 4))


def tube(points, radius):
    curve = vtkPoints()
    for point in points:
        curve.InsertNextPoint(*point)
    path = vtkParametricSpline()
    path.SetPoints(curve)
    line = vtkParametricFunctionSource()
    line.SetParametricFunction(path)
    body = vtkTubeFilter()
    body.SetInputConnection(line.GetOutputPort())
    body.SetRadius(radius)
    body.SetNumberOfSides(12)
    body.CappingOn()
    return body


class Scene(QVTKRenderWindowInteractor):
    """静止基座和载物台，三个嵌套的移动部件，以及可旋转的观察视角。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.start_drag = None
        self.ready = self.closed = False
        self.window3d = self.GetRenderWindow()
        self.window3d.SetMultiSamples(0)
        self.renderer = vtkRenderer()
        self.renderer.GradientBackgroundOn()
        self.renderer.SetInteractive(False)
        self.window3d.AddRenderer(self.renderer)
        for position, intensity in [
            ((-100, 190, 105), 0.83),
            ((95, 80, 65), 0.38),
            ((10, 95, -110), 0.55),
        ]:
            lamp = vtkLight()
            lamp.SetPosition(*position)
            lamp.SetFocalPoint(0, 20, 0)
            lamp.SetIntensity(intensity)
            self.renderer.AddLight(lamp)
        self.stage = vtkTransform()
        self.y_axis = vtkTransform()
        self.head = vtkTransform()
        self.xy_axes = vtkTransform()
        self.cameras = [(-80, 108, 40), (-23, 134, 17)]
        self.rig()
        self.rails()
        self.details()
        self.move((0, 0, 0))
        self.platform()
        self.ready = True

    def part(self, source, color, xyz=(0, 0, 0), mobile=False):
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(source.GetOutputPort())
        mapper.ScalarVisibilityOff()
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.SetPosition(*xyz)
        prop = actor.GetProperty()
        prop.SetColor(*rgb(color))
        prop.SetInterpolationToPhong()
        prop.SetAmbient(0.19)
        prop.SetDiffuse(0.74)
        prop.SetSpecular(0.28)
        prop.SetSpecularPower(36)
        if color in (STEEL, "cbd1d8", "c6cbd1", "d1dce1"):
            prop.SetSpecular(0.52)
            prop.SetSpecularPower(64)
            prop.SetDiffuse(0.64)
        elif color in (DARK, GRAPHITE):
            prop.SetSpecular(0.16)
            prop.SetSpecularPower(15)
        elif color in (MINT, BLUE, "ffb562"):
            prop.SetAmbient(0.47)
        if mobile:
            actor.SetUserTransform(mobile)
        self.renderer.AddActor(actor)
        return actor

    def block(self, center, dims, color, **flags):
        box = vtkCubeSource()
        box.SetXLength(dims[0])
        box.SetYLength(dims[1])
        box.SetZLength(dims[2])
        return self.part(box, color, center, **flags)

    def wheel(self, center, radius, height, color, **flags):
        disk = vtkCylinderSource()
        disk.SetRadius(radius)
        disk.SetHeight(height)
        disk.SetResolution(48)
        return self.part(disk, color, center, **flags)

    def rig(self):
        # 固定底座、右侧导轨与侧向观察支架。
        self.room()
        self.block((0, 12, 0), (189, 22, 166), "c6cbd1")
        self.block((0, 1, 0), (191, 4, 167), GRAPHITE)
        self.block((0, 23, 0), (190, 3, 167), STEEL)
        self.block((0, 13, 83.5), (180, 10, 2), "354059")
        self.block((-70, 13, 85), (22, 19, 3), "ffd154")
        self.wheel((-70, 13, 91), 8, 11, "d22228").RotateX(90)
        self.block((-47, 13, 85), (11, 9, 3), DARK)
        self.block((-30, 13, 85), (9, 8, 3), "58e967")
        self.block((6, 13, 85), (36, 11, 3), "101620")
        digits = vtkVectorText()
        digits.SetText("SIM")
        self.part(digits, "ff6241", (-4, 10, 87)).SetScale(5)
        self.block((0, 28, 1), (148, 7, 93), "e5e8e9")
        self.block((0, 33, 1), (138, 7, 81), "161d26")
        self.block((0, 38, 0), (109, 5, 58), "d9dee2")
        for sign in (-1, 1):
            for x in (-40, -19):
                self.wheel((x, 45, sign * 33), 3, 22, STEEL)
                self.wheel((x, 55, sign * 33), 5.5, 4, "e6ebed")
                self.wheel((x, 58, sign * 33), 3.3, 3, DARK)
            self.block((-27, 38, sign * 36), (46, 5, 8), DARK)
            self.block((25, 41, sign * 32), (54, 10, 8), "1b2027")
        self.block((-84, 27, 29), (19, 6, 36), DARK)
        self.wheel((-84, 45, 31), 4, 33, GRAPHITE)
        self.wheel((-84, 62, 31), 7, 6, DARK)
        self.part(tube([(-84, 61, 31), (-96, 77, 38), (-92, 98, 39), (-85, 111, 43)], 3), GRAPHITE)
        self.block((85, 33, 0), (22, 17, 168), STEEL)
        for d in (-78, 78):
            self.block((85, 49, d), (25, 49, 10), "c6ccd3")
        for x in (77, 90):
            self.block((x, 44, 0), (5, 7, 148), DARK)
            self.block((x, 48, 0), (4, 2, 148), "d1dce1")
        self.block((94, 41, 0), (1, 2, 145), MINT)

    def rails(self):
        # 第一级沿台面前后移动，承载整个立柱和横臂。
        y = dict(mobile=self.y_axis)
        self.block((83, 52, -39), (32, 8, 32), GRAPHITE, **y)
        self.block((83, 58, -39), (32, 6, 32), "c9cfd6", **y)
        self.block((83, 106, -39), (24, 95, 27), STEEL, **y)
        for x in (77, 88):
            self.block((x, 105, -25), (3, 90, 1), GRAPHITE, **y)
        self.block((83, 61, -22), (28, 3, 1), MINT, **y)
        self.block((0, 149, -38), (197, 30, 26), "cbd1d8", **y)
        self.block((0, 149, -24), (192, 5, 3), GRAPHITE, **y)
        for h in (140, 158):
            self.block((0, h, -24), (190, 2, 2), "6b788a", **y)
        for x in (-98, 99):
            self.block((x, 149, -38), (5, 32, 28), "9daaba", **y)
            for h in (140, 158):
                self.wheel((x, h, -23), 2, 2, DARK, **y).RotateX(90)
        # 第二级左右移动，升降座沿横梁滑行。
        xy = dict(mobile=self.xy_axes)
        self.block((0, 149, -20), (39, 38, 13), GRAPHITE, **xy)
        self.block((0, 149, -11), (38, 40, 7), STEEL, **xy)
        self.block((0, 167, -7), (35, 3, 1), BLUE, **xy)
        self.block((0, 145, -5), (22, 62, 9), "cdd6dd", **xy)
        for x in (-7, 7):
            self.wheel((x, 144, 0), 2, 60, GRAPHITE, **xy)
        # 第三级沿竖直方向带动上方组件。
        head = dict(mobile=self.head)
        self.block((0, 148, 4), (31, 27, 9), DARK, **head)
        self.block((0, 145, 12), (57, 12, 12), STEEL, **head)
        self.block((0, 153, 9), (28, 3, 1), "ffb562", **head)
        for x in (-4, 7):
            self.wheel((x, 145, 16), 4, 34, "b9c8d4", **head)
            self.wheel((x, 162, 16), 3, 5, STEEL, **head)
        self.wheel((25, 143, 13), 9, 27, STEEL, **head)
        self.wheel((25, 135, 13), 10, 6, "788594", **head)
        self.wheel((25, 117, 13), 4.4, 30, "a9b8c8", **head)
        self.wheel((25, 102, 13), 4, 3, "d5ebee", **head)
        self.part(tube([(-24, 154, 17), (-24, 176, 3), (-13, 183, -10), (3, 169, 3)], 1.5), DARK, **head)
        self.part(tube([(7, 162, 16), (1, 177, 14), (-3, 178, 9), (-4, 162, 16)], 1.2), "d7dfe4", **head)
        self.part(tube([(25, 156, 13), (32, 165, 8), (12, 174, -4), (9, 157, 5)], 1.1), DARK, **head)
        self.part(
            tube([(-85, 111, 43), (-114, 121, 32), (-155, 102, 20), (-147, 26, -27)], 1.2), "d0d8e0"
        )
        for i, origin in enumerate(self.cameras):
            x, y, z = origin
            dx, dz = -x, -z
            angle = math.degrees(math.atan2(math.hypot(dx, dz), y - 49))
            pose = vtkTransform()
            if i == 1:
                pose.SetInput(self.head)
            pose.Translate(x, y, z)
            pose.RotateWXYZ(angle, -dz, 0, dx)
            group = dict(mobile=pose)
            if i == 1:
                self.block((0, 10, 0), (22, 33, 24), "131924", **group)
                self.block((0, 7, 12), (17, 15, 2), "222a34", **group)
                self.wheel((0, 7, 14), 5, 2, STEEL, **group).RotateX(90)
                self.wheel((0, 7, 15), 4, 2, "101620", **group).RotateX(90)
            else:
                self.wheel((0, 9, 0), 5, 34, STEEL, **group)
            for offset, radius, height, color in [
                (-3, 8, 8, GRAPHITE),
                (-8, 7, 4, (MINT, BLUE)[i]),
                (-14, 7, 10, DARK),
                (-19, 5, 2, "325667"),
            ]:
                self.wheel((0, offset, 0), radius, height, color, **group)

    def details(self):
        # 三个不同颜色的标尺和指针分别绑定到导轨及其滑块。
        self.indicators = []
        for axis, frame, color in (
            ("X", self.xy_axes, BLUE),
            ("Y", self.y_axis, MINT),
            ("Z", self.head, "ffb562"),
        ):
            lettering = vtkVectorText()
            lettering.SetText(axis)
            xyz = {"X": (-17, 158, -6), "Y": (79, 54, -22), "Z": (12, 139, 19)}[axis]
            glyph = self.part(lettering, color, xyz, frame)
            glyph.SetScale(6)
            self.indicators.append(glyph)
        for i in range(-10, 11):
            length = 4 if i % 5 == 0 else 2
            self.block((i * 7.4, 160, -22.6), (0.7, length, 0.65), "384c63", mobile=self.y_axis)
            self.block((96.2, 39, i * 6.5), (0.9, length, 0.8), DARK)
        for i in range(-6, 7):
            self.block((10, 145 + i * 4, 0), (2 if i % 3 else 4, 0.45, 1), DARK, mobile=self.xy_axes)
        for x in (-88, 89):
            for z in (-74, 74):
                self.wheel((x, 24.9, z), 2.2, 1.2, GRAPHITE)
        for x in (-94, 93):
            for y in (139, 158):
                self.wheel((x, y, -22.3), 2.6, 2, STEEL, mobile=self.y_axis).RotateX(90)
                self.wheel((x, y, -21), 1.15, 1, DARK, mobile=self.y_axis).RotateX(90)
        # 双导轨上的滑块和滚轮随立柱移动。
        for x in (77, 90):
            for z in (-48, -30):
                self.block((x, 49, z), (8, 5, 11), "526579", mobile=self.y_axis)
                self.wheel((x, 53, z), 2, 2, STEEL, mobile=self.y_axis)
        for x in (-7, 7):
            for h in (137, 157):
                self.wheel((x, h, 0), 3.15, 6, "65788c", mobile=self.head)
        self.block((0, 146, -23), (192, 1, 1), BLUE, mobile=self.y_axis)
        self.block((95, 42, -39), (3, 6, 19), MINT, mobile=self.y_axis)
        self.block((0, 130, -1), (14, 3, 5), "566574", mobile=self.xy_axes)
        # 固定底板接触阴影和上方组件的柔边投影。
        self.block((0, -0.43, 2), (197, 0.55, 173), "161e27")
        self.shade = vtkTransform()
        for i in range(5):
            shade = self.wheel(
                (0, 40.81 + 0.016 * i, 0), 16 - i * 1.75, 0.01, "364b5c", mobile=self.shade
            )
            shade.SetScale(1, 1, 0.66)
            shade.GetProperty().SetOpacity(0.048)
            shade.GetProperty().LightingOff()
        self.cable = vtkPoints()
        self.cable.SetNumberOfPoints(5)
        self.spline = vtkParametricSpline()
        self.spline.SetPoints(self.cable)
        path = vtkParametricFunctionSource()
        path.SetParametricFunction(self.spline)
        self.conduit = vtkTubeFilter()
        self.conduit.SetInputConnection(path.GetOutputPort())
        self.conduit.SetRadius(1.85)
        self.conduit.SetNumberOfSides(14)
        self.part(self.conduit, "192332")

    def move(self, percent):
        x, y, z = percent
        shift = (x * 0.39, z * 0.16, -y * 0.185)
        for frame, pos in (
            (self.y_axis, (0, 0, shift[2])),
            (self.xy_axes, (shift[0], 0, shift[2])),
            (self.head, shift),
        ):
            frame.Identity()
            frame.Translate(*pos)
        dx, dz, dy = shift
        self.shade.Identity()
        self.shade.Translate(dx * 0.86, 0, dy * 0.85)
        for i, point in enumerate(
            (
                (86, 156, -43 + dy),
                (77, 181, -40 + dy),
                (36 + dx * 0.4, 190 - dx * 0.18, -34 + dy),
                (dx + 6, 184 + dz * 0.25, -24 + dy),
                (dx, 162 + dz, 8 + dy),
            )
        ):
            self.cable.SetPoint(i, *point)
        self.cable.Modified()
        self.spline.Modified()
        self.conduit.Modified()

    def Finalize(self):
        if not getattr(self, "closed", True):
            self.closed = True
            self.ready = False
            super().Finalize()

    def render(self):
        if self.ready and self.isVisible():
            self.window3d.Render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.ready:
            self.adjust()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.start_drag = event.pos()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.start_drag is not None:
            delta = event.pos() - self.start_drag
            self.start_drag = event.pos()
            self.azimuth -= delta.x() * 0.42
            self.elevation = max(1, min(89, self.elevation + delta.y() * 0.35))
            self.adjust()

    def mouseReleaseEvent(self, event):
        self.start_drag = None
        self.unsetCursor()

    def wheelEvent(self, event):
        self.zoom = max(0.68, min(3.7, self.zoom * 1.13 ** (event.angleDelta().y() / 120)))
        self.adjust()

    def keyPressEvent(self, event):
        event.ignore()

    def keyReleaseEvent(self, event):
        event.ignore()
