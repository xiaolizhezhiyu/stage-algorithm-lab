"""Render the project cover and application icon from Stage Lab's own geometry."""

import struct
from pathlib import Path

from PyQt5.QtCore import QBuffer, QIODevice, QPointF, QRectF, Qt
from PyQt5.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PyQt5.QtWidgets import QApplication
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkRenderingCore import vtkLight, vtkWindowToImageFilter

from stage_lab.brand import MINT, PALE, mark, symbol
from stage_lab.engine import MOTION
from stage_lab.examples import example
from stage_lab.scene import Stage
from stage_lab.vision import world

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs" / "media"


def draw_text(p, x, y, value, px, color=PALE, family="Segoe UI", weight=QFont.Normal, spacing=0):
    f = QFont(family)
    f.setPixelSize(px)
    f.setWeight(weight)
    f.setLetterSpacing(QFont.AbsoluteSpacing, spacing)
    f.setHintingPreference(QFont.PreferNoHinting)
    p.setFont(f)
    p.setPen(QColor(color))
    p.drawText(QPointF(x, y), value)
    return p.fontMetrics().horizontalAdvance(value)


def line(p, x, y, xx, yy, shade, weight=1):
    p.setPen(QPen(QColor(shade), weight))
    p.drawLine(QPointF(x, y), QPointF(xx, yy))


def write_icon():
    frames = []
    for size in (16, 24, 32, 48, 64, 128, 256):
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        if not mark(size).toImage().save(buf, "PNG"):
            raise OSError("Cannot render icon.")
        frames.append((size, bytes(buf.data())))
    header = struct.pack("<HHH", 0, 1, len(frames))
    offset = len(header) + 16 * len(frames)
    for size, png in frames:
        header += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(png), offset)
        offset += len(png)
    (ROOT / "assets" / "lab.ico").write_bytes(header + b"".join(png for _, png in frames))


def model(app):
    """Use the same VTK scene and a transparent background for publication."""
    scene = Stage()
    scene.setAttribute(Qt.WA_DontShowOnScreen)
    scene.resize(2300, 1800)
    scene.window3d.SetAlphaBitPlanes(1)
    scene.renderer.GradientBackgroundOff()
    scene.renderer.SetBackground(0, 0, 0)
    scene.renderer.SetBackgroundAlpha(0)
    scene.renderer.SetUseFXAA(False)
    scene.show()
    app.processEvents()
    try:
        result, _, _ = example(MOTION)
        scene.set_result(result, 2, 411)
        scene.angle(-31, 21)
        camera = scene.renderer.GetActiveCamera()
        camera.ParallelProjectionOn()
        camera.SetParallelScale(143)
        # Omit just the drawing grid. The cover supplies a larger perspective grid.
        for actor in scene.hardware:
            if actor.GetBounds()[3] <= 0:
                actor.VisibilityOff()
        white = vtkLight()
        white.SetPosition(170, 250, -90)
        white.SetFocalPoint(12, 100, 15)
        white.SetColor(0.4, 0.86, 1.0)
        white.SetIntensity(0.95)
        scene.renderer.AddLight(white)
        scene.estimate.tube.SetRadius(0.95)
        scene.tracker.SetScale(1.55)
        scene.render()
        export = vtkWindowToImageFilter()
        export.SetInput(scene.window3d)
        export.SetInputBufferTypeToRGBA()
        export.ReadFrontBufferOff()
        export.ShouldRerenderOff()
        export.Update()
        image = export.GetOutput()
        width, height, _ = image.GetDimensions()
        rgba = vtk_to_numpy(image.GetPointData().GetScalars())
        if rgba[:, 3].max() != 255 or rgba[0, 3] != 0:
            raise RuntimeError("Transparent render not available on this system.")
        return QImage(rgba.data, width, height, 4 * width, QImage.Format_RGBA8888).mirrored().copy()
    finally:
        scene.Finalize()
        scene.close()


def cover(app):
    render = model(app)
    size = (1920, 672)
    img = QImage(*size, QImage.Format_RGB32)
    p = QPainter(img)
    p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform)
    p.scale(1.5, 1.5)
    bounds = QRectF(0, 0, 1280, 448)
    bg = QLinearGradient(0, 0, 1280, 448)
    bg.setColorAt(0, QColor("#0a1523"))
    bg.setColorAt(0.56, QColor("#0b1c2e"))
    bg.setColorAt(1, QColor("#0a1a2b"))
    p.fillRect(bounds, bg)
    glow = QRadialGradient(961, 216, 485)
    glow.setColorAt(0, QColor(31, 148, 162, 132))
    glow.setColorAt(0.5, QColor(11, 95, 129, 70))
    glow.setColorAt(1, QColor(15, 54, 90, 0))
    p.fillRect(bounds, glow)
    # A sloping engineering grid behind the rendered assembly.
    p.save()
    p.setClipRect(QRectF(478, 0, 802, 448))
    for n in range(-24, 25):
        x = 951 + 52 * n
        line(p, x - 870, 85, x + 870, 590, "#1b3c50", 0.65)
        line(p, x - 560, 610, x + 560, 66, "#174053", 0.65)
    p.restore()
    fade = QLinearGradient(458, 0, 813, 0)
    fade.setColorAt(0, QColor("#0b1a2b"))
    fade.setColorAt(1, QColor(10, 27, 45, 0))
    p.fillRect(QRectF(458, 0, 355, 448), fade)
    # Plot the reference and estimated tool paths in scene coordinates.
    run, _, _ = example(MOTION)
    for stream, hue, weight in [(run.truth, "#3a6680", 1.0), (run.positions[2], "#26b8bd", 1.85)]:
        path = QPainterPath()
        for i, point in enumerate(world(stream)):
            x, y, z = point
            u, v = 900 + (x - 25) * 11.6 + z * 3.8, 205 + z * 7.3 - (y - 95) * 3.8
            (path.lineTo if i else path.moveTo)(u, v)
        p.setPen(QPen(QColor(hue), weight))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        for i in (24, 155, 229, 366, 458, 552):
            q = path.elementAt(i)
            p.setBrush(QColor("#0a2635"))
            p.drawEllipse(QPointF(q.x, q.y), 3, 3)
    ground = QRadialGradient(0, 0, 1)
    ground.setColorAt(0, QColor(1, 9, 17, 235))
    ground.setColorAt(1, QColor(4, 13, 23, 0))
    p.save()
    p.translate(963, 374)
    p.scale(234, 61)
    p.setPen(Qt.NoPen)
    p.setBrush(ground)
    p.drawEllipse(QPointF(0, 0), 1, 1)
    p.restore()
    p.drawImage(QRectF(656, 10, 564, 441), render)
    for x, y in ((622, 45), (1229, 45), (622, 400), (1229, 400)):
        line(p, x - 5, y, x + 5, y, "#527d8d")
        line(p, x, y - 5, x, y + 5, "#527d8d")
    mono = "Cascadia Mono"
    symbol(p, 57, 51, 39)
    draw_text(
        p, 111, 76, "MOTION   /   VISION   /   CALIBRATION", 13, "#97c3d4", mono, QFont.Medium, 1.05
    )
    offset = draw_text(p, 50, 202, "Stage", 108, "#f2f9ff", "Segoe UI", QFont.Bold, -4)
    draw_text(p, 50 + offset + 21, 202, "Lab", 108, MINT, "Segoe UI", QFont.Bold, -4)
    draw_text(p, 59, 273, "三维滑台算法实验室", 32, "#deeff8", "Microsoft YaHei UI", QFont.DemiBold, 3)
    draw_text(p, 60, 312, "A simulation workbench for 3-axis motion.", 20, "#98b8cc", "Segoe UI")
    line(p, 60, 353, 505, 353, "#2b4759", 1)
    line(p, 60, 353, 124, 353, MINT, 2.5)
    for x, title, hue in [
        (60, "轨迹跟踪", "#f8b462"),
        (204, "双目视觉", "#b39aff"),
        (349, "手眼标定", MINT),
    ]:
        p.fillRect(QRectF(x, 382, 7, 7), QColor(hue))
        draw_text(p, x + 17, 392, title, 16, "#c4d9e6", "Microsoft YaHei UI", QFont.Medium, 0.9)
    p.end()
    MEDIA.mkdir(parents=True, exist_ok=True)
    if not img.save(str(MEDIA / "cover.png")):
        raise OSError("Cannot write cover.")


def main():
    app = QApplication([])
    app.setStyle("Fusion")
    write_icon()
    cover(app)


if __name__ == "__main__":
    main()
