"""Shared vector mark and interface icons. No font icons or network assets."""

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import QWidget

MINT = "#55ead3"
PALE = "#ecf5fc"


def symbol(painter, x, y, size):
    """Three offset planes form the stage and its two upper carriages."""
    painter.save()
    painter.translate(x, y)
    painter.scale(size / 40, size / 40)
    painter.setPen(Qt.NoPen)
    geometry = [
        ("#3b89ff", [(1, 24), (20, 34), (39, 24), (39, 30), (20, 40), (1, 30)]),
        ("#19bfc9", [(1, 15), (20, 25), (39, 15), (39, 21), (20, 31), (1, 21)]),
        (MINT, [(0, 11), (20, 0), (40, 11), (20, 22)]),
        ("#0a2633", [(12, 11), (20, 6.6), (28, 11), (20, 15.4)]),
    ]
    for shade, points in geometry:
        painter.setBrush(QColor(shade))
        painter.drawPolygon(QPolygonF([QPointF(*p) for p in points]))
    painter.restore()


def mark(size=96):
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    symbol(p, size * 0.035, size * 0.035, size * 0.93)
    p.end()
    return pm


class Wordmark(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(169, 54)
        self.setAccessibleName("Stage Lab 三维滑台算法实验室")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        symbol(p, 0, 8, 38)
        f = QFont("Segoe UI")
        f.setPixelSize(21)
        f.setBold(True)
        f.setLetterSpacing(QFont.AbsoluteSpacing, 0.35)
        p.setFont(f)
        p.setPen(QColor(PALE))
        p.drawText(QPointF(48, 25), "Stage")
        p.setPen(QColor(MINT))
        p.drawText(QPointF(48 + p.fontMetrics().horizontalAdvance("Stage "), 25), "Lab")
        f = QFont("Microsoft YaHei UI")
        f.setPixelSize(11)
        f.setLetterSpacing(QFont.AbsoluteSpacing, 0.85)
        p.setFont(f)
        p.setPen(QColor("#9ab4ca"))
        p.drawText(QPointF(49, 44), "三维滑台算法实验室")
        p.end()


def icon(name, color="#b3cddd"):
    """Render clean outline glyphs for the main actions at 2x pixel density."""
    canvas = QPixmap(40, 40)
    canvas.fill(Qt.transparent)
    p = QPainter(canvas)
    p.scale(2, 2)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor(color), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))

    def path(*coords):
        p.drawPolyline(QPolygonF([QPointF(*point) for point in coords]))

    if name == "open":
        path((2, 15), (2, 4), (7, 4), (9, 6), (16, 6), (16, 9))
        path((2, 16), (5, 9), (18, 9), (15, 16), (2, 16))
    elif name == "save":
        path((3, 3), (14, 3), (17, 6), (17, 17), (3, 17), (3, 3))
        path((6, 3), (6, 8), (13, 8), (13, 3))
        path((6, 17), (6, 12), (14, 12), (14, 17))
    elif name == "examples":
        for x in (2.5, 11.5):
            for y in (2.5, 11.5):
                p.drawRoundedRect(QRectF(x, y, 6, 6), 0.8, 0.8)
    elif name == "help":
        p.drawEllipse(QRectF(2, 2, 16, 16))
        path((7.5, 8), (8.3, 6.3), (11.4, 6.3), (12.6, 8), (12, 9.5), (10, 10.8), (10, 11.6))
        p.drawPoint(QPointF(10, 14.1))
    elif name == "peak":
        path((2, 16), (6, 10), (9, 13), (13, 5), (18, 15))
        p.drawEllipse(QRectF(11, 3, 4, 4))
    elif name == "play":
        p.setBrush(QColor(color))
        p.drawPolygon(QPolygonF([QPointF(6, 3), QPointF(17, 10), QPointF(6, 17)]))
    elif name == "pause":
        p.setBrush(QColor(color))
        for x in (5.5, 12.5):
            p.drawRect(QRectF(x, 4, 2, 12))
    p.end()
    canvas.setDevicePixelRatio(2)
    return QIcon(canvas)
