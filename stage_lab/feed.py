"""双路合成图像和标定板角点层。"""

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen
from PyQt5.QtWidgets import QWidget

from .engine import CALIB, COLORS, VISION
from .handeye import board_image
from .plot import CYAN, DIM, GRID, INK, TEXT, TRUTH, dot, fmt, line, text


def frame_image(frame):
    h, w = frame.shape[:2]
    if frame.ndim == 2:
        return QImage(frame.data, w, h, w, QImage.Format_Grayscale8).copy()
    return QImage(frame.data, w, h, w * 3, QImage.Format_RGB888).copy()


def draw_image(p, img, rect):
    scale = min(rect.width() / img.width(), rect.height() / img.height())
    w = img.width() * scale
    h = img.height() * scale
    box = QRectF(rect.center().x() - w / 2, rect.center().y() - h / 2, w, h)
    p.drawImage(box, img)
    return box, scale


def cross(p, x, y, color, size=5):
    line(p, x - size, y, x + size, y, color, 1.5)
    line(p, x, y - size, x, y + size, color, 1.5)


class Feeds(QWidget):
    def __init__(self):
        super().__init__()
        self.r = None
        self.i = self.k = 0
        self.overlay = True
        self.zoom_board = True
        self.setMinimumSize(210, 140)
        self.images = []
        self.setToolTip("十字为理想投影。彩色圆圈为算法估计或模拟观测。遮挡期间可显示短时预测。")

    def bind(self, r, k, i):
        self.r = r
        self.k = k
        self.seek(i)

    def seek(self, i):
        self.i = i
        if self.r.cfg.mode == VISION:
            self.images = [frame_image(f) for f in self.r.frames[i]]
        elif self.r.cfg.mode == CALIB:
            self.images = [frame_image(board_image(self.r.calibration, i, self.r.cfg))]
        self.update()

    def stereo(self, p):
        w, h = self.width(), self.height()
        r = self.r
        i = self.i
        k = self.k
        horizontal = w > 1.7 * h
        vh = h if horizontal else h / 2
        vw = w / 2 if horizontal else w
        for j, img in enumerate(self.images):
            x0 = vw * j if horizontal else 0
            y0 = 0 if horizontal else j * vh
            p.fillRect(QRectF(x0, y0, vw, 24), QColor("#172c3c"))
            text(
                p, x0 + 10, y0, vw * 0.51, 24, "A    左视点" if j == 0 else "B    右视点", TEXT, 12, True
            )
            status = (
                "已识别"
                if np.isfinite(r.observed[i, j]).all()
                else "画面缺失"
                if r.missing[i, j]
                else "未检出"
            )
            predicted = r.predicted[k, i]
            if predicted:
                status += " · 预测"
            text(
                p,
                x0 + vw * 0.38,
                y0,
                vw * 0.62 - 10,
                24,
                status,
                "#f7b870" if status != "已识别" else CYAN,
                12,
                False,
                Qt.AlignRight,
            )
            box, scale = draw_image(p, img, QRectF(x0 + 4, y0 + 25, vw - 8, vh - 28))
            if not self.overlay:
                continue
            p.save()
            p.setClipRect(box)
            for n, uv in enumerate([r.pixel_truth[i, j], r.pixel_est[k, i, j]]):
                if not np.isfinite(uv).all():
                    continue
                x = box.left() + (uv[0] + 0.5) * scale
                y = box.top() + (uv[1] + 0.5) * scale
                if n == 0:
                    cross(p, x, y, TRUTH, 6)
                else:
                    p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(QColor(COLORS[k]), 1.7, Qt.DashLine if predicted else Qt.SolidLine))
                    rad = max(7.0, scale * 9.0)
                    p.drawEllipse(QPointF(x, y), rad, rad)
                    dot(p, x, y, 2, COLORS[k])
            p.restore()

    def calibration(self, p):
        w, h = self.width(), self.height()
        r = self.r
        i = self.i
        k = self.k
        cal = r.calibration
        test = i >= r.cfg.samples
        p.fillRect(QRectF(0, 0, w, 25), QColor("#172c3c"))
        text(
            p,
            10,
            0,
            w * 0.6,
            25,
            "留出验证" if test else "求解样本",
            "#ffbc78" if test else CYAN,
            12,
            True,
        )
        tag = "注入异常" if cal["corrupt"][i] else f"姿态 {i + 1:02d} / {len(r.t)}"
        text(p, w * 0.46, 0, w * 0.54 - 10, 25, tag, TEXT, 12, True, Qt.AlignRight)
        foot = 91 if h >= 280 else 65
        image = self.images[0]
        left = top = 0
        if self.zoom_board:
            uv = cal["extracted"][i]
            margin = np.ptp(uv, axis=0) * [0.30, 0.42] + 4
            left, top = np.maximum(0, np.floor(uv.min(axis=0) - margin)).astype(int)
            right, bottom = np.minimum(
                [image.width(), image.height()], np.ceil(uv.max(axis=0) + margin)
            ).astype(int)
            if right > left and bottom > top:
                image = image.copy(int(left), int(top), int(right - left), int(bottom - top))
            else:
                left = top = 0
        box, scale = draw_image(p, image, QRectF(0, 27, w, h - foot - 29))
        if self.overlay:
            p.save()
            p.setClipRect(box)
            for seen, truth in zip(r.observed[i], cal["projected"][i]):
                x = box.left() + (seen[0] - left + 0.5) * scale
                y = box.top() + (seen[1] - top + 0.5) * scale
                tx = box.left() + (truth[0] - left + 0.5) * scale
                ty = box.top() + (truth[1] - top + 0.5) * scale
                cross(p, tx, ty, "#1b6072", 4.0)
                dot(p, x, y, max(1.35, min(2.5, scale * 1.45)), "#ff9551")
            p.restore()
        line(p, 10, h - foot, w - 10, h - foot, GRID)
        rows = [
            ("角点重投影", fmt(cal["reprojection"][i], 3) + " px"),
            ("位置残差", fmt(r.errors[k, i], 3) + " u"),
        ]
        if foot > 65:
            if r.cfg.geometry == "xyz":
                rows.append(("绝对平移", "不可辨"))
            elif r.cfg.geometry == "anchored":
                rows.append(("位置基准", "已给定"))
            else:
                rows.append(("平移约束秩", str(int(cal["rank"])) + " / 3"))
        for j, (key, value) in enumerate(rows):
            y = h - foot + 3 + j * 28
            text(p, 12, y, w * 0.53, 26, key, DIM, 12)
            text(
                p,
                w * 0.47,
                y,
                w * 0.53 - 11,
                26,
                value,
                "#ffc482" if value == "不可辨" else TEXT,
                14,
                True,
                Qt.AlignRight,
            )

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(INK))
        if self.r is not None:
            if self.r.cfg.mode == VISION:
                self.stereo(p)
            else:
                self.calibration(p)
        p.end()
