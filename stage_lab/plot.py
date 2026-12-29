"""绘制同一时刻的曲线、算法指标和独立的二维投影。"""

import math

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QAbstractButton, QSizePolicy, QToolTip, QWidget

from .engine import CALIB, COLORS, TRUTH, VISION, XYZ

DIM = "#8da8bc"
TEXT = "#e0ecf5"
INK = "#0e1b29"
GRID = "#233749"
CYAN = "#63e4cf"


def font(size, bold=False, mono=False):
    f = QFont("Consolas" if mono else "Microsoft YaHei UI")
    f.setPixelSize(size)
    if bold:
        f.setWeight(QFont.DemiBold)
    return f


def text(p, x, y, w, h, label, color=TEXT, size=13, bold=False, align=Qt.AlignLeft, mono=False):
    if w < 2:
        return
    p.setFont(font(size, bold, mono))
    p.setPen(QColor(color))
    value = p.fontMetrics().elidedText(str(label), Qt.ElideRight, max(0, round(w)))
    p.drawText(QRectF(x, y, w, h), align | Qt.AlignVCenter, value)


def line(p, x1, y1, x2, y2, col, width=1.0, dash=False):
    p.setPen(QPen(QColor(col), width, Qt.DashLine if dash else Qt.SolidLine))
    p.drawLine(QPointF(x1, y1), QPointF(x2, y2))


def dot(p, x, y, r, col, outline=None):
    p.setBrush(QColor(col))
    p.setPen(QPen(QColor(outline), 1.5) if outline else Qt.NoPen)
    p.drawEllipse(QPointF(x, y), r, r)
    p.setBrush(Qt.NoBrush)


def fmt(v, d=2):
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.{d}f}"


class Metric(QAbstractButton):
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.result = None
        self.frame = 0
        self.spark = None
        self.setCheckable(True)
        self.setFixedHeight(86)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)

    def bind(self, r):
        self.result = r
        self.spark = None
        self.frame = 0
        if r is not None:
            m = r.metrics[self.k]
            title = r.names[self.k]
            self.setAccessibleName(title + "   RMSE " + fmt(m["rmse"], 3))
            extra = ""
            if r.cfg.mode == VISION:
                extra = f"\n仅预测 {m['predicted']} 帧。预测误差 {fmt(m['prediction_rmse'])} %"
            if r.cfg.mode == CALIB:
                extra = f"\n训练误差 {m['train_rmse']:.4f} u。验证姿态 {m['common_count']} 组。"
            self.setToolTip(
                f"选择 {title} 用于回放\n平均误差 {m['mae']:.3f}     峰值 {m['peak']:.3f}" + extra
            )
        self.update()

    def seek(self, index):
        self.frame = index
        if self.result is not None and self.width() >= 335:
            self.update()

    def sparkline(self, p, area, color):
        # These thumbnails use the same vertical scale for all three methods.
        r = self.result
        if self.spark is None or self.spark[0] != area:
            top = max(1e-9, float(np.nanmax(r.errors)))
            xx = np.linspace(area.left(), area.right(), len(r.t))
            yy = area.bottom() - r.errors[self.k] * area.height() / top
            path = QPainterPath()
            previous = False
            for x, y in zip(xx, yy):
                if np.isfinite(y):
                    (path.lineTo if previous else path.moveTo)(x, y)
                    previous = True
                else:
                    previous = False
            self.spark = (area, path, xx, yy)
        _, path, xx, yy = self.spark
        hue = QColor(color)
        hue.setAlpha(170)
        p.setPen(QPen(hue, 1.25))
        p.drawPath(path)
        x, y = xx[self.frame], yy[self.frame]
        if np.isfinite(y):
            dot(p, x, y, 3.15, color, INK)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        active = self.isChecked()
        col = COLORS[self.k]
        p.fillRect(
            self.rect(), QColor("#162d3b" if active else "#172837" if self.underMouse() else "#101f2e")
        )
        p.setPen(QPen(QColor(col if active or self.hasFocus() else "#304858"), 1.25))
        p.drawRect(QRectF(0.7, 0.7, w - 1.4, h - 1.4))
        p.fillRect(0, 0, 3, h, QColor(col if active else "#253a4a"))
        r = self.result
        if r is None:
            text(p, 15, 7, w - 30, 60, "准备数据…", DIM)
            p.end()
            return
        s = r.metrics[self.k]
        cal = r.cfg.mode == CALIB
        short = w < 286
        line(p, 15, 20, 31, 20, col, 2.5)
        text(p, 39, 6, w - 102 if active else w - 54, 27, r.names[self.k], TEXT, 14, True)
        if active:
            text(
                p,
                w - 75,
                6,
                61,
                27,
                "回放中" if getattr(self, "playing", False) else "已选择",
                col,
                12,
                True,
                Qt.AlignRight,
            )
        digits = 3 if cal else 2
        number = fmt(s["rmse"], digits)
        size = 24 if short else 28
        text(p, 15, 32, w * 0.49, 32, number, col, size, True, mono=True)
        text(
            p,
            15,
            h - 24,
            w * 0.56,
            18,
            "验证 RMSE · u" if cal else "位置 RMSE · %",
            DIM,
            11 if short else 12,
        )
        if w >= 335:
            self.sparkline(p, QRectF(128, 41, w - 286, 25), col)
        if cal:
            rows = [
                ("角度", fmt(s["rotation_deg"], 2) + "°"),
                (
                    "偏移",
                    fmt(s["translation_u"], 2) + " u" if s["translation_u"] is not None else "不可辨",
                ),
            ]
        elif r.cfg.mode == VISION:
            rows = [("像素", fmt(s["pixel_rmse"]) + " px"), ("覆盖", fmt(s["coverage"], 1) + "%")]
        else:
            rows = [("P95", fmt(s["p95"]) + "%"), ("峰值", fmt(s["peak"]) + "%")]
        for i, (key, value) in enumerate(rows):
            y = 34 + 21 * i
            width = min(132, w * 0.47)
            text(p, w - width - 11, y, width * 0.4, 20, key, DIM, 12)
            text(
                p,
                w - width * 0.74 - 12,
                y,
                width * 0.74,
                20,
                value,
                "#ffbc78" if value == "不可辨" else TEXT,
                12 if short else 13,
                True,
                Qt.AlignRight,
            )
        p.end()


def quantities(r):
    if r.cfg.mode == CALIB:
        return ["位置残差", "X 轴残差", "Y 轴残差", "Z 轴残差", "角点重投影误差"]
    choices = ["三维位置误差", "X 轴位置", "Y 轴位置", "Z 轴位置", "X 轴误差", "Y 轴误差", "Z 轴误差"]
    if r.cfg.mode == VISION:
        choices += ["双目像素误差"]
    else:
        choices += ["X 轴速度", "Y 轴速度", "Z 轴速度"]
    return choices


def arrays(r, q):
    if r.cfg.mode == CALIB:
        if q == 4:
            return r.calibration["reprojection"][None, :], None, "px"
        return (r.errors if q == 0 else r.residual[:, :, q - 1]), None, "u"
    if q == 0:
        return r.errors, None, "%"
    if q <= 3:
        return r.positions[:, :, q - 1], r.truth[:, q - 1], "%"
    if q <= 6:
        return r.residual[:, :, q - 4], None, "%"
    if r.cfg.mode == VISION:
        return r.pixel_errors, None, "px"
    v = np.gradient(r.positions[:, :, q - 7], r.t, axis=1)
    return v, np.gradient(r.truth[:, q - 7], r.t), "%/s"


def blocks(mask):
    change = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(change > 0), np.flatnonzero(change < 0)))


class Plot(QWidget):
    jump = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(280, 113)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.r = None
        self.q = self.k = self.i = 0
        self.hover = None
        self.chart = None
        self.setAccessibleName("误差曲线，单击或拖动跳转回放")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def bind(self, r, q, k, index):
        self.r = r
        self.q = q
        self.k = k
        self.i = index
        self.hover = None
        self.traces, self.truth, self.unit = arrays(r, q)
        low = float(np.nanmin(self.traces))
        high = float(np.nanmax(self.traces))
        if self.truth is not None:
            low = min(low, float(np.min(self.truth)))
            high = max(high, float(np.max(self.truth)))
        low = min(low, 0.0)
        high = max(high, 0.0)
        span = max(high - low, 0.001 if self.unit == "u" else 0.01)
        scale = 10 ** math.floor(math.log10(span / 4.0))
        step = (
            next(c for c in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if c * scale >= span / 4 - 1e-12) * scale
        )
        self.lo = math.floor(low / step) * step
        self.hi = max(self.lo + step * 2, math.ceil(high / step) * step)
        self.precision = min(5, max(0, -math.floor(math.log10(step)) + (1 if step % 1 else 0)))
        self.step = step
        self.chart = None
        self.update()

    def seek(self, i):
        self.i = i
        self.update()

    def resizeEvent(self, e):
        self.chart = None
        super().resizeEvent(e)

    def area(self):
        return QRectF(61, 11, max(5, self.width() - 83), max(5, self.height() - 39))

    def coords(self, i, y):
        a = self.area()
        return a.left() + i * a.width() / (len(self.r.t) - 1), a.bottom() - (y - self.lo) * a.height() / (
            self.hi - self.lo
        )

    def point_index(self, x):
        a = self.area()
        return int(np.clip(round((x - a.left()) / a.width() * (len(self.r.t) - 1)), 0, len(self.r.t) - 1))

    def mousePressEvent(self, e):
        if self.r and e.button() == Qt.LeftButton:
            self.jump.emit(self.point_index(e.x()))

    def mouseMoveEvent(self, e):
        if self.r is None:
            return
        self.hover = self.point_index(e.x())
        if e.buttons() & Qt.LeftButton:
            self.jump.emit(self.hover)
        self.update()

    def leaveEvent(self, e):
        self.hover = None
        QToolTip.hideText()
        self.update()

    def background(self):
        from PyQt5.QtGui import QPixmap

        self.chart = QPixmap(self.size())
        self.chart.fill(QColor(INK))
        p = QPainter(self.chart)
        p.setRenderHint(QPainter.Antialiasing)
        a = self.area()
        r = self.r
        last = len(r.t) - 1
        cal = r.cfg.mode == CALIB
        if cal:
            x = self.coords(r.cfg.samples - 0.5, 0)[0]
            p.fillRect(QRectF(x, a.top(), a.right() - x, a.height()), QColor("#193541"))
            text(
                p,
                x + 4,
                a.top() + 1,
                a.right() - x - 8,
                17,
                "留出验证",
                "#83c8ce",
                11,
                True,
                Qt.AlignRight,
            )
        elif r.cfg.mode == VISION:
            for start, end in blocks(~r.detected):
                left = self.coords(max(0, start - 0.5), 0)[0]
                right = self.coords(min(last, end - 0.5), 0)[0]
                p.fillRect(QRectF(left, a.top(), max(1.0, right - left), a.height()), QColor("#453226"))
        for tick in np.arange(self.lo, self.hi + self.step * 0.1, self.step):
            y = self.coords(0, tick)[1]
            line(p, a.left(), y, a.right(), y, GRID if abs(tick) > self.step * 0.01 else "#41566a")
            text(
                p,
                0,
                y - 9,
                a.left() - 10,
                18,
                f"{0.0 if abs(tick) < 1.0e-10 else tick:.{self.precision}f}",
                DIM,
                12,
                align=Qt.AlignRight,
                mono=True,
            )
        tick_count = min(10, max(4, int(a.width() // 115)))
        if cal:
            indices = sorted({int(i) for i in np.rint(np.linspace(0, last, tick_count + 1))})
        else:
            indices = np.linspace(0, last, tick_count + 1)
        for i in indices:
            x = self.coords(i, 0)[0]
            line(p, x, a.top(), x, a.bottom(), GRID)
            lab = str(i + 1) if cal else f"{i / r.cfg.fps:.1f}".rstrip("0").rstrip(".") + "s"
            text(
                p,
                min(x - 31, self.width() - 65),
                a.bottom() + 3,
                62,
                22,
                lab,
                DIM,
                12,
                align=Qt.AlignCenter,
                mono=True,
            )
        p.save()
        p.setClipRect(a.adjusted(-3, -4, 3, 4))

        def draw(vals, shade, bold=False, dashed=False):
            path = QPainterPath()
            last_ok = False
            for j, v in enumerate(vals):
                if not np.isfinite(v):
                    last_ok = False
                    continue
                x, y = self.coords(j, v)
                if last_ok:
                    path.lineTo(x, y)
                else:
                    path.moveTo(x, y)
                last_ok = True
            c = QColor(shade)
            if not bold and not dashed:
                c.setAlpha(195)
            p.setPen(
                QPen(
                    c,
                    2.2 if bold else 1.45,
                    Qt.DashLine if dashed else Qt.SolidLine,
                    Qt.RoundCap,
                    Qt.RoundJoin,
                )
            )
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
            if cal:
                for j, v in enumerate(vals):
                    if np.isfinite(v):
                        x, y = self.coords(j, v)
                        dot(p, x, y, 2.35 if bold else 1.65, shade)

        if self.truth is not None:
            draw(self.truth, TRUTH, dashed=True)
        if len(self.traces) == 1:
            draw(self.traces[0], CYAN, True)
        else:
            for k in [i for i in range(3) if i != self.k] + [self.k]:
                draw(self.traces[k], COLORS[k], k == self.k)
        p.restore()
        p.end()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.r is None:
            p.fillRect(self.rect(), QColor(INK))
            p.end()
            return
        if self.chart is None:
            self.background()
        p.drawPixmap(0, 0, self.chart)
        a = self.area()
        x = self.coords(self.i, 0)[0]
        line(p, x, a.top(), x, a.bottom(), "#c9dce6", 1.15)
        for k, row in enumerate(self.traces):
            if np.isfinite(row[self.i]):
                _, y = self.coords(self.i, row[self.i])
                dot(
                    p, x, y, 4.3 if k == self.k else 3.0, COLORS[k] if len(self.traces) > 1 else CYAN, INK
                )
        if self.hover is not None:
            i = self.hover
            hx = self.coords(i, 0)[0]
            line(p, hx, a.top(), hx, a.bottom(), "#87acbd", 1.0, True)
            q = f"样本 {i + 1}" if self.r.cfg.mode == CALIB else f"{self.r.t[i]:.2f} s"
            rows = [(q + "   ·   " + self.unit, TRUTH)]
            if self.truth is not None:
                rows.append(("参考  " + fmt(self.truth[i]), TRUTH))
            for j, series in enumerate(self.traces):
                label = self.r.names[j] if len(self.traces) > 1 else "重投影"
                rows.append(
                    (label + "   " + fmt(series[i], 3), COLORS[j] if len(self.traces) > 1 else CYAN)
                )
            ww = 183
            hh = 16 * len(rows) + 12
            x = hx + 9 if hx + ww + 9 < self.width() else hx - ww - 9
            p.fillRect(QRectF(x, 6, ww, hh), QColor(6, 19, 30, 243))
            for j, (s, c) in enumerate(rows):
                text(p, x + 9, 11 + 16 * j, ww - 18, 16, s, c, 12)
        p.end()


class Projection(QWidget):
    def __init__(self):
        super().__init__()
        self.r = None
        self.i = self.k = 0
        self.plane = (0, 1)
        self.setMinimumSize(210, 135)

    def bind(self, r, k, i):
        self.r = r
        self.k = k
        self.i = i
        self.update()

    def seek(self, i):
        self.i = i
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(INK))
        if self.r is None:
            p.end()
            return
        r = self.r
        k = self.k
        i = self.i
        u, v = self.plane
        th = 86 if h > 235 else 66
        avail = h - th
        scale = min((w - 40) / 2.0, (avail - 12) / 2.0) / max(
            r.cfg.amplitude * 1.07, np.max(abs(r.positions[:, :, self.plane])) * 1.04, 10.0
        )
        ox = w / 2
        oy = avail / 2
        for dx in range(-100, 101, 20):
            x = ox + dx * scale
            y = oy - dx * scale
            if 9 <= x < w - 9:
                line(p, x, 5, x, avail - 5, GRID if dx else "#4b6275")
            if 4 <= y < avail - 5:
                line(p, 9, y, w - 9, y, GRID if dx else "#4b6275")
        for data, c, thickness, dash in [
            (r.truth, TRUTH, 1.4, True),
            (r.positions[k], COLORS[k], 2.0, False),
        ]:
            path = QPainterPath()
            for j, pt in enumerate(data):
                x = ox + pt[u] * scale
                y = oy - pt[v] * scale
                if j:
                    path.lineTo(x, y)
                else:
                    path.moveTo(x, y)
            p.setPen(QPen(QColor(c), thickness, Qt.DashLine if dash else Qt.SolidLine))
            p.drawPath(path)
            pt = data[i]
            dot(p, ox + pt[u] * scale, oy - pt[v] * scale, 4.4, c, INK)
        text(p, w - 31, oy - 21, 25, 19, "XYZ"[u], DIM, 12)
        text(p, ox + 5, 2, 35, 18, "XYZ"[v], DIM, 12)
        line(p, 11, avail, w - 11, avail, GRID)
        cell = (w - 48) / 3
        step = th / 4
        for j, label in enumerate(("参考 %", "实际 %", "差值 %")):
            text(p, 42 + j * cell, avail, cell - 3, step, label, DIM, 11, align=Qt.AlignRight)
        for axis, ch in enumerate("XYZ"):
            y = avail + (axis + 1) * step
            text(p, 14, y, 35, step, ch, XYZ[axis], 13, True)
            vals = [r.truth[i, axis], r.positions[k, i, axis], r.residual[k, i, axis]]
            for j, val in enumerate(vals):
                text(
                    p,
                    42 + j * cell,
                    y,
                    cell - 3,
                    step,
                    fmt(val),
                    COLORS[k] if j == 1 else TEXT,
                    13,
                    align=Qt.AlignRight,
                    mono=True,
                )
        p.end()
