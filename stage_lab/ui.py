"""滑台算法实验室。独立持有三个实验的参数、结果、曲线与播放时钟。"""

import threading
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
from PyQt5.QtCore import QPoint, QRect, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QIcon, QKeySequence, QPainter
from PyQt5.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QShortcut,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .brand import Wordmark, icon, mark
from .controls import STYLE, Choices, Controls, button, label, panel, scrolling
from .engine import (
    CALIB,
    COLORS,
    GEOMETRY,
    MOTION,
    MOUNTS,
    PATHS,
    TITLES,
    VISION,
    Aborted,
    repeat,
    run,
)
from .examples import CASES, base_folder, example, example_path
from .feed import Feeds
from .plot import Metric, Plot, Projection, fmt, quantities
from .scene import Stage


@dataclass
class Work:
    cfg: object
    controls: object
    result: object = None
    index: int = 0
    which: int = 2
    quantity: int = 0
    speed: float = 1.0
    batch: object = None
    focus: bool = False
    rays: bool = True
    traces: bool = True
    overlay: bool = True
    board_zoom: bool = True
    view: object = None


class Worker(QThread):
    progress = pyqtSignal(int, int)

    def __init__(self, fn, parent):
        super().__init__(parent)
        self.fn = fn
        self.stop = threading.Event()
        self.output = None
        self.error = None

    def run(self):
        try:
            self.output = self.fn(self.progress.emit, self.stop)
        except Aborted:
            pass
        except Exception as error:
            import traceback

            traceback.print_exc()
            self.error = str(error) or type(error).__name__


class Lab(QMainWindow):
    def __init__(self, mode=MOTION, auto=True):
        super().__init__()
        self._layout_ready = False
        self.setWindowTitle("Stage Lab    /    三维滑台算法实验室")
        self.setStyleSheet(STYLE)
        self.setWindowIcon(QIcon(mark()))
        self.resize(1470, 914)
        self.setMinimumSize(960, 620)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setAcceptDrops(True)
        self.mode = mode
        self.states = {}
        self.worker = None
        self.on_ready = None
        self.closing = False
        self.last_folder = None
        self.tick = QTimer(self)
        self.tick.setTimerType(Qt.PreciseTimer)
        self.tick.setInterval(30)
        self.tick.timeout.connect(self.animate)
        self.body = QWidget()
        self.body.setObjectName("shell")
        self.setCentralWidget(self.body)
        outer = QVBoxLayout(self.body)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        top, row = panel("top", False, (17, 0, 15, 0), 8)
        top.setFixedHeight(62)
        outer.addWidget(top)
        row.addWidget(Wordmark())
        self.tag = label("●   离线仿真", "tag")
        self.tag.setFixedHeight(25)
        row.addWidget(self.tag)
        row.addSpacing(6)
        self.nav = {}
        self.group = QButtonGroup(self)
        for i, (key, title) in enumerate(TITLES.items()):
            nav = button(f"0{i + 1}   " + title, lambda _, m=key: self.switch(m), "mode", True)
            nav.setFixedHeight(61)
            nav.setAccessibleName(title)
            self.nav[key] = nav
            self.group.addButton(nav)
            row.addWidget(nav)
        row.addStretch()
        self.examples_button = button(
            "示例", self.examples_menu, "small", tip="打开内置的三类扫描与回放示例"
        )
        self.open_button = button(
            "打开实验", self.open_file, "small", tip="打开包含完整序列的 .simlab 文件  Ctrl+O"
        )
        self.save_button = button(
            "保存实验", self.export, "small", tip="保存可回放实验、CSV、PNG 和图文报告  Ctrl+S"
        )
        self.help_button = button("帮助", self.help, "small", tip="实验说明与快捷键  F1")
        self.file_actions = (self.examples_button, self.open_button, self.save_button, self.help_button)
        self.file_icons = [icon(k) for k in ("examples", "open", "save", "help")]
        for b in self.file_actions:
            b.setIconSize(QSize(15, 15))
            b.setMinimumHeight(32)
            row.addWidget(b)
        interior = QHBoxLayout()
        interior.setContentsMargins(12, 11, 12, 11)
        interior.setSpacing(10)
        outer.addLayout(interior, 1)
        self.left, col = panel("controls", True, (1, 1, 1, 1), 0)
        self.left.setFixedWidth(270)
        interior.addWidget(self.left)
        head, hr = panel("stagebar", False, (12, 7, 10, 7), 8)
        col.addWidget(head)
        hr.addWidget(label("实验参数", "controlHead"))
        hr.addStretch()
        self.reset_button = button("恢复默认", self.reset, "tiny")
        hr.addWidget(self.reset_button)
        self.forms = QStackedWidget()
        col.addWidget(self.forms, 1)
        for key in TITLES:
            fields = Controls(key)
            fields.changed.connect(self.dirty)
            w = Work(fields.config(), fields)
            self.states[key] = w
            self.forms.addWidget(scrolling(fields))
        bottom, bottom_box = panel("actionArea", True, (11, 6, 11, 11), 7)
        col.addWidget(bottom)
        self.status = label("准备运行", "hint")
        self.status.setMinimumWidth(0)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        bottom_box.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        bottom_box.addWidget(self.progress)
        self.go = button("运行对比    Ctrl+R", self.execute, "primary")
        self.go.setAccessibleName("运行对比")
        bottom_box.addWidget(self.go)
        tools = QHBoxLayout()
        self.batch = button("重复实验", self.repeat_menu, "tiny", tip="在相同参数下连续更换随机种子")
        self.scan_button = button(
            "参数扫描", self.sweep_dialog, "tiny", tip="逐档改变一个参数，比较三种算法，再带入任一档回放"
        )
        self.details = button("结果详情", self.show_details, "tiny")
        for btn in (self.batch, self.scan_button, self.details):
            btn.setMinimumHeight(30)
            tools.addWidget(btn, 1)
        bottom_box.addLayout(tools)
        workspace = QVBoxLayout()
        workspace.setSpacing(9)
        interior.addLayout(workspace, 1)
        metrics = QHBoxLayout()
        metrics.setSpacing(8)
        workspace.addLayout(metrics)
        self.cards = []
        self.comparison = QButtonGroup(self)
        for k in range(3):
            b = Metric(k)
            self.cards.append(b)
            self.comparison.addButton(b)
            b.clicked.connect(lambda _, idx=k: self.select(idx))
            metrics.addWidget(b, 1)
        self.main_split = QSplitter(Qt.Vertical)
        self.main_split.setHandleWidth(7)
        self.main_split.setChildrenCollapsible(False)
        workspace.addWidget(self.main_split, 1)
        self.split = QSplitter(Qt.Horizontal)
        self.split.setHandleWidth(7)
        self.split.setChildrenCollapsible(False)
        self.main_split.addWidget(self.split)
        stage_panel, stage_col = panel()
        self.split.addWidget(stage_panel)
        bar, line = panel("stagebar", False, (11, 5, 8, 5), 5)
        stage_col.addWidget(bar)
        line.addWidget(label("三维回放", "subhead"))
        line.addStretch()
        self.scene = Stage(stage_panel)
        self.track = button("轨迹", self.paths, "tiny", True)
        self.track.setChecked(True)
        self.rays = button("视线", self.beams, "tiny", True)
        self.closeup = button("轨迹特写", self.toggle_view, "tiny", True)
        self.angle = button("视角", self.orbit_menu, "tiny")
        for btn in [self.track, self.rays, self.closeup, self.angle]:
            line.addWidget(btn)
        stage_col.addWidget(self.scene, 1)
        self.frame_status = label("载物台固定    /    上方组件移动", "summary")
        self.frame_status.setFixedHeight(31)
        self.frame_status.setContentsMargins(10, 0, 8, 0)
        self.frame_status.setMinimumWidth(0)
        self.frame_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        stage_col.addWidget(self.frame_status)
        side, sc = panel()
        side.setMinimumWidth(240)
        self.split.addWidget(side)
        shape, sl = panel("axisbar", False, (10, 5, 8, 5), 6)
        self.side_title = label("轨迹投影", "subhead")
        sl.addWidget(self.side_title)
        sl.addStretch()
        self.plane = Choices()
        self.plane.setObjectName("tiny")
        self.plane.addItems(["XY 平面", "XZ 平面", "YZ 平面"])
        self.plane.currentIndexChanged.connect(self.change_plane)
        self.overlay = button("标记", self.marks, "tiny", True)
        self.enlarge = button(
            "放大", self.board_zoom, "tiny", True, tip="仅放大棋盘显示，不改变角点测量或求解结果"
        )
        self.enlarge.hide()
        self.overlay.setToolTip("开关投影真值和观测标记")
        sl.addWidget(self.plane)
        sl.addWidget(self.enlarge)
        sl.addWidget(self.overlay)
        sc.addWidget(shape)
        self.panels = QStackedWidget()
        self.projection = Projection()
        self.feeds = Feeds()
        self.panels.addWidget(self.projection)
        self.panels.addWidget(self.feeds)
        sc.addWidget(self.panels, 1)
        self.side_reading = label("", "summary")
        self.side_reading.setContentsMargins(9, 0, 4, 0)
        self.side_reading.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.side_reading.setFixedHeight(31)
        sc.addWidget(self.side_reading)
        self.split.setSizes([690, 375])
        self.split.setStretchFactor(0, 2)
        self.split.setStretchFactor(1, 1)
        graph, gl = panel()
        self.main_split.addWidget(graph)
        gb, gr = panel("stagebar", False, (10, 5, 10, 5), 10)
        gl.addWidget(gb)
        self.quantity = Choices()
        self.quantity.setMinimumWidth(148)
        self.quantity.setAccessibleName("曲线类型")
        self.quantity.currentIndexChanged.connect(self.chart_change)
        gr.addWidget(self.quantity)
        self.unit = label("", "hint")
        gr.addWidget(self.unit)
        self.legend = label("", "legend")
        self.legend.setTextFormat(Qt.RichText)
        self.legend.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        gr.addWidget(self.legend, 1)
        self.time_hint = label("", "reading")
        gr.addWidget(self.time_hint)
        self.peak = button(
            "定位峰值",
            self.jump_peak,
            "tiny",
            tip="跳至当前算法在这条曲线上绝对值最大的有效样本。标定只看验证集。",
        )
        self.peak.setIcon(icon("peak"))
        self.peak.setIconSize(QSize(15, 15))
        gr.addWidget(self.peak)
        self.plot = Plot()
        self.plot.jump.connect(self.scrub)
        gl.addWidget(self.plot, 1)
        self.main_split.setSizes([432, 222])
        self.main_split.setStretchFactor(0, 3)
        self.main_split.setStretchFactor(1, 2)
        footer, fr = panel("playbar", False, (9, 7, 10, 7), 7)
        workspace.addWidget(footer)
        self.play = button("播放", self.toggle_play, "runKey", tip="播放 / 暂停  空格")
        self.play_icon = icon("play", "#092231")
        self.pause_icon = icon("pause", "#092231")
        self.play.setIcon(self.play_icon)
        self.play.setIconSize(QSize(15, 15))
        self.play.setMinimumWidth(78)
        self.home = button("起点", lambda: self.scrub(0), "small", tip="跳到起点  Home")
        self.prev = button("‹", lambda: self.step(-1), "small", tip="上一个采样点  ←")
        self.next = button("›", lambda: self.step(1), "small", tip="下一个采样点  →")
        self.prev.setAccessibleName("上一帧")
        self.next.setAccessibleName("下一帧")
        for b in (self.prev, self.next):
            b.setFixedWidth(32)
            b.setStyleSheet("font:bold 20px Arial;padding:2px")
        for w in (self.home, self.prev, self.play, self.next):
            fr.addWidget(w)
        self.position = label("", "reading")
        self.position.setMinimumWidth(104)
        fr.addWidget(self.position)
        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.setAccessibleName("实验回放进度")
        self.timeline.sliderPressed.connect(self.pause)
        self.timeline.valueChanged.connect(self.seek)
        fr.addWidget(self.timeline, 1)
        self.loop = button("循环", None, "small", True)
        fr.addWidget(self.loop)
        self.speed = Choices()
        for factor in [0.25, 0.5, 1.0, 1.5, 2.0, 4.0]:
            self.speed.addItem(f"{factor:g} ×", factor)
        self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(self.change_speed)
        self.speed.setFixedWidth(83)
        fr.addWidget(self.speed)
        self.shortcuts = []
        for key, fn in (
            ("Space", self.toggle_play),
            ("Left", lambda: self.step(-1)),
            ("Right", lambda: self.step(1)),
            ("Home", lambda: self.scrub(0)),
            ("End", lambda: self.scrub(self.timeline.maximum())),
            ("Ctrl+R", self.execute),
            ("Ctrl+O", self.open_file),
            ("Ctrl+S", self.export),
            ("F1", self.help),
            ("F11", self.fullscreen),
            ("Ctrl+1", lambda: self.switch(MOTION)),
            ("Ctrl+2", lambda: self.switch(VISION)),
            ("Ctrl+3", lambda: self.switch(CALIB)),
        ):
            self.shortcuts.append(QShortcut(QKeySequence(key), self, activated=fn))
        self.nav[self.mode].setChecked(True)
        self.forms.setCurrentIndex(list(TITLES).index(self.mode))
        self.available(False)
        self._layout_ready = True
        self.fit_layout(self.size())
        if auto:
            QTimer.singleShot(0, self.initial_run)

    def initial_run(self):
        if not self.closing and self.worker is None and self.result is None:
            self.execute()

    @property
    def state(self):
        return self.states[self.mode]

    @property
    def result(self):
        return self.state.result

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # VTK can create the native window and deliver a resize before the toolbar exists.
        if self._layout_ready:
            self.fit_layout(event.size())

    def fit_layout(self, size):
        compact = size.width() < 1100
        for b, glyph in zip(self.file_actions, self.file_icons):
            b.setIcon(glyph if size.width() >= 1170 else QIcon())
        self.tag.setVisible(not compact)
        self.peak.setIcon(QIcon() if compact else icon("peak"))
        self.left.setFixedWidth(250 if compact else 272)
        for card in self.cards:
            card.setFixedHeight(79 if size.height() < 675 else 86)

    def fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    def switch(self, key):
        if self.worker or self.closing:
            return
        self.pause()
        if self.result is not None:
            self.state.view = (self.scene.azimuth, self.scene.elevation, self.scene.zoom)
        self.mode = key
        self.nav[key].setChecked(True)
        self.forms.setCurrentIndex(list(TITLES).index(key))
        if self.result is None:
            self.clear_view()
            self.execute()
        else:
            self.bind()

    def clear_view(self):
        for card in self.cards:
            card.bind(None)
        self.scene.result = None
        self.scene.update_scene_visibility()
        self.scene.render()
        self.feeds.r = None
        self.feeds.images = []
        self.feeds.update()
        self.projection.r = None
        self.projection.update()
        self.plot.r = None
        self.plot.update()
        self.frame_status.setText("准备实验数据")
        self.side_reading.clear()
        self.time_hint.clear()
        self.position.clear()
        self.legend.clear()
        self.unit.clear()
        self.quantity.blockSignals(True)
        self.quantity.clear()
        self.quantity.blockSignals(False)
        self.timeline.blockSignals(True)
        self.timeline.setRange(0, 0)
        self.timeline.blockSignals(False)
        self.available(False)

    def reset(self):
        if self.worker:
            return
        self.pause()
        self.state.controls.reset()

    def jump_peak(self):
        if self.worker or self.result is None:
            return
        y = self.plot.traces[self.state.which if len(self.plot.traces) > 1 else 0]
        valid = np.isfinite(y)
        if self.mode == CALIB:
            valid[: self.result.cfg.samples] = False
        if valid.any():
            self.scrub(int(np.argmax(np.where(valid, np.abs(y), -np.inf))))

    def notify(self, text, warn=False):
        self.status.setText(text)
        self.status.setToolTip(text)
        self.status.setStyleSheet(
            "color:" + ("#ffc07d" if warn else "#9cb9cb") + ";font:12px 'Microsoft YaHei UI';"
        )

    def dirty(self):
        if self.worker:
            return
        self.pause()
        if self.result is None:
            self.notify("点击运行对比生成新实验。")
            return
        stale = self.state.controls.config() != self.result.cfg
        if stale:
            self.notify("参数已改，当前仍显示上次结果。", True)
        else:
            r = self.result
            if self.mode == CALIB:
                self.notify(f"求解 {r.cfg.samples} 组    /    验证 {len(r.t) - r.cfg.samples} 组")
            elif self.mode == VISION:
                self.notify(f"配对 {int(r.detected.sum())}/{len(r.t)} 帧    ·    {r.cfg.fps} Hz")
            else:
                self.notify(f"{len(r.t)} 个采样点    ·    {r.cfg.fps} Hz    ·    种子 {r.cfg.seed}")
        self.save_button.setEnabled(not stale)
        self.batch.setEnabled(not stale)
        self.scan_button.setEnabled(not stale)

    def available(self, ok):
        for b in [
            self.play,
            self.home,
            self.prev,
            self.next,
            self.speed,
            self.loop,
            self.timeline,
            self.save_button,
            self.batch,
            self.details,
            self.track,
            self.closeup,
            self.rays,
            self.angle,
            self.plane,
            self.quantity,
            self.overlay,
            self.enlarge,
            self.peak,
            self.scan_button,
            *self.cards,
        ]:
            b.setEnabled(ok)
        self.plot.setEnabled(ok)

    def execute(self):
        if self.closing:
            return
        if self.worker:
            self.cancel()
            return
        cfg = self.state.controls.config()
        self.submit("计算中", lambda p, s: run(cfg, p, s), self.accept_result)

    def submit(self, title, fn, ready):
        if self.closing or self.worker:
            return
        self.pause()
        self.available(False)
        for b in [
            self.forms,
            self.open_button,
            self.examples_button,
            self.reset_button,
            *self.nav.values(),
        ]:
            b.setEnabled(False)
        self.progress.setValue(0)
        self.progress.show()
        self.notify(title + "…")
        self.go.setText("取消" + title.rstrip("中"))
        self.worker = Worker(fn, self)
        self.worker.progress.connect(self.on_progress)
        self.on_ready = ready
        self.worker.finished.connect(self.finish)
        self.worker.start()

    def cancel(self):
        if self.worker:
            self.worker.stop.set()
            self.go.setEnabled(False)
            self.notify("等待当前步骤结束…")

    def on_progress(self, i, total):
        self.progress.setRange(0, total)
        self.progress.setValue(i)

    def finish(self):
        job = self.worker
        self.worker = None
        job.deleteLater()
        if self.closing:
            QTimer.singleShot(0, self.close)
            return
        for b in [
            self.forms,
            self.open_button,
            self.examples_button,
            self.reset_button,
            self.go,
            *self.nav.values(),
        ]:
            b.setEnabled(True)
        self.go.setText("运行对比    Ctrl+R")
        self.progress.hide()
        fn = self.on_ready
        self.on_ready = None
        self.available(self.result is not None)
        if job.error:
            self.dirty()
            self.notify(
                "本次未完成，已保留上次结果。" if self.result else "本次未完成，请调整参数后再试。", True
            )
            QMessageBox.warning(self, "实验未完成", job.error)
        elif job.output is None:
            self.dirty()
            self.notify("本次任务已取消。", True)
        else:
            try:
                fn(job.output)
            except Exception as exc:
                import traceback

                traceback.print_exc()
                QMessageBox.warning(self, "未能显示结果", str(exc))
        job.output = None
        if self.result is not None:
            self.rays.setEnabled(not self.state.focus)
        self.go.setFocus()

    def accept_result(self, r):
        w = self.state
        w.result = r
        w.cfg = r.cfg
        w.index = r.default_index()
        w.batch = None
        if w.quantity >= len(quantities(r)):
            w.quantity = 0
        self.bind()

    def bind(self):
        self.pause()
        w = self.state
        r = w.result
        self.available(True)
        for k, card in enumerate(self.cards):
            card.bind(r)
            card.seek(w.index)
            card.setChecked(k == w.which)
        self.track.setText("采样点" if self.mode == CALIB else "轨迹")
        self.track.setChecked(w.traces)
        self.closeup.setChecked(w.focus)
        self.closeup.setText("滑台全景" if w.focus else "轨迹特写" if self.mode != CALIB else "采样特写")
        self.rays.setVisible(self.mode != MOTION)
        self.rays.setChecked(w.rays)
        self.rays.setEnabled(not w.focus)
        self.plane.setVisible(self.mode == MOTION)
        self.overlay.setVisible(self.mode != MOTION)
        self.overlay.setChecked(w.overlay)
        self.enlarge.setVisible(self.mode == CALIB)
        self.enlarge.setChecked(w.board_zoom)
        self.feeds.zoom_board = w.board_zoom
        self.scan_button.setText("扫描结果" if r.sweep else "参数扫描")
        self.side_title.setText({MOTION: "轨迹投影", VISION: "双目观测", CALIB: "标板观测"}[self.mode])
        self.panels.setCurrentIndex(0 if self.mode == MOTION else 1)
        self.quantity.blockSignals(True)
        self.quantity.clear()
        self.quantity.addItems(quantities(r))
        self.quantity.setCurrentIndex(w.quantity)
        self.quantity.blockSignals(False)
        self.timeline.blockSignals(True)
        self.timeline.setRange(0, len(r.t) - 1)
        self.timeline.setValue(w.index)
        self.timeline.blockSignals(False)
        self.speed.blockSignals(True)
        self.speed.setCurrentIndex(self.speed.findData(w.speed))
        self.speed.blockSignals(False)
        self.scene.set_result(r, w.which, w.index)
        self.scene.display(not w.focus, w.traces, w.rays)
        if w.view is not None:
            self.scene.azimuth, self.scene.elevation, self.scene.zoom = w.view
            self.scene.adjust()
        self.feeds.overlay = w.overlay
        self.panels.currentWidget().bind(r, w.which, w.index)
        self.chart_change(w.quantity)
        self.update_labels()
        self.dirty()

    def select(self, k):
        if self.worker or not self.result:
            return
        self.state.which = k
        self.cards[k].setChecked(True)
        self.scene.select(k)
        self.panels.currentWidget().bind(self.result, k, self.state.index)
        self.chart_change(self.state.quantity)
        self.update_labels()

    def chart_change(self, which):
        if not self.result or which < 0:
            return
        w = self.state
        w.quantity = which
        self.plot.bind(w.result, which, w.which, w.index)
        self.unit.setText(self.plot.unit)
        if len(self.plot.traces) == 1:
            items = [("PnP 重投影", "#67d5e3")]
        else:
            items = list(zip(w.result.names, COLORS))
        if self.plot.truth is not None:
            items.insert(0, ("参考", "#d5e5ef"))
        if self.mode == VISION:
            items.append(("缺测区", "#e7a665"))
        self.legend.setText(
            "&nbsp;&nbsp;&nbsp;".join(f'<span style="color:{c}">━&nbsp; {n}</span>' for n, c in items)
        )
        self.update_labels()

    def change_plane(self, k):
        self.projection.plane = ((0, 1), (0, 2), (1, 2))[k]
        self.projection.update()

    def marks(self, on):
        self.state.overlay = on
        self.feeds.overlay = on
        self.feeds.update()
        self.update_labels()

    def board_zoom(self, on):
        self.state.board_zoom = on
        self.feeds.zoom_board = on
        self.feeds.update()

    def paths(self, on):
        self.state.traces = on
        self.scene.display(paths=on)

    def beams(self, on):
        self.state.rays = on
        self.scene.display(rays=on)

    def toggle_view(self, on):
        self.state.focus = on
        self.closeup.setText("滑台全景" if on else "轨迹特写" if self.mode != CALIB else "采样特写")
        self.scene.display(not on)
        self.rays.setEnabled(not on)

    def orbit_menu(self):
        menu = QMenu(self)
        for s, a, e in [
            ("立体视角", -24, 20),
            ("正视", 0, 1),
            ("左侧", -87, 8),
            ("俯视", 0, 88),
            ("斜上方", 35, 38),
        ]:
            menu.addAction(s, lambda _, az=a, el=e: self.scene.angle(az, el))
        menu.exec_(self.angle.mapToGlobal(QPoint(0, self.angle.height())))
        menu.deleteLater()

    def update_labels(self):
        r = self.result
        if not r:
            return
        w = self.state
        i = w.index
        k = w.which
        val = r.errors[k, i]
        cal = self.mode == CALIB
        clock = f"{i + 1:02d} / {len(r.t)} 组" if cal else f"{r.t[i]:05.2f} / {r.t[-1]:g} s"
        self.position.setText(clock)
        reading = self.plot.traces[k if len(self.plot.traces) > 1 else 0, i]
        self.time_hint.setText(fmt(reading, 3) + " " + self.plot.unit)
        if cal:
            self.frame_status.setText(
                f"{MOUNTS[r.cfg.mount]}    /    {GEOMETRY[r.cfg.geometry]}    ·    {r.names[k]}"
            )
            self.side_reading.setText(
                "橙点为输入角点    ·    十字为真值" if w.overlay else "已隐藏角点标记"
            )
        else:
            desc = r.names[k] + "    ·    " + PATHS[r.cfg.path]
            self.frame_status.setText(
                desc + "    /    当前误差 " + (fmt(val) + " %" if np.isfinite(val) else "无估计")
            )
            if self.mode == MOTION:
                self.side_reading.setText("虚线为参考轨迹    ·    实线为实际轨迹")
            else:
                state = "短时预测" if r.predicted[k, i] else "已配对" if r.valid[k, i] else "无估计"
                self.side_reading.setText(f"{state}    ·    像素误差  {fmt(r.pixel_errors[k, i])} px")
        for lab in (self.frame_status, self.side_reading):
            lab.setToolTip(lab.text())

    def seek(self, index):
        if not self.result or self.worker:
            return
        w = self.state
        index = max(0, min(int(index), len(w.result.t) - 1))
        w.index = index
        self.timeline.blockSignals(True)
        self.timeline.setValue(index)
        self.timeline.blockSignals(False)
        self.scene.seek(index)
        for card in self.cards:
            card.seek(index)
        self.plot.seek(index)
        self.panels.currentWidget().seek(index)
        self.update_labels()

    def scrub(self, i):
        if self.worker:
            return
        self.pause()
        self.seek(i)

    def step(self, n):
        self.scrub(self.state.index + n)

    def change_speed(self, *_):
        self.state.speed = self.speed.currentData()
        if self.tick.isActive():
            self.start_clock()

    def start_clock(self):
        self.start_time = monotonic()
        self.start_index = self.state.index

    def toggle_play(self):
        if self.worker or self.result is None:
            return
        if self.tick.isActive():
            self.pause()
            return
        if self.state.index == len(self.result.t) - 1:
            self.seek(0)
        self.start_clock()
        self.tick.start()
        self.play.setText("暂停")
        self.play.setIcon(self.pause_icon)
        for card in self.cards:
            card.playing = True
            card.update()

    def pause(self):
        self.tick.stop()
        self.play.setText("播放")
        self.play.setIcon(self.play_icon)
        for card in self.cards:
            card.playing = False
            card.update()

    def animate(self):
        if self.closing or not self.result or self.worker:
            self.pause()
            return
        i = self.start_index + int(
            (monotonic() - self.start_time) * self.state.speed * self.result.cfg.fps
        )
        n = len(self.result.t)
        if i >= n:
            if self.loop.isChecked():
                self.seek(i % n)
                self.start_clock()
            else:
                self.seek(n - 1)
                self.pause()
        elif i != self.state.index:
            self.seek(i)

    def sweep_dialog(self):
        if self.worker or not self.result or self.state.controls.config() != self.result.cfg:
            return
        self.pause()
        from .sweep_ui import scan_results, setup_scan

        (scan_results if self.result.sweep else setup_scan)(self)

    def start_scan(self, key, count):
        from .sweep import scan

        r = self.result
        if self.worker or not r or self.state.controls.config() != r.cfg:
            return
        self.submit("参数扫描", lambda p, s: scan(r, key, count, p, s), self.scan_done)

    def scan_done(self, data):
        self.result.sweep = data
        self.scan_button.setText("扫描结果")
        self.notify(f"已完成 {len(data['axis'])} 档扫描，可随实验保存。")
        self.sweep_dialog()

    def replay_scan(self, cfg):
        if self.worker or not self.result or not self.result.sweep:
            return
        data = self.result.sweep
        if cfg == self.result.cfg:
            self.scrub(0)
            self.toggle_play()
            return

        def ready(result):
            from .sweep import check_scan

            check_scan(data, result)
            result.sweep = data
            self.state.controls.set_config(result.cfg)
            self.accept_result(result)
            self.scrub(0)
            self.toggle_play()

        self.submit("生成回放", lambda p, s: run(cfg, p, s), ready)

    def repeat_menu(self):
        if self.worker or not self.result:
            return
        self.pause()
        menu = QMenu(self)
        for n in (3, 5, 10, 20):
            menu.addAction(f"连续 {n} 组种子", lambda _, count=n: self.start_repeat(count))
        if self.state.batch:
            menu.addAction("查看上次汇总", self.show_details)
        menu.exec_(self.batch.mapToGlobal(QPoint(0, 0)))
        menu.deleteLater()

    def start_repeat(self, n):
        cfg = self.result.cfg
        if self.worker or cfg != self.state.controls.config():
            return
        self.submit("重复实验", lambda p, s: repeat(cfg, n, p, s), self.batch_done)

    def batch_done(self, stats):
        self.state.batch = stats
        self.notify(f"已完成 {len(stats)} 组。结果可随实验保存。")
        self.show_details()

    def show_details(self):
        if self.worker or not self.result:
            return
        self.pause()
        from .info import details

        details(self, self.state)

    def help(self):
        self.pause()
        from .info import help_dialog

        help_dialog(self, self.mode)

    def capture(self):
        self.pause()
        img = self.body.grab().toImage()
        view = self.scene.image()
        painter = QPainter(img)
        painter.drawImage(QRect(self.scene.mapTo(self.body, QPoint()), self.scene.size()), view)
        painter.end()
        return img

    def export(self):
        if self.worker or not self.result:
            return
        self.pause()
        if self.state.controls.config() != self.result.cfg:
            self.notify("请先运行修改后的参数。", True)
            return
        from .store import save_run

        folder = QFileDialog.getExistingDirectory(
            self,
            "选择实验结果的保存位置。将自动新建子目录。",
            str(self.last_folder or self.default_folder()),
        )
        if not folder:
            return
        self.last_folder = Path(folder)
        r = self.result
        info = self.display_state()
        shot = self.capture()
        stats = self.state.batch
        self.submit(
            "保存中", lambda p, s: save_run(self.last_folder, r, info, shot, stats, p, s), self.saved
        )

    def default_folder(self):
        path = base_folder()
        return path / "实验记录" if (path / "实验记录").is_dir() else path

    def open_example(self, mode):
        title = "读取示例" if example_path(mode).is_file() else "生成示例"
        self.submit(title, lambda p, s: example(mode, p, s), self.restore)

    def examples_menu(self):
        if self.worker:
            return
        self.pause()
        menu = QMenu(self)
        for key, (_, _, title) in CASES.items():
            menu.addAction(title, lambda _, mode=key: self.open_example(mode))
        menu.exec_(self.examples_button.mapToGlobal(QPoint(0, self.examples_button.height())))
        menu.deleteLater()

    def saved(self, dest):
        from PyQt5.QtCore import QUrl
        from PyQt5.QtGui import QDesktopServices

        self.dirty()
        self.notify("实验与报告已保存。")
        dialog = QMessageBox(self)
        dialog.setWindowTitle("保存完成")
        dialog.setText("实验、逐帧数据和图文报告已保存。")
        dialog.setInformativeText(str(dest))
        folder = dialog.addButton("打开目录", QMessageBox.ActionRole)
        report = dialog.addButton("查看报告", QMessageBox.ActionRole)
        dialog.addButton("关闭", QMessageBox.RejectRole)
        dialog.exec_()
        hit = dialog.clickedButton()
        if hit is folder or hit is report:
            QDesktopServices.openUrl(
                QUrl.fromLocalFile(str(dest if hit is folder else dest / "实验报告.html"))
            )

    def display_state(self):
        w = self.state
        return dict(
            index=w.index,
            which=w.which,
            quantity=w.quantity,
            speed=w.speed,
            focus=w.focus,
            rays=w.rays,
            traces=w.traces,
            overlay=w.overlay,
            plane=self.plane.currentIndex(),
            board_zoom=w.board_zoom,
            view=[self.scene.azimuth, self.scene.elevation, self.scene.zoom],
        )

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if (
            not self.worker
            and len(urls) == 1
            and urls[0].isLocalFile()
            and urls[0].toLocalFile().lower().endswith(".simlab")
        ):
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if (
            not self.worker
            and len(urls) == 1
            and urls[0].isLocalFile()
            and urls[0].toLocalFile().lower().endswith(".simlab")
        ):
            event.acceptProposedAction()
            self.load(Path(urls[0].toLocalFile()))

    def open_file(self):
        if self.worker:
            return
        self.pause()
        file, _ = QFileDialog.getOpenFileName(
            self, "打开实验记录", str(self.last_folder or self.default_folder()), "实验记录 (*.simlab)"
        )
        if file:
            self.load(Path(file))

    def load(self, file):
        from .store import open_run

        if self.worker:
            return
        if Path(file) not in [example_path(mode) for mode in TITLES]:
            self.last_folder = Path(file).parent
        self.submit("读取中", lambda p, s: open_run(file, p, s), self.restore)

    def restore(self, value):
        r, options, batch = value
        self.mode = r.cfg.mode
        self.nav[self.mode].setChecked(True)
        self.forms.setCurrentIndex(list(TITLES).index(self.mode))
        w = self.state
        w.controls.set_config(r.cfg)
        w.cfg = r.cfg
        w.result = r
        w.batch = batch
        for k in ("index", "which", "quantity", "speed", "focus", "rays", "traces", "overlay", "view"):
            setattr(w, k, options[k])
        w.board_zoom = options.get("board_zoom", True)
        self.plane.setCurrentIndex(options["plane"])
        self.bind()
        self.notify("回放已恢复，可查看扫描结果。" if r.sweep else "已恢复实验记录与回放位置。")

    def closeEvent(self, event):
        self.pause()
        if self.worker is not None:
            self.closing = True
            self.cancel()
            event.ignore()
            return
        self.closing = True
        self.scene.Finalize()
        event.accept()
