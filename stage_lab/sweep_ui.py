"""单因素扫描的设置、交互曲线与逐档复盘。"""

from dataclasses import replace

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter
from PyQt5.QtWidgets import QHBoxLayout, QHeaderView, QWidget

from .controls import FIELDS, Choices, button, label
from .engine import COLORS, TITLES
from .info import dialog_frame, table
from .plot import CYAN, DIM, GRID, INK, dot, line, text
from .sweep import keys, levels, metrics, series, summary_rows


def axis_label(key):
    name, _, unit = FIELDS[key]
    return name + (" (" + unit.strip() + ")" if unit else "")


class ScanPlot(QWidget):
    chosen = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(148)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName("扫描误差曲线，单击档位查看数据")
        self.active = 0
        self.axis = []

    def bind(self, result, metric):
        self.names = result.names
        self.axis = result.sweep["axis"]
        self.means, self.std, self.count = series(result.sweep, metric)
        self.active = self.axis.index(getattr(result.cfg, result.sweep["key"]))
        self.update()

    def select(self, index):
        if 0 <= index < len(self.axis):
            self.active = index
            self.update()

    def graph_x(self):
        values = np.asarray(self.axis)
        return 62 + (values - values[0]) / (values[-1] - values[0]) * (self.width() - 98)

    def mousePressEvent(self, event):
        if self.axis and event.button() == Qt.LeftButton:
            self.chosen.emit(int(np.argmin(np.abs(self.graph_x() - event.x()))))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(INK))
        if not self.axis:
            p.end()
            return
        w, h = self.width(), self.height()
        for k, name in enumerate(self.names):
            x = 65 + k * (w - 82) / 3
            line(p, x, 17, x + 18, 17, COLORS[k], 2.5)
            text(p, x + 25, 5, (w - 82) / 3 - 32, 23, name, COLORS[k], 13, True)
        xs = self.graph_x()
        top, bottom = 39, h - 29
        valid = np.isfinite(self.means)
        if not np.any(valid):
            text(
                p,
                12,
                top,
                w - 24,
                bottom - top,
                "这些条件下没有可比较的有效输出",
                DIM,
                14,
                align=Qt.AlignCenter,
            )
            p.end()
            return
        maximum = max(1e-6, float(np.nanmax(self.means + np.nan_to_num(self.std))) * 1.06)

        def y(v):
            return bottom - (bottom - top) * max(0, v) / maximum

        for f in np.linspace(0, 1, 5):
            yy = y(f * maximum)
            line(p, xs[0], yy, xs[-1], yy, GRID)
            text(p, 0, yy - 9, 53, 18, f"{f * maximum:.3g}", DIM, 12, align=Qt.AlignRight, mono=True)
        for i, x in enumerate(xs):
            on = i == self.active
            line(p, x, top, x, bottom, CYAN if on else GRID, 1.2 if on else 1, on)
            if on or all(abs(x - xx) > 41 for j, xx in enumerate(xs) if j == self.active or j < i):
                text(
                    p,
                    x - 34,
                    bottom + 2,
                    68,
                    24,
                    f"{self.axis[i]:g}",
                    CYAN if on else DIM,
                    12,
                    on,
                    Qt.AlignCenter,
                    True,
                )
        for k, color in enumerate(COLORS):
            prev = None
            for i, x in enumerate(xs):
                if not valid[i, k]:
                    prev = None
                    continue
                value, spread = self.means[i, k], self.std[i, k]
                z = y(value)
                if prev is not None:
                    line(p, *prev, x, z, color, 1.8)
                if np.isfinite(spread):
                    lo, hi = y(value - spread), y(value + spread)
                    line(p, x, hi, x, lo, color, 1)
                    for pos in (lo, hi):
                        line(p, x - 3, pos, x + 3, pos, color)
                dot(p, x, z, 4.5 if i == self.active else 3.2, color, INK)
                prev = (x, z)
        p.end()


def setup_scan(parent):
    cfg = parent.result.cfg
    dlg, col = dialog_frame(parent, TITLES[cfg.mode] + "   /   参数扫描")
    dlg.resize(min(590, dlg.width()), 320)
    col.addWidget(
        label("每次只改变一个参数。每档使用相同的随机种子序列，三种算法共用输入。", "hint", True)
    )
    row = QHBoxLayout()
    param, repeats = Choices(), Choices()
    param.setAccessibleName("扫描变量")
    repeats.setAccessibleName("每档种子数")
    for key in keys(cfg):
        param.addItem(axis_label(key), key)
    for count in (1, 3, 5):
        repeats.addItem(f"每档 {count} 组种子", count)
    if parent.result.sweep:
        param.setCurrentIndex(param.findData(parent.result.sweep["key"]))
        repeats.setCurrentIndex(repeats.findData(len(parent.result.sweep["seeds"])))
    row.addWidget(param, 1)
    row.addWidget(repeats, 1)
    col.addLayout(row)
    note = label("", "info", True)
    col.addWidget(note)

    def describe():
        axis = levels(cfg, param.currentData())
        n = repeats.currentData()
        note.setText(
            "档位    "
            + "   /   ".join(f"{v:g}" for v in axis)
            + f"\n共 {len(axis)} 档、{len(axis) * n} 次实验，包含当前参数。种子从 {cfg.seed} 开始。"
        )

    param.currentIndexChanged.connect(describe)
    repeats.currentIndexChanged.connect(describe)
    describe()
    col.addWidget(label("扫描将替换本实验的上次扫描。中途取消时保留原结果。", "hint", True))
    row = QHBoxLayout()
    row.addStretch()
    row.addWidget(button("返回", dlg.reject, "small"))
    row.addWidget(button("开始扫描", dlg.accept, "primary"))
    col.addLayout(row)
    if dlg.exec_():
        parent.start_scan(param.currentData(), repeats.currentData())
    dlg.deleteLater()


def scan_results(parent):
    r = parent.result
    cfg, data = r.cfg, r.sweep
    key = data["key"]
    dlg, col = dialog_frame(parent, TITLES[cfg.mode] + "   /   参数扫描")
    head = QHBoxLayout()
    head.addWidget(label(axis_label(key), "group"))
    head.addWidget(
        label(
            f"共 {len(data['axis'])} 档    ·    每档 {len(data['seeds'])} 组    ·    起始种子 {data['seeds'][0]}",
            "hint",
        )
    )
    head.addStretch()
    selector = Choices()
    selector.setAccessibleName("扫描指标")
    for k, title in metrics(cfg).items():
        selector.addItem(title, k)
    head.addWidget(selector)
    col.addLayout(head)
    plot = ScanPlot()
    col.addWidget(plot, 4)
    results = table([axis_label(key), "完成", *r.names], summary_rows(data))
    results.setAccessibleName("各档实验结果")
    results.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
    results.verticalHeader().setMinimumSectionSize(22)
    results.verticalHeader().setDefaultSectionSize(26)
    results.setStyleSheet("QTableWidget{padding:0} QHeaderView::section{padding:4px;}")
    results.setMinimumHeight(110)
    col.addWidget(results, 5)
    note = label("", "hint", True)
    note.setTextFormat(Qt.PlainText)
    col.addWidget(note)
    row = QHBoxLayout()
    again = button("新扫描", lambda: dlg.done(2), "small")
    use = button("带入并回放", dlg.accept, "primary")
    row.addWidget(again)
    row.addStretch()
    seeds = Choices()
    seeds.setAccessibleName("回放种子")
    seeds.setToolTip("选择本档的某次实验，核对该次指标或回放。")
    seeds.setMinimumWidth(142)
    row.addWidget(seeds)
    row.addWidget(button("关闭", dlg.reject, "small"))
    row.addWidget(use)
    col.addLayout(row)

    def describe_seed():
        index = plot.active
        j = seeds.currentIndex()
        if j < 0 or index < 0:
            return
        slot = data["rows"][index][j]
        use.setEnabled("failure" not in slot)
        current = (
            f"{FIELDS[key][0]} {data['axis'][index]:g}{FIELDS[key][2]}    ·    种子 {seeds.currentData()}"
        )
        if "failure" in slot:
            description = "未完成。 " + slot["failure"].replace("\n", " ")
        else:
            values = slot[selector.currentData()]
            description = "    ".join(
                name + "  " + ("—" if value is None else f"{value:.4f}")
                for name, value in zip(r.names, values)
            )
        note.setText(current + "    /    " + description)
        note.setToolTip(note.text())

    def choose(index, *_):
        if index < 0:
            return
        plot.select(index)
        seed = seeds.currentData()
        if seed is None:
            seed = cfg.seed
        slots = data["rows"][index]
        seeds.blockSignals(True)
        seeds.clear()
        for value, slot in zip(data["seeds"], slots):
            suffix = "  ·  未完成" if "failure" in slot else ""
            seeds.addItem(f"种子 {value}{suffix}", value)
        # 在不同档位间优先使用同一组种子。该组失败时自动选中可回放的组。
        first = seeds.findData(seed)
        if "failure" in slots[first]:
            first = next((j for j, slot in enumerate(slots) if "failure" not in slot), first)
        seeds.setCurrentIndex(first)
        seeds.blockSignals(False)
        describe_seed()

    def refresh():
        previous = plot.active if plot.axis else None
        plot.bind(r, selector.currentData())
        for i, values in enumerate(summary_rows(data, selector.currentData())):
            for j, value in enumerate(values):
                cell = results.item(i, j)
                cell.setText(value)
                cell.setToolTip(value)
        if previous is not None:
            plot.select(previous)
        results.selectRow(plot.active)
        choose(plot.active)

    seeds.currentIndexChanged.connect(describe_seed)
    if len(data["seeds"]) > 1:
        head.insertWidget(2, label("均值 ± 样本标准差", "hint"))
    results.currentCellChanged.connect(choose)
    results.cellDoubleClicked.connect(lambda *_: use.click())
    plot.chosen.connect(results.selectRow)
    selector.currentIndexChanged.connect(refresh)
    refresh()
    code = dlg.exec_()
    if code == 1:
        parent.replay_scan(replace(cfg, seed=seeds.currentData(), **{key: data["axis"][plot.active]}))
    elif code == 2:
        setup_scan(parent)
    dlg.deleteLater()
