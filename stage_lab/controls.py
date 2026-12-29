"""三类实验的独立参数与深色工作台控件。"""

from PyQt5.QtCore import QPointF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .engine import (
    CALIB,
    COUNTS,
    GEOMETRY,
    LIMITS,
    MOTION,
    MOUNTS,
    OBSERVATIONS,
    PATHS,
    VISION,
    Config,
    presets,
)

STYLE = """
QWidget {font:14px 'Microsoft YaHei UI';color:#d6e5f0;}
QMainWindow, #shell, QDialog {background:#080f19;}
#top {background:#101d2b;border-bottom:1px solid #23394a;}
#tag {font:bold 12px 'Microsoft YaHei UI';color:#65e4ce;background:#103436;border:1px solid #205153;padding:2px 7px;border-radius:3px;}
#mode {font:bold 15px 'Microsoft YaHei UI';color:#a5bace;background:transparent;border:none;border-bottom:3px solid transparent;padding:7px 13px;}
#mode:hover {background:#1a2c3f;color:white;}
#mode:checked {color:#70f0db;background:#102e38;border-bottom-color:#4ae5ce;}
#container,#controls {background:#0e1b29;border:1px solid #24394a;}
#controlHead {font:bold 16px 'Microsoft YaHei UI';color:#eaf5ff;}
#subhead {font:bold 14px 'Microsoft YaHei UI'; color:#e0eef6;}
#hint {color:#97adbf;font:12px 'Microsoft YaHei UI';}
#info {background:#132a39;color:#bcd4e4;border-left:2px solid #49beca;padding:9px 11px;font:13px 'Microsoft YaHei UI';}
#group {color:#62dcd0;font:bold 13px 'Microsoft YaHei UI';padding:7px 0 1px 0;}
#actionArea{border-top:1px solid #233a4c;background:#101f2e;}
#fields QComboBox{background:#102333;}
#reading {font:bold 14px Consolas;color:#dce9f1;}
#stagebar,#axisbar {background:#142536;border-bottom:1px solid #223b4e;}
#playbar {background:#101f2e;border:1px solid #293f52;}
#legend {color:#a9c5d6;font:12px 'Microsoft YaHei UI';}
#summary {background:#112132;font:13px 'Microsoft YaHei UI';color:#c6d9e6;border-top:1px solid #20394b;}
#pending {color:#ffbd74;font:13px 'Microsoft YaHei UI';}
#separator {background:#284151;max-height:1px;min-height:1px;}
QPushButton,QToolButton,QComboBox,QSpinBox,QDoubleSpinBox {background:#15283a;color:#dceaf4;border:1px solid #30495f;border-radius:3px;padding:6px 10px;}
QPushButton:hover,QToolButton:hover,QComboBox:hover {background:#1c3a50;border-color:#578298;}
QPushButton:checked {background:#12494c;color:#bafbf1;border-color:#2a7d78;}
QPushButton:disabled,QToolButton:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled,QLabel:disabled,QComboBox:disabled {color:#668094;border-color:#293e4d;}
QPushButton:focus,QComboBox:focus,QSpinBox:focus,QDoubleSpinBox:focus {border-color:#5ecedc;}
#primary {background:#50e1cb;color:#082532;font:bold 15px 'Microsoft YaHei UI';padding:9px;border:1px solid #65e9d4;}
#primary:hover {background:#83f0dd;}
#primary:disabled {background:#224552;color:#92abb6;border-color:#2a5261;}
#small {font:13px 'Microsoft YaHei UI';padding:4px 9px;}
#tiny {font:12px 'Microsoft YaHei UI';padding:3px 8px;background:#132638;border:1px solid #30485c;}
#tiny:checked {color:#87eedb;background:#143f43;border-color:#31817e;}
#tiny:hover {background:#245469;}
#small:checked {color:#9fedf1;background:#124448;border-color:#2b7f7d;}
#runKey {font:bold 14px 'Microsoft YaHei UI';color:#102b37;background:#55e3cd;border:1px solid #65e6d3;padding:6px 13px;}
#runKey:hover {background:#84f0e1;}
QSpinBox,QDoubleSpinBox {padding:5px 6px;background:#0c1825;font:14px Consolas;selection-background-color:#18647a;}
QComboBox {font:13px 'Microsoft YaHei UI';padding:6px 8px;background:#112232;}
QComboBox QAbstractItemView,QMenu {background:#142d40;color:#e6f4fb;border:1px solid #38586d;selection-background-color:#1c5555;selection-color:white;outline:0;}
QMenu::item {padding:8px 20px;}
QMenu::item:selected {background:#1c5555;}
QComboBox::drop-down {width:20px;border-left:1px solid #284155;}
QComboBox::down-arrow {image:none;}
QSpinBox::up-button,QDoubleSpinBox::up-button,QSpinBox::down-button,QDoubleSpinBox::down-button{width:19px;}
QScrollArea,#fields,QScrollArea > QWidget > QWidget {background:#0e1b29;border:0;}
QScrollBar:vertical {width:8px;background:#0e202d;}
QScrollBar::handle:vertical {min-height:24px;background:#365368;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent;}
QSlider:horizontal {min-height:22px;}
QSlider::groove:horizontal {background:#3a5264;height:4px;}
QSlider::sub-page:horizontal {background:#40cfbf;}
QSlider::handle:horizontal {background:#9bf3e5;width:10px;margin:-6px 0;border:1px solid #51cfbd;}
QCheckBox {font:13px 'Microsoft YaHei UI';spacing:6px;}
QToolTip {background:#182c3d;color:#d4e7f0;border:1px solid #527184;padding:6px;font:13px 'Microsoft YaHei UI';}
QPlainTextEdit,QTextBrowser,QListWidget,QTableWidget {background:#101d2b;alternate-background-color:#142b38;border:1px solid #324b5c;padding:6px;color:#dce9f2;selection-background-color:#195958;selection-color:#f0fbff;gridline-color:#354c5a;}
QTableWidget::item:selected {background:#15514f;color:#f2fbff;}
QHeaderView::section {background:#213849;color:#d9eaf3;padding:7px;border:1px solid #2d495c;}
QProgressBar {background:#263e52;border:0;min-height:4px;max-height:5px;}
QProgressBar::chunk {background:#53dcca;}
QSplitter::handle{background:#0b1522;} QSplitter::handle:hover{background:#4e9eaf;}
#helpText {font:14px 'Microsoft YaHei UI';padding:12px;}
"""


def label(s, role="", wrap=False):
    w = QLabel(s)
    if role:
        w.setObjectName(role)
    w.setWordWrap(wrap)
    w.setTextFormat(Qt.PlainText)
    return w


def button(s, fn=None, role="", check=False, tip=""):
    w = QPushButton(s)
    w.setCursor(Qt.PointingHandCursor)
    if role:
        w.setObjectName(role)
    w.setCheckable(check)
    w.setAutoDefault(False)
    if fn:
        w.clicked.connect(fn)
    if tip:
        w.setToolTip(tip)
    return w


def panel(name="container", vertical=True, margins=(0, 0, 0, 0), spacing=0):
    box = QFrame()
    box.setObjectName(name)
    layout = QVBoxLayout(box) if vertical else QHBoxLayout(box)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    return box, layout


def muted(s):
    return label(s, "hint", True)


class SafeWheel:
    def wheelEvent(self, e):
        if self.hasFocus():
            super().wheelEvent(e)
        else:
            e.ignore()


class Choices(SafeWheel, QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        x, y = self.width() - 11.5, self.height() / 2
        shade = "#adc5d8" if self.isEnabled() else "#4f667a"
        p.setPen(QPen(QColor(shade), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline(
            QPolygonF([QPointF(x - 3.5, y - 1.5), QPointF(x, y + 2), QPointF(x + 3.5, y - 1.5)])
        )
        p.end()


class Integer(SafeWheel, QSpinBox):
    pass


class Number(SafeWheel, QDoubleSpinBox):
    pass


FIELDS = {
    "path": ("参考轨迹", PATHS),
    "duration": ("时长", 1, " s"),
    "amplitude": ("运动幅度", 1, " %"),
    "seed": ("随机种子", 1, ""),
    "delay": ("指令延迟", 20, " ms"),
    "noise": ("测量噪声", 0.1, " %"),
    "load": ("模拟偏载", 0.5, " %/s"),
    "kp": ("比例 Kp", 0.1, ""),
    "ki": ("积分 Ki", 0.1, ""),
    "kd": ("微分 Kd", 0.01, ""),
    "ff": ("前馈权重", 0.05, ""),
    "jitter": ("图像抖动", 0.1, " px"),
    "grain": ("灰度噪声", 1, ""),
    "blur": ("散焦模糊", 0.1, " px"),
    "gap": ("右目遮挡", 50, " ms"),
    "drop": ("单路丢帧率", 1, " %"),
    "alpha": ("平滑系数 α", 0.05, ""),
    "process": ("过程噪声", 5.0, ""),
    "measurement": ("观测噪声", 0.1, " px"),
    "source": ("角点来源", OBSERVATIONS),
    "mount": ("相机位置", MOUNTS),
    "geometry": ("运动条件", GEOMETRY),
    "samples": ("求解姿态", 1, " 组"),
    "spread": ("移动范围", 1, " %"),
    "tilt": ("转角上限", 1, " °"),
    "corners": ("角点噪声", 0.05, " px"),
    "outliers": ("异常姿态", 1, " %"),
}
TIPS = {
    "amplitude": "各轴幅度按轨迹形状分配。百分比均为从中心到单侧端点的相对量。",
    "delay": "三种算法共用相同的指令滞后。运动采样周期为 20 ms。",
    "load": "模拟速度偏置，中段加入阶跃偏载并叠加周期扰动。",
    "noise": "三轴反馈位置上的独立零均值高斯噪声标准差。",
    "kp": "所有控制器共用比例项。",
    "ki": "PID 和前馈组共用积分项，带条件积分限幅。",
    "kd": "对实测位置求滤波微分，避免直接微分参考跳变。",
    "ff": "仅作用于第三组。设为 0 即与 PID 完全相同。",
    "jitter": "在图像合成阶段加入的独立高斯位置抖动标准差。",
    "blur": "对合成图像应用的高斯模糊标准差，单位为像素。",
    "grain": "灰度值范围为 0 到 255。此处为叠加噪声的标准差。",
    "gap": "从总时长约 44% 处开始，右侧视点连续不可见。",
    "drop": "除第一帧外，两路各自独立随机丢失画面的概率。",
    "alpha": "越大越接近当前观测。完全失去配对时不产生平滑值。",
    "process": "卡尔曼模型假设的像素加速度标准差，单位为 px/s²。",
    "measurement": "卡尔曼模型假设的像素观测标准差。",
    "samples": "此外生成约 25% 的独立验证姿态，至少 4 组。留出姿态不参与拟合。",
    "spread": "用于生成虚拟三轴样本的最大相对位移。只保留虚拟标板完整可见的样本。",
    "tilt": "只在附加虚拟旋转的教学模型中生效，三维滑台本身仍只做平移。",
    "outliers": "对部分训练帧加入整帧角点错位，不会污染留出姿态。",
    "source": "合成角点使用理想投影。图像提取先生成棋盘图，再从像素检测 35 个内角点并做亚像素细化。",
    "corners": "投影或图像提取后，分别给每个角点叠加可调高斯噪声，标准差以像素计。",
    "seed": "同一版本与相同参数可复现输入；更换种子可检查算法对不同样本的稳定性。",
}

GROUPS = {
    MOTION: [
        ("01   轨迹输入", "path duration amplitude"),
        ("02   仿真条件", "delay noise load seed"),
        ("03   控制参数", "kp ki kd ff"),
    ],
    VISION: [
        ("01   标记运动", "path duration amplitude"),
        ("02   虚拟成像", "jitter grain blur gap drop seed"),
        ("03   跟踪参数", "alpha process measurement"),
    ],
    CALIB: [
        ("01   标定模型", "mount geometry source"),
        ("02   采样姿态", "samples spread tilt"),
        ("03   观测误差", "corners outliers grain blur seed"),
    ],
}


class Controls(QWidget):
    changed = pyqtSignal()

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.setObjectName("fields")
        self.widgets = {}
        self.loading = True
        self.options = presets(mode)
        col = QVBoxLayout(self)
        col.setContentsMargins(11, 0, 11, 8)
        col.setSpacing(6)
        self.presets = Choices()
        self.presets.setAccessibleName("场景预设")
        self.presets.setFocusPolicy(Qt.StrongFocus)
        self.presets.addItems(list(self.options))
        self.presets.addItem("自定义参数")
        self.presets.currentIndexChanged.connect(self.from_preset)
        col.addWidget(self.presets)
        for title, fields in GROUPS[mode]:
            col.addWidget(label(title, "group"))
            for key in fields.split():
                fieldspec = FIELDS[key]
                row = QHBoxLayout()
                row.setSpacing(7)
                name = label(fieldspec[0])
                name.setStyleSheet("font:13px 'Microsoft YaHei UI';color:#b2c9d9;")
                row.addWidget(name)
                if isinstance(fieldspec[1], dict):
                    w = Choices()
                    w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                    w.setMinimumContentsLength(5)
                    for v, t in fieldspec[1].items():
                        w.addItem(t, v)
                    w.currentIndexChanged.connect(self.edited)
                    name.setMinimumWidth(57)
                else:
                    w = Integer() if key in COUNTS else Number()
                    w.setRange(*LIMITS[key])
                    w.setSingleStep(fieldspec[1])
                    if key not in COUNTS:
                        w.setDecimals(2)
                    w.setSuffix(fieldspec[2])
                    w.setKeyboardTracking(False)
                    w.setAlignment(Qt.AlignRight)
                    w.valueChanged.connect(self.edited)
                    name.setMinimumWidth(84)
                w.setFocusPolicy(Qt.StrongFocus)
                w.setMinimumWidth(70)
                w.setFixedHeight(30)
                w.setAccessibleName(fieldspec[0])
                tip = TIPS.get(key, fieldspec[0])
                w.setToolTip(tip)
                name.setToolTip(tip)
                row.addWidget(w, 1)
                self.widgets[key] = w
                col.addLayout(row)
        self.note = muted("")
        col.addWidget(self.note)
        col.addStretch()
        self.set_config(next(iter(self.options.values())))

    def config(self):
        args = {
            k: (w.currentData() if isinstance(w, QComboBox) else w.value())
            for k, w in self.widgets.items()
        }
        return Config(mode=self.mode, **args)

    def set_config(self, cfg):
        self.loading = True
        for k, w in self.widgets.items():
            if isinstance(w, QComboBox):
                w.setCurrentIndex(w.findData(getattr(cfg, k)))
            else:
                w.setValue(getattr(cfg, k))
        self.loading = False
        self.edited()

    def from_preset(self, index):
        if not self.loading and 0 <= index < len(self.options):
            self.set_config(list(self.options.values())[index])

    def reset(self):
        self.set_config(next(iter(self.options.values())))

    def edited(self, *_):
        if self.loading:
            return
        # 可手输毫秒值，归整为完整的离散采样周期。
        self.loading = True
        for key, step in [("delay", 20), ("gap", 50)]:
            if key in self.widgets:
                w = self.widgets[key]
                w.setValue(round(w.value() / step) * step)
        cfg = self.config()
        self.presets.setCurrentIndex(
            next((i for i, c in enumerate(self.options.values()) if c == cfg), len(self.options))
        )
        if self.mode == MOTION:
            message = "三组控制器共用参考轨迹和扰动。速度与加速度均有限幅。"
        elif self.mode == VISION:
            message = "两路画面独立加噪。配对缺失时，卡尔曼最多预测 0.6 秒。"
        else:
            self.widgets["tilt"].setEnabled(cfg.geometry == "rotate")
            for item in ("blur", "grain"):
                self.widgets[item].setEnabled(cfg.source == "image")
            message = {
                "xyz": "纯平移无法单独确定相机安装偏移。仅评估方向和相对位置。",
                "anchored": "额外给定标板中心基准，用于消除平移歧义。",
                "rotate": "添加虚拟多轴旋转，只用于比较完整手眼求解方法。",
            }[cfg.geometry]
        self.note.setText(message)
        self.loading = False
        self.changed.emit()


def scrolling(child):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setFrameShape(QFrame.NoFrame)
    area.setWidget(child)
    return area
