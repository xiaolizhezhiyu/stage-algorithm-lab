"""量化结果与学习指引。"""

from html import escape

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
)

from .controls import button, label
from .engine import CALIB, GEOMETRY, MOTION, MOUNTS, PATHS, TITLES, VISION
from .plot import fmt

INTRO = {
    MOTION: "三种算法共用一条参考轨迹、相同的噪声序列和扰动。所有位置都按从中心到单侧端点的百分比计。三维位置误差使用三个轴的欧氏距离，可能超过 100%。",
    VISION: "两台虚拟固定相机观察同一个发光标记。先从灰度像素提取质心，再做平滑或预测，最后根据两条反投影射线估计三维位置。两路画面由同一个目标的位置同步生成。",
    CALIB: "棋盘格有 7 × 5 个内角点。可使用合成角点，或从本地渲染的棋盘图提取亚像素角点，再用 PnP 估计姿态。u 为虚拟场景绘图单位，不能换算为实机长度。",
}
STEPS = {
    MOTION: [
        (
            "第一步   看懂哪条曲线更贴近参考",
            "先选“无噪声基线”，点“运行对比”。切换到 X 轴位置，白色虚线是参考。单击顶部算法卡，三维滑台和右侧投影将切换成该算法的运行结果。",
        ),
        (
            "第二步   单独改变一个参数",
            "把前馈权重改为 0，保留其余参数。再运行，第二组和第三组曲线应完全重合。恢复默认后，把指令延迟逐步调高，观察峰值和振荡。",
        ),
        (
            "模型怎么工作",
            "每秒采样 50 次。比例项使用当前位置偏差，积分项有饱和限制，微分项对测量值做低通滤波。第三种算法叠加参考轨迹的后向差分速度。指令经过延迟、速度响应、加速度和行程限幅后得到实际位置。",
        ),
        (
            "阅读结果",
            "RMSE 是三维误差平方均值的平方根。P95 表示 95% 的采样误差不超过该值。数值反映当前模型和输入，换一条轨迹后算法排序可能改变。",
        ),
    ],
    VISION: [
        (
            "第一步   从像素看定位",
            "先运行“清晰基线”，再运行“噪声与短遮挡”。关闭右侧“标记”可查看原始合成灰度图。白色十字为理想投影，彩色圆圈为估计，虚线圆圈为预测。",
        ),
        (
            "第二步   比较遮挡恢复",
            "选择“长遮挡与丢帧”，观察褐色缺测区。直接质心与指数平滑在双目不完整时留空。卡尔曼按匀速模型最多预测 0.6 秒，超过期限也会停止输出。",
        ),
        (
            "指标口径",
            "顶部位置和像素 RMSE 只比较所有算法均有效且有双目观测的帧。覆盖率包含短时预测。结果详情另列预测误差、含预测误差和配对率。空值不按 0 计入。",
        ),
        (
            "合成相机假设",
            "每秒 20 帧。两台固定教学相机为 288 × 166 的针孔模型，不含真实镜头畸变。图像抖动先扰动投影位置，再合成标记、模糊与灰度噪声。检测器只接收像素，不读取真值。识别不到的帧会保留缺测标志。",
        ),
    ],
    CALIB: [
        (
            "第一步   看纯平移能确定什么",
            "保留默认“XYZ 纯平移”。三轴方向变化足以估计坐标方向和相对映射，但相机安装平移与标板位置存在共同偏移。低验证误差也不能据此推断绝对安装偏移，因此该项显示“不可辨”。",
        ),
        (
            "第二步   比较外部基准与附加旋转",
            "选择“已知安装基准”，额外提供虚拟标板中心在其安装坐标系的位置。切换为“多轴手眼求解”则给教学模型附加多方向转动，比较 Tsai、Park 和 Horaud。实物三轴滑台不会因此获得旋转自由度。",
        ),
        (
            "第三步   验证而非只拟合",
            "求解帧之后另生成约 25% 的姿态作为验证集。图中浅蓝区域为验证集，顶部 RMSE 只统计这些姿态。添加异常观测，可比较全部点拟合、Huber 加权和随机采样一致性拟合。角点重投影误差很小也可能存在整帧关联偏差。",
        ),
        (
            "变换约定",
            "G 表示上方组件到基座，C 表示标板到相机。随动相机模式中 H = G，X 为相机到上方组件。固定相机模式中 H = G⁻¹，X 为相机到基座。两种模式都满足 H X C = W，其中 W 是标板在其安装坐标系的姿态。纯平移的相对运动方程中，(R_A − I) t_X 恒为零。",
        ),
        (
            "图像和场景",
            "蓝色采样点用于求解，黄色点留作验证。三维上方组件只按实物结构平移，教学相机坐标轴、标板和视锥额外展示虚拟姿态。每次换姿态的间隔仅为回放节奏。选择“棋盘图像检测”可从实际合成帧识别角点并做亚像素细化。青色基准点标明棋盘朝向。橙点表示最终输入，十字表示真值。",
        ),
    ],
}


def explain(r):
    c = r.cfg
    if c.mode == MOTION:
        return f"{PATHS[c.path]}  ·  {c.duration} 秒  ·  {c.fps} Hz  ·  共 {len(r.t)} 点"
    if c.mode == VISION:
        return f"完整配对 {r.detected.sum()} / {len(r.t)} 帧  ·  共同评分 {r.shared.sum()} 帧  ·  预测上限 0.6 秒"
    return f"{MOUNTS[c.mount]}  ·  {GEOMETRY[c.geometry]}  ·  {c.samples} 组求解  ·  {len(r.t) - c.samples} 组验证"


def overview(r):
    cal = r.cfg.mode == CALIB
    unit = "u" if cal else "%"
    rows = [
        ("验证位置 RMSE" if cal else "共同帧位置 RMSE", "rmse", unit),
        ("平均位置误差", "mae", unit),
        ("位置误差 P95", "p95", unit),
        ("峰值位置误差", "peak", unit),
        *[(a + " 轴 RMSE", "rmse_" + a.lower(), unit) for a in "XYZ"],
    ]
    if r.cfg.mode == VISION:
        rows.extend(
            [
                ("双目像素 RMSE", "pixel_rmse", "px"),
                ("输出覆盖率", "coverage", "%"),
                ("预测输出", "predicted", "帧"),
                ("仅预测时 RMSE", "prediction_rmse", "%"),
                ("全部输出 RMSE", "rmse_available", "%"),
            ]
        )
    if cal:
        rows.extend(
            [
                ("求解集位置 RMSE", "train_rmse", "u"),
                ("旋转角误差", "rotation_deg", "°"),
                ("绝对平移误差", "translation_u", "u"),
                ("验证角点重投影 RMSE", "board_px", "px"),
                ("相对转动平移约束秩", "rank", "/ 3"),
            ]
        )
    data = []
    for title, key, units in rows:

        def show(m, key=key):
            value = m[key]
            if value is None:
                return "不可辨" if key == "translation_u" else "无预测"
            if key in ("predicted", "rank"):
                return str(value)
            return fmt(value, 4 if cal else 3)

        data.append([title + "  (" + units + ")"] + [show(m) for m in r.metrics])
    return data


def brief(r):
    if r.cfg.mode == CALIB:
        if r.cfg.geometry == "xyz":
            return "纯平移只能验证相对位置。相机的绝对安装平移不可辨，没有输出伪解。"
        if r.cfg.geometry == "anchored":
            return "平移求解使用了额外给定的标板中心基准。该基准不是由纯平移观测推得的。"
        return "使用附加虚拟转角，图中最后一段是未参与手眼求解的独立验证姿态。"
    if r.cfg.mode == VISION:
        return f"位置 RMSE 在 {r.shared.sum()} 个共同可见帧上比较。预测帧另计，覆盖率包括预测。"
    return "位置以中心到单侧端点的百分比计。三轴使用统一参考和干扰，排名只适用于这次虚拟条件。"


def batch_table(r, batch):
    data = np.array([[m["rmse"] for m in e["metrics"]] for e in batch])
    rows = [[f"种子 {e['seed']}"] + [fmt(v, 4) for v in row] for e, row in zip(batch, data)]
    for key, values in [
        ("平均值", data.mean(axis=0)),
        ("样本标准差", data.std(axis=0, ddof=1)),
        ("最小值", data.min(axis=0)),
        ("最大值", data.max(axis=0)),
    ]:
        rows.append([key] + [fmt(v, 4) for v in values])
    return rows


def matrix_text(r):
    if r.cfg.mode != CALIB:
        return ""
    meta = r.calibration
    title = "相机 → 上方组件" if r.cfg.mount == "wrist" else "相机 → 基座"
    out = [title + "    /    虚拟坐标 u", "前三列为旋转矩阵，最后一列为平移。"]
    if r.cfg.geometry == "xyz":
        out.append("缺少绝对基准，平移列留空。")
    for name, m in zip(r.names, meta["estimates"]):
        out += ["", name]
        for row in m[:3]:
            out.append("  ".join(f"{v:10.5f}" if np.isfinite(v) else "         —" for v in row))
    return "\n".join(out)


def table(headers, rows):
    w = QTableWidget(len(rows), len(headers))
    w.setHorizontalHeaderLabels(headers)
    w.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    w.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
    w.verticalHeader().hide()
    w.setEditTriggers(QAbstractItemView.NoEditTriggers)
    w.setAlternatingRowColors(True)
    w.setSelectionBehavior(QAbstractItemView.SelectRows)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = QTableWidgetItem(str(val))
            cell.setTextAlignment(int(Qt.AlignVCenter | (Qt.AlignLeft if j == 0 else Qt.AlignCenter)))
            w.setItem(i, j, cell)
    return w


def dialog_frame(parent, title):
    d = QDialog(parent)
    d.setWindowTitle(title)
    d.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
    screen = parent.screen().availableGeometry()
    d.resize(min(890, screen.width() - 60), min(670, screen.height() - 70))
    col = QVBoxLayout(d)
    col.setContentsMargins(18, 16, 18, 16)
    col.setSpacing(11)
    col.addWidget(label(title, "controlHead"))
    return d, col


def details(parent, state):
    r = state.result
    dlg, col = dialog_frame(parent, TITLES[r.cfg.mode] + "   /   结果详情")
    col.addWidget(label(explain(r) + f"    ·    种子 {r.cfg.seed}", "hint", True))
    tabs = QTabWidget()
    tabs.setStyleSheet(
        "QTabWidget::pane{border:none}QTabBar::tab{padding:8px 17px;background:#1b3244;color:#b4cad9;} QTabBar::tab:selected{background:#185568;color:#e5f8fa;}"
    )
    col.addWidget(tabs, 1)
    tabs.addTab(table(["指标", *r.names], overview(r)), "算法对比")
    if r.cfg.mode == CALIB:
        mat = QTextBrowser()
        mat.setStyleSheet("font:15px Consolas,'Microsoft YaHei UI';padding:12px;")
        mat.setPlainText(matrix_text(r))
        tabs.addTab(mat, "估计矩阵")
        meta = r.calibration
        rows = []
        for j in range(len(r.t)):
            kind = "验证" if j >= r.cfg.samples else "异常输入" if meta["corrupt"][j] else "求解"
            rows.append(
                [str(j + 1) + "  " + kind, fmt(meta["reprojection"][j], 4)]
                + [fmt(e, 4) for e in r.errors[:, j]]
            )
        tabs.addTab(table(["姿态编号", "重投影 px", *r.names], rows), "逐姿态残差")
    if state.batch:
        tabs.addTab(table(["位置 RMSE", *r.names], batch_table(r, state.batch)), "重复实验")
        tabs.setCurrentIndex(tabs.count() - 1)
    col.addWidget(label(brief(r), "info", True))
    row = QHBoxLayout()
    row.addWidget(label("数值只代表虚拟模型。结果以保存时的参数为准。", "hint", True), 1)
    row.addWidget(button("关闭", dlg.accept, "small"))
    col.addLayout(row)
    dlg.exec_()
    dlg.deleteLater()


def help_dialog(parent, mode):
    dlg, col = dialog_frame(parent, TITLES[mode] + "   /   学习指南")
    area = QTextBrowser()
    area.setObjectName("helpText")
    html = "<p>" + escape(INTRO[mode]) + "</p>"
    for s, t in STEPS[mode]:
        html += f"<h3 style='color:#67d6e2;font-size:15px'>{escape(s)}</h3><p>{escape(t)}</p>"
    html += """<h3 style='color:#67d6e2;font-size:15px'>回放和记录</h3>
    <p>拖动三维场景旋转，滚轮缩放。单击或拖动曲线跳转。空格播放或暂停，左右方向键逐帧，Home / End 跳到首尾。Ctrl+1、2、3 切换实验，F11 全屏。</p>
    <p>“定位峰值”跳到当前曲线绝对值最大的有效样本。标定曲线只在留出验证集内定位。标板的“放大”仅改变显示范围。</p>
    <h3 style='color:#67d6e2;font-size:15px'>重复实验和参数扫描</h3>
    <p>Ctrl+R 运行。重复实验固定所有参数，只换随机种子。参数扫描每次改变一个条件，例如延迟、遮挡或角点噪声，同一档位可运行 1、3 或 5 组。曲线表示各档均值，误差棒表示样本标准差。点击档位后可在下方选择种子，查看单组指标并点击“带入并回放”。切换指标会保留当前档位。</p>
    <p>无有效预测时显示横线。某档无法识别棋盘时会记录失败原因，不计为零误差。不同档位的有效帧或成功组数可能不同，比较视觉结果时请同时看覆盖率。</p>
    <p>顶部“示例”可直接载入三类实验及对应的扫描曲线。修改参数后请重新运行。Ctrl+S 保存到新目录，Ctrl+O 或拖入 .simlab 可恢复实验和扫描数据。实验仅使用合成数据，不连接硬件。</p>"""
    area.setHtml(html)
    col.addWidget(area, 1)
    col.addWidget(button("返回实验", dlg.accept, "primary"))
    dlg.exec_()
    dlg.deleteLater()
