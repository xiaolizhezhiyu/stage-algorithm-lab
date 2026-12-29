"""仅由 --self-check 触发的离线发行验收，所有临时输出随测试清除。"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage

from .engine import CALIB, TITLES, run
from .examples import example, example_path
from .store import open_run, save_run


def verify_lab(app, window):
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.resize(1160, 730)
    window.show()
    app.processEvents()
    try:
        with TemporaryDirectory() as folder:
            for mode in TITLES:
                if getattr(sys, "frozen", False) and not example_path(mode).is_file():
                    raise RuntimeError("发行版缺少内置示例。")
                payload = example(mode)
                window.restore(payload)
                r = window.result
                if r.cfg.mode != mode or not r.sweep or not window.save_button.isEnabled():
                    raise RuntimeError("示例与实验页不匹配。")
                trial = run(r.cfg, keep_frames=False)
                if not np.allclose(r.positions, trial.positions, equal_nan=True, atol=1e-5):
                    raise RuntimeError("示例与同种子重新计算的结果不符。")
                window.jump_peak()
                app.processEvents()
                i = window.state.index
                if not i == window.plot.i == window.scene.index == window.panels.currentWidget().i:
                    raise RuntimeError("曲线、回放及图像不同步。")
                if mode == CALIB and i < r.cfg.samples:
                    raise RuntimeError("标定峰值必须取自验证集。")
                image = window.scene.image().convertToFormat(QImage.Format_RGB888)
                data = image.constBits()
                data.setsize(image.byteCount())
                if np.frombuffer(data, np.uint8).std() < 3:
                    raise RuntimeError("三维窗口没有绘制内容。")
                path = save_run(Path(folder), r, window.display_state(), window.capture())
                restored, view, _ = open_run(path / "实验回放.simlab")
                if (
                    view["index"] != i
                    or restored.sweep != r.sweep
                    or not (path / "参数扫描.csv").is_file()
                ):
                    raise RuntimeError("报告或回放未完整恢复。")
        return 0
    finally:
        window.close()
        app.processEvents()
