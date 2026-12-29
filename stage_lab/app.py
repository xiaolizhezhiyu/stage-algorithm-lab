"""Stage Lab 桌面入口。启动时可直接传入一份 .simlab 回放。"""

import sys
from pathlib import Path


def startup_record(args):
    """在改变任何工作目录之前解析相对路径。"""
    if len(args) == 1 and Path(args[0]).suffix.lower() == ".simlab":
        return Path(args[0]).resolve()
    return None


def main():
    record = startup_record(sys.argv[1:])
    check = sys.argv[1:] == ["--self-check"]
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QIcon
    from PyQt5.QtWidgets import QApplication, QMessageBox, QProgressDialog

    from .brand import mark

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setApplicationName("三维滑台算法实验室")
    app.setOrganizationName("Stage Lab")
    app.setWindowIcon(QIcon(mark()))
    progress = QProgressDialog("正在准备离线算法实验环境…", "", 0, 0)
    progress.setWindowTitle("算法实验室")
    progress.setStyleSheet(
        "QProgressDialog{background:#101f2e;} QLabel{padding:14px 10px;color:#deecfa;font:14px 'Microsoft YaHei UI';}"
        "QProgressBar{background:#24384a;border:0;height:4px;} QProgressBar::chunk{background:#55e2cb;}"
    )
    progress.setMinimumWidth(380)
    progress.setCancelButton(None)
    progress.setAttribute(Qt.WA_QuitOnClose, False)
    if not check:
        progress.show()
        app.processEvents()
    try:
        import cv2

        from .ui import Lab

        # 小图像逐帧处理。限制线程调度开销，保留 GUI 响应。
        cv2.setNumThreads(1)

        # 读取记录与默认计算互斥。慢机器上也不会丢掉启动参数。
        window = Lab(auto=not check and record is None)
        progress.close()
        if check:
            from .check import verify_lab

            return verify_lab(app, window)
        window.showMaximized()
        if record is not None:
            QTimer.singleShot(0, lambda: window.load(record))
        return app.exec_()
    except Exception as exc:
        progress.close()
        if check:
            import tempfile
            import traceback

            Path(tempfile.gettempdir(), "simlab-check-error.txt").write_text(
                traceback.format_exc(), encoding="utf8"
            )
            return 2
        QMessageBox.critical(None, "无法启动算法实验室", str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
