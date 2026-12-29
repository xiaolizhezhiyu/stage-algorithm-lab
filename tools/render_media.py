"""Record real Qt widgets and VTK frames. Run with python -m tools.render_media.

FFmpeg is needed only for the animated README assets, never for the application.
The screenshots come from hidden application widgets, not the user's screen.
"""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PyQt5.QtCore import QPoint, QRect, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QImage, QPainter
from PyQt5.QtWidgets import QApplication, QComboBox, QDialog, QTableWidget

from stage_lab.brand import MINT, symbol
from stage_lab.engine import CALIB, MOTION, VISION
from stage_lab.examples import example
from stage_lab.ui import Lab
from tools.masthead import MEDIA, ROOT, draw_text, line


def output(img, path):
    if not img.save(str(path)):
        raise OSError(f"Cannot write {path}")


def encode(folder, name, rate, width):
    filters = (
        f"scale={width}:-2:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=224:stats_mode=full[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    )
    target = MEDIA / f"{name}.gif"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(rate),
            "-i",
            str(folder / "%04d.png"),
            "-filter_complex",
            filters,
            "-loop",
            "0",
            str(target),
        ],
        check=True,
    )
    print(name, len(list(folder.glob("*.png"))), "frames,", target.stat().st_size, "bytes", flush=True)


def window_capture(lab):
    """Preserve playback state while rendering the VTK child native window."""
    img = lab.body.grab().toImage()
    p = QPainter(img)
    p.drawImage(QRect(lab.scene.mapTo(lab.body, QPoint()), lab.scene.size()), lab.scene.image())
    p.end()
    return img


def instrument(lab):
    """A matched layout for the two detailed views in the README gallery."""
    w, h = 860, 496
    image = QImage(w, h, QImage.Format_RGB32)
    image.fill(QColor("#091522"))
    p = QPainter(image)
    p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform)
    i = lab.state.index
    r = lab.result
    cal = lab.mode == CALIB
    title = "手眼标定" if cal else "双目视觉"
    subtitle = "HAND–EYE CALIBRATION" if cal else "STEREO TRACKING"
    symbol(p, 17, 15, 27)
    draw_text(p, 56, 37, title, 20, "#ecf6fe", "Microsoft YaHei UI", QFont.Bold)
    draw_text(p, 159, 36, subtitle, 14, "#8faec2", "Cascadia Mono", QFont.Medium, 0.75)
    clock = f"{i + 1:02d} / {len(r.t):02d}" if cal else f"{r.t[i]:05.2f} s"
    draw_text(p, 751, 37, clock, 20, MINT, "Cascadia Mono", QFont.DemiBold)
    line(p, 0, 55, w, 55, "#33485c")
    first, second = QRectF(12, 67, 518, 366), QRectF(539, 67, 309, 366)
    p.fillRect(first, QColor("#0e1b29"))
    p.fillRect(second, QColor("#0e1b29"))
    for box, widget in [(first, lab.scene), (second, lab.feeds)]:
        frame = lab.scene.image() if widget is lab.scene else widget.grab().toImage()
        fit = min(box.width() / frame.width(), box.height() / frame.height())
        new = QRectF(0, 0, frame.width() * fit, frame.height() * fit)
        new.moveCenter(box.center())
        p.drawImage(new, frame)
        p.setPen(QColor("#2a4355"))
        p.setBrush(Qt.NoBrush)
        p.drawRect(box)
    k = lab.state.which
    state = (
        ("留出验证" if i >= r.cfg.samples else "求解样本")
        if cal
        else ("短时预测" if r.predicted[k, i] else "双目配对" if r.valid[k, i] else "暂无估计")
    )
    val = r.errors[k, i]
    reading = f"{val:.3f} {'u' if cal else '%'}" if np.isfinite(val) else "—"
    draw_text(p, 16, 467, r.names[k], 17, MINT, "Microsoft YaHei UI", QFont.DemiBold)
    draw_text(
        p,
        147,
        467,
        state,
        16,
        "#f9b66c" if state in ("短时预测", "留出验证") else "#b4c8db",
        "Microsoft YaHei UI",
    )
    draw_text(p, 622, 467, "位置误差", 15, "#9bb6c9", "Microsoft YaHei UI")
    draw_text(p, 720, 467, reading, 19, "#edf5fc", "Cascadia Mono", QFont.DemiBold)
    line(p, 16, 483, w - 16, 483, "#20394c", 3)
    line(p, 16, 483, 16 + (w - 32) * (i + 1) / len(r.t), 483, MINT, 3)
    p.end()
    return image


def capture_scan(app, lab, folder):
    captured, errors = [], []

    def sample():
        dlg = next((d for d in app.topLevelWidgets() if isinstance(d, QDialog) and d.isVisible()), None)
        if dlg is None:
            errors.append("Scan dialog not visible")
            app.closeAllWindows()
            return
        try:
            table = dlg.findChild(QTableWidget)
            choices = {box.accessibleName(): box for box in dlg.findChildren(QComboBox)}
            output(dlg.grab(), MEDIA / "sweep.png")
            for i, (k, row, seed) in enumerate(
                [(0, j, 0) for j in range(7)]
                + [(0, 5, 1), (0, 5, 2), (1, 5, 2), (1, 4, 2), (1, 2, 2), (1, 1, 2)]
            ):
                choices["扫描指标"].setCurrentIndex(k)
                table.selectRow(row)
                choices["回放种子"].setCurrentIndex(seed)
                app.processEvents()
                output(dlg.grab(), folder / f"{i:04d}.png")
                captured.append(i)
        except Exception as exc:
            errors.append(str(exc))
        finally:
            dlg.reject()

    QTimer.singleShot(150, sample)
    lab.sweep_dialog()
    if errors or len(captured) != 13:
        raise RuntimeError(errors or "Scan frames missing")
    encode(folder, "sweep", 1.6, 830)


def render(app, lab, names):
    for mode, name in ((MOTION, "motion"), (VISION, "stereo"), (CALIB, "handeye")):
        if not (name in names or "screens" in names or mode == MOTION and "sweep" in names):
            continue
        lab.resize(1520, 946)
        lab.restore(example(mode))
        app.processEvents()
        lab.split.setSizes([782, 425])
        lab.main_split.setSizes([462, 238])
        app.processEvents()
        if "screens" in names:
            output(lab.capture(), MEDIA / (name + ".png"))
        if name == "motion" and "sweep" in names:
            with TemporaryDirectory(dir=ROOT / "build") as folder:
                capture_scan(app, lab, Path(folder))
        if name not in names:
            continue
        if mode == MOTION:
            lab.resize(1320, 830)
            lab.speed.setCurrentIndex(lab.speed.findData(2.0))
            lab.loop.setChecked(True)
            lab.scrub(0)
            lab.toggle_play()
            # A deterministic clock replaces the timer while stepping through the actual UI.
            lab.tick.stop()
            indices = range(0, len(lab.result.t) - 1, 8)
            rate, width = 12.5, 1160
        else:
            lab.resize(1146, 908)
            app.processEvents()
            lab.main_split.setSizes([435, 225])
            lab.split.setSizes([520, 311])
            indices = range(0, len(lab.result.t)) if mode == CALIB else range(85, 137)
            rate, width = (3.2, 820) if mode == CALIB else (12.5, 820)
        app.processEvents()
        with TemporaryDirectory(dir=ROOT / "build") as tmp:
            folder = Path(tmp)
            for i, pos in enumerate(indices):
                lab.seek(pos)
                app.processEvents()
                if lab.plot.i != lab.scene.index or lab.scene.index != pos:
                    raise RuntimeError("Playback widgets drifted")
                frame = window_capture(lab) if mode == MOTION else instrument(lab)
                output(frame, folder / f"{i:04d}.png")
            lab.pause()
            lab.loop.setChecked(False)
            encode(folder, name, rate, width)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", default=["screens", "motion", "stereo", "handeye", "sweep"])
    args = parser.parse_args()
    os.environ["QT_SCALE_FACTOR"] = "1"
    QApplication.setAttribute(Qt.AA_DisableHighDpiScaling)
    app = QApplication([])
    app.setStyle("Fusion")
    cv2.setNumThreads(1)
    MEDIA.mkdir(parents=True, exist_ok=True)
    (ROOT / "build").mkdir(exist_ok=True)
    lab = Lab(auto=False)
    lab.setAttribute(Qt.WA_DontShowOnScreen)
    lab.show()
    app.processEvents()
    try:
        render(app, lab, args.names)
    finally:
        lab.close()
        app.processEvents()


if __name__ == "__main__":
    main()
