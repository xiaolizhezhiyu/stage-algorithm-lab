"""只使用离线数据检查实验室的多页交互、后台任务和回放。"""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from PyQt5 import sip
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QResizeEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QComboBox, QDialog, QTableWidget

from stage_lab.engine import CALIB, MOTION, VISION, Aborted, Config, run
from stage_lab.scene import Stage
from stage_lab.store import open_run, write_run
from stage_lab.sweep import scan
from stage_lab.ui import Lab

APP = QApplication.instance() or QApplication([])


def wait_until(predicate, seconds=30):
    deadline = monotonic() + seconds
    while not predicate():
        if monotonic() >= deadline:
            raise AssertionError("后台任务或界面状态更新超时。")
        QTest.qWait(15)


def close_window(window):
    if not sip.isdeleted(window):
        window.close()
        wait_until(lambda: sip.isdeleted(window) or not window.isVisible())
    APP.processEvents()


class LabWindow(unittest.TestCase):
    def setUp(self):
        for target in ("cv2.VideoCapture",):
            guard = patch(target, side_effect=AssertionError("离线回放不能连接设备"))
            guard.start()
            self.addCleanup(guard.stop)
        warning = patch("stage_lab.ui.QMessageBox.warning")
        self.warnings = warning.start()
        self.addCleanup(warning.stop)
        self.w = Lab(auto=False)
        self.addCleanup(close_window, self.w)
        self.w.setAttribute(Qt.WA_DontShowOnScreen)
        self.w.resize(1024, 660)
        self.w.show()
        APP.processEvents()
        self.assertFalse(self.w.save_button.isEnabled())
        self.assertIsNone(self.w.worker)

    def finished(self):
        wait_until(lambda: self.w.worker is None)
        self.warnings.assert_not_called()

    def assert_sync(self, index):
        w = self.w
        self.assertEqual(
            [w.state.index, w.timeline.value(), w.plot.i, w.scene.index, w.panels.currentWidget().i],
            [index] * 5,
        )

    def test_native_resize_before_toolbar_creation(self):
        def create_stage(parent):
            window = parent.window()
            self.assertFalse(hasattr(window, "peak"))
            window.resizeEvent(QResizeEvent(window.size(), window.size()))
            return Stage(parent)

        with patch("stage_lab.ui.Stage", side_effect=create_stage):
            window = Lab(auto=False)
        self.addCleanup(close_window, window)
        self.assertFalse(window.peak.icon().isNull())
        self.assertFalse(window.save_button.icon().isNull())

    def test_pages_peaks_and_dirty_state(self):
        w = self.w
        self.assertFalse(w.tag.isVisible())
        self.assertTrue(w.examples_button.isVisible())
        self.assertLessEqual(w.width(), 1024)
        self.assertLessEqual(w.height(), 660)
        self.assertTrue(
            w.body.rect().contains(w.help_button.mapTo(w.body, w.help_button.rect().bottomRight()))
        )
        for mode in (MOTION, VISION, CALIB):
            w.nav[mode].click()
            self.finished()
            self.assertEqual(w.mode, mode)
            self.assertTrue(w.save_button.isEnabled())
            w.timeline.setValue(2)
            self.assert_sync(2)
            w.next.click()
            self.assert_sync(3)
            w.prev.click()
            self.assert_sync(2)
            w.cards[0].click()
            w.peak.click()
            values = np.abs(w.plot.traces[0]).copy()
            if mode == CALIB:
                values[: w.result.cfg.samples] = np.nan
            self.assert_sync(int(np.nanargmax(values)))
            if mode == CALIB:
                w.enlarge.click()
                self.assertFalse(w.feeds.zoom_board)
                w.overlay.click()
                self.assertFalse(w.feeds.overlay)
            seed = w.state.controls.widgets["seed"]
            initial = seed.value()
            seed.setValue(initial + 1)
            self.assertFalse(w.save_button.isEnabled())
            self.assertFalse(w.scan_button.isEnabled())
            self.assertFalse(w.batch.isEnabled())
            seed.setValue(initial)
            self.assertTrue(w.save_button.isEnabled())
        w.nav[MOTION].click()
        self.assertIsNone(w.worker)
        self.assertEqual(w.state.which, 0)
        self.assert_sync(int(np.nanargmax(np.abs(w.plot.traces[0]))))

    def test_replay_selected_scan_seed_then_reopen(self):
        w = self.w
        cfg = Config(seed=999999, duration=6)
        w.state.controls.set_config(cfg)
        original = run(cfg)
        original.sweep = scan(original, "delay", 3)
        w.accept_result(original)
        sweep = original.sweep
        level = sweep["axis"].index(240)
        sweep["rows"][level][0] = {"failure": "本次观测不完整"}

        def select_trial(dlg):
            selectors = {b.accessibleName(): b for b in dlg.findChildren(QComboBox)}
            table = dlg.findChild(QTableWidget)
            table.selectRow(level)
            box = selectors["回放种子"]
            self.assertEqual(box.currentData(), 0)
            box.setCurrentIndex(2)
            selectors["扫描指标"].setCurrentIndex(1)
            self.assertEqual(table.currentRow(), level)
            self.assertEqual(box.currentData(), 1)
            return 1

        with patch.object(QDialog, "exec_", select_trial):
            w.sweep_dialog()
        self.finished()
        self.assertTrue(w.tick.isActive())
        w.pause()
        self.assertEqual(w.result.cfg, replace(cfg, seed=1, delay=240))
        self.assertEqual(w.state.controls.config(), w.result.cfg)
        self.assertIs(w.result.sweep, sweep)
        w.scrub(6)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "第 3 组.simlab"
            write_run(target, w.result, w.display_state())
            saved, _, _ = open_run(target)
            self.assertEqual(saved.sweep, sweep)
            w.scrub(12)
            w.load(target)
            self.finished()
            self.assert_sync(6)
            self.assertEqual(w.result.cfg.seed, 1)
            self.assertTrue(w.save_button.isEnabled())

    def test_cancel_and_close_keep_last_complete_run(self):
        w = self.w
        original = run(Config())
        w.accept_result(original)

        def until_cancelled(progress, stop):
            progress(1, 2)
            if stop.wait(3):
                raise Aborted()
            raise AssertionError("未收到取消请求")

        w.submit("计算中", until_cancelled, self.fail)
        self.assertFalse(w.nav[CALIB].isEnabled())
        w.go.click()
        self.finished()
        self.assertIs(w.result, original)
        self.assertTrue(w.save_button.isEnabled())
        self.assertIn("取消", w.status.text())
        w.submit("计算中", until_cancelled, self.fail)
        self.assertFalse(w.close())
        wait_until(lambda: sip.isdeleted(w) or not w.isVisible())
