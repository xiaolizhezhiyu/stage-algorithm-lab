"""Regression tests for a clean checkout and self-contained experiment reports."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PyQt5.QtGui import QImage

from stage_lab.app import startup_record
from stage_lab.engine import CALIB, MOTION, VISION, Config, run
from stage_lab.examples import example, example_path
from stage_lab.report import report
from stage_lab.store import DEFAULTS, save_run, write_run


class StandaloneLab(unittest.TestCase):
    def test_fresh_checkout_computes_demo_without_local_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("stage_lab.examples.base_folder", return_value=root):
                result, view, batch = example(MOTION)
                self.assertFalse(example_path(MOTION).exists())
                self.assertEqual(result.sweep["seeds"], [42, 43, 44])
                self.assertEqual(result.sweep["axis"], [0, 60, 120, 180, 240, 320, 400])
                self.assertEqual(view["index"], result.default_index())
                self.assertIsNone(batch)
                self.assertEqual(list(root.iterdir()), [])

    def test_wrong_example_is_not_silently_used(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch("stage_lab.examples.base_folder", return_value=Path(folder)):
                target = example_path(MOTION)
                target.parent.mkdir()
                write_run(target, run(Config(mode=VISION, duration=6)), dict(DEFAULTS))
                with self.assertRaisesRegex(ValueError, "示例类型"):
                    example(MOTION)

    def test_each_report_embeds_an_offline_figure_and_escapes_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "sample.png"
            shot = QImage(64, 32, QImage.Format_RGB32)
            shot.fill(0xAACCFF)
            self.assertTrue(shot.save(str(image)))
            for mode in (MOTION, VISION, CALIB):
                with self.subTest(mode=mode):
                    result = run(Config(mode=mode, duration=6))
                    page = Path(folder) / f"{mode}.html"
                    report(page, result, image, None, "<example>", dict(DEFAULTS))
                    content = page.read_text(encoding="utf8")
                    self.assertEqual(content.count('class="metric"'), 3)
                    self.assertIn("&lt;example&gt;", content)
                    self.assertIn("<svg", content)
                    self.assertIn("data:image/png;base64,", content)
                    self.assertNotIn(str(Path(folder)), content)
                    self.assertNotIn("<script", content.lower())
                    self.assertNotRegex(content.lower(), r"""(href|src)=["'](?:https?:|file:|//)""")
                    for name in result.names:
                        self.assertIn(name, content)

    def test_invalid_screenshot_does_not_leave_partial_run(self):
        result = run(Config(duration=6))
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(OSError, "截图"):
                save_run(Path(folder), result, dict(DEFAULTS), QImage())
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_startup_accepts_only_one_replay(self):
        name = "数据/复现 01.SIMLAB"
        self.assertEqual(startup_record([name]), Path(name).resolve())
        for args in ([], ["--self-check"], ["notes.txt"], [name, name]):
            self.assertIsNone(startup_record(args))
