"""算法对照、验证集、像素提取、单因素扫描和归档边界。"""

import csv
import json
import tempfile
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
from PyQt5.QtGui import QImage

from stage_lab.app import startup_record
from stage_lab.board import detect_board
from stage_lab.engine import CALIB, VISION, Aborted, Config, presets, repeat, run
from stage_lab.handeye import dataset, inv, render_board
from stage_lab.info import matrix_text
from stage_lab.store import DEFAULTS, open_run, save_run, write_run
from stage_lab.sweep import check_scan, keys, scan, series
from stage_lab.vision import CAMERAS, relative, triangulate, world


class ExperimentalControls(TestCase):
    def setUp(self):
        for item in ("cv2.VideoCapture",):
            blocked = patch(item, side_effect=AssertionError("离线实验不能访问设备"))
            blocked.start()
            self.addCleanup(blocked.stop)

    def test_synchronized_input_and_disabled_feedforward(self):
        r = run(Config(duration=6, ff=0.0))
        np.testing.assert_array_equal(r.positions[1], r.positions[2])
        measurement_noise = r.observed - r.positions
        np.testing.assert_allclose(measurement_noise[0], measurement_noise[2], atol=3e-14)
        self.assertLessEqual(abs(r.positions).max(), 100.0)
        self.assertLessEqual(abs(r.drive).max(), 88.0)
        again = run(r.cfg)
        np.testing.assert_array_equal(again.positions, r.positions)

    def test_stereo_projection_and_missing_frame(self):
        xyz = np.array([[0.0, 0.0, 0.0], [62.0, -27.0, -11.0], [-21.0, 45.0, 52.0]])
        np.testing.assert_allclose(relative(world(xyz)), xyz, atol=1e-12)
        pixels = np.stack([cam.project(world(xyz)) for cam in CAMERAS], axis=1)
        np.testing.assert_allclose(triangulate(pixels), xyz, atol=1e-10)
        pixels[1, 1] = np.nan
        self.assertTrue(np.isnan(triangulate(pixels)[1]).all())

    def test_prediction_expires_and_never_contaminates_scores(self):
        cfg = replace(presets(VISION)["清晰基线"], duration=6, gap=1300)
        r = run(cfg)
        start = round(cfg.duration * cfg.fps * 0.44)
        self.assertTrue(r.predicted[2, start : start + 12].all())
        self.assertFalse(r.valid[2, start + 12 : start + 26].any())
        self.assertTrue(r.valid[:, start + 26].all())
        self.assertFalse(r.shared[start : start + 26].any())
        self.assertTrue(np.isnan(r.errors[:2, start : start + 26]).all())
        self.assertEqual(r.metrics[2]["predicted"], 12)
        np.testing.assert_allclose(r.metrics[2]["rmse"], np.sqrt(np.mean(r.errors[2, r.shared] ** 2)))

    def test_all_handeye_models_without_noise(self):
        for mount in ("wrist", "fixed"):
            for geometry in ("xyz", "anchored", "rotate"):
                with self.subTest(mount=mount, geometry=geometry):
                    r = run(Config(mode=CALIB, mount=mount, geometry=geometry, corners=0.0))
                    c = r.calibration
                    self.assertEqual(int(c["rank"]), 3 if geometry == "rotate" else 0)
                    self.assertFalse(r.shared[: r.cfg.samples].any())
                    self.assertTrue(r.shared[r.cfg.samples :].all())
                    for m in r.metrics:
                        self.assertLess(m["rmse"], 1e-4)
                        self.assertLess(m["rotation_deg"], 1e-4)
                        if geometry == "xyz":
                            self.assertIsNone(m["translation_u"])
                            self.assertIn("平移列留空", matrix_text(r))
                        else:
                            self.assertLess(m["translation_u"], 1e-4)
                    self.assertTrue(
                        np.allclose(c["estimates"][:, :3, :3], c["truth_x"][:3, :3], atol=1e-6)
                    )

    def test_image_extraction_across_mounts_and_pose_types(self):
        for mount in ("wrist", "fixed"):
            for geometry in ("xyz", "anchored", "rotate"):
                with self.subTest(mount=mount, geometry=geometry):
                    cfg = Config(
                        mode=CALIB,
                        samples=8,
                        source="image",
                        mount=mount,
                        geometry=geometry,
                        corners=0.0,
                        grain=15,
                        blur=1.0,
                        seed=99,
                    )
                    r = run(cfg)
                    delta = r.calibration["extracted"] - r.calibration["projected"]
                    self.assertGreater(float(np.linalg.norm(delta)), 0.0)
                    self.assertLess(float(np.sqrt(np.mean(delta**2))), 0.3)
                    np.testing.assert_allclose(r.observed, r.calibration["extracted"], atol=1e-12)
                    self.assertLess(r.metrics[0]["board_px"], 0.4)

    def test_direction_mark_handles_rotation_and_reflection(self):
        cfg = Config(
            mode=CALIB,
            geometry="rotate",
            mount="fixed",
            source="image",
            corners=0.0,
            grain=37,
            blur=1.7,
            samples=8,
        )
        _, _, cams, boards, truth, *_ = dataset(cfg)
        frame = render_board(inv(cams[8]) @ boards[8], cfg, 8)
        uv = truth[8].copy()
        for i in range(4):
            with self.subTest(quarter_turns=i):
                points = detect_board(np.ascontiguousarray(frame))
                np.testing.assert_allclose(points, uv, atol=1.25)
                mirrored = detect_board(np.ascontiguousarray(frame[:, ::-1]))
                np.testing.assert_allclose(mirrored[:, 0], frame.shape[1] - 1 - uv[:, 0], atol=1.25)
                np.testing.assert_allclose(mirrored[:, 1], uv[:, 1], atol=1.25)
            uv = np.column_stack([uv[:, 1], frame.shape[1] - 1 - uv[:, 0]])
            frame = np.rot90(frame)
        with self.assertRaisesRegex(ValueError, "朝向标记"):
            detect_board(cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB))
        with self.assertRaises(ValueError):
            detect_board(np.zeros_like(frame))

    def test_outliers_are_training_only_and_no_holdout_leakage(self):
        cfg = Config(mode=CALIB, geometry="anchored", outliers=20, corners=0.0)
        r = run(cfg)
        self.assertEqual(int(r.calibration["corrupt"].sum()), 4)
        self.assertFalse(r.calibration["corrupt"][cfg.samples :].any())
        self.assertLess(r.metrics[2]["rmse"], r.metrics[0]["rmse"])
        data = dataset(cfg)
        data[5][cfg.samples :] += 1.8
        with patch("stage_lab.handeye.dataset", return_value=data):
            changed = run(cfg)
        np.testing.assert_allclose(r.calibration["estimates"], changed.calibration["estimates"])
        self.assertNotEqual(changed.metrics[0]["rmse"], r.metrics[0]["rmse"])

    def test_cancellation_at_frame_boundaries(self):
        for cfg in (Config(), Config(mode=VISION), Config(mode=CALIB, source="image")):
            token = Event()

            def cancel(i, total):
                token.set()

            with self.assertRaises(Aborted):
                run(cfg, cancel, token)
            with self.assertRaises(Aborted):
                repeat(cfg, 3, stop=token)

    def test_scan_matched_seeds_and_statistics(self):
        r = run(Config(duration=6, delay=100, seed=999999))
        ticks = []
        data = scan(r, "delay", 3, lambda i, n: ticks.append(i / n))
        check_scan(data, r)
        self.assertEqual(data["seeds"], [999999, 0, 1])
        self.assertIn(100, data["axis"])
        self.assertEqual(ticks[-1], 1.0)
        self.assertTrue(np.all(np.diff(ticks) >= 0))
        means, std, count = series(data, "rmse")
        i = data["axis"].index(100)
        expected = np.array([[m["rmse"] for m in trial["metrics"]] for trial in repeat(r.cfg, 3)])
        np.testing.assert_allclose(means[i], expected.mean(axis=0))
        np.testing.assert_allclose(std[i], expected.std(axis=0, ddof=1))
        self.assertTrue((count == 3).all())
        self.assertNotIn("tilt", keys(Config(mode=CALIB)))
        self.assertNotIn("grain", keys(Config(mode=CALIB)))
        token = Event()
        token.set()
        with self.assertRaises(Aborted):
            scan(r, "delay", 1, stop=token)
        with self.assertRaises(ValueError):
            scan(r, "corners", 1)

    def test_failures_and_no_prediction_stay_missing(self):
        r = run(Config(mode=CALIB, samples=8))
        with patch("stage_lab.sweep.run", side_effect=ValueError("模拟角点提取失败")):
            data = scan(r, "corners", 1)
        check_scan(data, r)
        mean, sd, count = series(data, "rmse")
        self.assertEqual(int((count[:, 0] == 0).sum()), len(data["axis"]) - 1)
        self.assertTrue(np.isnan(mean[count == 0]).all())
        self.assertTrue(np.isnan(sd).all())
        changed = deepcopy(data)
        changed["rows"][data["axis"].index(0.25)][0]["rmse"][0] = 17.0
        with self.assertRaises(ValueError):
            check_scan(changed, r)

    def test_report_roundtrip_resumes_three_modes_and_scan(self):
        for cfg in (
            Config(duration=6),
            Config(mode=CALIB, samples=8),
            Config(mode=VISION, duration=6, grain=0, blur=0),
        ):
            with self.subTest(mode=cfg.mode), tempfile.TemporaryDirectory() as d:
                r = run(cfg)
                r.sweep = scan(r, keys(cfg)[0])
                view = dict(DEFAULTS, index=r.default_index(), board_zoom=False)
                shot = QImage(24, 24, QImage.Format_RGB32)
                shot.fill(0x16425C)
                dest = save_run(Path(d), r, view, shot)
                restored, saved, _ = open_run(dest / "实验回放.simlab")
                self.assertEqual(restored.cfg, cfg)
                self.assertEqual(saved, view)
                self.assertEqual(restored.sweep, r.sweep)
                np.testing.assert_allclose(restored.positions, r.positions, equal_nan=True)
                self.assertIn("单因素参数扫描", (dest / "实验报告.html").read_text(encoding="utf8"))
                self.assertEqual(
                    json.loads((dest / "结果摘要.json").read_text(encoding="utf8"))["参数扫描"], r.sweep
                )
                with (dest / "逐帧数据.csv").open(encoding="utf-8-sig", newline="") as fp:
                    rows = list(csv.reader(fp))
                    self.assertEqual(len(rows), cfg.count + 1)
                    self.assertEqual(len(set(map(len, rows))), 1)
                self.assertTrue((dest / "参数扫描.csv").is_file())
                if cfg.mode == CALIB:
                    self.assertIn("不可辨", (dest / "手眼矩阵.csv").read_text(encoding="utf-8-sig"))
                    with (dest / "棋盘角点.csv").open(encoding="utf-8-sig") as f:
                        self.assertEqual(len(f.readlines()), cfg.count * 35 + 1)

    def test_record_rejects_changed_binary_and_partial_writes(self):
        r = run(Config(duration=6))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "基础回放.simlab"
            write_run(path, r, DEFAULTS)
            self.assertEqual(startup_record([str(path)]), path.resolve())
            self.assertIsNone(startup_record(["other.txt"]))
            bad = path.with_name("损坏.simlab")
            with ZipFile(path) as src, ZipFile(bad, "w") as dst:
                for file in src.namelist():
                    raw = src.read(file)
                    if file == "truth.bin":
                        raw = bytes([raw[0] ^ 1]) + raw[1:]
                    dst.writestr(file, raw)
            with self.assertRaisesRegex(ValueError, "完整性"):
                open_run(bad)
            token = Event()

            def stop(i, n):
                if i == 1:
                    token.set()

            with self.assertRaises(Aborted):
                save_run(Path(d), r, DEFAULTS, QImage(), progress=stop, stop=token)
            self.assertEqual(set(Path(d).iterdir()), {path, bad})
