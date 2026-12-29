"""算法实验室离线回归测试。只使用合成数据。"""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from stage_lab.engine import CALIB, MOTION, VISION, Config, repeat, run
from stage_lab.store import open_run, write_run


class AlgorithmLabTests(unittest.TestCase):
    def test_all_three_engines_produce_metrics(self):
        for cfg in (Config(mode=MOTION), Config(mode=VISION), Config(mode=CALIB)):
            result = run(cfg)
            self.assertEqual(len(result.metrics), 3)
            self.assertEqual(result.positions.shape, (3, cfg.count, 3))
            self.assertTrue(np.isfinite(result.errors[:, result.shared]).all())

    def test_handeye_image_extraction_fixed_rotation(self):
        cfg = replace(
            Config(mode=CALIB),
            source="image",
            mount="fixed",
            geometry="rotate",
            corners=0.0,
            grain=8,
            blur=0.55,
        )
        result = run(cfg)
        self.assertEqual(result.calibration["extracted"].shape, (cfg.count, 35, 2))
        self.assertLess(float(result.metrics[0]["board_px"]), 1.0)
        self.assertEqual(int(result.metrics[0]["rank"]), 3)

    def test_pure_translation_reports_unobservable_offset(self):
        result = run(Config(mode=CALIB))
        self.assertIsNone(result.metrics[0]["translation_u"])
        self.assertTrue(np.isnan(result.calibration["offset_error"]).all())
        self.assertTrue(np.isnan(result.calibration["estimates"][:, :3, 3]).all())

    def test_repeat_uses_contiguous_seeds(self):
        cfg = replace(Config(mode=MOTION), duration=6)
        batch = repeat(cfg, 3)
        self.assertEqual([item["seed"] for item in batch], [cfg.seed, cfg.seed + 1, cfg.seed + 2])
        self.assertEqual(len(batch[0]["metrics"]), 3)

    def test_simlab_round_trip_and_tamper_detection(self):
        result = run(replace(Config(mode=VISION), duration=6))
        view = dict(
            index=0,
            which=2,
            quantity=0,
            speed=1.0,
            focus=False,
            rays=True,
            traces=True,
            overlay=True,
            plane=0,
            view=[-24.0, 20.0, 1.0],
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "roundtrip.simlab"
            write_run(path, result, view)
            restored, restored_view, _ = open_run(path)
            np.testing.assert_allclose(restored.truth, result.truth)
            self.assertEqual(restored_view, view)
            tampered = Path(folder) / "tampered.simlab"
            with ZipFile(path) as source, ZipFile(tampered, "w", compression=ZIP_DEFLATED) as target:
                for item in source.infolist():
                    payload = source.read(item.filename)
                    if item.filename == "record.json":
                        outer = json.loads(payload.decode("utf8"))
                        outer["sha256"] = "0" * 64
                        payload = json.dumps(outer, ensure_ascii=False, separators=(",", ":")).encode(
                            "utf8"
                        )
                    target.writestr(item, payload)
            # 修改元数据摘要必须被校验拒绝，不能静默打开一份篡改记录。
            with self.assertRaises(ValueError):
                open_run(tampered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
