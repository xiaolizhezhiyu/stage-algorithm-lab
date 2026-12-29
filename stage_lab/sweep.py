"""单因素参数扫描。每档复用相同种子，组内共享输入，失败组保留原因。"""

from dataclasses import replace
from math import isfinite

import numpy as np

from .engine import CALIB, MOTION, VISION, run, stopped

LEVELS = {
    MOTION: {
        "delay": (0, 60, 120, 180, 240, 320, 400),
        "noise": (0.0, 0.35, 1.0, 2.0, 3.0, 5.0),
        "load": (0.0, 5.0, 10.0, 15.0, 20.0, 30.0),
        "kp": (1.0, 2.0, 4.8, 6.0, 8.0, 12.0),
        "ff": (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
    },
    VISION: {
        "gap": (0, 200, 450, 600, 900, 1500, 2500),
        "jitter": (0.0, 0.5, 1.35, 2.0, 3.0, 5.0),
        "grain": (0, 8, 15, 25, 37, 50),
        "drop": (0, 2, 5, 10, 20, 40),
        "alpha": (0.1, 0.25, 0.42, 0.6, 0.8, 1.0),
    },
    CALIB: {
        "corners": (0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0),
        "outliers": (0, 5, 10, 15, 20, 25),
        "spread": (10, 20, 30, 40, 60, 80),
        "tilt": (5, 10, 16, 20, 25),
        "blur": (0.0, 0.55, 1.0, 1.5, 2.0, 2.5, 3.5),
        "grain": (0, 8, 15, 25, 37, 50),
    },
}


def keys(cfg):
    options = list(LEVELS[cfg.mode])
    if cfg.mode == CALIB:
        if cfg.geometry != "rotate":
            options.remove("tilt")
        if cfg.source != "image":
            options.remove("blur")
            options.remove("grain")
    return options


def levels(cfg, key):
    if key not in keys(cfg):
        raise ValueError("当前实验条件不支持该扫描项。")
    return sorted(set(LEVELS[cfg.mode][key]) | {getattr(cfg, key)})


def metrics(cfg):
    if cfg.mode == VISION:
        return {
            "rmse": "共同帧位置 RMSE (%)",
            "coverage": "输出覆盖率 (%)",
            "rmse_available": "全部输出 RMSE (%)",
            "prediction_rmse": "仅预测 RMSE (%)",
        }
    if cfg.mode == CALIB:
        result = {
            "rmse": "验证位置 RMSE (u)",
            "rotation_deg": "旋转误差 (°)",
            "board_px": "角点重投影 RMSE (px)",
        }
        if cfg.geometry != "xyz":
            result["translation_u"] = "绝对平移误差 (u)"
        return result
    return {"rmse": "位置 RMSE (%)", "p95": "位置误差 P95 (%)", "peak": "峰值误差 (%)"}


def scan(result, key, count=1, progress=None, stop=None):
    cfg = result.cfg
    if count not in (1, 3, 5):
        raise ValueError("每档仅支持 1、3 或 5 组种子。")
    axis = levels(cfg, key)
    seeds = [(cfg.seed + j) % 1000000 for j in range(count)]
    data = {"key": key, "axis": axis, "seeds": seeds, "rows": []}
    total = len(axis) * count * 1000
    for i, value in enumerate(axis):
        slots = []
        for j, seed in enumerate(seeds):
            stopped(stop)
            point = replace(cfg, **{key: value, "seed": seed})
            start = (i * count + j) * 1000

            def report(done, size, start=start):
                if progress:
                    progress(start + round(1000 * done / size), total)

            try:
                trial = result if point == cfg else run(point, report, stop, keep_frames=False)
                slots.append({name: [m[name] for m in trial.metrics] for name in metrics(cfg)})
            except ValueError as exc:
                # 不能以零误差代替未识别的标板，或把失败档位从轴上移走。
                slots.append({"failure": str(exc)[:240]})
            report(1, 1)
        data["rows"].append(slots)
    stopped(stop)
    return data


def check_scan(data, result):
    """允许从任一已扫档位回放。自定义起点可能不在默认档位中。"""
    if data is None:
        return
    cfg = result.cfg
    if not isinstance(data, dict) or set(data) != {"key", "axis", "seeds", "rows"}:
        raise ValueError("扫描记录字段不完整。")
    key, axis, seeds, rows = (data[k] for k in ("key", "axis", "seeds", "rows"))
    if key not in keys(cfg) or not isinstance(axis, list) or not isinstance(rows, list):
        raise ValueError("扫描参数不匹配。")
    base = LEVELS[cfg.mode][key]
    if not len(base) <= len(axis) <= len(base) + 1 or len(rows) != len(axis):
        raise ValueError("扫描档位数量不正确。")
    for value in axis:
        replace(cfg, **{key: value})
    if axis != sorted(set(axis)) or not set(base) <= set(axis) or getattr(cfg, key) not in axis:
        raise ValueError("扫描档位不完整。")
    if (
        not isinstance(seeds, list)
        or len(seeds) not in (1, 3, 5)
        or any(type(s) is not int or s != (seeds[0] + j) % 1000000 for j, s in enumerate(seeds))
        or cfg.seed not in seeds
    ):
        raise ValueError("扫描种子顺序不正确。")
    for slots in rows:
        if not isinstance(slots, list) or len(slots) != len(seeds):
            raise ValueError("扫描组数不正确。")
        for entry in slots:
            if not isinstance(entry, dict):
                raise ValueError("扫描数据不完整。")
            if (
                set(entry) == {"failure"}
                and isinstance(entry["failure"], str)
                and 0 < len(entry["failure"]) <= 240
            ):
                continue
            if set(entry) != set(metrics(cfg)):
                raise ValueError("扫描指标不完整。")
            for name, values in entry.items():
                if not isinstance(values, list) or len(values) != 3:
                    raise ValueError("算法数量不正确。")
                for val in values:
                    if val is None and name == "prediction_rmse":
                        continue
                    if type(val) not in (int, float) or not isfinite(val) or not 0 <= val <= 1e7:
                        raise ValueError("扫描统计无效。")
                    if name == "coverage" and val > 100:
                        raise ValueError("覆盖率超出范围。")
    actual = rows[axis.index(getattr(cfg, key))][seeds.index(cfg.seed)]
    for metric in metrics(cfg):
        saved = np.array(actual.get(metric, []), dtype=float)
        expected = np.array([m[metric] for m in result.metrics], dtype=float)
        if saved.shape != expected.shape or not np.allclose(
            saved, expected, rtol=1e-6, atol=1e-8, equal_nan=True
        ):
            raise ValueError("扫描记录与当前实验不一致。")


def series(data, metric):
    """返回各档的均值、样本标准差、有效组数。缺失预测不作零值处理。"""
    groups = data["rows"]
    mean = np.full((len(groups), 3), np.nan)
    std = np.full_like(mean, np.nan)
    count = np.zeros_like(mean, dtype=int)
    for i, slots in enumerate(groups):
        for j in range(3):
            values = [e[metric][j] for e in slots if metric in e and e[metric][j] is not None]
            count[i, j] = len(values)
            if values:
                mean[i, j] = np.mean(values)
            if len(values) > 1:
                std[i, j] = np.std(values, ddof=1)
    return mean, std, count


def summary_rows(data, metric="rmse"):
    mean, std, count = series(data, metric)
    rows = []
    for i, val in enumerate(data["axis"]):
        complete = sum("failure" not in slot for slot in data["rows"][i])
        row = [f"{val:g}", f"{complete}/{len(data['seeds'])}"]
        for k in range(3):
            cell = "—" if not count[i, k] else f"{mean[i, k]:.4f}"
            if count[i, k] > 1:
                cell += f" ± {std[i, k]:.4f}"
            if 0 < count[i, k] < complete:
                cell += f" ({count[i, k]} 组)"
            row.append(cell)
        rows.append(row)
    return rows
