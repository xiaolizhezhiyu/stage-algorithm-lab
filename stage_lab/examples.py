"""Built-in experiments are deterministic and contain no recordings from users."""

import sys
from pathlib import Path

from .engine import CALIB, MOTION, TITLES, VISION, presets, run, stopped
from .store import DEFAULTS, open_run
from .sweep import scan

# Same randomized input at every level. Each algorithm sees the same observation.
CASES = {
    MOTION: ("综合跟踪", "delay", "控制延迟 · 三轴跟踪"),
    VISION: ("噪声与短遮挡", "gap", "右目遮挡 · 双目跟踪"),
    CALIB: ("固定相机图像标定", "corners", "棋盘图像 · 手眼标定"),
}


def base_folder():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def example_path(mode, folder=None):
    directory = Path(folder) if folder is not None else base_folder() / "examples"
    return directory / f"{list(TITLES).index(mode) + 1:02d} {TITLES[mode]}.simlab"


def generate(mode, progress=None, stop=None):
    """Run one of three curated examples, including a matched three-seed sweep."""
    name, key, _ = CASES[mode]
    cfg = presets(mode)[name]

    def phase(start, span):
        if progress is None:
            return None
        return lambda i, n: progress(start + round(i * span / n), 1000)

    result = run(cfg, phase(0, 50), stop)
    result.sweep = scan(result, key, 3, phase(50, 950), stop)
    stopped(stop)
    view = dict(DEFAULTS, index=result.default_index(), board_zoom=True)
    return result, view, None


def example(mode, progress=None, stop=None):
    """Use a bundled sample if present. Fresh source checkouts compute on demand."""
    source = example_path(mode)
    if source.is_file():
        payload = open_run(source, progress, stop)
        if payload[0].cfg.mode != mode:
            raise ValueError("示例类型与当前页面不匹配。")
        return payload
    return generate(mode, progress, stop)
