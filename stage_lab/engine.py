"""独立、可复现的三类教学实验。坐标是相对量，不接受设备命令或实机参数。"""

import math
from dataclasses import dataclass, replace

import numpy as np

SCHEMA = 1
MOTION, VISION, CALIB = "motion", "vision", "calib"
TITLES = {MOTION: "三轴轨迹跟踪", VISION: "双目视觉跟踪", CALIB: "手眼标定"}
NAMES = {
    MOTION: ("比例 P", "PID", "PID + 前馈"),
    VISION: ("直接质心", "指数平滑", "卡尔曼滤波"),
    CALIB: ("SVD", "Huber 加权", "RANSAC"),
}
OBSERVATIONS = {"synthetic": "合成角点", "image": "图像提取"}
MOUNTS = {"wrist": "随动相机 · 固定板", "fixed": "固定相机 · 随动板"}
GEOMETRY = {"xyz": "XYZ 纯平移", "anchored": "XYZ ＋已知基准", "rotate": "虚拟多轴旋转"}
PATHS = {"eight": "空间八字", "ellipse": "倾斜椭圆", "steps": "分段往返", "wave": "变频曲线"}
COLORS = ("#f8b462", "#b39aff", "#46e3cd")
TRUTH = "#d4e5f5"
XYZ = ("#66bbff", "#5adcc2", "#feb56e")
PREDICTION_SECONDS = 0.60
LIMITS = {
    "samples": (8, 60),
    "spread": (10, 80),
    "tilt": (5, 25),
    "corners": (0.0, 2.0),
    "outliers": (0, 25),
    "duration": (6, 24),
    "amplitude": (15, 85),
    "seed": (0, 999999),
    "delay": (0, 400),
    "noise": (0.0, 5.0),
    "load": (0.0, 30.0),
    "kp": (0.0, 16.0),
    "ki": (0.0, 14.0),
    "kd": (0.0, 1.2),
    "ff": (0.0, 1.5),
    "jitter": (0.0, 5.0),
    "grain": (0, 50),
    "blur": (0.0, 3.5),
    "gap": (0, 2500),
    "drop": (0, 40),
    "alpha": (0.05, 1.0),
    "process": (5.0, 700.0),
    "measurement": (0.1, 6.0),
}
COUNTS = {
    "samples",
    "spread",
    "tilt",
    "outliers",
    "duration",
    "amplitude",
    "seed",
    "delay",
    "grain",
    "gap",
    "drop",
}


class Aborted(Exception):
    """一次计算在完整采样点之间取消。"""


@dataclass(frozen=True)
class Config:
    mode: str = MOTION
    path: str = "eight"
    duration: int = 12
    amplitude: int = 64
    seed: int = 42
    delay: int = 60
    noise: float = 0.35
    load: float = 5.0
    kp: float = 4.8
    ki: float = 2.2
    kd: float = 0.14
    ff: float = 1.0
    jitter: float = 1.35
    grain: int = 15
    blur: float = 1.0
    gap: int = 450
    drop: int = 2
    alpha: float = 0.42
    process: float = 145.0
    measurement: float = 1.5
    mount: str = "wrist"
    geometry: str = "xyz"
    samples: int = 20
    spread: int = 60
    tilt: int = 16
    corners: float = 0.25
    outliers: int = 0
    source: str = "synthetic"

    def __post_init__(self):
        if self.mode not in TITLES or self.path not in PATHS:
            raise ValueError("未识别的实验类型或轨迹。")
        if self.source not in OBSERVATIONS:
            raise ValueError("不支持的角点来源。")
        if self.mount not in MOUNTS or self.geometry not in GEOMETRY:
            raise ValueError("相机或运动条件无效。")
        for key, (lo, hi) in LIMITS.items():
            v = getattr(self, key)
            if (
                type(v) not in (int, float)
                or not math.isfinite(v)
                or not lo <= v <= hi
                or (key in COUNTS and type(v) is not int)
            ):
                raise ValueError(f"实验参数 {key} 超出有效范围。")
        if self.delay % 20 or self.gap % 50:
            raise ValueError("延迟或遮挡时长与采样周期不匹配。")

    @property
    def fps(self):
        return {MOTION: 50, VISION: 20, CALIB: 2}[self.mode]

    @property
    def count(self):
        return (
            self.samples + max(4, (self.samples + 3) // 4)
            if self.mode == CALIB
            else self.fps * self.duration + 1
        )

    def params(self):
        common = ("mode", "path", "duration", "amplitude", "seed")
        active = (
            ("delay", "noise", "load", "kp", "ki", "kd", "ff")
            if self.mode == MOTION
            else ("jitter", "grain", "blur", "gap", "drop", "alpha", "process", "measurement")
        )
        if self.mode == CALIB:
            common = ("mode", "seed")
            active = ("geometry", "mount", "source", "samples", "spread", "tilt", "corners", "outliers")
            if self.source == "image":
                active += ("grain", "blur")
        return {k: getattr(self, k) for k in common + active}


def presets(mode):
    base = Config(mode=mode)
    if mode == CALIB:
        return {
            "三轴可辨性": base,
            "棋盘图像检测": replace(
                base, source="image", geometry="anchored", corners=0.0, grain=8, blur=0.55
            ),
            "固定相机图像标定": replace(
                base, source="image", mount="fixed", geometry="rotate", corners=0.0, grain=8, blur=0.55
            ),
            "已知安装基准": replace(base, geometry="anchored"),
            "多轴手眼求解": replace(base, geometry="rotate"),
            "固定相机": replace(base, mount="fixed", geometry="rotate"),
            "异常观测": replace(base, geometry="anchored", outliers=15),
            "无噪声验证": replace(base, geometry="rotate", corners=0.0),
        }
    if mode == MOTION:
        return {
            "综合跟踪": base,
            "无噪声基线": replace(base, delay=0, noise=0.0, load=0.0),
            "延迟与振荡": replace(base, delay=240, noise=0.8, load=8.0, kp=6.0),
            "分段换向": replace(base, path="steps", delay=40, load=4.0),
            "快速变频": replace(base, path="wave", duration=10, amplitude=52),
        }
    return {
        "噪声与短遮挡": base,
        "清晰基线": replace(base, jitter=0.0, grain=0, blur=0.0, gap=0, drop=0),
        "强噪声": replace(base, jitter=2.8, grain=37, blur=1.7, gap=0, drop=0),
        "长遮挡与丢帧": replace(base, gap=1300, drop=7),
        "快速变向": replace(base, path="wave", duration=10, amplitude=55, gap=250),
    }


def reference(cfg):
    t = np.arange(cfg.count, dtype=float) / cfg.fps
    u = t / cfg.duration
    a = 2 * np.pi * u
    if cfg.path == "eight":
        arr = np.column_stack((np.sin(a), 0.74 * np.sin(2 * a), 0.58 * np.sin(a) * np.sin(2 * a)))
    elif cfg.path == "ellipse":
        arr = np.column_stack((np.sin(a), 0.82 * np.cos(a), 0.6 * np.sin(a + 0.6)))
    elif cfg.path == "wave":
        b = a * (0.55 + 1.35 * u)
        arr = np.column_stack((0.92 * np.sin(b), 0.66 * np.sin(b * 1.4), 0.52 * np.sin(b * 0.8)))
    else:
        knots = np.array(
            [
                [0, 0, 0],
                [0.87, -0.33, 0.43],
                [-0.58, 0.82, -0.42],
                [0.26, 0.18, 0.77],
                [-0.78, -0.62, 0.12],
                [0, 0, 0],
            ]
        )
        arr = np.zeros((len(t), 3))
        for i in range(5):
            f = np.clip((u - i * 0.19 - 0.035) / 0.105, 0.0, 1.0)
            arr += np.outer(f * f * (3.0 - 2.0 * f), knots[i + 1] - knots[i])
    return t, arr * cfg.amplitude


@dataclass
class Result:
    cfg: Config
    t: np.ndarray
    truth: np.ndarray
    positions: np.ndarray
    # 与真值分开存放算法实际见到的输入和估计值。
    observed: np.ndarray
    drive: np.ndarray = None
    frames: np.ndarray = None
    pixel_truth: np.ndarray = None
    pixel_est: np.ndarray = None
    missing: np.ndarray = None
    calibration: dict = None
    sweep: dict = None

    def __post_init__(self):
        self.valid = np.isfinite(self.positions).all(axis=2)
        self.residual = self.positions - self.truth[None, :, :]
        if self.cfg.mode == CALIB:
            from .vision import SHAPE

            self.residual = self.residual * np.linalg.norm(SHAPE, axis=0)
        self.errors = np.linalg.norm(self.residual, axis=2)
        self.shared = self.valid.all(axis=0)
        if self.cfg.mode == CALIB:
            self.shared[: self.cfg.samples] = False
        self.predicted = np.zeros_like(self.valid)
        self.pixel_errors = None
        if self.cfg.mode == VISION:
            self.detected = np.isfinite(self.observed).all(axis=(1, 2))
            self.shared &= self.detected
            self.predicted = self.valid & ~self.detected[None, :]
            self.pixel_errors = np.sqrt(
                np.mean(np.sum((self.pixel_est - self.pixel_truth[None, :, :, :]) ** 2, axis=3), axis=2)
            )
        if not np.any(self.shared):
            raise ValueError("没有共同有效样本。请降低噪声、模糊或丢帧率。")
        self.metrics = [self.measure(i) for i in range(3)]

    @property
    def names(self):
        if self.cfg.mode == CALIB and self.cfg.geometry == "rotate":
            return ("Tsai", "Park", "Horaud")
        return NAMES[self.cfg.mode]

    def measure(self, k):
        common = self.errors[k, self.shared]
        valid = self.errors[k, self.valid[k]]
        stats = {
            "rmse": rms(common),
            "mae": float(common.mean()),
            "peak": float(common.max()),
            "p95": float(np.percentile(common, 95)),
            "coverage": float(np.mean(self.valid[k]) * 100),
            "rmse_available": rms(valid),
            "common_count": int(self.shared.sum()),
            "count": len(self.t),
            "predicted": int(self.predicted[k].sum()),
        }
        for i, ax in enumerate("xyz"):
            stats["rmse_" + ax] = rms(self.residual[k, self.shared, i])
        if self.cfg.mode == CALIB:
            cal = self.calibration
            stats.update(
                rotation_deg=float(cal["rotation_error"][k]),
                translation_u=float(cal["offset_error"][k]) if self.cfg.geometry != "xyz" else None,
                train_rmse=rms(self.errors[k, : self.cfg.samples]),
                board_px=rms(cal["reprojection"][self.cfg.samples :]),
                rank=int(cal["rank"]),
            )
        if self.pixel_errors is not None:
            stats["pixel_rmse"] = rms(self.pixel_errors[k, self.shared])
            stats["detected"] = int(self.detected.sum())
            stats["prediction_rmse"] = (
                rms(self.errors[k, self.predicted[k]]) if self.predicted[k].any() else None
            )
        return stats

    def default_index(self):
        if self.cfg.mode == CALIB:
            return self.cfg.samples
        if self.cfg.mode == VISION:
            target = int(0.44 * self.cfg.duration * self.cfg.fps)
            if self.cfg.gap:
                return min(target + min(self.cfg.gap // 100, 7), len(self.t) - 1)
        return int(0.33 * (len(self.t) - 1))


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def stopped(stop):
    if stop is not None and stop.is_set():
        raise Aborted()


def motion(cfg, progress=None, stop=None):
    """同一输入噪声、扰动和速度对象，闭环各自独立。指令仅为无量纲仿真变量。"""
    t, ref = reference(cfg)
    dt = 1.0 / cfg.fps
    rng = np.random.default_rng(cfg.seed)
    noise = rng.normal(0, cfg.noise, ref.shape)
    # 一段偏载与较弱的周期扰动，三种方法逐样本共用。
    phase = t / cfg.duration
    bias = cfg.load * (
        np.outer(((phase >= 0.29) & (phase < 0.72)).astype(float), [1.0, -0.62, 0.42])
        + 0.24 * np.sin(2 * np.pi * phase[:, None] * [2.0, 3.0, 1.0])
    )
    pos = np.empty((3, len(t), 3))
    observed = np.empty_like(pos)
    drive = np.zeros_like(pos)
    pos[:, 0] = ref[0]
    lag = cfg.delay // 20
    vel = np.zeros((3, 3))
    d_meas = np.zeros_like(vel)
    integral = np.zeros_like(vel)
    # 三轴共用标量控制参数，各自有不同的虚拟时间常数。
    tau = np.array([0.105, 0.125, 0.145])
    amax = np.array([245.0, 215.0, 190.0])
    vmax = np.array([88.0, 80.0, 70.0])
    for i in range(len(t)):
        if i % 20 == 0:
            stopped(stop)
            if progress:
                progress(i, len(t))
        measured = pos[:, i] + noise[i]
        observed[:, i] = measured
        err = ref[i] - measured
        if i:
            rate = (measured - observed[:, i - 1]) / dt
            d_meas += dt / (0.085 + dt) * (rate - d_meas)
        servo = cfg.kp * err
        servo[1:] -= cfg.kd * d_meas[1:]
        if i:
            servo[2] += cfg.ff * (ref[i] - ref[i - 1]) / dt
        trial = np.clip(integral[1:] + cfg.ki * dt * err[1:], -42.0, 42.0)
        # 条件积分，避免在饱和时积累同方向偏差。
        freeze = (np.abs(servo[1:] + trial) > vmax) & ((servo[1:] + trial) * err[1:] > 0)
        integral[1:] = np.where(freeze, integral[1:], trial)
        drive[:, i] = np.clip(servo + integral, -vmax, vmax)
        if i == len(t) - 1:
            break
        command = drive[:, i - lag] if i >= lag else np.zeros_like(vel)
        acc = np.clip((command + bias[i] - vel) / tau, -amax, amax)
        new_vel = np.clip(vel + acc * dt, -vmax, vmax)
        nxt = pos[:, i] + 0.5 * (vel + new_vel) * dt
        pos[:, i + 1] = np.clip(nxt, -100.0, 100.0)
        vel = np.where((np.abs(nxt) >= 100) & (new_vel * nxt > 0), 0.0, new_vel)
    stopped(stop)
    if progress:
        progress(len(t), len(t))
    return Result(cfg, t, ref, pos, observed, drive=drive)


def run(cfg, progress=None, stop=None, keep_frames=True):
    if cfg.mode == MOTION:
        return motion(cfg, progress, stop)
    if cfg.mode == CALIB:
        from .handeye import calibrate

        return calibrate(cfg, progress, stop)
    from .vision import vision

    return vision(cfg, progress, stop, keep_frames)


def repeat(cfg, n, progress=None, stop=None):
    """有限组独立种子，每组复用同一套输入。只返回汇总和原始分组指标。"""
    if n not in (3, 5, 10, 20):
        raise ValueError("重复次数不支持。")
    output = []
    for index in range(n):
        seed = (cfg.seed + index) % 1000000
        stopped(stop)

        def report(i, total, index=index):
            # 不同实验的阶段数不同，整批统一使用固定分母。
            if progress:
                progress(index * 1000 + round(1000 * i / total), n * 1000)

        trial = run(replace(cfg, seed=seed), report, stop, False)
        stopped(stop)
        output.append({"seed": seed, "metrics": trial.metrics})
    return output
