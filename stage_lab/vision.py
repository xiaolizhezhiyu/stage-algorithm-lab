"""两个固定教学视点。检测只访问灰度帧，真值仅用于合成和评分。"""

import cv2
import numpy as np

from .engine import PREDICTION_SECONDS, Result, reference, stopped

WIDTH, HEIGHT = 288, 166
ORIGIN = np.array([25.0, 95.0, 13.0])
# 与三维回放 Scene.move 采用相同的绘图方向和比例。
SHAPE = np.array([[0.39, 0, 0], [0, 0, 0.16], [0, -0.185, 0]])
INVERSE = np.linalg.inv(SHAPE)


def world(xyz):
    return np.asarray(xyz) @ SHAPE.T + ORIGIN


def relative(points):
    return (np.asarray(points) - ORIGIN) @ INVERSE.T


def unit(v):
    return v / np.linalg.norm(v)


def look(center, target, up=(0, 1, 0)):
    forward = unit(np.asarray(target, dtype=float) - center)
    right = unit(np.cross(forward, up))
    return np.column_stack((right, np.cross(forward, right), forward))


class Camera:
    def __init__(self, pos):
        self.center = np.array(pos, dtype=float)
        self.axes = look(self.center, ORIGIN)
        self.f = 265.0
        self.origin = np.array([(WIDTH - 1) / 2, (HEIGHT - 1) / 2])
        self.background = self.board()

    def project(self, xyz):
        parts = (np.asarray(xyz) - self.center) @ self.axes
        return self.origin + self.f * parts[..., :2] / parts[..., 2:3]

    def rays(self, uv):
        xy = (uv - self.origin) / self.f
        return np.column_stack((xy, np.ones(len(xy)))) @ self.axes.T

    def board(self):
        y, x = np.indices((HEIGHT, WIDTH))
        field = 38 + 16 * np.cos((x - WIDTH * 0.5) / 128) * np.cos((y - HEIGHT * 0.5) / 86)
        frame = field.astype(np.uint8)
        for i in range(-8, 9):
            for points in [
                np.array([[14 * i, 40, -100], [14 * i, 40, 120]]),
                np.array([[-120, 40, 14 * i], [120, 40, 14 * i]]),
            ]:
                # 视场外的线段由绘图库裁剪。
                local = (points - self.center) @ self.axes
                if local[:, 2].min() < 5:
                    continue
                ends = np.rint(self.project(points)).astype(int)
                cv2.line(frame, tuple(ends[0]), tuple(ends[1]), 59, 1, cv2.LINE_AA)
        for x in range(12, WIDTH, 22):
            for y in range(12, HEIGHT, 22):
                cv2.circle(frame, (x, y), 1, 70, -1)
        cv2.rectangle(frame, (4, 4), (WIDTH - 5, HEIGHT - 5), 73, 1)
        for x in range(10, WIDTH - 10, 10):
            cv2.line(frame, (x, HEIGHT - 6), (x, HEIGHT - (11 if x % 50 == 0 else 8)), 97, 1)
        return frame

    def frame(self, uv, cfg, rng, hidden):
        im = self.background.copy()
        center = tuple(np.rint(16 * (uv + rng.normal(0, cfg.jitter, 2))).astype(int))
        if not hidden:
            cv2.line(im, (center[0] + 15 * 16, -16), center, 83, 10, cv2.LINE_AA, 4)
            cv2.line(im, (center[0] + 15 * 16, -16), center, 108, 2, cv2.LINE_AA, 4)
            for radius, intensity in [(13, 17), (11, 106), (9, 37), (5, 244), (2, 255)]:
                cv2.circle(im, center, 16 * radius, intensity, -1, cv2.LINE_AA, 4)
        else:
            im[:] = 25
            im[::6, :] = 34
        if cfg.blur:
            im = cv2.GaussianBlur(im, (0, 0), cfg.blur)
        if cfg.grain:
            im = np.clip(
                im.astype(np.float32) + cfg.grain * rng.standard_normal(im.shape, dtype=np.float32),
                0,
                255,
            ).astype(np.uint8)
        return im


CAMERAS = (Camera((-55, 127, 116)), Camera((105, 127, 116)))


def triangulate(uv):
    """两条观测射线最近点的中点。输入 (帧, 相机, 像素 xy)。"""
    a, b = CAMERAS
    out = np.full((len(uv), 3), np.nan)
    visible = np.isfinite(uv).all(axis=(1, 2))
    if not visible.any():
        return out
    lines = uv[visible]
    d = a.rays(lines[:, 0])
    e = b.rays(lines[:, 1])
    sep = b.center - a.center
    dd = (d * d).sum(axis=1)
    ee = (e * e).sum(axis=1)
    de = (d * e).sum(axis=1)
    det = dd * ee - de * de
    m = d @ sep
    n = e @ sep
    ok = det > 1e-9
    denom = np.where(ok, det, 1.0)
    t = (m * ee - n * de) / denom
    u = (m * de - n * dd) / denom
    ok &= (t > 0) & (u > 0)
    points = 0.5 * (a.center + d * t[:, None] + b.center + e * u[:, None])
    points[~ok] = np.nan
    out[visible] = relative(points)
    return out


def centroid(im):
    """亮斑检测。位置、种子和模拟遮挡状态均不传入。"""
    mask = cv2.threshold(im, 140, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count < 2:
        return np.full(2, np.nan)
    valid = np.flatnonzero((stats[1:, 4] >= 15) & (stats[1:, 4] <= 160)) + 1
    if not len(valid):
        return np.full(2, np.nan)
    ind = valid[stats[valid, 4].argmax()]
    x, y, w, h, _ = stats[ind]
    roi = im[y : y + h, x : x + w].astype(float)
    mask = labels[y : y + h, x : x + w] == ind
    weights = np.where(mask, np.maximum(roi - 110, 0), 0.0)
    m = cv2.moments(weights)
    if m["m00"] <= 0:
        return np.full(2, np.nan)
    return np.array([x + m["m10"] / m["m00"], y + m["m01"] / m["m00"]])


def trackers(pairs, cfg):
    """四个像素分量使用同一时钟。一次配对缺失时只允许短时预测。"""
    step = 1.0 / cfg.fps
    out = np.full((3, len(pairs), 2, 2), np.nan)
    smooth = None
    state = None
    last = None
    transition = np.array([[1.0, step], [0.0, 1.0]])
    accel = np.array([0.5 * step**2, step])
    q = np.outer(accel, accel) * cfg.process**2
    var = cfg.measurement**2
    initial_cov = np.diag([var, 1600.0])
    cov = initial_cov
    for i, pair in enumerate(pairs):
        measurement = pair.ravel()
        valid = np.all(np.isfinite(pair))
        if last is not None and (i - last) / cfg.fps > PREDICTION_SECONDS + 1e-9:
            state = smooth = None
        if state is not None:
            state = transition @ state
            cov = transition @ cov @ transition.T + q
        if valid:
            out[0, i] = pair
            smooth = pair.copy() if smooth is None else cfg.alpha * pair + (1 - cfg.alpha) * smooth
            out[1, i] = smooth
            if state is None:
                state = np.stack([measurement, np.zeros(4)])
                cov = initial_cov
            else:
                gain = cov[:, 0] / (cov[0, 0] + var)
                state += np.outer(gain, measurement - state[0])
                # Joseph 形式保持协方差矩阵非负。
                correction = np.eye(2) - np.outer(gain, [1.0, 0.0])
                cov = correction @ cov @ correction.T + var * np.outer(gain, gain)
            last = i
        if state is not None:
            out[2, i] = state[0].reshape(2, 2)
    return out


def vision(cfg, progress=None, stop=None, keep_frames=True):
    t, truth = reference(cfg)
    xyz = world(truth)
    truth_uv = np.stack([cam.project(xyz) for cam in CAMERAS], axis=1)
    images = np.empty((len(t), 2, HEIGHT, WIDTH), dtype=np.uint8) if keep_frames else None
    observations = np.full_like(truth_uv, np.nan)
    rng = np.random.default_rng([cfg.seed, 86])
    missing = rng.random((len(t), 2)) < cfg.drop / 100.0
    start = round(cfg.duration * cfg.fps * 0.44)
    missing[start : start + cfg.gap // 50, 1] = True
    missing[0] = False
    for i in range(len(t)):
        stopped(stop)
        for j, cam in enumerate(CAMERAS):
            frame = cam.frame(
                truth_uv[i, j], cfg, np.random.default_rng([cfg.seed, i, j, 71]), missing[i, j]
            )
            observations[i, j] = centroid(frame)
            if images is not None:
                images[i, j] = frame
        if progress and i % 5 == 0:
            progress(i, len(t))
    stopped(stop)
    pixels = trackers(observations, cfg)
    xyz_est = np.stack([triangulate(lines) for lines in pixels])
    if progress:
        progress(len(t), len(t))
    return Result(
        cfg,
        t,
        truth,
        xyz_est,
        observations,
        frames=images,
        pixel_truth=truth_uv,
        pixel_est=pixels,
        missing=missing,
    )
