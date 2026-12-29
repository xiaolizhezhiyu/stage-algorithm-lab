"""合成棋盘格手眼实验。只处理本文件生成的虚拟姿态与角点。

G 是上方组件到基座的刚体变换，C 为板到相机。随动相机 H=G，固定相机
H=inv(G)，均满足 W=H X C。X、W 的真值只参与造数、误差评估和可视化。
"""

import math
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

from .board import detect_board
from .engine import Result, stopped
from .vision import look, relative, world

CW, CH = 384, 246
K = np.array([[252.0, 0.0, (CW - 1) / 2], [0.0, 252.0, (CH - 1) / 2], [0.0, 0.0, 1.0]])
SQUARE = 3.8
BOARD = np.array([[i * SQUARE, j * SQUARE, 0.0] for j in range(-2, 3) for i in range(-3, 4)])
OUTLINE = np.array([[x * SQUARE, y * SQUARE, 0.0] for x, y in [(-4, -3), (4, -3), (4, 3), (-4, 3)]])


def pose(r=None, t=None):
    p = np.eye(4)
    if r is not None:
        p[:3, :3] = r
    if t is not None:
        p[:3, 3] = np.asarray(t).reshape(3)
    return p


def inv(p):
    r = p[..., :3, :3].swapaxes(-2, -1)
    out = np.zeros_like(p)
    out[..., :3, :3] = r
    out[..., :3, 3:4] = -r @ p[..., :3, 3:4]
    out[..., 3, 3] = 1.0
    return out


def projected(c, pts=BOARD):
    coords = pts @ c[:3, :3].T + c[:3, 3]
    h = coords @ K.T
    if np.min(h[:, 2]) <= 1:
        raise ValueError("合成标定板位于视场之外。")
    return h[:, :2] / h[:, 2:3]


def axis_angle(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))))


def pnp(uv):
    ok, rv, t = cv2.solvePnP(
        BOARD, np.ascontiguousarray(uv, dtype=float), K, None, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok or not np.isfinite(t).all() or t[2, 0] <= 0:
        raise ValueError("虚拟角点无法恢复有效姿态，请降低观测噪声。")
    mat = pose(cv2.Rodrigues(rv)[0], t)
    return mat, float(np.sqrt(np.mean(np.sum((projected(mat) - uv) ** 2, axis=1))))


def dataset(cfg, stop=None):
    """产生训练和独立留出姿态。只有训练帧会加入可调比例的离群点。"""
    rng = np.random.default_rng([cfg.seed, 170])
    wrist = cfg.mount == "wrist"
    rx = cv2.Rodrigues(np.array([0.03, -0.12, 0.06]))[0]
    if wrist:
        fixed_board = np.array([10.0, 42.0, 1.0])
        center = world(np.zeros(3)) + np.array([-13.0, 17.0, -10.0])
        x = pose(look(center, fixed_board, (0, 0, -1)) @ rx, center - world(np.zeros(3)))
        w = pose(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]), fixed_board)
    else:
        center = np.array([8.0, 190.0, 55.0])
        x = pose(look(center, world(np.zeros(3)), (0, 0, -1)), center)
        w = pose(x[:3, :3] @ rx, [0.0, -1.0, 5.0])
    poses = []
    actual = []
    cams = []
    boards = []
    pixels = []
    for _ in range(cfg.count):
        stopped(stop)
        for attempt in range(180):
            xyz = rng.uniform(-1, 1, 3) * cfg.spread
            rv = rng.uniform(-1.0, 1.0, 3)
            rv = (
                rv
                / (max(np.linalg.norm(rv), 1.0))
                * math.radians(cfg.tilt if cfg.geometry == "rotate" else 0.0)
            )
            g = pose(cv2.Rodrigues(rv)[0], world(xyz))
            camera = g @ x if wrist else x
            board = w if wrist else g @ w
            c = inv(camera) @ board
            limits = projected(c, OUTLINE)
            if (limits > [11, 11]).all() and (limits < [CW - 12, CH - 12]).all():
                break
        else:
            raise ValueError("无法生成足够的可见姿态。请减小运动范围或转角。")
        poses.append(g)
        actual.append(xyz)
        cams.append(camera)
        boards.append(board)
        pixels.append(projected(c))
    uv = np.array(pixels)
    sample_rng = np.random.default_rng([cfg.seed, 171])
    seen = uv + sample_rng.normal(0, cfg.corners, uv.shape)
    bad = np.zeros(cfg.count, dtype=bool)
    bad[sample_rng.choice(cfg.samples, round(cfg.samples * cfg.outliers * 0.01), replace=False)] = True
    # 少数整帧关联偏移，PnP 的帧内残差未必能揭示这种错误。
    angle = sample_rng.uniform(0.0, 2 * np.pi, int(bad.sum()))
    seen[bad] += np.column_stack((np.cos(angle), np.sin(angle)))[:, None, :] * 12.0
    return np.array(poses), np.array(actual), np.array(cams), np.array(boards), uv, seen, bad, x, w


def align(a, b, weights):
    """带权正交 Procrustes 拟合 b_i=R a_i+s，要求非共线。"""
    weights = weights / np.sum(weights)
    ca, cb = weights @ a, weights @ b
    u, s, vt = np.linalg.svd(((a - ca) * weights[:, None]).T @ (b - cb))
    if s[1] < 1.0e-9:
        raise ValueError("采样点接近共线，映射方向无法唯一确定。")
    r = vt.T @ np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)]) @ u.T
    return r, cb - r @ ca


def translation_fit(a, b, method, seed):
    weights = np.ones(len(a))
    r, s = align(a, b, weights)
    if method == 1:
        for _ in range(12):
            err = np.linalg.norm(a @ r.T + s - b, axis=1)
            threshold = max(0.015, 1.5 * np.median(err))
            weights = np.minimum(1.0, threshold / np.maximum(err, 1.0e-12))
            r, s = align(a, b, weights)
    if method == 2:
        rng = np.random.default_rng([seed, 92])
        if len(a) <= 11:
            subsets = list(combinations(range(len(a)), 3))
        else:
            subsets = [rng.choice(len(a), 3, replace=False) for _ in range(150)]
        best = None
        for idx in subsets:
            ind = list(idx)
            try:
                rr, ss = align(a[ind], b[ind], np.ones(3))
            except ValueError:
                continue
            err = np.linalg.norm(a @ rr.T + ss - b, axis=1)
            score = (float(np.median(err)), float(np.percentile(err, 68)))
            if best is None or score < best[0]:
                best = (score, err)
        if best is None:
            raise ValueError("随机采样未找到非共线的三点组。")
        err = best[1]
        mask = err <= max(0.04, np.median(err) * 2.8)
        if mask.sum() < 3:
            mask[np.argsort(err)[:3]] = True
        weights = mask.astype(float)
        r, s = align(a, b, weights)
    return r, s, weights


def average_rotation(matrices):
    u, _, v = np.linalg.svd(matrices.mean(axis=0))
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ v)]) @ v


def gauge_rank(h):
    diff = h[1:, :3, :3] - h[0, :3, :3]
    return int(np.linalg.matrix_rank(diff.reshape(-1, 3), tol=1.0e-7))


def solve(h, ct, mode, seed, anchor=None):
    """求解器只接收训练姿态及 PnP 观测。anchor 仅在显式基准模式提供。"""
    rank = gauge_rank(h)
    if mode != "rotate":
        if rank:
            raise ValueError("纯平移模型不能接收转动样本。")
        # H 的转动恒定，a=C 平移，b=-R_H^T t_H，b=R_X a+t_X-R_H^T t_W。
        a = ct[:, :3, 3]
        b = -h[:, :3, 3] @ h[0, :3, :3]
        if mode == "anchored" and anchor is None:
            raise ValueError("没有提供已知的虚拟标板基准。")
        fits = []
        for idx in range(3):
            r, s, weights = translation_fit(a, b, idx, seed)
            # 在未定平移的情形只选内部规范原点用于计算残差，不输出该原点作为标定结果。
            tx = np.zeros(3) if anchor is None else s + h[0, :3, :3].T @ anchor
            tw = h[0, :3, :3] @ (tx - s)
            x = pose(r, tx)
            w = pose(average_rotation((h @ x @ ct)[:, :3, :3]), tw)
            fits.append((x, w, weights))
        return fits, rank
    if rank < 3:
        raise ValueError("转动约束不足，不能给出完整手眼变换。")
    fits = []
    for method in [cv2.CALIB_HAND_EYE_TSAI, cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_HORAUD]:
        r, t = cv2.calibrateHandEye(
            [p[:3, :3].copy() for p in h],
            [p[:3, 3].copy() for p in h],
            [p[:3, :3].copy() for p in ct],
            [p[:3, 3].copy() for p in ct],
            method=method,
        )
        if not np.isfinite(r).all() or not np.isfinite(t).all() or abs(np.linalg.det(r) - 1) > 1.0e-4:
            raise ValueError("这组虚拟转角或观测不足以稳定求解。请提高姿态多样性或减少噪声。")
        x = pose(r, t)
        joined = h @ x @ ct
        w = pose(average_rotation(joined[:, :3, :3]), joined[:, :3, 3].mean(axis=0))
        fits.append((x, w, np.ones(len(h))))
    return fits, rank


def calibrate(cfg, progress=None, stop=None):
    poses, actual, cams, boards, uv, seen, bad, x, w = dataset(cfg, stop)
    ct = []
    repro = []
    extracted = uv.copy()
    total = cfg.count * (2 if cfg.source == "image" else 1)
    if cfg.source == "image":
        for i, (camera, board_pose) in enumerate(zip(cams, boards)):
            stopped(stop)
            frame = render_board(inv(camera) @ board_pose, cfg, i)
            try:
                extracted[i] = detect_board(frame)
            except ValueError as exc:
                raise ValueError(
                    f"第 {i + 1} 组姿态未通过角点检查。{exc}\n请降低散焦模糊、灰度噪声或转角后再试。"
                ) from exc
            if progress:
                progress(i + 1, total)
        # 图像模式的观测基底来自检测值。只叠加配置要求的额外角点噪声和关联错位。
        seen = extracted + (seen - uv)
    for i, corners in enumerate(seen):
        stopped(stop)
        value, px = pnp(corners)
        ct.append(value)
        repro.append(px)
        if progress:
            progress(total - cfg.count + i + 1, total)
    ct = np.array(ct)
    wrist = cfg.mount == "wrist"
    h = poses if wrist else inv(poses)
    n = cfg.samples
    anchor = w[:3, 3] if cfg.geometry == "anchored" else None
    fits, rank = solve(h[:n], ct[:n], cfg.geometry, cfg.seed, anchor)
    position = []
    errors = []
    dist = []
    solutions = []
    weights = []
    for sol, board, conf in fits:
        stopped(stop)
        # 通过保留的姿态方向和当前观测反算三轴中心。求解时未使用留出帧。
        marker = (sol @ ct)[:, :3, 3]
        if wrist:
            estimate = board[:3, 3] - np.einsum("ijk,ik->ij", poses[:, :3, :3], marker)
        else:
            estimate = marker - poses[:, :3, :3] @ board[:3, 3]
        position.append(relative(estimate))
        errors.append(axis_angle(sol[:3, :3] @ x[:3, :3].T))
        dist.append(np.linalg.norm(sol[:3, 3] - x[:3, 3]) if cfg.geometry != "xyz" else np.nan)
        shown = sol.copy()
        if cfg.geometry == "xyz":
            shown[:3, 3] = np.nan
        solutions.append(shown)
        weights.append(conf)
    meta = dict(
        extracted=extracted,
        poses=poses,
        cameras=cams,
        boards=boards,
        projected=uv,
        corrupt=bad,
        measured=ct,
        reprojection=np.array(repro),
        rotation_error=np.array(errors),
        offset_error=np.array(dist),
        estimates=np.array(solutions),
        truth_x=x,
        weights=np.array(weights),
        rank=np.array(rank),
    )
    stopped(stop)
    if progress:
        progress(total, total)
    return Result(
        cfg,
        np.arange(cfg.count, dtype=float) / cfg.fps,
        actual,
        np.array(position),
        seen,
        calibration=meta,
    )


@lru_cache(maxsize=1)
def texture():
    tile = 40
    im = np.full((7 * tile, 9 * tile, 3), 225, np.uint8)
    for x in range(8):
        for y in range(6):
            corner = (20 + x * tile, 20 + y * tile)
            im[corner[1] : corner[1] + tile, corner[0] : corner[0] + tile] = 236 if (x + y) % 2 else 22
    cv2.circle(im, (39, 39), 9, (15, 174, 211), -1, cv2.LINE_AA)
    return im


def render_board(c, cfg, index):
    # 对棋盘纹理进行透视栅格化。超采样后降采样以减小锯齿导致的位置偏差。
    source = np.array([[19.5, 19.5], [339.5, 19.5], [339.5, 259.5], [19.5, 259.5]], np.float32)
    pts = projected(c, OUTLINE) * 2 + 0.5
    h = cv2.getPerspectiveTransform(source, pts.astype(np.float32))
    img = cv2.warpPerspective(
        texture(), h, (CW * 2, CH * 2), flags=cv2.INTER_LINEAR, borderValue=(18, 35, 48)
    )
    img = cv2.resize(img, (CW, CH), interpolation=cv2.INTER_AREA)
    if cfg is not None and cfg.source == "image":
        if cfg.blur:
            img = cv2.GaussianBlur(img, (0, 0), cfg.blur)
        if cfg.grain:
            rng = np.random.default_rng([cfg.seed, index, 973])
            img = np.clip(img.astype(np.float32) + rng.normal(0, cfg.grain, (CH, CW, 1)), 0, 255).astype(
                np.uint8
            )
    return img


def board_image(data, index, cfg=None):
    return render_board(inv(data["cameras"][index]) @ data["boards"][index], cfg, index)
