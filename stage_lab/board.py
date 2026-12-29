"""从合成相机的 RGB 像素检测带白边和青色方向点的 8 × 6 棋盘。"""

import cv2
import numpy as np

# 标板先矫正至正视图。固定尺寸可限制噪声帧的搜索开销。
TILE = 24
WIDTH, HEIGHT = 9 * TILE, 7 * TILE
BOUNDARY = np.float32([[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]]) - 0.5
Y, X = np.mgrid[1:7, 1:9]
LIGHT = (X + Y) % 2 == 1
GRID = np.float32([(x + 0.5, y + 0.5) for y in range(1, 6) for x in range(1, 8)]) * TILE - 0.5


def outline(gray):
    """白边在暗背景上构成最大四边形。保留轮廓顶点的环绕顺序。"""
    smooth = cv2.GaussianBlur(gray, (5, 5), 0.9)
    for threshold in (111, 92, 133):
        mask = cv2.threshold(smooth, threshold, 255, cv2.THRESH_BINARY)[1]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        border = cv2.convexHull(max(contours, key=cv2.contourArea))
        if cv2.contourArea(border) < 500:
            continue
        quad = cv2.approxPolyDP(border, 0.026 * cv2.arcLength(border, True), True)
        if len(quad) != 4:
            continue
        vertices = quad.reshape(4, 2).astype(np.float32)
        if np.min(np.linalg.norm(vertices - np.roll(vertices, 1, axis=0), axis=1)) < 24:
            continue
        yield vertices


def direction_mark(frame):
    """用色差信号定位标记，排除白边、暗背景与灰度噪声。"""
    r, g, b = cv2.split(frame)
    chroma = np.minimum(cv2.subtract(b, r), cv2.subtract(g, r))
    # 背景蓝红相差 30，但绿红仅相差 17。青色方向点的两项同时较大。
    _, _, stats, centers = cv2.connectedComponentsWithStats((chroma > 29).astype(np.uint8), 8)
    if len(stats) <= 1:
        raise ValueError("未找到青色朝向标记。")
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[idx, cv2.CC_STAT_AREA] < 3:
        raise ValueError("青色朝向标记过小。")
    return centers[idx]


def rectified(gray, mark):
    """检查黑白格排列，从两个可能的行列方向选出 8 × 6 朝向。"""
    for vertices in outline(gray):
        nearest = np.argmin(np.linalg.norm(vertices - mark, axis=1))
        adjacent = np.roll(vertices, -nearest, axis=0)
        for order in ([0, 1, 2, 3], [0, 3, 2, 1]):
            mat = cv2.getPerspectiveTransform(adjacent[order], BOUNDARY)
            uv = cv2.perspectiveTransform(mark.reshape(1, 1, 2), mat).ravel()
            if np.linalg.norm(uv - (TILE - 0.5)) > TILE * 0.52:
                continue
            view = cv2.warpPerspective(gray, mat, (WIDTH, HEIGHT), flags=cv2.INTER_CUBIC)
            # 在每个方格的中心小区域取均值，方向标记所在的第一个格子除外。
            means = cv2.boxFilter(view, cv2.CV_32F, (11, 11))[Y * TILE, X * TILE]
            light, dark = np.median(means[LIGHT]), np.median(means[~LIGHT])
            threshold = (light + dark) * 0.5
            consistent = np.where(LIGHT, means - threshold, threshold - means)
            if light - dark >= 48 and np.percentile(consistent.ravel()[1:], 5) > 8:
                return view, mat
    raise ValueError("未识别到完整白边和 8 × 6 黑白方格。")


def saddle_points(view, sigma=6.0):
    """在棋盘鞍点的两个方向做高斯导数相关，并在局部峰值处拟合亚像素位置。"""
    axis = np.arange(-13, 14, dtype=np.float32)
    kernel = axis * np.exp(-0.5 * (axis / sigma) ** 2)
    kernel /= np.abs(kernel).sum()
    response = cv2.sepFilter2D(view, cv2.CV_32F, kernel, kernel)
    # 交替的黑白格给出响应极性。搜索与真值投影、相机姿态无关。
    pol = np.where(np.arange(len(GRID)) % 2, 1, -1).astype(np.float32)
    offsets = np.arange(-8, 8)
    xs, ys = np.rint(GRID).astype(int).T
    search = (
        response[ys[:, None, None] + offsets[None, :, None], xs[:, None, None] + offsets[None, None, :]]
        * pol[:, None, None]
    )
    iy, ix = np.unravel_index(search.reshape(len(GRID), -1).argmax(axis=1), search.shape[1:])
    x, y = xs + offsets[ix], ys + offsets[iy]
    center = response[y, x] * pol
    if np.min(center) < 8 or np.median(center) < 20:
        raise ValueError("角点响应太弱，无法定位全部内角点。")

    def peak(a, b):
        den = 2 * (2 * center - (a + b) * pol)
        return np.clip((b - a) * pol / np.maximum(den, 1e-6), -0.5, 0.5)

    return np.float32(
        np.column_stack(
            (
                x + peak(response[y, x - 1], response[y, x + 1]),
                y + peak(response[y - 1, x], response[y + 1, x]),
            )
        )
    )


def detect_board(frame):
    """仅依赖画面、格数和方向标记，不接收姿态、随机种子或投影真值。"""
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
    ):
        raise ValueError("标板画面应为 RGB 图像。")
    mark = direction_mark(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    view, transform = rectified(gray, mark)
    # 根据像素高频分量估计噪声水平，允许高噪声棋盘使用更宽的滤波核。
    residual = cv2.absdiff(gray, cv2.GaussianBlur(gray, (5, 5), 1.0))
    sigma = float(np.clip(4.25 + np.median(residual) / 6, 4.25, 7.5))
    corners = saddle_points(view, sigma)
    # 搜索窗小于半格。用实测鞍点的对角明暗检查拒绝缺失角点。
    smooth = cv2.GaussianBlur(view, (5, 5), 1.15)
    if not np.isfinite(corners).all() or np.max(np.linalg.norm(corners - GRID, axis=1)) > TILE * 0.47:
        raise ValueError("内角点位置不稳定。")
    xx, yy = np.rint(corners).astype(int).T
    field = cv2.boxFilter(smooth, cv2.CV_32F, (7, 7))
    delta = 8
    diag = (
        field[yy - delta, xx - delta]
        + field[yy + delta, xx + delta]
        - field[yy + delta, xx - delta]
        - field[yy - delta, xx + delta]
    ) * 0.5
    contrast = diag * np.where(np.arange(35) % 2, 1, -1)
    if np.min(contrast) < 12 or np.median(contrast) < 40:
        raise ValueError("部分角点的黑白对比度不足。")
    # 用平面单应性检查 35 个独立测量值的几何一致性，输出保留测量残差。
    fitted = cv2.findHomography(GRID, corners, 0)[0]
    if fitted is None:
        raise ValueError("棋盘格几何退化。")
    reproj = cv2.perspectiveTransform(GRID[:, None], fitted)[:, 0]
    if np.max(np.linalg.norm(reproj - corners, axis=1)) > TILE * 0.28:
        raise ValueError("角点排列与平面棋盘不一致。")
    xy = cv2.perspectiveTransform(corners[:, None], np.linalg.inv(transform))[:, 0]
    return np.ascontiguousarray(xy, dtype=float)
