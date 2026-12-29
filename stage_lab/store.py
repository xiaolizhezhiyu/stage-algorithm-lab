"""可移植、无可执行对象的实验包和离线图文报告。"""

import csv
import hashlib
import json
import math
import tempfile
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np

from .controls import FIELDS
from .engine import (
    CALIB,
    MOTION,
    SCHEMA,
    TITLES,
    VISION,
    Config,
    Result,
    stopped,
)
from .info import brief
from .report import report
from .sweep import check_scan
from .sweep import metrics as scan_metrics

MAX_ARCHIVE = 84 * 1024 * 1024
DEFAULTS = dict(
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


def dumps(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf8")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def objects(cfg):
    n = cfg.count
    shapes = {"t": (n,), "truth": (n, 3), "positions": (3, n, 3)}
    if cfg.mode == MOTION:
        shapes.update(observed=(3, n, 3), drive=(3, n, 3))
    elif cfg.mode == VISION:
        from .vision import HEIGHT, WIDTH

        shapes.update(
            observed=(n, 2, 2),
            pixel_truth=(n, 2, 2),
            pixel_est=(3, n, 2, 2),
            missing=(n, 2),
            frames=(n, 2, HEIGHT, WIDTH),
        )
    else:
        shapes.update(observed=(n, 35, 2))
        for k, shape in dict(
            extracted=(n, 35, 2),
            poses=(n, 4, 4),
            cameras=(n, 4, 4),
            boards=(n, 4, 4),
            projected=(n, 35, 2),
            corrupt=(n,),
            measured=(n, 4, 4),
            reprojection=(n,),
            rotation_error=(3,),
            offset_error=(3,),
            estimates=(3, 4, 4),
            truth_x=(4, 4),
            weights=(3, cfg.samples),
            rank=(),
        ).items():
            shapes["cal_" + k] = shape
    return shapes


def dtype(name):
    return np.dtype(
        "u1"
        if name == "frames"
        else "?"
        if name in ("missing", "cal_corrupt")
        else "<i8"
        if name == "cal_rank"
        else "<f8"
    )


def write_run(dest, r, display, batch=None, stop=None):
    validate_view(display, r.cfg)
    validate_batch(batch, r)
    check_scan(r.sweep, r)
    meta = {
        "type": "offline-stage-study",
        "schema": SCHEMA,
        "config": asdict(r.cfg),
        "view": display,
        "batch": batch,
        "sweep": r.sweep,
        "data": {},
    }
    with ZipFile(dest, "x", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for k, shape in objects(r.cfg).items():
            stopped(stop)
            value = r.calibration[k[4:]] if k.startswith("cal_") else getattr(r, k)
            arr = np.asarray(value, dtype=dtype(k))
            if arr.shape != shape:
                raise ValueError("实验数据不完整，不能保存。")
            raw = arr.tobytes(order="C")
            meta["data"][k] = digest(raw)
            z.writestr(k + ".bin", raw)
        z.writestr("record.json", dumps({"snapshot": meta, "sha256": digest(dumps(meta))}))


def validate_view(view, cfg):
    if not isinstance(view, dict) or set(view) - {"board_zoom"} != set(DEFAULTS):
        raise ValueError("回放视图缺少字段。")
    if type(view.get("board_zoom", True)) is not bool:
        raise ValueError("标板缩放选项不正确。")
    for key, limit in [
        ("index", cfg.count),
        ("which", 3),
        ("plane", 3),
        ("quantity", {MOTION: 10, VISION: 8, CALIB: 5}[cfg.mode]),
    ]:
        if type(view[key]) is not int or not 0 <= view[key] < limit:
            raise ValueError("回放位置或曲线编号不合法。")
    if any(type(view[k]) is not bool for k in ("focus", "rays", "traces", "overlay")):
        raise ValueError("视图选项不正确。")
    if type(view["speed"]) not in (int, float) or view["speed"] not in (0.25, 0.5, 1.0, 1.5, 2.0, 4.0):
        raise ValueError("不支持的回放速度。")
    v = view["view"]
    if (
        not isinstance(v, list)
        or len(v) != 3
        or not all(type(n) in (int, float) and math.isfinite(n) for n in v)
        or not (1 <= v[1] <= 89 and 0.68 <= v[2] <= 3.7 and abs(v[0]) <= 1e7)
    ):
        raise ValueError("视角超出有效范围。")


def validate_data(cfg, arrays):
    n = cfg.count
    if not np.allclose(arrays["t"], np.arange(n) / cfg.fps, rtol=0.0, atol=1.0e-9):
        raise ValueError("实验时钟不匹配。")
    if np.any(abs(arrays["truth"]) > 100):
        raise ValueError("参考位置超出模拟范围。")
    if cfg.mode == MOTION and np.any(abs(arrays["positions"]) > 100.0):
        raise ValueError("仿真行程超出限制。")
    for k, v in arrays.items():
        if v.dtype.kind != "f":
            continue
        if np.any(np.isinf(v)) or np.any(abs(v) > 1.0e7):
            raise ValueError("发现异常数值。")
        if not np.isnan(v).any():
            continue
        if cfg.mode == VISION and k in ("observed", "pixel_est", "positions"):
            if not np.all(np.isnan(v).all(axis=-1) | np.isfinite(v).all(axis=-1)):
                raise ValueError("缺失数据标记不完整。")
            continue
        if cfg.mode == CALIB and cfg.geometry == "xyz":
            if k == "cal_offset_error" and np.isnan(v).all():
                continue
            if k == "cal_estimates" and np.isnan(v[:, :3, 3]).all() and np.isnan(v).sum() == 9:
                continue
        raise ValueError("出现未定义的实验数据。")
    if cfg.mode == VISION:
        valid = np.isfinite(arrays["positions"]).all(axis=-1)
        if not np.array_equal(valid, np.isfinite(arrays["pixel_est"]).all(axis=(2, 3))):
            raise ValueError("像素与轨迹帧不一致。")
    if cfg.mode == CALIB:
        for name in (
            "cal_cameras",
            "cal_boards",
            "cal_poses",
            "cal_measured",
            "cal_estimates",
            "cal_truth_x",
        ):
            v = arrays[name]
            rotation = v[..., :3, :3]
            if (
                not np.allclose(v[..., 3, :], [0, 0, 0, 1])
                or not np.allclose(np.linalg.det(rotation), 1.0, atol=1.0e-4)
                or not np.allclose(rotation.swapaxes(-2, -1) @ rotation, np.eye(3), atol=1.0e-4)
            ):
                raise ValueError("标定姿态格式不正确。")
        if np.any(arrays["cal_reprojection"] < 0) or np.any(arrays["cal_corrupt"][cfg.samples :]):
            raise ValueError("标定验证数据不匹配。")
        if np.any((arrays["cal_weights"] < 0) | (arrays["cal_weights"] > 1)):
            raise ValueError("标定权重不正确。")
        if int(arrays["cal_rank"]) != (3 if cfg.geometry == "rotate" else 0):
            raise ValueError("姿态约束与标定条件不一致。")
        if cfg.geometry == "xyz" and (
            np.isfinite(arrays["cal_estimates"][:, :3, 3]).any()
            or np.isfinite(arrays["cal_offset_error"]).any()
        ):
            raise ValueError("无基准纯平移不应包含绝对偏移解。")


def validate_batch(batch, r):
    if batch is None:
        return
    if not isinstance(batch, list) or len(batch) not in (3, 5, 10, 20):
        raise ValueError("重复实验组数无效。")
    for i, entry in enumerate(batch):
        if (
            not isinstance(entry, dict)
            or entry.get("seed") != (r.cfg.seed + i) % 1000000
            or not isinstance(entry.get("metrics"), list)
            or len(entry["metrics"]) != 3
        ):
            raise ValueError("重复实验记录不完整。")
        for j, values in enumerate(entry["metrics"]):
            if not isinstance(values, dict) or set(values) != set(r.metrics[j]):
                raise ValueError("指标字段不完整。")
            if (
                not all(
                    v is None or type(v) in (int, float) and math.isfinite(v) for v in values.values()
                )
                or values["rmse"] is None
            ):
                raise ValueError("统计指标无效。")


def open_run(file, progress=None, stop=None):
    try:
        stopped(stop)
        if Path(file).stat().st_size > MAX_ARCHIVE:
            raise ValueError("记录体积超过当前实验范围。")
        with ZipFile(file) as z:
            if len(z.infolist()) > 25 or z.getinfo("record.json").file_size > 500000:
                raise ValueError("记录结构不正确。")
            outer = json.loads(z.read("record.json").decode("utf8"))
            meta = outer["snapshot"]
            if (
                not isinstance(meta, dict)
                or meta.get("type") != "offline-stage-study"
                or meta.get("schema") != SCHEMA
            ):
                raise ValueError("当前版本不能打开这种记录。")
            if digest(dumps(meta)) != outer["sha256"]:
                raise ValueError("实验参数完整性校验失败。")
            cfg = Config(**meta["config"])
            specs = objects(cfg)
            if set(meta["data"]) != set(specs) or sorted(z.namelist()) != sorted(
                ["record.json"] + [k + ".bin" for k in specs]
            ):
                raise ValueError("记录文件清单不匹配。")
            validate_view(meta["view"], cfg)
            arrays = {}
            for i, (name, shape) in enumerate(specs.items()):
                stopped(stop)
                info = z.getinfo(name + ".bin")
                typ = dtype(name)
                if info.file_size != math.prod(shape) * typ.itemsize:
                    raise ValueError("记录长度与实验设置不匹配。")
                buf = z.read(info)
                if digest(buf) != meta["data"][name]:
                    raise ValueError("实验序列完整性校验失败。")
                arrays[name] = np.frombuffer(buf, dtype=typ).reshape(shape)
                if progress:
                    progress(i + 1, len(specs))
            validate_data(cfg, arrays)
            cal = {k[4:]: v for k, v in arrays.items() if k.startswith("cal_")}
            r = Result(
                cfg,
                **{k: v for k, v in arrays.items() if not k.startswith("cal_")},
                calibration=cal or None,
            )
            validate_batch(meta["batch"], r)
            check_scan(meta.get("sweep"), r)
            r.sweep = meta.get("sweep")
            stopped(stop)
            return r, meta["view"], meta["batch"]
    except (
        BadZipFile,
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
        EOFError,
        RuntimeError,
        AttributeError,
        UnicodeError,
    ) as exc:
        raise ValueError("实验记录损坏或格式不正确。请选择本程序生成的 .simlab 文件。") from exc


def num(x):
    return "" if not np.isfinite(x) else f"{float(x):.10g}"


def curve_csv(path, r):
    cal = r.cfg.mode == CALIB
    vis = r.cfg.mode == VISION
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        head = ["序号", "回放秒", "共同评分", "参考X_pct", "参考Y_pct", "参考Z_pct"]
        if vis:
            head += ["左目检出", "右目检出", "左u_px", "左v_px", "右u_px", "右v_px"]
        if cal:
            head += ["用途", "注入异常", "角点重投影_rmse_px", *[name + "_求解权重" for name in r.names]]
        for name in r.names:
            keys = ["X_pct", "Y_pct", "Z_pct", "误差_u" if cal else "误差_pct"]
            if vis:
                keys += ["像素误差_px", "预测", "左u_px", "左v_px", "右u_px", "右v_px"]
            if r.cfg.mode == MOTION:
                keys += [
                    "测量X_pct",
                    "测量Y_pct",
                    "测量Z_pct",
                    "指令X_pct_s",
                    "指令Y_pct_s",
                    "指令Z_pct_s",
                ]
            head.extend(name + "_" + k for k in keys)
        writer.writerow(head)
        for i, t in enumerate(r.t):
            row = [i + 1, num(t), int(r.shared[i]), *map(num, r.truth[i])]
            if vis:
                row.extend(
                    [*map(int, np.isfinite(r.observed[i]).all(axis=1)), *map(num, r.observed[i].ravel())]
                )
            if cal:
                row.extend(
                    [
                        "求解" if i < r.cfg.samples else "验证",
                        int(r.calibration["corrupt"][i]),
                        num(r.calibration["reprojection"][i]),
                    ]
                )
                row.extend(map(num, r.calibration["weights"][:, i]) if i < r.cfg.samples else [""] * 3)
            for k in range(3):
                row.extend([*map(num, r.positions[k, i]), num(r.errors[k, i])])
                if vis:
                    row.extend(
                        [
                            num(r.pixel_errors[k, i]),
                            int(r.predicted[k, i]),
                            *map(num, r.pixel_est[k, i].ravel()),
                        ]
                    )
                if r.cfg.mode == MOTION:
                    row.extend([*map(num, r.observed[k, i]), *map(num, r.drive[k, i])])
            writer.writerow(row)
    if cal:
        with (path.parent / "棋盘角点.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "姿态",
                    "角点",
                    "真值u_px",
                    "真值v_px",
                    "输入前u_px",
                    "输入前v_px",
                    "观测u_px",
                    "观测v_px",
                ]
            )
            for i, uv in enumerate(r.observed):
                for j, p in enumerate(uv):
                    writer.writerow(
                        [
                            i + 1,
                            j + 1,
                            *map(num, r.calibration["projected"][i, j]),
                            *map(num, r.calibration["extracted"][i, j]),
                            *map(num, p),
                        ]
                    )
        with (path.parent / "手眼矩阵.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["算法", "变换方向", "行号", "R1", "R2", "R3", "平移_u", "绝对平移"])
            direction = "相机到上方组件" if r.cfg.mount == "wrist" else "相机到基座"
            for name, matrix in zip(r.names, r.calibration["estimates"]):
                for i, row in enumerate(matrix[:3]):
                    writer.writerow(
                        [
                            name,
                            direction,
                            i + 1,
                            *map(num, row),
                            "不可辨" if r.cfg.geometry == "xyz" else "已估计",
                        ]
                    )


def scan_csv(path, r):
    data = r.sweep
    key = data["key"]
    name, _, unit = FIELDS[key]
    metrics = scan_metrics(r.cfg)
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow([name + unit, "种子", "算法", *metrics.values(), "未完成原因"])
        for val, slots in zip(data["axis"], data["rows"]):
            for seed, slot in zip(data["seeds"], slots):
                for k, algorithm in enumerate(r.names):
                    values = [slot[m][k] if m in slot else None for m in metrics]
                    reason = slot.get("failure", "")
                    if reason.startswith(("=", "+", "-", "@", "\t", "\r")):
                        reason = "'" + reason
                    writer.writerow([val, seed, algorithm, *values, reason])


def save_run(parent, r, view, shot, batch=None, progress=None, stop=None):
    parent = Path(parent)
    stamp = datetime.now()
    validate_view(view, r.cfg)
    validate_batch(batch, r)

    def step(i):
        stopped(stop)
        if progress:
            progress(i, 5)

    name = TITLES[r.cfg.mode] + "_" + stamp.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:5]
    dest = parent / name
    with tempfile.TemporaryDirectory(dir=parent, prefix=".slide-") as tmp:
        staging = Path(tmp) / name
        staging.mkdir()
        step(0)
        write_run(staging / "实验回放.simlab", r, view, batch, stop)
        step(1)
        curve_csv(staging / "逐帧数据.csv", r)
        if r.sweep:
            scan_csv(staging / "参数扫描.csv", r)
        if batch:
            with (staging / "重复实验.csv").open("w", newline="", encoding="utf-8-sig") as fp:
                writer = csv.writer(fp)
                writer.writerow(["种子", "算法", *r.metrics[0]])
                for row in batch:
                    for j, metrics in enumerate(row["metrics"]):
                        writer.writerow(
                            [row["seed"], r.names[j], *[metrics[key] for key in r.metrics[0]]]
                        )
        step(2)
        image = staging / "三维回放.png"
        if shot.isNull() or not shot.save(str(image), "PNG"):
            raise OSError("无法写入截图，请确认目录可用。")
        step(3)
        report(staging / "实验报告.html", r, image, batch, stamp.isoformat(timespec="seconds"), view)
        summary = {
            "类型": TITLES[r.cfg.mode],
            "来源": "独立离线仿真",
            "格式": SCHEMA,
            "时间": stamp.isoformat(timespec="seconds"),
            "设置": r.cfg.params(),
            "算法": dict(zip(r.names, r.metrics)),
            "重复实验": batch,
            "参数扫描": r.sweep,
            "说明": brief(r),
        }
        (staging / "结果摘要.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
        )
        step(4)
        if dest.exists():
            raise FileExistsError("结果目录已存在，请重新保存。")
        staging.rename(dest)
        if progress:
            progress(5, 5)
    return dest
