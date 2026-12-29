"""Self-contained reports. All plots, values and pictures stay in a single HTML file."""

import base64
from html import escape

import numpy as np

from . import __version__
from .controls import FIELDS
from .engine import CALIB, COLORS, TITLES, VISION
from .info import INTRO, STEPS, batch_table, brief, explain, matrix_text, overview
from .plot import quantities
from .sweep import metrics as scan_metrics
from .sweep import summary_rows


def table(headers, rows):
    return (
        '<div class="grid"><table><thead><tr>'
        + "".join('<th scope="col">' + escape(str(h)) + "</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + escape(str(cell)) + "</td>" for cell in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def readable(cfg):
    result = []
    for key, v in cfg.params().items():
        if key == "mode":
            continue
        lab, spec, *rest = FIELDS[key]
        if key == "tilt" and cfg.mode == CALIB and cfg.geometry != "rotate":
            continue
        value = spec[v] if isinstance(spec, dict) else f"{v}" + rest[0]
        result.append((lab, value))
    return result


def chart(r):
    from .plot import blocks

    cal = r.cfg.mode == CALIB
    last = len(r.t) - 1
    w = 980
    left = 64
    top = 16
    h = 192

    def xpos(i):
        return left + i * (w - left - 26) / last

    maximum = max(0.00001, float(np.nanmax(r.errors)) * 1.035)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} 243" role="img" aria-label="三组算法位置误差"><rect width="100%" height="100%" fill="#0d1b27"/>'
    ]
    if cal:
        x = xpos(r.cfg.samples - 0.5)
        out.append(f'<rect x="{x:.2f}" y="16" width="{xpos(last) - x:.2f}" height="{h}" fill="#1b3a48"/>')
    elif r.cfg.mode == VISION:
        for s, e in blocks(~r.detected):
            x = xpos(max(0, s - 0.5))
            xx = xpos(min(last, e - 0.5))
            out.append(f'<rect x="{x:.2f}" y="16" width="{xx - x:.2f}" height="{h}" fill="#4d3928"/>')
    for j in range(5):
        y = top + h * j / 4
        out.append(
            f'<path d="M{left} {y}H{w - 26}" stroke="#2a414f"/><text x="{left - 7}" y="{y + 4}" fill="#b8cedb" font-size="12" text-anchor="end">{(1 - j / 4) * maximum:.3g}</text>'
        )
    for j in range(9):
        i = round(j * last / 8)
        tick = str(i + 1) if cal else f"{r.t[i]:g}s"
        out.append(
            f'<text x="{xpos(i):.2f}" y="229" fill="#b8cedb" font-size="12" text-anchor="middle">{tick}</text>'
        )
    for k, row in enumerate(r.errors):
        strokes = []
        start = True
        for i, y in enumerate(row):
            if not np.isfinite(y):
                start = True
                continue
            strokes.append(("M" if start else "L") + f"{xpos(i):.2f} {top + h * (1 - y / maximum):.2f}")
            start = False
        out.append(f'<path d="{" ".join(strokes)}" fill="none" stroke="{COLORS[k]}" stroke-width="1.8"/>')
    return "".join(out) + "</svg>"


STYLES = """
*{box-sizing:border-box}
body{margin:0;background:#e8eef3;color:#143049;font:15px/1.7 "Segoe UI","Microsoft YaHei UI",sans-serif}
main{max-width:1120px;margin:24px auto;background:#fff;box-shadow:0 8px 32px #152d4410}
header{padding:36px 5% 30px;color:#eef7ff;background:linear-gradient(115deg,#0a1726 10%,#133146 78%,#114456)}
header small{display:block;font:600 13px/1.3 Consolas,monospace;letter-spacing:2px;color:#67e7d3}
header h1{margin:18px 0 7px;font-size:clamp(24px,4vw,34px);letter-spacing:.03em;line-height:1.35}
header time{color:#a7c1d5;font-variant-numeric:tabular-nums}
article{padding:0 5% 30px}
h2{margin:32px 0 13px;font-size:20px;border-left:4px solid #15998d;padding-left:12px;line-height:1.3}
h3{margin:24px 0 8px;font-size:16px;color:#334f64}
p{margin:12px 0 17px}img,svg{width:100%;height:auto;display:block}
.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:21px 0}
.metric{background:#102334;color:#e3f0f8;padding:15px 19px 13px;border-top:3px solid var(--accent)}
.metric strong{display:block;font:bold 30px/1.35 Consolas,monospace;color:var(--accent);margin:4px 0 0}
.metric small{color:#bfd4e2;font-size:13px}
.grid{max-width:100%;overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:8px 13px;border-bottom:1px solid #d7e2e9;text-align:right;white-space:nowrap}
th{color:#e9f7ff;background:#203d53}td:first-child,th:first-child{text-align:left}
tr:nth-child(even){background:#f1f6f9}tbody tr:hover{background:#e3f5f4}
pre{font:14px/1.7 Consolas,monospace;overflow-x:auto;background:#edf4f6;padding:16px}
.note{padding:12px 16px;background:#e8f7f5;border-left:3px solid #13978c;color:#1f5057}
.sw{background:#0d1b27;padding:15px 6% 0;font-size:14px;display:flex;gap:20px;flex-wrap:wrap}
footer{border-top:1px solid #cfdee7;padding:16px 5%;color:#537083;font:13px/1.6 Consolas,monospace}
@media (max-width:650px){
main{margin:0}.metric{padding:10px 8px;font-size:12px}.metric strong{font-size:19px}
.metrics{gap:4px}.metric small{font-size:11px}.sw{font-size:11px;gap:8px}td,th{padding:6px 9px}
}
@media print{
main{margin:0;box-shadow:none}body{font-size:12px;background:white}
html{print-color-adjust:exact}header,article{padding:14px 0}header{padding-left:3%}
img,svg,tr,pre,.sw,.metrics{break-inside:avoid}h2,h3,.sw{break-after:avoid}
.grid,pre{overflow:visible}td,th{font-size:11px;padding:5px 7px;white-space:normal}
}
"""


def headline(r):
    label = {
        "calib": "验证位置 RMSE · u",
        "vision": "共同帧位置 RMSE · %",
        "motion": "位置 RMSE · %",
    }[r.cfg.mode]
    cards = [
        f'<section class="metric" style="--accent:{color}">{escape(name)}'
        f"<strong>{values['rmse']:.3f}</strong><small>{label}</small></section>"
        for name, color, values in zip(r.names, COLORS, r.metrics)
    ]
    return '<div class="metrics">' + "".join(cards) + "</div>"


def report(dest, r, shot, batch, stamp, view):
    mode = r.cfg.mode
    title = escape(TITLES[mode]) + "实验报告"
    doc = [
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{title} · Stage Lab</title><style>{STYLES}</style></head><body><main>",
        "<header><small>STAGE LAB &nbsp; / &nbsp; EXPERIMENT REPORT</small>",
        f"<h1>{title}</h1>{escape(explain(r))}<br>",
        f"<time>{escape(stamp)}　 /　 随机种子 {r.cfg.seed}</time></header><article>",
        headline(r),
        "<p class='note'>" + escape(brief(r)) + "</p>",
    ]
    doc += [
        "<h2>位置误差曲线　" + ("u　/　姿态编号" if mode == CALIB else "%　/　时间") + "</h2>",
        "<div class='sw'>"
        + "".join(f'<span style="color:{c}">━　{escape(n)}</span>' for n, c in zip(r.names, COLORS))
        + "</div>",
        chart(r),
    ]
    doc += ["<p>" + escape(INTRO[mode]) + "</p>"]
    doc += ["<h2>算法对比</h2>", table(["指标", *r.names], overview(r))]
    if mode == CALIB:
        doc += ["<h2>手眼变换</h2><pre>" + escape(matrix_text(r)) + "</pre>"]
    if batch:
        doc += ["<h2>多种子重复试验</h2>", table(["位置 RMSE", *r.names], batch_table(r, batch))]
    if r.sweep:
        data = r.sweep
        name, _, unit = FIELDS[data["key"]]
        doc += [
            "<h2>单因素参数扫描　" + escape(name + unit) + "</h2>",
            "<p>各档共用种子 "
            + escape("、".join(map(str, data["seeds"])))
            + "。表中为有效组均值，± 后为样本标准差。未完成的组不计入统计。</p>",
        ]
        for key, title in scan_metrics(r.cfg).items():
            doc += [
                "<h3>" + escape(title) + "</h3>",
                table([name + unit, "完成", *r.names], summary_rows(data, key)),
            ]
        for x, slots in zip(data["axis"], data["rows"]):
            for seed, slot in zip(data["seeds"], slots):
                if "failure" in slot:
                    doc.append(
                        "<p>" + escape(f"{name} {x:g}{unit}，种子 {seed}。" + slot["failure"]) + "</p>"
                    )
    doc += [
        "<h2>实验快照</h2><p>选中算法　"
        + escape(r.names[view["which"]])
        + "　　曲线　"
        + escape(quantities(r)[view["quantity"]])
        + "　　样本 "
        + str(view["index"] + 1)
        + "</p>",
        '<img alt="回放时刻的算法界面" src="data:image/png;base64,'
        + base64.b64encode(shot.read_bytes()).decode("ascii")
        + '">',
        "<h2>输入参数</h2>",
        table(["条件", "设置"], readable(r.cfg)),
        "<h2>阅读说明</h2>",
    ]
    for label, body in STEPS[mode][2:]:
        doc.append("<p><b>" + escape(label) + "</b><br>" + escape(body) + "</p>")
    doc += [
        "<p class='note'>记录只来自本地合成数据。本报告不能证明实机标定、定位精度或操作安全性。</p></article>",
        f"<footer>STAGE LAB　/　v{__version__}　·　OFFLINE SIMULATION</footer></main></body></html>",
    ]
    dest.write_text("".join(doc), encoding="utf8")
