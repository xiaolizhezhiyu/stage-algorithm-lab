[返回首页](../README.md)　/　[实验指南](guide.md)　/　开发与构建

# 开发与构建

已验证的环境为 Windows x64 和 CPython 3.11。桌面界面使用 PyQt5，三维视图使用 VTK，数值计算与图像处理使用 NumPy 和 OpenCV。测试中的桌面窗口以隐藏方式渲染，仍需要可用的图形桌面和 OpenGL 上下文。

## 建立开发环境

在仓库根目录打开 PowerShell。以下命令直接使用虚拟环境中的解释器，无需更改脚本执行策略。

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m stage_lab
```

也可以运行 `& $python algorithm_lab.py`，或在命令末尾传入一个 `.simlab` 路径。入口首先解析回放路径，避免默认实验与读档同时启动。

## 复现一个数值实验

在项目根目录用虚拟环境运行下面的代码。这里仅计算轨迹和扫描结果，无需启动图形窗口。

```python
import numpy as np

from stage_lab.engine import MOTION, presets, run
from stage_lab.sweep import scan

cfg = presets(MOTION)["综合跟踪"]
result = run(cfg)
summary = scan(result, "delay", 3)

print("ms", *result.names, sep="\t")
for delay, trials in zip(summary["axis"], summary["rows"]):
    valid = [trial["rmse"] for trial in trials if "failure" not in trial]
    if len(valid) < 2:
        print(delay, "有效组不足，无法计算样本标准差")
        continue
    values = np.asarray(valid)
    mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
    print(delay, *(f"{m:.2f} ± {s:.2f}" for m, s in zip(mean, std)), sep="\t")
```

默认种子为 42，三组重复依次使用 42、43、44。60 ms 档的 PID 加前馈位置 RMSE 均值约为 3.05%。不同 OpenCV 构建和浮点实现可能产生细小差异，图像类实验应按容差比较。

## 代码导航

| 入口 | 职责 |
| --- | --- |
| [app.py](../stage_lab/app.py)、[ui.py](../stage_lab/ui.py) | 应用启动、后台任务、回放时钟和界面状态 |
| [engine.py](../stage_lab/engine.py) | 配置、参考轨迹、三轴闭环模型、重复实验和统一指标 |
| [vision.py](../stage_lab/vision.py) | 双目投影、合成图像、质心、平滑和预测 |
| [board.py](../stage_lab/board.py)、[handeye.py](../stage_lab/handeye.py) | 棋盘像素检测、位姿估计、变换求解和留出验证 |
| [sweep.py](../stage_lab/sweep.py)、[sweep_ui.py](../stage_lab/sweep_ui.py) | 单因素档位、配对种子、统计和回放选择 |
| [rig.py](../stage_lab/rig.py)、[scene.py](../stage_lab/scene.py) | 程序化三轴装置、场景状态和相机视角 |
| [plot.py](../stage_lab/plot.py)、[feed.py](../stage_lab/feed.py) | 指标卡、交互曲线、投影和图像叠加 |
| [store.py](../stage_lab/store.py)、[report.py](../stage_lab/report.py) | 实验包校验、CSV、JSON 和单文件 HTML 报告 |

## 运行测试

```powershell
& $python -m unittest discover -s tests -v
& $python -m stage_lab --self-check
$LASTEXITCODE
```

测试包含无噪声基准、单因素扫描、图像方向标记、缺测处理、纯平移可辨性、样本隔离、保存与回读、错误数据拒绝和不同窗口尺寸。桌面自检会运行三类示例，检查三维渲染、峰值和图像同步，并在临时目录保存后重新打开实验。成功退出码为 0。若自检返回 2，请查看 `$env:TEMP\simlab-check-error.txt`。

## 生成示例与视觉素材

```powershell
& $python -m tools.generate_examples
& $python -m tools.masthead
& $python -m tools.render_media
```

- 第一条命令把三份可复现实验写入 `examples/`。未执行时，源码版会在首次打开示例时按需计算。生成过程会更新本地同名示例。
- 第二条命令用场景几何、参考轨迹和应用字标生成封面与图标。
- 第三条命令从应用的 Qt 控件和 VTK 渲染缓冲逐帧录制。它需要 PATH 中的 `ffmpeg`，不会抓取桌面其他窗口。可在命令末尾加 `screens`、`motion`、`stereo`、`handeye` 或 `sweep`，只重建所选素材。

界面、参数预设或默认视角改变后，请重新生成示例和截图。便携包中的示例报告使用 `docs/media` 内对应的默认帧截图。

## 构建 Windows 便携包

```powershell
& $python -m pip install -r requirements-build.txt
& $python -m tools.build_windows
Get-FileHash .\dist\StageLab-v1.0.0-windows-x64.zip -Algorithm SHA256
Get-Content .\dist\SHA256SUMS.txt
```

构建脚本从空的临时目录组装应用，重新合成三份示例，写入离线报告、快速上手文档与第三方组件声明。它会清除子进程的开发环境路径，调用打包后的 `StageLab.exe --self-check`，接着验证 ZIP 的 CRC 并生成 SHA-256 校验文件。

发布时只需使用 `dist/` 中的 ZIP 和校验文件。个人实验、示例缓存、虚拟环境和构建目录均不进入源码仓库。
