<p align="center">
  <img src="docs/media/cover.png" width="100%" alt="Stage Lab · 三维滑台算法实验室，三轴滑台模型与空间八字轨迹">
</p>

<p align="center">
  <strong>三维回放、双目图像和误差曲线，共用一条时间轴。</strong><br>
  在相同的合成输入下比较算法，点一下曲线，回到误差发生的那一帧。
</p>

<p align="center">
  <a href="https://github.com/xiaolizhezhiyu/stage-algorithm-lab/releases/download/v1.0.0/StageLab-v1.0.0-windows-x64.zip"><img src="docs/media/download.svg" alt="下载 Windows x64 便携版" width="218" height="42"></a>
</p>

<p align="center">
  <a href="https://github.com/xiaolizhezhiyu/stage-algorithm-lab/releases/latest">发行说明</a>　·　
  <a href="docs/guide.md">实验指南</a>　·　
  <a href="docs/development.md">开发与构建</a>　·　
  <a href="README.en.md">English</a>
</p>

## 从一次轨迹跟踪开始

让上方组件沿空间八字运动，试着把指令延迟从 **60 ms** 调到 **320 ms**。点击上方的算法卡，在比例控制、PID 和 PID 加前馈之间切换。下方的光标、右侧的投影和三维模型会一起移动。

[![三轴运动实录，三条误差曲线与滑台、轨迹投影同步播放](docs/media/motion.gif)](docs/media/motion.png)

**第一次使用**　完整解压 [Windows 便携版](https://github.com/xiaolizhezhiyu/stage-algorithm-lab/releases/latest)，双击 `StageLab.exe`。打开 **示例 → 控制延迟 · 三轴跟踪**，按 <kbd>Space</kbd> 播放，用 <kbd>←</kbd> <kbd>→</kbd> 逐帧查看。[查看高清界面](docs/media/motion.png)

## 换一个观察角度

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/media/stereo.png"><img src="docs/media/stereo.gif" width="100%" alt="右目短暂遮挡时，卡尔曼滤波从双目配对切换到预测，再恢复观测"></a>
      <br><br>
      <strong>双目跟踪 · 遮挡时还能信任预测吗？</strong>
      <p>暂时遮住右目，对比直接质心、指数平滑和卡尔曼滤波。虚线圆圈表示预测，超过 0.6 秒就停止补帧。</p>
      <a href="docs/media/stereo.png">查看高清界面</a> · <a href="docs/guide.md#双目跟踪">读懂缺测与预测</a>
    </td>
    <td width="50%" valign="top">
      <a href="docs/media/handeye.png"><img src="docs/media/handeye.gif" width="100%" alt="棋盘在虚拟姿态中运动，界面标出 35 个内角点并切换到留出验证"></a>
      <br><br>
      <strong>手眼标定 · 哪些量能从运动中求出？</strong>
      <p>从合成棋盘图像提取 35 个内角点。用 20 组姿态求解，再用 5 组未参与求解的姿态验证。</p>
      <a href="docs/media/handeye.png">查看高清界面</a> · <a href="docs/guide.md#手眼标定">理解纯平移限制</a>
    </td>
  </tr>
</table>

## 一次只改一个参数

打开 **扫描结果**，选中一个档位和随机种子，点击 **带入并回放**。再点 **定位峰值**，检查误差最大的时刻发生了什么。

<p align="center">
  <a href="docs/media/sweep.png"><img src="docs/media/sweep.gif" width="680" alt="在控制延迟扫描中切换档位、随机种子和评分指标"></a>
</p>

下面取自内置的空间八字实验。每档使用相同的三个种子 `42 / 43 / 44`，数值是位置 RMSE 的均值 ± 样本标准差，单位为单侧行程的百分比。每行加粗该档均值最低的一组。

| 指令延迟 | 比例 P | PID | PID + 前馈 |
| ---: | ---: | ---: | ---: |
| 60 ms | 10.54 ± 0.01 | 11.32 ± 0.01 | **3.05 ± 0.01** |
| 240 ms | 12.90 ± 0.02 | 14.18 ± 0.04 | **11.20 ± 0.11** |
| 320 ms | 28.42 ± 0.03 | 29.18 ± 0.09 | **25.95 ± 0.08** |
| 400 ms | 37.47 ± 0.27 | **36.47 ± 0.09** | 36.60 ± 0.39 |

在这组参数下，前馈在 60 ms 时的误差最低。到 400 ms，PID 和加前馈的均值已经很接近。三个种子足以复现这个现象，判断稳定性还需要更多重复实验。[复现实验并导出数据 →](docs/guide.md#重复与扫描)

## 保留一次完整实验

按 <kbd>Ctrl</kbd> + <kbd>S</kbd> 会生成一个新目录。把 `.simlab` 拖回窗口，就能恢复参数、视角、当前帧和已完成的扫描。还可以直接打开离线 HTML 报告，或用 CSV、JSON 和 PNG 做后续分析。

<details>
<summary><strong>从源码运行</strong>　·　Python 3.11 / Windows x64</summary>

```powershell
git clone https://github.com/xiaolizhezhiyu/stage-algorithm-lab.git
cd stage-algorithm-lab
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m stage_lab
```

首次点击示例时程序会在本机计算。也可以运行 `python -m tools.generate_examples` 预先生成三组示例。测试、打包和动图录制步骤见[开发文档](docs/development.md)。

</details>

> **模型边界**　载物台固定，XYZ 三轴带动上方组件。手眼实验中的旋转是额外的虚拟条件。缺少外部基准时，仅靠纯平移无法单独确定绝对安装偏移。全部输入由本机合成，程序不控制设备，结果不能用作实机精度指标。
