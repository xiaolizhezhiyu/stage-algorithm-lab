<p align="center">
  <img src="docs/media/cover.png" width="100%" alt="Stage Lab, a three-axis motion simulation workbench">
</p>

<p align="center">
  <strong>Replay motion, stereo observations and tracking errors on one timeline.</strong><br>
  Compare three algorithms on the same synthetic input. Select an error peak to inspect the frame that produced it.
</p>

<p align="center">
  <a href="https://github.com/xiaolizhezhiyu/stage-algorithm-lab/releases/download/v1.0.0/StageLab-v1.0.0-windows-x64.zip"><img src="docs/media/download.svg" alt="Download for Windows x64" width="218" height="42"></a>
</p>

<p align="center">
  <a href="https://github.com/xiaolizhezhiyu/stage-algorithm-lab/releases/latest">Release notes</a>　·　
  <a href="#first-run">First run</a>　·　
  <a href="#run-from-source">Run from source</a>　·　
  <a href="README.md">简体中文</a>
</p>

## First run

Extract the entire archive and launch **StageLab.exe**. The application runs offline with a Simplified Chinese interface. The portable build includes three replays and matching HTML reports in `examples/`. It needs a Windows x64 desktop with OpenGL support.

Open **示例** (Examples) and choose **控制延迟 · 三轴跟踪** (Control delay). Press <kbd>Space</kbd> to start playback. Click a controller card to see how P, PID and PID with feedforward follow the same figure-eight reference.

[![Controller error curves synchronized with a three-axis stage and XY projection](docs/media/motion.gif)](docs/media/motion.png)

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/media/stereo.png"><img src="docs/media/stereo.gif" width="100%" alt="A Kalman filter bridges a brief loss of the right camera image"></a>
      <br><br>
      <strong>Stereo tracking</strong>
      <p>Compare centroid triangulation, exponential smoothing and a Kalman filter. Dashed circles indicate predictions. After 0.6 seconds without a valid pair, the filter stops predicting.</p>
      <a href="docs/media/stereo.png">Full-resolution view</a>
    </td>
    <td width="50%" valign="top">
      <a href="docs/media/handeye.png"><img src="docs/media/handeye.gif" width="100%" alt="A rendered chessboard changes pose as detected corners and validation labels update"></a>
      <br><br>
      <strong>Hand–eye calibration</strong>
      <p>Detect 35 inner corners in each synthetic image. The fixed-camera example fits 20 poses and holds out 5 to compare the Tsai, Park and Horaud solutions.</p>
      <a href="docs/media/handeye.png">Full-resolution view</a>
    </td>
  </tr>
</table>

## Reproduce a delay sweep

Open **扫描结果** (Sweep results), pick a delay and a seed, then select **带入并回放** (Replay this trial). Choose **定位峰值** to inspect the largest absolute value on the selected curve.

<p align="center">
  <a href="docs/media/sweep.png"><img src="docs/media/sweep.gif" width="680" alt="Switching delay levels, random seeds and error metrics in a one-factor sweep"></a>
</p>

The built-in motion example runs each delay with seeds 42, 43 and 44. Each cell is the mean position RMSE ± sample standard deviation, in percent of center-to-end travel.

| Delay | P | PID | PID + feedforward |
| ---: | ---: | ---: | ---: |
| 60 ms | 10.54 ± 0.01 | 11.32 ± 0.01 | **3.05 ± 0.01** |
| 240 ms | 12.90 ± 0.02 | 14.18 ± 0.04 | **11.20 ± 0.11** |
| 320 ms | 28.42 ± 0.03 | 29.18 ± 0.09 | **25.95 ± 0.08** |
| 400 ms | 37.47 ± 0.27 | **36.47 ± 0.09** | 36.60 ± 0.39 |

Feedforward has the smallest mean at 60 ms. At 400 ms the two PID variants are close. These results describe one simulated configuration and three seeds.

## Controls and files

| Action | Key or control |
| --- | --- |
| Switch between motion, stereo and calibration | Ctrl + 1 / 2 / 3 |
| Run a comparison after changing parameters | Ctrl + R |
| Play, pause or step through samples | Space, ← and → |
| Jump to the first or last sample | Home and End |
| Orbit and zoom the 3D view | Drag and scroll |
| Save an experiment or reopen a replay | Ctrl + S and Ctrl + O |
| Show help or toggle full screen | F1 and F11 |

Each export contains a `.simlab` replay, a standalone HTML report, a PNG snapshot, per-frame CSV data and a JSON summary. Drag the replay back into the window to restore the camera, settings, selected frame and any sweep. Numerical results in the stereo example use frames common to all methods. Inspect coverage and prediction-only error separately.

## Run from source

```powershell
git clone https://github.com/xiaolizhezhiyu/stage-algorithm-lab.git
cd stage-algorithm-lab
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m stage_lab
```

The source checkout computes examples on demand. To precompute them, run `python -m tools.generate_examples` in the environment. Use `python -m unittest discover -s tests -v` for regression tests and `python -m stage_lab --self-check` for an end-to-end desktop check. See the [build guide in Chinese](docs/development.md) for packaging and media capture.

> **Model limits**　The work surface stays fixed while the upper assembly translates along three axes. Pure translation alone cannot separate an unknown absolute mounting offset from an unknown reference. Additional rotations in the calibration example are virtual. All data are synthetic. The application has no hardware controls, and its results do not establish real-world accuracy.
