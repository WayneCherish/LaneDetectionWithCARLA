# UFLD-v2 车道线检测 · 分步调试手册

> 适用环境：VSCODE 集成终端（PowerShell） → WSL 发行版 `UniAD` → conda 环境 `MapTR`（推理）/ `UFLDV2`（训练）
> 调试顺序：**先视频驱动检测（离线）→ 通过后再进 CARLA**。每一步都留有反馈区，请按实际情况填写。

---

## 0. 阅读约定：三种命令层级

本手册每条命令前都有层级标签，表示"该在哪一层执行"。请勿混用。

| 标签 | 含义 | 提示符特征 | 如何进入 |
|---|---|---|---|
| **【PS】** | Windows PowerShell（VSCODE 集成终端默认） | `PS C:\>` | 打开 VSCODE 终端即可 |
| **【WSL】** | WSL `UniAD` 内的 bash | `wayne@...:~$` | 从【PS】执行 `wsl -d UniAD` |
| **【conda】** | WSL 内已激活某 conda 环境 | `(MapTR) wayne@...:~$` | 从【WSL】执行 `source ~/miniconda3/etc/profile.d/conda.sh && conda activate MapTR` |

**一条命令直达（不想反复切换时）**：从【PS】直接执行，无需先进入 WSL：

```powershell
# 【PS】单条命令直达 WSL + conda（conda run 免 activate）
wsl -d UniAD -- bash -lc 'cd ~/Ultra-Fast-Lane-Detection-v2 && ~/miniconda3/bin/conda run -n MapTR python -c "import torch;print(torch.__version__,torch.cuda.is_available())"'
```

**关键路径速查**（已核对）：

| 项目 | 路径 |
|---|---|
| WSL 项目根目录 | `/home/wayne/Ultra-Fast-Lane-Detection-v2` |
| 检测器脚本 | `~/Ultra-Fast-Lane-Detection-v2/ufld_lane_detector.py` |
| 权重 | `~/Ultra-Fast-Lane-Detection-v2/weights/culane_res18.pth` |
| 示例视频 | `~/Ultra-Fast-Lane-Detection-v2/example.mp4`（25 MB） |
| CARLA 根目录 | Windows `L:\CARLA` / WSL `/mnt/l/CARLA`（0.9.16） |
| CARLA 采集脚本 | `C:\Users\Alienware\WorkBuddy\2026-12-12-15-27-23\carla_front_capture.py` |
| CARLA Python 环境 | Windows `D:\Users\Alienware\miniconda3\envs\carla_env\python.exe`（3.12.12，carla 已装） |

---

## 第 1 步：进入 WSL 并确认文件就位

目标：确认检测器、权重、示例视频都在，conda 环境可列出。

```powershell
# 【PS】进入 WSL
wsl -d UniAD
```

```bash
# 【WSL】确认关键文件
cd ~/Ultra-Fast-Lane-Detection-v2
ls -lh ufld_lane_detector.py example.mp4 weights/culane_res18.pth configs/culane_res18.py
```

```bash
# 【WSL】确认 conda 环境（应看到 MapTR / UFLDV2）
~/miniconda3/bin/conda env list
```

预期：`ufld_lane_detector.py`、`example.mp4`、`culane_res18.pth`、`culane_res18.py` 四个文件均存在；环境列表含 `MapTR`、`UFLDV2`。

> **📝 第 1 步 · 测试反馈**
> - 结果：☐ 通过　☐ 失败
> - `ls` 实际输出 / 报错：
> - 备注：

---

## 第 2 步：确认推理环境与 GPU

目标：确认用 `MapTR` 环境（torch 2.7.1+cu118）做 GPU 推理。**不要用 `UFLDV2` 做推理**——它是 torch 1.8.1+cu101，不支持 RTX 4080（sm_89），会报 `no kernel image is available`。

```bash
# 【WSL】激活推理环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate MapTR
```

```bash
# 【conda】检查 torch 与 GPU
python -c "import sys,torch; print('py',sys.version.split()[0]); print('torch',torch.__version__,'cuda',torch.version.cuda); print('gpu',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

预期：输出 `torch 2.7.1` / `cuda 11.8` / `gpu NVIDIA GeForce RTX 4080`（或类似），`gpu` 不为 `NO GPU`。

> **📝 第 2 步 · 测试反馈**
> - 结果：☐ 通过　☐ 失败
> - 实际输出（torch 版本 / GPU 型号）：
> - 备注：

---

## 第 3 步：★ 视频驱动检测（进入 CARLA 之前的中间验证）

目标：**先用离线视频 `example.mp4` 跑通"检测→输出"全链路**。这样做的好处是：若本步通过，则后续 CARLA 阶段出问题可排除检测器本身；若本步失败，则与 CARLA 无关，先修检测器。

> 本步仍在第 2 步激活的 `MapTR` 环境中执行。

```bash
# 【conda】用示例视频跑前 30 帧，输出 JSON 与可视化图
cd ~/Ultra-Fast-Lane-Detection-v2
python ufld_lane_detector.py configs/culane_res18.py \
  --test_model weights/culane_res18.pth \
  --input example.mp4 \
  --output-dir /tmp/lane_json_video \
  --vis-dir /tmp/lane_vis_video \
  --max-frames 30
```

预期输出含 `[DET]` 行与 `[DONE]` 行，例如：

```
[MODEL] culane_res18.pth | backbone=18 fc_norm=0 ...
[DET] 0 frame_000000 lanes=4
[DET] 20 frame_000020 lanes=4
[DONE] JSON -> /tmp/lane_json_video
```

如需单帧快速冒烟测试，把 `--max-frames 30` 改成 `--max-frames 1`。

> **📝 第 3 步 · 测试反馈**
> - 结果：☐ 通过　☐ 失败
> - `[DET]` / `[DONE]` 实际输出：
> - 生成的 JSON 文件数（`ls /tmp/lane_json_video | wc -l`）：
> - 报错信息（如有）：
> - 备注：

---

## 第 4 步：检查视频检测结果（坐标是否合理）

目标：确认输出的 JSON 结构正确、坐标落在图像范围内，并目视核对叠加图。

```bash
# 【WSL】查看 JSON 数量与首帧内容
ls /tmp/lane_json_video | wc -l
cat /tmp/lane_json_video/000000.json | head -c 900; echo
```

JSON 结构说明（每帧一个文件）：

```json
{
  "frame_id": 0,
  "source": "frame_000000",
  "width": 1280,
  "height": 720,
  "lanes": [
    {"lane_id": 1, "points": [[u, v], ...]},
    {"lane_id": 2, "points": [[u, v], ...]}
  ]
}
```

`points` 中的 `[u, v]` 是**原图像素坐标**（未做缩放还原，检测器内部已处理 crop 与 resize）。

**目视核对叠加图**：可视化图在 WSL 路径 `/tmp/lane_vis_video/000000.jpg`，Windows 侧可用资源管理器直接打开：

```
\\wsl$\UniAD\tmp\lane_vis_video\000000.jpg
```

判断标准：绿色车道线应贴合画面中真实车道线，无整体上下偏移、无左右错位、无缩放比例错误。

```bash
# 【conda】可选：统计每帧检测到的车道线数量
python -c "import json,glob;fs=sorted(glob.glob('/tmp/lane_json_video/*.json'));print([(f.split('/')[-1],len(json.load(open(f))['lanes'])) for f in fs[:8]])"
```

> **📝 第 4 步 · 测试反馈**
> - 结果：☐ 通过　☐ 失败
> - JSON 文件数 / 车道线数统计：
> - 叠加图目视结论：☐ 贴合　☐ 有偏移（描述：　　　　　　　）
> - 备注：

---

## 第 5 步：启动 CARLA 并采集前视帧

目标：从 Windows 侧启动 CARLA Server，用 `carla_env` 采集前风挡摄像头帧到共享目录。

**5.1 启动 CARLA Server**（新开一个 VSCODE PowerShell 终端，保持运行）

```powershell
# 【PS】终端 A：启动 CARLA（Town03，1280x720 窗口）
cd L:\CARLA
.\CarlaUE4.exe /Game/Carla/Maps/Town03 -windowed -ResX=1280 -ResY=720
```

等待窗口出现并加载地图（首次加载约 30–60 秒）。

**5.2 采集前视帧**（另一个 VSCODE PowerShell 终端）

```powershell
# 【PS】终端 B：确认 carla 模块可用
& "D:\Users\Alienware\miniconda3\envs\carla_env\python.exe" -c "import carla;print('carla OK')"
```

```powershell
# 【PS】终端 B：采集 30 秒，开启自动驾驶，前视相机 1280x720/fov110
& "D:\Users\Alienware\miniconda3\envs\carla_env\python.exe" `
  "C:\Users\Alienware\WorkBuddy\2026-12-12-15-27-23\carla_front_capture.py" `
  --out-root "L:\CARLA\PythonAPI\WayneIsComing\CARLA_Autonomous_Dataset\output\bridge" `
  --duration 30 --autopilot
```

预期：打印 `[CARLA] world=Town03 ...`、`[CAPTURE] 50 frames` 等，最后 `[CARLA] done, N frames`。

采集完成后共享目录结构：

```
L:\CARLA\PythonAPI\WayneIsComing\CARLA_Autonomous_Dataset\output\bridge\
├── frames\000000.png ...   相机原始帧
├── meta\000000.json ...    相机位姿/内参
└── lanes\                  （下一步由 WSL 检测器写入）
```

> **📝 第 5 步 · 测试反馈**
> - CARLA Server 是否启动成功：☐ 是　☐ 否
> - 采集到的帧数：
> - `frames` / `meta` 目录是否有文件：☐ 是　☐ 否
> - 报错信息（如有）：
> - 备注：

---

## 第 6 步：对 CARLA 帧做检测

目标：让 WSL 检测器读取 CARLA 采集的 `frames` 目录，把结果写回同一个 `bridge/lanes` 目录，供 OpenGL 端消费。

```bash
# 【WSL】先确认能挂载到 Windows 侧目录
ls /mnt/l/CARLA/PythonAPI/WayneIsComing/CARLA_Autonomous_Dataset/output/bridge/frames | head
```

```bash
# 【conda】激活环境（若第 2 步后未退出可跳过）
source ~/miniconda3/etc/profile.d/conda.sh && conda activate MapTR
```

```bash
# 【conda】对 CARLA 帧批量检测，写回 bridge/lanes
cd ~/Ultra-Fast-Lane-Detection-v2
B=/mnt/l/CARLA/PythonAPI/WayneIsComing/CARLA_Autonomous_Dataset/output/bridge
python ufld_lane_detector.py configs/culane_res18.py \
  --test_model weights/culane_res18.pth \
  --input "$B/frames" \
  --output-dir "$B/lanes" \
  --vis-dir /tmp/carla_lane_vis \
  --max-frames 20
```

> **注意**：CARLA 图像与 CULane 训练数据存在域差异（视角、纹理、车道线样式不同），检测置信度可能下降。若某帧 `lanes=0`，属正常现象，可观察整体帧的平均检出率。

若需要同时输出**地面坐标**（车辆坐标系 X 前 / Y 右，单位 m），追加参数（高度值需按车型核实，Model3 相机离地约 2.4–2.6 m）：

```bash
python ufld_lane_detector.py configs/culane_res18.py \
  --test_model weights/culane_res18.pth \
  --input "$B/frames" --output-dir "$B/lanes" \
  --cam-fov 110 --cam-height 2.4 --cam-pitch 0
```

> **📝 第 6 步 · 测试反馈**
> - 结果：☐ 通过　☐ 失败
> - `bridge/lanes` 文件数：
> - 平均检出车道线数（观察 `[DET]` 行）：
> - CARLA 域差异是否明显：☐ 不明显　☐ 明显（描述：　　　　　　　）
> - 报错信息（如有）：
> - 备注：

---

## 第 7 步：OpenGL 叠加（可选，AR 显示）

目标：把 `bridge/lanes` 中的像素坐标叠加到前视画面。核心是 `LaneOverlay.h` 中的像素→NDC 映射：

```cpp
// 像素坐标 (u,v) -> NDC，左上原点 -> OpenGL 中心原点
float x_ndc =  2.0f * u / W - 1.0f;
float y_ndc =  1.0f - 2.0f * v / H;
```

因为 UFLD 输出的就是**原图像素坐标**，画回同一路画面时**不需要任何 homography 或 3D 反投影**。

> 本步依赖已有 `SurroundView3D` 工程（`L:\CARLA\PythonAPI\WayneIsComing\CARLA_Autonomous_Dataset\SurroundView3D`），需先按工程 CMake 构建。若只想先验证坐标正确性，可跳过本步，直接目视第 6 步生成的 `/tmp/carla_lane_vis/*.jpg`。

> **📝 第 7 步 · 测试反馈**
> - 结果：☐ 未执行　☐ 通过　☐ 失败
> - 叠加效果描述：
> - 报错信息（如有）：
> - 备注：

---

## 附录 A：常见报错速查

| 报错 | 原因 | 处理 |
|---|---|---|
| `no kernel image is available for execution on the device` | 用了 `UFLDV2`（torch 1.8.1+cu101）在 RTX 4080 上推理 | 改用 `MapTR` 环境（第 2 步） |
| `ModuleNotFoundError: carla` | Windows 侧 Python 不是 3.12 | 用 `D:\Users\Alienware\miniconda3\envs\carla_env\python.exe` |
| `[DET] lanes=0` 在 CARLA 帧上 | CARLA 与 CULane 域差异 | 属正常，观察整体；可考虑微调或换 MapTRv2 管线 |
| 车道线整体上下偏移 | 手写了错误的 row_anchor / crop 起点 | 用本检测器（内部已按 `merge_config` 归一化锚点处理） |
| `\\wsl$` 路径打不开 | WSL 发行版未运行 | 先在 PS 执行 `wsl -d UniAD` 使其保持运行 |

---

## 附录 B：坐标概念速记（详细解释见对话）

- UFLD 输出的是**图像坐标系像素点** `[u, v]`，模型本身不知道现实世界位置。
- **图像→同一路图像 AR 叠加**：不需要内外参（本手册第 7 步）。
- **图像→车辆坐标系 / 鸟瞰图**：需要相机**内参**（fov→fx,fy,cx,cy）+ **外参**（安装位姿，尤其离地高度 h 与俯仰角 pitch）。检测器 `--cam-height` / `--cam-pitch` 参数即用于此，公式见检测脚本 `pixel_to_ground()`。
