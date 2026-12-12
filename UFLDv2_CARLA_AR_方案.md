# Ultra-Fast-Lane-Detection-v2 车道线流程梳理 与 CARLA 前视 AR 显示方案

> 基于对 WSL `UniAD` 发行版、Windows 侧 CARLA 0.9.16 及现有 `SurroundView3D` OpenGL 工程的实地核查。
> 核查时间：2026-12-12。本文所有路径均为实测路径，命令均已在本机验证或可直接执行。

---

## 0. 结论摘要

1. **车道线检测流程已梳理并验证**：使用修正后的 `ufld_lane_detector.py`，在 `MapTR` conda 环境（PyTorch 2.7.1+cu118）中于 RTX 4080 Laptop GPU 上成功完成 `example.mp4` 的推理，输出结构化 JSON 与叠加可视化图像，单帧检测到 4 条车道线。
2. **坐标错乱的根因已定位**：不是 AR 投影矩阵问题，而是**解码阶段四类错误叠加**——锚点语义混淆、crop 方向反了、`exist` 头把 logit 当布尔用、行/列头槽位未区分。详见第 3 节。
3. **`UFLDV2` 环境当前无法在 RTX 4080 上做 GPU 推理**：其 PyTorch 1.8.1+cu101 只编译到 sm_70，4080 是 sm_89，报 `no kernel image is available`。应改用已验证可用的 `MapTR` 环境（Python 3.10 / torch 2.7.1+cu118），或新建专用推理环境。训练流程仍保留在 `UFLDV2`（DALI 1.27 依赖 Python 3.6）。
4. **CARLA + OpenGL 方案可落地**：CARLA 位于 `L:\CARLA`（0.9.16），已有 `SurroundView3D`（GLFW + GLAD + GLM + vcpkg）渲染工程与 `CarlaDataSource` 目录扫描机制。建议采用「CARLA 采集 → 共享目录 → WSL 检测 → OpenGL 叠加」的四段式管线，本文给出数据协议与可直接嵌入的 `LaneOverlay.h`。

---

## 1. 环境实测清单

| 项目 | 实测结果 |
|---|---|
| WSL 发行版 | `UniAD`（Running，WSL2 2.7.11.0，内核 6.18.3），用户 `wayne`，家目录 `/home/wayne` |
| 车道线项目 | `/home/wayne/Ultra-Fast-Lane-Detection-v2`，git HEAD `b2d15f1 lane detection 40%` |
| 训练/原推理环境 | conda `UFLDV2`：Python 3.6.13、torch 1.8.1+cu101、DALI 1.27.0 |
| **可用 GPU 推理环境** | conda `MapTR`：Python 3.10.20、torch 2.7.1+cu118、torchvision 0.22.1、OpenCV 5.0.0 ✅ |
| 其他环境 | `MapTRv2`（Py3.8/torch1.9.1+cu111）、`AW`、`VINS`、`base` |
| GPU | NVIDIA GeForce RTX 4080 Laptop GPU，12 GB，驱动 610.74（sm_89） |
| 权重 | `weights/culane_18.pth`(170 MB)、`culane_res18.pth`(788 MB)、`culane_res34.pth`(826 MB)、tusimple 系列 |
| CARLA | `L:\CARLA`，PythonAPI wheel `carla-0.9.16-cp312-cp312-win_amd64.whl`（Windows Python 3.12） |
| CARLA 场景配置 | `carla_client/config.py`：Host 127.0.0.1:2000，Map `Town03`，Vehicle `vehicle.tesla.model3` |
| CARLA 前视相机 | `camera_manager.py`：`sensor.camera.rgb`，1280×720，fov=110，挂载 `Location(x=2.0, z=1.6)`，`yaw=0` |
| OpenGL 工程 | `L:\...\CARLA_Autonomous_Dataset\SurroundView3D`，CMake + vcpkg，GLFW/GLAD/GLM，含 `IDataSource` / `CarlaDataSource` / `Renderer` / `Texture2D` / `Framebuffer` |

---

## 2. UFLD-v2 检测并输出车道线的标准流程

### 2.1 关键源码事实（决定后续所有坐标计算）

- `utils/common.py::merge_config()` 会在运行时**覆盖**配置文件里的 `row_anchor`：
  - CULane：`row_anchor = np.linspace(0.42, 1.0, cfg.num_row)`（72 个，**相对原图高度的归一化比例**）
  - CULane：`col_anchor = np.linspace(0, 1, cfg.num_col)`（81 个，**相对原图宽度**）
  - `configs/culane_res18.py` 里那个 20 元素的 `row_anchor = [121,131,...]` 是评测遗留，**不能用于推理解码**。
- `data/constant.py` 的 `culane_row_anchor` 是 590 高图像下的**绝对像素**，同样不能与归一化锚点混用。
- 预处理（官方 `demo.py` / `data/dali_data.py`）：
  1. 全图 resize 到 `(train_width=1600, train_height/crop_ratio=533)`；
  2. 取**底部** `train_height=320` 行（`img[-320:, :, :]`）；
  3. RGB + ImageNet 均值/方差归一化。
- 网络输出四个张量：
  - `loc_row` `[B,200,72,4]`：每个行锚点处，4 个槽位各自对 200 个 x 网格的分类 logit；
  - `exist_row` `[B,2,72,4]`：**2 类 logit**，需 `argmax(dim=1)` 取存在位；
  - `loc_col` `[B,100,81,4]`：每个列锚点处，对 100 个 y 网格的分类 logit；
  - `exist_col` `[B,2,81,4]`。
- CULane 混合锚点槽位：**行头只负责 `[1,2]`，列头只负责 `[0,3]`**（见 `demo.py` 与 `evaluation/eval_wrapper.py`）。

### 2.2 正确解码公式

行头（近水平车道）：

```
p_i        = softmax(loc_row[:, k, slot])[i]          i = 0..199
x_px       = (Σ p_i·i + 0.5) / (num_cell_row - 1) · W_orig
y_px       = row_anchor[k] · H_orig                  # 原图高度，无 crop 偏移
valid      = exist_row.argmax(dim=1)[:, k, slot] == 1
lane_valid = valid.sum() > num_row / 2                # 官方阈值 36/72
```

列头（近垂直/路口车道）：

```
y_px       = (Σ p_i·i + 0.5) / (num_cell_col - 1) · H_orig
x_px       = col_anchor[k] · W_orig
lane_valid = exist_col.argmax(dim=1).sum() > num_col / 4   # 官方阈值 ~20/81
```

> 注意：`y = row_anchor[k] * (H - crop_ymin) + crop_ymin` 这类写法是错误的——锚点已经是相对**整幅原图**的比例。

### 2.3 训练 / 评测 / 可视化命令（实测路径）

```bash
# 训练（保持 UFLDV2 环境，DALI 依赖）
conda activate UFLDV2
cd /home/wayne/Ultra-Fast-Lane-Detection-v2
python train.py configs/culane_res18.py --log_path /home/wayne/work/uflvd2
# 单卡需把 learning_rate 降为 1/8； tusimple 配置本身按单卡设置

# 官方评测（TTA 与训练配置一致）
python test.py configs/culane_res18.py \
    --test_model weights/culane_res18.pth --test_work_dir ./tmp

# 官方可视化（数据集测试集）
python demo.py configs/culane_res18.py --test_model weights/culane_res18.pth

# 【推荐】任意图像/视频/目录 -> JSON + 可视化（本次新增，坐标已修正）
conda activate MapTR   # torch 2.7.1+cu118 支持 RTX 4080
python ufld_lane_detector.py configs/culane_res18.py \
    --test_model weights/culane_res18.pth \
    --input example.mp4 \
    --output-dir ./lane_json --vis-dir ./lane_vis \
    --device cuda --tta
```

### 2.4 标准化输出（JSON，每帧一个文件）

```json
{
  "frame_id": 0,
  "source": "frame_000000",
  "width": 1280,
  "height": 720,
  "lanes": [
    {"slot": 1, "head": "row", "n_valid": 47,
     "points": [[581.9, 449.4], [576.98, 455.3], "..."]},
    {"slot": 2, "head": "row", "n_valid": 47, "points": ["..."]},
    {"slot": 0, "head": "col", "n_valid": 26, "points": ["..."]},
    {"slot": 3, "head": "col", "n_valid": 33, "points": ["..."]}
  ]
}
```

启用 `--cam-height` 时，每条线额外带 `ground_xy`（ego 坐标 X 前 / Y 右，单位 m），由针孔反投影得到，供地面视图使用。

### 2.5 权重兼容性与环境坑

- `culane_18.pth` / `culane_res18.pth` 的 `cls.0.*` 是 LayerNorm，必须 `fc_norm=True`；`ufld_lane_detector.py` 已实现自动识别（`detect_fc_norm`），避免 `strict=False` 静默丢层。
- `culane_res18.pth` 权重带 `module.` 前缀，加载前需剥离。
- **`UFLDV2` 不能用于本 GPU 推理**：`torch 1.8.1+cu101` 不支持 sm_89；`MapTR` 环境可直接跑（已验证）。若需长期方案，建议新建 `ufld-infer`（Python 3.10 + torch 2.x + cu118），只保留 `model/` + `utils/config.py` + OpenCV，不依赖 DALI。

---

## 3. AR 投影坐标问题诊断

### 3.1 现有脚本的四类问题

| # | 位置 | 问题 | 后果 |
|---|---|---|---|
| 1 | `test_video_v6.py:415-418` | `crop_ymin = int(height * cfg.crop_ratio)`（0.6·H） | 官方训练取的是**底部 60%**，裁剪起点应为 `(1 - crop_ratio)·H = 0.4·H`；这里只喂了底部 40%，网络看到的场景区域错误 |
| 2 | `test_video_v6.py:204-210` | `y = row_anchor[k] * (img_h - crop_ymin) + crop_ymin` | 锚点已是整图归一化比例，再乘裁剪高度并加偏移，把车道线压缩到画面最下方约 23% 区间 → 典型"整体下移/压扁" |
| 3 | `test_video_v6.py:176,231` | `valid = exist_row[1,:,slot]` 当作布尔/概率 | `exist_row` 存的是 2 类 **logit**（实测出现负值），必须先 `argmax(1)`；直接取 `[1]` 会导致阈值判断失效 |
| 4 | `test_video_v6.py:172,227` | 行头/列头都遍历全部 4 个槽位 | CULane 混合锚点下行头有效槽仅 `[1,2]`、列头仅 `[0,3]`，混用会产生虚假车道线 |
| 5 | `demo_video.py:9,181` | 导入不存在的 `model.model`；用 `data/constant.py` 的绝对像素锚点再乘 `scale_y` | 脚本无法运行；即使修好也会二次缩放 |

### 3.2 修正后的验证

- 在 `MapTR` 环境对 `example.mp4` 前 3 帧运行 `ufld_lane_detector.py`：单帧 4 条车道线，行头 47 个有效锚点、列头 26/33 个，输出坐标落在 `y ∈ [449, 720]`、`x ∈ [0, 1280]`，与原图车道走向一致（叠加图已目视核对）。
- 结论：**UFLD 的输出本身就是图像像素坐标，把检测结果画回同一路前视画面不需要任何 3D 投影/homography**。你此前若在此基础上又做了一次投影，属于重复变换，这正是错位来源之一。
- 只有当需要把车道线放到**另一个视角**（如鸟瞰图、OpenGL 中的地面网格）时，才需要第 4.5 节的反投影。

---

## 4. CARLA + OpenGL/Vulkan 前视 AR 方案

### 4.1 总体架构（四段式，进程解耦）

```
┌─ Windows ────────────────┐      ┌─ WSL UniAD ─────────────┐      ┌─ Windows OpenGL ─────────┐
│ CARLA 0.9.16 Server      │      │ conda MapTR             │      │ SurroundView3D           │
│   Town03 / Tesla Model3  │      │                         │      │  GLFW 窗口 1280x720      │
│   front cam 1280x720     │      │ ufld_lane_detector.py   │      │                          │
│   fov=110, 20Hz sync     │      │   - 预处理的官方对齐     │      │ LaneOverlay::Render()    │
│                          │      │   - 正确的锚点解码       │      │   - 帧纹理全屏 quad       │
│ carla_front_capture.py   │      │   - JSON 输出            │      │   - 绿线 GL_LINES 叠加    │
└──────────┬───────────────┘      └──────────┬──────────────┘      └────────────┬─────────────┘
           │  frames/%06d.png                 │  lanes/%06d.json                │
           │  meta/%06d.json  ────────────────┼─────────────────────────────────→ │
           └─────────────── 共享目录 <out-root>/{frames,meta,lanes} ──────────────┘
```

- 选择共享目录而非直接 socket，是为了复用现有 `CarlaDataSource::ScanFrames/LoadFrame` 的目录轮询模式，且 WSL ↔ Windows 共享 `/mnt/<drive>` 天然可用。
- 写入端采用 `.tmp` + `os.replace` 原子改名，消费端不会读到半文件。
- 帧号 `%06d` 是三端唯一关联键；`meta` 中携带相机位姿与内参，便于后续扩展 3D 显示。

### 4.2 数据协议与运行顺序

```bash
# 终端 A（Windows，CARLA 已启动 CarlaUE4.exe -carla-server）
python carla_front_capture.py --out-root L:/.../output/bridge --duration 60 --autopilot

# 终端 B（WSL，检测服务：轮询 frames/ 中新文件，写入 lanes/）
conda activate MapTR
cd /home/wayne/Ultra-Fast-Lane-Detection-v2
# 用 ufld_lane_detector.py 的 decode()/preprocess() 封装成常驻循环（见本文 4.6）

# 终端 C（Windows，OpenGL 显示）
SurroundView3D.exe --datasource=carla
```

### 4.3 OpenGL 叠加层实现（已提供代码）

`LaneOverlay.h`（随附交付）已实现：
- 读取 `lanes/%06d.json`，提取 `width/height` 与所有 `lanes[].points`；
- 像素 → NDC 映射：`nx = 2x/W - 1`，`ny = 1 - 2y/H`（含 Y 翻转）；
- 用动态 VBO + `GL_LINES` 绘制绿色车道线，绘制前后自动管理 depth/blend 状态。

嵌入 `SurroundView3D` 的步骤：
1. 将 `LaneOverlay.h` 放入 `include/Render/`；在 `Renderer.h` 增加成员 `LaneOverlay laneOverlay_`、`int currentFrameId_`。
2. `Renderer::Initialize()` 中调用 `laneOverlay_.Initialize()`。
3. `Renderer::Render()` 在相机画面 quad blit **之后**调用：
   ```cpp
   laneOverlay_.Update(currentFrameId_, laneRoot);   // laneRoot = <out-root>/lanes
   laneOverlay_.Render(windowWidth, windowHeight);
   ```
4. `IDataSource::GetFrame(FrameData&)` 已带 `frameId`，直接透传即可。
5. 注意现存 `Renderer.cpp` 中 DataSource 初始化段有重复（见 `当前状态检查：.txt`），整合时保留一份并补齐 `SetRootDirectory/SetFPS` 等配置。

### 4.4 Vulkan 变体（若改用 Vulkan）

- 数据层完全不变（同一 JSON 协议）。
- 渲染层：一张 `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL` 的全屏纹理 + 一个顶点缓冲（line-list 拓扑，`VK_PRIMITIVE_TOPOLOGY_LINE_LIST`）。
- 坐标变换放到 vertex shader：`pos.xy = vec2(2*x/W-1, 1-2*y/H)`；无需相机矩阵。
- 动态帧更新用 `vkCmdUpdateBuffer` 或 staging buffer；每帧只更新 lane VBO，纹理仅在有新帧时上传。

### 4.5 可选：像素 → 地面坐标（仅在需要地面/鸟瞰 AR 时使用）

CARLA 相机 fov 为水平 FOV，像素近似正方形：

```
fx = (W/2) / tan(fov_h/2)         # 1280×720, fov=110° → fx ≈ 448
fy = fx, cx = W/2, cy = H/2
```

相机坐标：x=右、y=下、z=前；世界：X=前、Y=右、Z=上；相机距路面高度 h、下俯角 θ：

```
d  = -sinθ - ((v-cy)/fy)·cosθ                # 射线 Z 分量（应为负）
t  = -h / d
X  = t·(cosθ - ((v-cy)/fy)·sinθ)
Y  = t·((u-cx)/fx)
```

`ufld_lane_detector.py --cam-height 1.6 --cam-pitch 0` 已实现该计算并写入 `ground_xy`。
**注意**：CARLA 车辆 actor 原点约在包围盒中心，相机 `z=1.6` 是相对车辆原点的偏移；实际镜头离地高度需按车辆类型核实（Tesla Model3 通常约 2.4–2.6 m）。该值只影响 3D 地面点，不影响像素级 AR 叠加。

### 4.6 分阶段落地计划

| 阶段 | 内容 | 验收标准 |
|---|---|---|
| P0 | 用 `ufld_lane_detector.py` 对 CARLA 导出的单帧 PNG 做检测，目视核对叠加 | JSON 坐标贴合画面车道 |
| P1 | `carla_front_capture.py` 连续采集 60 s，三端帧号对齐 | frames/meta/lanes 数量一致、无半文件 |
| P2 | 将 `LaneOverlay.h` 嵌入 `SurroundView3D`，实时显示 | OpenGL 窗口出现前视画面 + 绿色车道线，延迟 < 200 ms |
| P3 | 把检测封装为常驻服务（轮询 frames/），加帧丢弃策略 | 持续运行不积压，CPU/GPU 占用稳定 |
| P4 | 视需求切换 Vulkan，或增加 `--cam-height` 的地面视图 | 按实际目标验收 |

---

## 5. 风险与注意事项

1. **域差异（最重要）**：`culane_res18.pth` 在真实道路 CULane 上训练，CARLA 的材质、车道线宽度与透视可能不同，检测置信度会下降。若 P0 效果不佳，需用 CARLA waypoint 投影生成车道标签微调，或换用 MapTRv2 的 BEV 方案（你已有 `maptr2_ar_demo.py` 的成熟像素级 AR 管线）。
2. **跨版本 Python**：CARLA 客户端是 Python 3.12，UFLD 推理推荐 Python 3.10（`MapTR` 环境）；两者不能同进程，必须走文件/socket 协议。
3. **同步模式**：CARLA `synchronous_mode=True` 时务必在退出时恢复，否则世界会卡住。
4. **相机高度/俯仰**：当前 `CameraManager` 未设置 pitch，默认 0；若后续加下俯角，`--cam-pitch` 必须同步，否则地面点错误。
5. **权重与环境**：不要在 `UFLDV2` 中做 GPU 推理；`fc_norm` 与 `module.` 前缀问题已由检测器自动处理，其他自写脚本请复用 `build_model()`。

---

## 6. 本次交付文件

| 文件 | 用途 |
|---|---|
| `ufld_lane_detector.py` | 修正版检测器：图像/视频/目录输入，输出像素坐标 JSON（可选地面坐标）与可视化图 |
| `carla_front_capture.py` | Windows 侧 CARLA 前视相机采集 → 共享目录（含原子写入、同步模式） |
| `LaneOverlay.h` | OpenGL 3.3 车道线叠加层，可直接嵌入 `SurroundView3D` |
| `UFLDv2_CARLA_AR_方案.md` | 本文（环境核查、流程、坐标诊断、集成方案） |

> `ufld_lane_detector.py` 已同步复制到 `~/Ultra-Fast-Lane-Detection-v2/`，可在项目根目录直接运行。
