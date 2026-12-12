#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UFLD-v2 车道线检测 / 输出模块（坐标映射修正版）

修正点（相对项目内 test_video_v6.py / demo_video.py）：
  1) 预处理严格对齐官方: 全图 resize 到 (train_width, train_height/crop_ratio)，
     再取【底部】train_height 行；不是先按 crop_ratio 裁再 resize。
  2) row_anchor / col_anchor 来自 utils.common.merge_config，是【相对原图尺寸】的
     归一化比例；y = row_anchor[k] * H_orig，x = col_anchor[k] * W_orig。
     不得再乘 (H-crop_ymin) 或加 crop_ymin 偏移。
  3) 混合锚点槽位固定: 行头只取 [1,2]，列头只取 [0,3]。
  4) 自动识别权重是否需要 fc_norm (LayerNorm)，避免 strict=False 静默丢权重。
  5) 输出结构化 JSON（像素坐标 + 可选地面坐标），供 OpenGL/Vulkan 叠加层直接消费。

运行（WSL UniAD, conda env UFLDV2, 项目根目录）:
  python ufld_lane_detector.py configs/culane_res18.py \
      --test_model weights/culane_res18.pth \
      --input example.mp4 --output-dir ./lane_json --vis-dir ./lane_vis
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import torch

from model.model_culane import parsingNet
from utils.config import Config


# ---------------------------------------------------------------------------
# 配置 / 锚点
# ---------------------------------------------------------------------------
def build_anchors(cfg):
    """与 utils.common.merge_config() 完全一致。注意：配置文件里的 row_anchor
    列表会被这里覆盖，它是评测遗留的绝对像素，不能再用于推理解码。"""
    n_row, n_col = cfg.num_row, cfg.num_col
    if cfg.dataset == "CULane":
        row = np.linspace(0.42, 1.0, n_row)
        col = np.linspace(0.0, 1.0, n_col)
    elif cfg.dataset == "Tusimple":
        row = np.linspace(160, 710, n_row) / 720.0
        col = np.linspace(0.0, 1.0, n_col)
    elif cfg.dataset == "CurveLanes":
        row = np.linspace(0.4, 1.0, n_row)
        col = np.linspace(0.0, 1.0, n_col)
    else:
        raise NotImplementedError(cfg.dataset)
    return row, col


def detect_fc_norm(state_dict):
    """ official 权重: cls.0.* = LayerNorm(fc_norm=True)
        res18 权重  : cls.1.* = Linear(fc_norm=False) """
    keys = list(state_dict.keys())
    if any(k.replace("module.", "").startswith("cls.0.") for k in keys):
        return True
    if any(k.replace("module.", "").startswith("cls.") for k in keys):
        return False
    # 兜底：按参数量判断（LayerNorm 多一组 weight/bias）
    return False


def build_model(cfg, ckpt_path, device="cuda"):
    raw = torch.load(ckpt_path, map_location="cpu")
    sd = raw.get("model", raw) if isinstance(raw, dict) else raw
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    fc_norm = detect_fc_norm(sd)

    net = parsingNet(
        pretrained=False,
        backbone=cfg.backbone,
        size=(cfg.train_height, cfg.train_width),
        num_grid_row=cfg.num_cell_row,
        num_cls_row=cfg.num_row,
        num_grid_col=cfg.num_cell_col,
        num_cls_col=cfg.num_col,
        num_lane_on_row=cfg.num_lanes,
        num_lane_on_col=cfg.num_lanes,
        use_aux=False,
        fc_norm=fc_norm,
    )
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print("[WARN] load_state_dict missing=%d unexpected=%d" %
              (len(missing), len(unexpected)))
        if unexpected:
            print("[WARN] unexpected sample:", unexpected[:5])
    net.to(device).eval()
    print("[MODEL] %s | backbone=%s fc_norm=%s device=%s" %
          (os.path.basename(ckpt_path), cfg.backbone, fc_norm, device))
    return net


# ---------------------------------------------------------------------------
# 预处理：严格复刻官方 demo.py / dali_data.py
# ---------------------------------------------------------------------------
def preprocess(frame_bgr, cfg, device="cuda"):
    h_resize = int(cfg.train_height / cfg.crop_ratio)   # CULane: 320/0.6 = 533
    resized = cv2.resize(frame_bgr, (cfg.train_width, h_resize),
                         interpolation=cv2.INTER_LINEAR)
    crop = resized[-cfg.train_height:, :, :]            # 底部 320 行
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = (rgb - mean) / std
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)[None, ...]).to(device)
    return tensor


# ---------------------------------------------------------------------------
# 解码：图像像素坐标
# ---------------------------------------------------------------------------
def decode(pred, cfg, row_anchor, col_anchor, W, H, local_width=1, tta=False):
    """返回 lanes: [{slot, head, points:[[x_px,y_px], ...], n_valid}]"""
    def split(p):
        if not tta:
            return p["loc_row"], p["loc_col"], p["exist_row"], p["exist_col"]
        lr, lr_l, lr_r, _, _ = torch.chunk(p["loc_row"], 5)
        lc, _, _, lc_u, lc_d = torch.chunk(p["loc_col"], 5)
        er, er_l, er_r, _, _ = torch.chunk(p["exist_row"], 5)
        ec, _, _, ec_u, ec_d = torch.chunk(p["exist_col"], 5)
        return (lr, lc, er, ec), (lr_l, lc_l, er_l, ec_l), (lr_r, lc_r, er_r, ec_r), (lc_u, ec_u), (lc_d, ec_d)

    if tta:
        parts = split(pred)
        loc_row, loc_col, exist_row, exist_col = parts[0]
    else:
        loc_row, loc_col, exist_row, exist_col = split(pred)

    loc_row = loc_row[0].detach().cpu()
    loc_col = loc_col[0].detach().cpu()
    exist_row = exist_row[0].detach().cpu()
    exist_col = exist_col[0].detach().cpu()

    lanes = []

    # --- 行锚点头：槽位 [1,2]，预测 x，y 来自 anchor ---
    for slot in (1, 2):
        # exist_row 存的是 2 类 logit，必须先 argmax 得到 0/1 有效位
        valid = exist_row.argmax(dim=0)[:, slot]
        if valid.sum() <= cfg.num_row / 2:
            continue
        pts = []
        for k in range(cfg.num_row):
            if not valid[k]:
                continue
            peak = int(loc_row[:, k, slot].argmax())
            lo, hi = max(0, peak - local_width), min(cfg.num_cell_row - 1, peak + local_width)
            idx = torch.arange(lo, hi + 1).float()
            prob = torch.softmax(loc_row[idx.long(), k, slot], dim=0)
            x = float((prob * idx).sum() + 0.5) / (cfg.num_cell_row - 1) * W
            y = float(row_anchor[k]) * H            # 关键：相对【原图】高度，无 crop 偏移
            if 0 <= x <= W:
                pts.append([round(x, 2), round(y, 2)])
        if pts:
            lanes.append({"slot": slot, "head": "row", "points": pts,
                          "n_valid": int(valid.sum())})

    # --- 列锚点头：槽位 [0,3]，预测 y，x 来自 anchor ---
    for slot in (0, 3):
        valid = exist_col.argmax(dim=0)[:, slot]
        if valid.sum() <= cfg.num_col / 4:
            continue
        pts = []
        for k in range(cfg.num_col):
            if not valid[k]:
                continue
            peak = int(loc_col[:, k, slot].argmax())
            lo, hi = max(0, peak - local_width), min(cfg.num_cell_col - 1, peak + local_width)
            idx = torch.arange(lo, hi + 1).float()
            prob = torch.softmax(loc_col[idx.long(), k, slot], dim=0)
            y = float((prob * idx).sum() + 0.5) / (cfg.num_cell_col - 1) * H
            x = float(col_anchor[k]) * W
            if 0 <= y <= H:
                pts.append([round(x, 2), round(y, 2)])
        if pts:
            lanes.append({"slot": slot, "head": "col", "points": pts,
                          "n_valid": int(valid.sum())})

    return lanes


# ---------------------------------------------------------------------------
# 可选：像素 -> 地面点（CARLA 前视相机，pinhole 模型）
# ---------------------------------------------------------------------------
def pixel_to_ground(u, v, fx, fy, cx, cy, cam_height, pitch_deg=0.0):
    """相机坐标: x=右, y=下, z=前；世界: X=前, Y=右, Z=上。
       相机安装高度 cam_height > 0 表示镜头在路面之上；pitch>0 表示下俯。"""
    th = math.radians(pitch_deg)
    yr = (u - cx) / fx          # camera right
    zd = (v - cy) / fy          # camera down
    dz = -math.sin(th) - zd * math.cos(th)
    if dz >= -1e-6:
        return None             # 射线未与地面相交（位于地平线以上）
    t = -cam_height / dz
    X = t * (math.cos(th) - zd * math.sin(th))
    Y = t * yr
    return [round(X, 3), round(Y, 3)]


def carla_intrinsics(width, height, fov_deg=110.0):
    """CARLA sensor.camera.rgb 的 fov 是水平 FOV；像素近似为正方形。"""
    fx = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    fy = fx
    return fx, fy, width / 2.0, height / 2.0


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def iter_inputs(path, max_frames=0):
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    if os.path.isdir(path):
        idx = 0
        for name in sorted(os.listdir(path)):
            if max_frames and idx >= max_frames:
                break
            if name.lower().endswith(exts):
                yield name, cv2.imread(os.path.join(path, name))
                idx += 1
    elif path.lower().endswith(exts):
        yield os.path.basename(path), cv2.imread(path)
    else:
        cap = cv2.VideoCapture(path)
        idx = 0
        while True:
            if max_frames and idx >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            yield "frame_%06d" % idx, frame
            idx += 1
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--test_model", required=True)
    ap.add_argument("--input", required=True, help="image / video / directory")
    ap.add_argument("--output-dir", default="./lane_json")
    ap.add_argument("--vis-dir", default=None)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--cam-fov", type=float, default=110.0)
    ap.add_argument("--cam-height", type=float, default=None,
                    help="若给出，则同时输出地面坐标 (ego: X前/Y右, 单位m)")
    ap.add_argument("--cam-pitch", type=float, default=0.0)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    row_anchor, col_anchor = build_anchors(cfg)
    net = build_model(cfg, args.test_model, args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.vis_dir:
        os.makedirs(args.vis_dir, exist_ok=True)

    with torch.no_grad():
        for idx, (name, frame) in enumerate(iter_inputs(args.input, args.max_frames)):
            if frame is None:
                continue
            H, W = frame.shape[:2]
            tensor = preprocess(frame, cfg, args.device)
            pred = net.forward_tta(tensor) if args.tta else net(tensor)
            lanes = decode(pred, cfg, row_anchor, col_anchor, W, H, tta=args.tta)

            record = {
                "frame_id": idx,
                "source": name,
                "width": W,
                "height": H,
                "lanes": lanes,
            }
            if args.cam_height is not None:
                fx, fy, cx, cy = carla_intrinsics(W, H, args.cam_fov)
                for lane in lanes:
                    lane["ground_xy"] = [
                        pixel_to_ground(p[0], p[1], fx, fy, cx, cy,
                                        args.cam_height, args.cam_pitch)
                        for p in lane["points"]
                    ]

            with open(os.path.join(args.output_dir, "%06d.json" % idx), "w") as fp:
                json.dump(record, fp, ensure_ascii=False)

            if args.vis_dir:
                vis = frame.copy()
                for lane in lanes:
                    pts = np.asarray(lane["points"], dtype=np.int32)
                    if len(pts) > 1:
                        cv2.polylines(vis, [pts], False, (0, 255, 0), 3, cv2.LINE_AA)
                cv2.imwrite(os.path.join(args.vis_dir, "%06d.jpg" % idx), vis)

            if idx % 20 == 0:
                print("[DET] %d %s lanes=%d" % (idx, name, len(lanes)))

    print("[DONE] JSON ->", args.output_dir)


if __name__ == "__main__":
    main()
