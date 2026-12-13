#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WSL 侧实时车道线检测：接收 Windows 摄像头帧 -> UFLD-v2 推理 -> 输出 JSON/叠加图

两种帧来源：
  tcp - 监听 0.0.0.0:PORT，Windows 侧 win_camera_stream.py --mode tcp 连入；
        本端每次发 1 字节 0x01 请求一帧，对方回 [4字节大端长度][JPEG]。
        请求-响应模式自带背压，不会堆积旧帧。
  dir - 轮询共享目录 latest.jpg，按 mtime 判断新帧（网络不通时的降级路径）。

输出：
  <out-dir>/lanes/%06d.json   结构化车道线（图像像素坐标，可选地面坐标）
  <out-dir>/overlay.jpg       最近一帧的叠加结果（原子写入，供 Windows 显示）
  --display                   在 WSLg 中直接弹窗显示（需 cv2 GUI 支持）

运行（WSL UniAD, conda env MapTR, 项目根目录）：
  python wsl_realtime_lane.py configs/culane_res18.py \
      --test_model weights/culane_res18.pth --mode tcp --port 5555 \
      --out-dir /tmp/lane_rt --display
"""
import argparse
import json
import os
import socket
import struct
import time

import cv2
import numpy as np
import torch

from ufld_lane_detector import build_anchors, build_model, preprocess, decode


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame_tcp(sock):
    size = struct.unpack(">I", recv_exact(sock, 4))[0]
    if size == 0:
        return None
    if size > 50 * 1024 * 1024:
        raise ValueError("frame too large: %d bytes" % size)
    data = recv_exact(sock, size)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def serve_tcp(args, cfg, row_anchor, col_anchor, net, lanes_dir, overlay_path):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    srv.settimeout(args.timeout)
    print("[TCP] listening on %s:%d, waiting for Windows camera ..." %
          (args.host, args.port))

    frame_id = 0
    t0 = time.time()
    while True:
        if args.max_frames and frame_id >= args.max_frames:
            break
        try:
            conn, addr = srv.accept()
        except socket.timeout:
            continue
        print("[TCP] client connected:", addr)
        conn.settimeout(args.timeout)
        try:
            while True:
                if args.max_frames and frame_id >= args.max_frames:
                    break
                conn.sendall(b"\x01")
                frame = recv_frame_tcp(conn)
                if frame is None:
                    continue
                frame_id = process_frame(
                    frame, frame_id, cfg, row_anchor, col_anchor, net,
                    args, lanes_dir, overlay_path
                )
                elapsed = time.time() - t0
                if frame_id % 10 == 0 and elapsed > 0:
                    print("[FPS] %d frames / %.1fs = %.1f fps" %
                          (frame_id, elapsed, frame_id / elapsed))
        except (ConnectionError, socket.timeout, OSError, ValueError) as exc:
            print("[TCP] client error (%s), waiting for reconnect" % exc)
        finally:
            conn.close()
    srv.close()


def serve_dir(args, cfg, row_anchor, col_anchor, net, lanes_dir, overlay_path):
    watch = args.watch_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "shared_frames", "latest.jpg"
    )
    if os.path.isdir(watch):
        watch = os.path.join(watch, "latest.jpg")
    print("[DIR] watching %s" % watch)
    frame_id = 0
    last_mtime = 0.0
    t0 = time.time()
    while True:
        if args.max_frames and frame_id >= args.max_frames:
            break
        try:
            mtime = os.path.getmtime(watch)
        except OSError:
            time.sleep(0.1)
            continue
        if mtime <= last_mtime:
            time.sleep(0.02)
            continue
        last_mtime = mtime
        frame = cv2.imread(watch)
        if frame is None:
            continue
        frame_id = process_frame(
            frame, frame_id, cfg, row_anchor, col_anchor, net,
            args, lanes_dir, overlay_path
        )
        elapsed = time.time() - t0
        if frame_id % 10 == 0 and elapsed > 0:
            print("[FPS] %d frames / %.1fs = %.1f fps" %
                  (frame_id, elapsed, frame_id / elapsed))


def process_frame(frame, frame_id, cfg, row_anchor, col_anchor, net, args,
                  lanes_dir, overlay_path):
    H, W = frame.shape[:2]
    tensor = preprocess(frame, cfg, args.device)
    with torch.no_grad():
        pred = net(tensor)
    lanes = decode(pred, cfg, row_anchor, col_anchor, W, H)

    record = {
        "frame_id": frame_id,
        "width": W,
        "height": H,
        "lanes": lanes,
        "ts": time.time(),
    }
    with open(os.path.join(lanes_dir, "%06d.json" % frame_id), "w") as fp:
        json.dump(record, fp, ensure_ascii=False)

    if overlay_path or args.display:
        vis = frame.copy()
        for lane in lanes:
            pts = np.asarray(lane["points"], dtype=np.int32)
            if len(pts) > 1:
                cv2.polylines(vis, [pts], False, (0, 255, 0), 3, cv2.LINE_AA)
        if overlay_path:
            tmp = overlay_path + ".tmp"
            # imwrite 依赖扩展名选编码器，.tmp 无编码器；用 imencode 显式指定 jpg
            ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                with open(tmp, "wb") as fp:
                    fp.write(buf.tobytes())
                os.replace(tmp, overlay_path)
        if args.display:
            cv2.imshow("UFLD-v2 Realtime Lane", vis)
            cv2.waitKey(1)
    return frame_id + 1


def main():
    ap = argparse.ArgumentParser(description="UFLD-v2 realtime lane detection for camera frames")
    ap.add_argument("config")
    ap.add_argument("--test_model", required=True)
    ap.add_argument("--mode", choices=["tcp", "dir"], default="tcp")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--watch-dir", default=None, help="dir mode: directory or latest.jpg path")
    ap.add_argument("--out-dir", default="/tmp/lane_rt")
    ap.add_argument("--display", action="store_true", help="show WSLg window")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = unlimited")
    args = ap.parse_args()

    cfg = None
    from utils.config import Config
    cfg = Config.fromfile(args.config)
    row_anchor, col_anchor = build_anchors(cfg)
    net = build_model(cfg, args.test_model, args.device)

    lanes_dir = os.path.join(args.out_dir, "lanes")
    os.makedirs(lanes_dir, exist_ok=True)
    overlay_path = os.path.join(args.out_dir, "overlay.jpg")

    try:
        if args.mode == "tcp":
            serve_tcp(args, cfg, row_anchor, col_anchor, net, lanes_dir, overlay_path)
        else:
            serve_dir(args, cfg, row_anchor, col_anchor, net, lanes_dir, overlay_path)
    except KeyboardInterrupt:
        print("[STOP] interrupted by user")
    finally:
        if args.display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
