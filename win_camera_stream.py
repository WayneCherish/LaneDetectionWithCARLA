#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Windows 侧摄像头采集与帧传输（配合 WSL 实时车道线检测）

设计要点：
  - Windows 作为【TCP 客户端】，连接 WSL 侧服务端 (127.0.0.1:PORT)。
    WSL2 的 localhost forwarding 使 Windows 可直接访问 WSL 中监听的端口，
    这样无需在 Windows 防火墙开放入站规则。
  - 采用【请求-响应】背压协议：WSL 每次准备好推理才请求一帧，
    Windows 收到请求后抓取【当前最新帧】并回传，避免 TCP 缓冲区堆积旧帧。
  - 帧格式: [4字节大端长度][JPEG bytes]，WSL 侧 cv2.imdecode 还原。
  - 另提供 --mode dir：直接把最新帧原子写入共享目录，供 WSL 轮询读取，
    作为网络不通时的降级路径（与 carla_front_capture.py 的目录协议一致）。

运行（Windows PowerShell, carla_env 已装 OpenCV 4.12）：
  & "D:\\Users\\Alienware\\miniconda3\\envs\\carla_env\\python.exe" `
      win_camera_stream.py --mode tcp --camera 0 --port 5555
"""
import argparse
import os
import socket
import struct
import time

import cv2


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf.extend(chunk)
    return bytes(buf)


def open_camera(index, backend="dshow"):
    if backend == "dshow":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened() and backend == "dshow":
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError("cannot open camera index=%d" % index)
    return cap


def run_tcp(args, cap):
    frame_id = 0
    while True:
        if args.max_frames and frame_id >= args.max_frames:
            break
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(args.timeout)
        try:
            sock.connect((args.host, args.port))
            print("[TCP] connected to WSL server %s:%d" % (args.host, args.port))
            while True:
                if args.max_frames and frame_id >= args.max_frames:
                    break
                req = recv_exact(sock, 1)
                if req != b"\x01":
                    print("[TCP] unexpected request byte:", req)
                    break
                ok, frame = cap.read()
                if not ok:
                    print("[WARN] camera read failed, send empty frame")
                    sock.sendall(struct.pack(">I", 0))
                    continue
                if args.mirror:
                    frame = cv2.flip(frame, 1)
                enc = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality]
                )[1].tobytes()
                sock.sendall(struct.pack(">I", len(enc)) + enc)
                frame_id += 1
                if frame_id % 30 == 0:
                    print("[TCP] sent %d frames" % frame_id)
        except (ConnectionError, socket.timeout, OSError) as exc:
            print("[TCP] disconnected (%s), retry in %.1fs" % (exc, args.retry))
        finally:
            sock.close()
        time.sleep(args.retry)


def run_dir(args, cap):
    outdir = args.outdir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "shared_frames"
    )
    os.makedirs(outdir, exist_ok=True)
    tmp = os.path.join(outdir, "latest.jpg.tmp")
    final = os.path.join(outdir, "latest.jpg")
    frame_id = 0
    while True:
        if args.max_frames and frame_id >= args.max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        if args.mirror:
            frame = cv2.flip(frame, 1)
        # imwrite 依赖扩展名选编码器，.tmp 无编码器；用 imencode 显式指定 jpg
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        if not ok:
            continue
        with open(tmp, "wb") as fp:
            fp.write(buf.tobytes())
        os.replace(tmp, final)  # 原子替换，WSL 侧读到的一定是完整帧
        frame_id += 1
        if args.interval > 0:
            time.sleep(args.interval)
        if frame_id % 30 == 0:
            print("[DIR] wrote %d frames -> %s" % (frame_id, final))


def main():
    ap = argparse.ArgumentParser(description="Windows camera frame source for WSL UFLD inference")
    ap.add_argument("--mode", choices=["tcp", "dir"], default="tcp")
    ap.add_argument("--camera", type=int, default=0, help="camera index (0=Integrated Webcam)")
    ap.add_argument("--backend", choices=["dshow", "any"], default="dshow")
    ap.add_argument("--host", default="127.0.0.1", help="WSL server host (localhost forwarding)")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--outdir", default=None, help="dir mode output directory")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--mirror", action="store_true", help="horizontally flip (selfie view)")
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--retry", type=float, default=2.0)
    ap.add_argument("--interval", type=float, default=0.0, help="dir mode min interval (s)")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = unlimited")
    args = ap.parse_args()

    cap = open_camera(args.camera, args.backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("[CAM] index=%d  %dx%d  backend=%s" %
          (args.camera, actual_w, actual_h, args.backend))

    try:
        if args.mode == "tcp":
            run_tcp(args, cap)
        else:
            run_dir(args, cap)
    except KeyboardInterrupt:
        print("[STOP] interrupted by user")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
