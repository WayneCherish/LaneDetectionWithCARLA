#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CARLA 前风挡摄像头采集 -> 共享目录（供 WSL UFLD-v2 检测 + OpenGL 显示消费）

运行环境：Windows Python 3.12 + carla 0.9.16 wheel
    pip install L:/CARLA/PythonAPI/carla/dist/carla-0.9.16-cp312-cp312-win_amd64.whl
    python carla_front_capture.py --out-root L:/CARLA_.../output/bridge

约定（与 SurroundView3D 的 CarlaDataSource 目录扫描风格一致）：
    <out-root>/frames/%06d.png   相机原始帧
    <out-root>/meta/%06d.json    帧元数据（相机位姿/内参/时间戳）
    <out-root>/lanes/%06d.json   WSL 检测器写入的车道线结果（像素 + 可选地面坐标）
先写 .tmp 再原子 rename，避免消费端读到半文件。
"""
import argparse
import json
import os
import time

import carla


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(obj, fp, ensure_ascii=False)
    os.replace(tmp, path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--map", default="Town03")
    p.add_argument("--vehicle", default="vehicle.tesla.model3")
    p.add_argument("--out-root", default=r"L:/CARLA/PythonAPI/WayneIsComing/CARLA_Autonomous_Dataset/output/bridge")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fov", type=float, default=110.0)
    p.add_argument("--cam-x", type=float, default=2.0, help="相对车辆原点的前向偏移 (m)")
    p.add_argument("--cam-z", type=float, default=1.6, help="相对车辆原点的高度 (m)")
    p.add_argument("--every", type=int, default=3, help="每 N 个仿真 tick 保存一帧")
    p.add_argument("--duration", type=float, default=60.0, help="采集时长 (s)，0=无限")
    p.add_argument("--autopilot", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    for d in ("frames", "meta", "lanes"):
        os.makedirs(os.path.join(args.out_root, d), exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.load_world(args.map)

    # 同步模式：保证帧号与数据一一对应
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05          # 20 Hz
    world.apply_settings(settings)

    bp_lib = world.get_blueprint_library()
    veh_bp = bp_lib.find(args.vehicle)
    spawn = world.get_map().get_spawn_points()[0]
    vehicle = world.spawn_actor(veh_bp, spawn)
    if args.autopilot:
        vehicle.set_autopilot(True)

    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(args.width))
    cam_bp.set_attribute("image_size_y", str(args.height))
    cam_bp.set_attribute("fov", str(args.fov))
    cam_tf = carla.Transform(carla.Location(x=args.cam_x, z=args.cam_z),
                             carla.Rotation(yaw=0.0))
    camera = world.spawn_actor(cam_bp, cam_tf, attach_to=vehicle)

    latest = {"image": None, "frame": -1}
    camera.listen(lambda img: latest.update(image=img, frame=img.frame))

    print("[CARLA] world=%s vehicle=%s cam=%dx%d fov=%.1f" %
          (args.map, args.vehicle, args.width, args.height, args.fov))
    print("[CARLA] output ->", args.out_root)

    start = time.time()
    tick = 0
    saved = 0
    try:
        while True:
            world.tick()
            tick += 1
            if tick % args.every or latest["image"] is None:
                continue
            img = latest["image"]
            seq = saved
            frame_path = os.path.join(args.out_root, "frames", "%06d.png" % seq)
            img.save_to_disk(frame_path)

            tf = camera.get_transform()
            vtf = vehicle.get_transform()
            meta = {
                "frame_id": seq,
                "carla_frame": img.frame,
                "timestamp": time.time() - start,
                "width": args.width,
                "height": args.height,
                "fov_horizontal": args.fov,
                "fx": (args.width / 2.0) /
                      __import__("math").tan(__import__("math").radians(args.fov) / 2.0),
                "camera": {"x": tf.location.x, "y": tf.location.y, "z": tf.location.z,
                           "yaw": tf.rotation.yaw, "pitch": tf.rotation.pitch},
                "vehicle": {"x": vtf.location.x, "y": vtf.location.y, "z": vtf.location.z,
                            "yaw": vtf.rotation.yaw},
            }
            atomic_json(os.path.join(args.out_root, "meta", "%06d.json" % seq), meta)
            saved += 1
            if saved % 50 == 0:
                print("[CAPTURE] %d frames" % saved)
            if args.duration > 0 and time.time() - start > args.duration:
                break
    finally:
        camera.stop()
        camera.destroy()
        vehicle.destroy()
        settings.synchronous_mode = False
        world.apply_settings(settings)
        print("[CARLA] done, %d frames" % saved)


if __name__ == "__main__":
    main()
