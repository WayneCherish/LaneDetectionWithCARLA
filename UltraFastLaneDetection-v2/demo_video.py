import torch
import os
import cv2
import numpy as np
from model.model import parsingNet
from utils.common import merge_config
from utils.dist_utils import dist_print
import torchvision.transforms as transforms
from data.constant import culane_row_anchor, tusimple_row_anchor
import scipy.special

def preprocess(frame, img_height, img_width):
    """
    预处理单帧图像，使其符合模型输入要求
    """
    # 调整大小: 注意 Ultra-Fast-Lane-Detection 默认输入是 H=288, W=800
    # 但为了保持比例，通常先resize再padding，或者直接resize。
    # 这里采用官方demo常用的直接resize方式，虽然可能轻微变形，但推理最快。
    img = cv2.resize(frame, (img_width, img_height))
    
    # BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 归一化
    img = img.astype(np.float32) / 255.0
    
    # 标准化 (ImageNet mean/std)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    for i in range(3):
        img[:, :, i] = (img[:, :, i] - mean[i]) / std[i]
        
    # HWC -> CHW
    img = np.transpose(img, (2, 0, 1))
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    return img

def postprocess(out, row_anchor, col_sample, num_lanes=4):
    """
    将模型输出转换为车道线坐标
    """
    # out shape: [1, grid_num+1, cls_num_per_lane, num_lanes]
    # 移除 batch 维度
    out = out.squeeze(0)
    
    # softmax 计算概率
    out = scipy.special.softmax(out[:-1, :, :], axis=0)
    
    # 获取每个位置概率最大的索引 (grid index)
    idx = np.argmax(out, axis=0)
    
    # 过滤掉表示"无车道线"的索引 (通常最后一个索引代表背景/无车道)
    # 注意：具体阈值和逻辑取决于训练时的配置，这里假设 grid_num+1 中最后一个是背景
    # 在 Tusimple/CULane 配置中，通常 idx == grid_num 表示无效
    
    # 获取网格对应的实际 x 坐标
    # col_sample 是 linspace(0, width-1, grid_num)
    inv_idx = np.where(idx < out.shape-1) # 排除背景类
    
    # 初始化结果数组
    # row_anchor 长度即为 cls_num_per_lane
    lanes_x = [[] for _ in range(num_lanes)]
    
    # 将网格索引映射回原始图像宽度的 x 坐标
    # 注意：这里的映射逻辑需要根据具体的 col_sample 定义来调整
    # 假设 col_sample 是对应 resize 后宽度 (800) 的采样点
    grid_num = out.shape - 1
    
    for lane_idx in range(num_lanes):
        for row_idx, anchor_val in enumerate(row_anchor):
            # 获取该行在当前车道上的预测 grid 索引
            current_idx = idx[row_idx, lane_idx]
            
            # 如果预测有效 (不是背景类)
            if current_idx < grid_num:
                # 计算 x 坐标
                x = col_sample[current_idx]
                lanes_x[lane_idx].append((x, anchor_val))
                
    return lanes_x

if __name__ == "__main__":
    # 1. 加载配置
    # 默认使用 tusimple 配置，如果你用的是 culane 模型，请改为 configs/culane.py
    args, cfg = merge_config()
    
    # 手动指定配置文件路径，避免命令行参数麻烦 (可选)
    # 如果 merge_config 支持命令行传参，也可以 python demo_video.py configs/tusimple.py --test_model xxx.pth
    # 这里假设你通过命令行传入: python demo_video.py configs/tusimple.py --test_model tusimple_18.pth
    
    dist_print('Start testing...')
    
    # 确定数据集类型以选择正确的 row_anchor
    if cfg.dataset == 'CULane':
        row_anchor = culane_row_anchor
        cls_num_per_lane = 18
        # CULane 输入通常是 288x800
        img_h, img_w = 288, 800
    elif cfg.dataset == 'Tusimple':
        row_anchor = tusimple_row_anchor
        cls_num_per_lane = 56
        # Tusimple 输入通常是 288x800
        img_h, img_w = 288, 800
    else:
        raise NotImplementedError
        
    # 2. 加载模型
    net = parsingNet(pretrained=False, backbone=cfg.backbone, 
                     cls_dim=(cfg.griding_num + 1, cls_num_per_lane, 4), 
                     use_aux=False).cuda()
                     
    # 加载权重
    state_dict = torch.load(cfg.test_model, map_location='cpu')['model']
    compatible_state_dict = {}
    for k, v in state_dict.items():
        if 'module.' in k:
            compatible_state_dict[k[7:]] = v
        else:
            compatible_state_dict[k] = v
            
    net.load_state_dict(compatible_state_dict, strict=False)
    net.eval()
    
    # 3. 准备视频读取和写入
    video_path = "example.mp4"  # 替换为你的视频路径
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        exit()
        
    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 设置输出视频
    output_path = "output_example.avi"
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out_video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # 生成列采样点 (对应 resize 后的宽度 800)
    col_sample = np.linspace(0, img_w - 1, cfg.griding_num)
    
    print(f"Processing video: {video_path}")
    print(f"Output saved to: {output_path}")
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        if frame_count % 10 == 0:
            print(f"Processing frame {frame_count}...")
            
        # 4. 预处理
        input_img = preprocess(frame, img_h, img_w)
        input_tensor = torch.from_numpy(input_img).cuda()
        
        # 5. 推理
        with torch.no_grad():
            out = net(input_tensor)
            
        # 6. 后处理
        lanes_x = postprocess(out, row_anchor, col_sample, num_lanes=4)
        
        # 7. 可视化
        # 需要将预测的 x 坐标从 resize 后的尺寸 (800) 映射回原始视频尺寸
        scale_x = width / img_w
        scale_y = height / img_h
        
        for lane_pts in lanes_x:
            if len(lane_pts) < 2:
                continue
            # 转换坐标
            pts = [(int(x * scale_x), int(y * scale_y)) for x, y in lane_pts]
            # 绘制线条
            for i in range(len(pts) - 1):
                cv2.line(frame, pts[i], pts[i+1], (0, 255, 0), 5) # 绿色线条
                
        # 写入输出视频
        out_video.write(frame)
        
        # 可选：实时显示 (按 q 退出)
        # cv2.imshow("Lane Detection", frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

    cap.release()
    out_video.release()
    # cv2.destroyAllWindows()
    print("Done!")
