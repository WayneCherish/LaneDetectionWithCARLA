import argparse
import cv2
import torch
import numpy as np
import torchvision.transforms as transforms
from PIL import Image

from model.model_culane import parsingNet  # 如果是22版引用 model22，普通版引用 model.model
from utils.config import Config

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--test_model', help='the path of test model')
    parser.add_argument('--video_path', default='input.mp4', help='input video path')
    parser.add_argument('--output_path', default='output.mp4', help='output video path')
    return parser.parse_args()

def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)

    # 1. 初始化 UFLDv2 模型
    net = parsingNet(
        pretrained=False,
        backbone=cfg.backbone,
        size=(cfg.train_height, cfg.train_width),  #(288,800),# CULane 数据集的默认图像输入尺寸为 (高: 288, 宽: 800)
        num_grid_row=cfg.num_cell_row,
        num_cls_row=cfg.num_row,
        num_grid_col=cfg.num_cell_col,
        num_cls_col=cfg.num_col,
        num_lane_on_row=cfg.num_lanes,
        num_lane_on_col=cfg.num_lanes,
        use_aux=False
    )

    # 2. 加载模型权重
    # state_dict = torch.load(args.test_model, map_location='cpu')
    # if 'model' in state_dict:
    #     state_dict = state_dict['model']

    # new_state_dict = {}
    # for k, v in state_dict.items():
    #     name = k[7:] if k.startswith('module.') else k
    #     new_state_dict[name] = v

    # net.load_state_dict(new_state_dict, strict=False)
    # 2. 加载模型权重
    print(f"Loading weights from {args.test_model}...")
    state_dict = torch.load(args.test_model, map_location='cpu')
    
    # 兼容各种 UFLDv2 保存格式
    if 'model' in state_dict:
        state_dict = state_dict['model']
    elif 'net' in state_dict:
        state_dict = state_dict['net']
    elif 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']

    # new_state_dict = {}
    # for k, v in state_dict.items():
    #     # UFLDv2 常规去前缀，兼容 module. 和 net. 等
    #     name = k.replace('module.', '').replace('net.', '') 
    #     new_state_dict[name] = v
    new_state_dict = {}
    for k, v in state_dict.items():
        # UFLDv2 常规去前缀，兼容 module. 和 net. 等
        name = k.replace('module.', '').replace('net.', '') 
        
        # === 核心修复：处理版本差异导致的 cls 层索引偏移 ===
        if name == 'cls.0.weight':
            name = 'cls.1.weight'
        elif name == 'cls.0.bias':
            name = 'cls.1.bias'
        elif name == 'cls.2.weight':
            name = 'cls.3.weight'
        elif name == 'cls.2.bias':
            name = 'cls.3.bias'
            
        new_state_dict[name] = v
    # 🛑 核心绝招：由于网格数配置不一致导致的维度冲突，直接剔除冲突的 cls.3
    # if 'cls.3.weight' in new_state_dict:
    #     print("⚠️ 自动剔除尺寸冲突的分类层权重 (cls.3)，以保证模型成功加载骨干网络")
    #     del new_state_dict['cls.3.weight']
    #     del new_state_dict['cls.3.bias']

    # 🚨 这里改为 strict=True，如果名字对不上它会直接报错，方便我们排查
    try:
        net.load_state_dict(new_state_dict, strict=True)
        print("✅ 模型权重完全匹配，加载成功！")
    except RuntimeError as e:
        print("❌ 模型权重名字不匹配，尝试使用 strict=False 强行加载...")
        missing, unexpected = net.load_state_dict(new_state_dict, strict=False)
        print(f"丢失的权重 (Missing): {len(missing)} 个")
        print(f"多余的权重 (Unexpected): {len(unexpected)} 个")
        # 打印前 5 个丢失的以便调试
        if len(missing) > 0:
            print(f"举例丢失的 key: {missing[:5]}")

    # net = net.cuda()
    # net.eval()
    net = net.cuda()
    net.eval()

    # 3. 图像预处理变换
    img_transforms = transforms.Compose([
        transforms.Resize((cfg.train_height, cfg.train_width)),#(288,800)),#
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    # 4. 视频读取与写入配置
    cap = cv2.VideoCapture(args.video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_path, fourcc, fps, (width, height))

    print("Starting video processing...")

    with torch.no_grad():
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 图像转换及推理
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            input_tensor = img_transforms(pil_img).unsqueeze(0).cuda()

            # UFLDv2 输出包含 row 和 col 两个方向的预测
            # out_row, out_col = net(input_tensor)

            # 运行模型推理，使用 preds 来接收，避免和 cv2.VideoWriter(out) 冲突
            preds = net(input_tensor)

            # 提取具体的张量
            if isinstance(preds, dict):
                loc_row = preds['loc_row']
                loc_col = preds['loc_col']
                exist_row = preds['exist_row']
                exist_col = preds['exist_col']
            elif isinstance(preds, tuple):
                # 兼容部分特殊改版的返回元组 (loc_row, loc_col, exist_row, exist_col)
                loc_row, loc_col, exist_row, exist_col = preds[:4]
            
            # 在这里将预测出的点绘制回原始 frame 上（目前未写渲染逻辑）
            # ================= 渲染车道线代码 =================
            
            # --- 1. 解析 Row 方向预测 (基于水平锚点找 X 坐标) ---
            loc_row_tensor = loc_row[0]  # 去除 batch 维度 [num_grid_row, num_cls_row, num_lanes]
            # 计算非背景区域的 Softmax 概率
            prob_row = torch.softmax(loc_row_tensor[:-1, :, :], dim=0)
            # 生成网格索引期望值
            idx_row = torch.arange(cfg.num_cell_row - 1, device=loc_row_tensor.device).float().view(-1, 1, 1)
            pos_row = torch.sum(prob_row * idx_row, dim=0).cpu().numpy()  # [num_cls_row, num_lanes]
            # 通过 argmax 判断该锚点上是否存在车道线点 (索引没到最后一个即为存在)
            valid_row = torch.argmax(loc_row_tensor, dim=0).cpu().numpy() < (cfg.num_cell_row - 1)

            # --- 2. 解析 Col 方向预测 (基于垂直锚点找 Y 坐标) ---
            loc_col_tensor = loc_col[0]  # [num_grid_col, num_cls_col, num_lanes]
            prob_col = torch.softmax(loc_col_tensor[:-1, :, :], dim=0)
            idx_col = torch.arange(cfg.num_cell_col - 1, device=loc_col_tensor.device).float().view(-1, 1, 1)
            pos_col = torch.sum(prob_col * idx_col, dim=0).cpu().numpy()  # [num_cls_col, num_lanes]
            valid_col = torch.argmax(loc_col_tensor, dim=0).cpu().numpy() < (cfg.num_cell_col - 1)

            # # --- 3. 动态生成锚点 ---
            # # 直接使用真实的训练分辨率 288 和 800
            # row_anchor = np.linspace(121, 288 - 1, cfg.num_row)
            # col_anchor = np.linspace(0, 800 - 1, cfg.num_col)

            # # --- 4. 映射到原图并绘制 ---
            # color_row = (0, 255, 0)
            # color_col = (255, 0, 0)
            
            # # 绘制 Row 方向的点
            # for i in range(cfg.num_lanes):
            #     for j in range(cfg.num_row):
            #         if valid_row[j, i]:
            #             x_val = (pos_row[j, i] / (cfg.num_cell_row - 1)) * width
            #             y_val = (row_anchor[j] / 288) * height  # ⬅️ cfg.train_height 改为 288
            #             cv2.circle(frame, (int(x_val), int(y_val)), 5, color_row, -1)

            # # 绘制 Col 方向的点 
            # for i in range(cfg.num_lanes):
            #     for j in range(cfg.num_col):
            #         if valid_col[j, i]:
            #             y_val = (pos_col[j, i] / (cfg.num_cell_col - 1)) * height
            #             x_val = (col_anchor[j] / 800) * width   # ⬅️ cfg.train_width 改为 800
            #             cv2.circle(frame, (int(x_val), int(y_val)), 5, color_col, -1)
            # --- 3. 动态生成锚点 ---
            row_anchor = np.linspace(160, cfg.train_height - 1, cfg.num_row)
            col_anchor = np.linspace(0, cfg.train_width - 1, cfg.num_col)

            # 映射绘制
            for i in range(cfg.num_lanes):
                for j in range(cfg.num_row):
                    if valid_row[j, i]:
                        x_val = (pos_row[j, i] / (cfg.num_cell_row - 1)) * width
                        y_val = (row_anchor[j] / cfg.train_height) * height  # ⬅️ 用 cfg.train_height
                        cv2.circle(frame, (int(x_val), int(y_val)), 5, (0, 255, 0), -1)

            for i in range(cfg.num_lanes):
                for j in range(cfg.num_col):
                    if valid_col[j, i]:
                        y_val = (pos_col[j, i] / (cfg.num_cell_col - 1)) * height
                        x_val = (col_anchor[j] / cfg.train_width) * width   # ⬅️ 用 cfg.train_width
                        cv2.circle(frame, (int(x_val), int(y_val)), 5, (255, 0, 0), -1)
                                    
            out.write(frame)

    cap.release()
    out.release()
    print(f"Finished. Saved to {args.output_path}")

if __name__ == '__main__':
    main()