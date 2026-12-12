import argparse
import cv2
import torch
import numpy as np
import torchvision.transforms as transforms
from PIL import Image

from model.model_culane import parsingNet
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
        size=(cfg.train_height, cfg.train_width),
        num_grid_row=cfg.num_cell_row,
        num_cls_row=cfg.num_row,
        num_grid_col=cfg.num_cell_col,
        num_cls_col=cfg.num_col,
        num_lane_on_row=cfg.num_lanes,
        num_lane_on_col=cfg.num_lanes,
        use_aux=False
    )

    # 2. 加载模型权重
    print(f"Loading weights from {args.test_model}...")
    state_dict = torch.load(args.test_model, map_location='cpu')
    
    if 'model' in state_dict:
        state_dict = state_dict['model']
    elif 'net' in state_dict:
        state_dict = state_dict['net']
    elif 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']

    new_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace('module.', '').replace('net.', '') 
        
        if name == 'cls.0.weight':
            name = 'cls.1.weight'
        elif name == 'cls.0.bias':
            name = 'cls.1.bias'
        elif name == 'cls.2.weight':
            name = 'cls.3.weight'
        elif name == 'cls.2.bias':
            name = 'cls.3.bias'
            
        new_state_dict[name] = v

    try:
        net.load_state_dict(new_state_dict, strict=True)
        print("✅ 模型权重完全匹配，加载成功！")
    except RuntimeError as e:
        print("❌ 模型权重名字不匹配，尝试使用 strict=False 强行加载...")
        missing, unexpected = net.load_state_dict(new_state_dict, strict=False)
        print(f"丢失的权重 (Missing): {len(missing)} 个")
        print(f"多余的权重 (Unexpected): {len(unexpected)} 个")

    net = net.cuda()
    net.eval()

    # 3. 图像预处理变换
    img_transforms = transforms.Compose([
        transforms.Resize((cfg.train_height, cfg.train_width)),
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

    # CULane 裁剪起始点（原图高度乘以 crop_ratio）
    crop_ymin = int(height * cfg.crop_ratio)

    with torch.no_grad():
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 复制一份原始未剪切的帧，用于最终全图绘制
            orig_frame = frame.copy()

            # 仅截取下方区域送入模型推理
            cropped_frame = frame[crop_ymin:, :, :]
            img_rgb = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            input_tensor = img_transforms(pil_img).unsqueeze(0).cuda()

            preds = net(input_tensor)

            print(type(preds))

            if isinstance(preds,tuple):
                for p in preds:
                    print(p.shape)

            if isinstance(preds,dict):
                for k,v in preds.items():
                    print(k,v.shape)

            if isinstance(preds, dict):
                loc_row = preds['loc_row']
                loc_col = preds['loc_col']
            elif isinstance(preds, tuple):
                loc_row, loc_col = preds[:2]
            
            # --- 1. 解析 Row 方向预测 ---
            loc_row_tensor = loc_row[0]  
            prob_row = torch.softmax(loc_row_tensor[:-1, :, :], dim=0)
            idx_row = torch.arange(cfg.num_cell_row - 1, device=loc_row_tensor.device).float().view(-1, 1, 1)
            pos_row = torch.sum(prob_row * idx_row, dim=0).cpu().numpy()  
            valid_row = torch.argmax(loc_row_tensor, dim=0).cpu().numpy() < (cfg.num_cell_row - 1)

            # --- 2. 解析 Col 方向预测 ---
            loc_col_tensor = loc_col[0]  
            prob_col = torch.softmax(loc_col_tensor[:-1, :, :], dim=0)
            idx_col = torch.arange(cfg.num_cell_col - 1, device=loc_col_tensor.device).float().view(-1, 1, 1)
            pos_col = torch.sum(prob_col * idx_col, dim=0).cpu().numpy()  
            valid_col = torch.argmax(loc_col_tensor, dim=0).cpu().numpy() < (cfg.num_cell_col - 1)

            # --- 3. 动态生成锚点 ---
            row_anchor = np.linspace(160, cfg.train_height - 1, cfg.num_row)
            # row_anchor = np.array(cfg.row_anchor)
            col_anchor = np.linspace(0, cfg.train_width - 1, cfg.num_col)

            # # --- 4. 投影并绘制到未经剪切的原始图像 (orig_frame) 上 ---
            # # 绘制 Row 方向的点 (绿色)
            # for i in range(cfg.num_lanes):
            #     for j in range(cfg.num_row):
            #         if valid_row[j, i]:
            #             x_val = (pos_row[j, i] / (cfg.num_cell_row - 1)) * width
            #             y_net_ratio = row_anchor[j] / cfg.train_height
            #             # 核心：将局部纵坐标正确投影回全尺寸原始图像
            #             y_val = y_net_ratio * (height - crop_ymin) + crop_ymin
            #             cv2.circle(orig_frame, (int(x_val), int(y_val)), 5, (0, 255, 0), -1)

            # # 绘制 Col 方向的点 (蓝色)
            # for i in range(cfg.num_lanes):
            #     for j in range(cfg.num_col):
            #         if valid_col[j, i]:
            #             y_net_ratio = pos_col[j, i] / (cfg.num_cell_col - 1)
            #             y_val = y_net_ratio * (height - crop_ymin) + crop_ymin
            #             x_val = (col_anchor[j] / cfg.train_width) * width 
            #             cv2.circle(orig_frame, (int(x_val), int(y_val)), 5, (255, 0, 0), -1)

            # # --- 4. 投影并绘制到未经剪切的原始图像 (orig_frame) 上 ---
            
            # # 定义一个高度拉伸微调系数（如果觉得还被压扁，可以适当调大或调小这个值，比如 1.25）
            # scale_y_factor = 0.7

            # # 绘制 Row 方向的点 (绿色)
            # for i in range(cfg.num_lanes):
            #     for j in range(cfg.num_row):
            #         if valid_row[j, i]:
            #             x_val = (pos_row[j, i] / (cfg.num_cell_row - 1)) * width
                        
            #             # === 核心修复：引入拉伸系数，解决高度方向被压缩的问题 ===
            #             y_net_ratio = row_anchor[j] / cfg.train_height
            #             # 加上微调系数，把被压扁的纵坐标向下延伸
            #             y_val = (y_net_ratio * (height - crop_ymin) * scale_y_factor) + crop_ymin
                        
            #             # 确保不超出画面边界
            #             y_val = min(max(int(y_val), 0), height - 1)
            #             x_val = min(max(int(x_val), 0), width - 1)
                        
            #             cv2.circle(orig_frame, (x_val, y_val), 5, (0, 255, 0), -1)

            # # 绘制 Col 方向的点 (蓝色，可选，如果蓝色点不需要可以不画)
            # for i in range(cfg.num_lanes):
            #     for j in range(cfg.num_col):
            #         if valid_col[j, i]:
            #             y_net_ratio = pos_col[j, i] / (cfg.num_cell_col - 1)
            #             y_val = (y_net_ratio * (height - crop_ymin) * scale_y_factor) + crop_ymin
            #             x_val = (col_anchor[j] / cfg.train_width) * width 
                        
            #             y_val = min(max(int(y_val), 0), height - 1)
            #             x_val = min(max(int(x_val), 0), width - 1)
                        
            #             cv2.circle(orig_frame, (x_val, y_val), 5, (255, 0, 0), -1)

            # --- 4. 将UFLDv2网络坐标反投影回原始视频坐标系 ---

            # 原始图像尺寸
            orig_h, orig_w = orig_frame.shape[:2]

            # crop之后送入网络的图像尺寸
            crop_h = orig_h - crop_ymin

            # 网络输入尺寸
            net_h = cfg.train_height
            net_w = cfg.train_width


            # ================================
            # Row方向车道点绘制 (绿色)
            # ================================
            for i in range(cfg.num_lanes):

                for j in range(cfg.num_row):

                    if valid_row[j, i]:

                        # -------------------------
                        # 1. 网络grid坐标
                        # -------------------------
                        x_net = (
                            pos_row[j, i]
                            /
                            (cfg.num_cell_row - 1)
                            *
                            net_w
                        )

                        y_net = row_anchor[j]


                        # -------------------------
                        # 2. 网络坐标 -> crop图像坐标
                        # -------------------------
                        x_crop = (
                            x_net
                            *
                            crop_h * 0 + 1
                        )

                        y_crop = (
                            y_net
                            *
                            crop_h
                            /
                            net_h
                        )


                        # -------------------------
                        # 3. crop坐标 -> 原始图像坐标
                        # -------------------------
                        x_img = (
                            x_net
                            *
                            orig_w
                            /
                            net_w
                        )

                        y_img = (
                            y_crop
                            +
                            crop_ymin
                        )


                        # 边界限制
                        x_img = int(
                            min(max(x_img,0),orig_w-1)
                        )

                        y_img = int(
                            min(max(y_img,0),orig_h-1)
                        )


                        cv2.circle(
                            orig_frame,
                            (x_img,y_img),
                            5,
                            (0,255,0),
                            -1
                        )



            # ================================
            # Col方向车道点绘制 (蓝色)
            # ================================
            # for i in range(cfg.num_lanes):

            #     for j in range(cfg.num_col):

            #         if valid_col[j,i]:

            #             # 网络坐标
            #             y_net = (
            #                 pos_col[j,i]
            #                 /
            #                 (cfg.num_cell_col-1)
            #                 *
            #                 net_h
            #             )

            #             x_net = col_anchor[j]


            #             # 网络 -> crop
            #             x_crop = (
            #                 x_net
            #             )

            #             y_crop = (
            #                 y_net
            #                 *
            #                 crop_h
            #                 /
            #                 net_h
            #             )


            #             # crop -> 原图
            #             x_img = (
            #                 x_crop
            #                 *
            #                 orig_w
            #                 /
            #                 net_w
            #             )

            #             y_img = (
            #                 y_crop
            #                 +
            #                 crop_ymin
            #             )


            #             x_img=int(
            #                 min(max(x_img,0),orig_w-1)
            #             )

            #             y_img=int(
            #                 min(max(y_img,0),orig_h-1)
            #             )


            #             cv2.circle(
            #                 orig_frame,
            #                 (x_img,y_img),
            #                 5,
            #                 (255,0,0),
            #                 -1
            #             )
            out.write(orig_frame)

    cap.release()
    out.release()
    print(f"Finished. Saved to {args.output_path}")

if __name__ == '__main__':
    main()