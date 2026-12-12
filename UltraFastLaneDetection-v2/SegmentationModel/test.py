import cv2
import torch
import numpy as np
from pidnet import PIDNet

def run_video_verification(input_video_path, output_video_path, model_weight_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 加载模型并设置为评估模式
    model = PIDNet(num_classes=2, planes=32).to(device)
    model.load_state_dict(torch.load(model_weight_path, map_location=device))
    model.eval()

    # 2. 打开输入视频并获取视频属性
    cap = cv2.VideoCapture(input_video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 配置视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    print(f"开始处理视频: {input_video_path} (共 {total_frames} 帧)")
    frame_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 3. 图像预处理 (BGR -> RGB -> Resize -> Normalize)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_img = cv2.resize(img_rgb, (1280, 720)) # 对齐模型训练输入分辨率
        input_tensor = torch.from_numpy(input_img.transpose(2, 0, 1)).unsqueeze(0).float() / 255.0
        input_tensor = input_tensor.to(device)

        # 4. 前向推理
        with torch.no_grad():
            # eval 模式下只返回 out_main，尺寸为 [1, 2, 720, 1280]
            logits = model(input_tensor)
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        # 5. 后处理：将预测结果还原至原视频尺寸
        pred_mask = cv2.resize(pred, (width, height), interpolation=cv2.INTER_NEAREST)

        # 6. 可视化叠加 (Overlay)
        # 创建绿色遮罩 (Freespace 区域)
        color_overlay = frame.copy()
        color_overlay[pred_mask == 1] = [0, 255, 0]  # BGR 格式下的纯绿色

        # 将原图与遮罩半透明融合 (0.7 原图 + 0.3 遮罩)
        blended_frame = cv2.addWeighted(frame, 0.7, color_overlay, 0.3, 0)

        # 提取 Freespace 边缘外轮廓，绘制黄色边界线
        contours, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended_frame, contours, -1, (0, 255, 255), 2)  # BGR 黄色边框

        # 写入结果视频
        out.write(blended_frame)

        frame_id += 1
        if frame_id % 30 == 0:
            print(f"已处理帧数: [{frame_id}/{total_frames}]")

    cap.release()
    out.release()
    print(f"视频验证完成！处理后的视频已保存至: {output_video_path}")

if __name__ == '__main__':
    run_video_verification(
        input_video_path='road_demo.mp4',
        output_video_path='freespace_result.mp4',
        model_weight_path='pidnet_freespace_epoch_50.pth'
    )