import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class FreespaceDataset(Dataset):
    def __init__(self, data_dir, target_size=(720, 1280)):
        self.img_dir = os.path.join(data_dir, 'images')
        self.mask_dir = os.path.join(data_dir, 'masks')
        self.img_names = sorted(os.listdir(self.img_dir))
        self.target_size = target_size # (H, W)

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace('.jpg', '.png'))

        # 1. 读取图像与语义 Mask
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # 2. 统一缩放到目标尺寸
        h, w = self.target_size
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # 3. 动态提取边缘用于 D 支路 (Canny + 膨胀算子扩展边缘宽度)
        edge = cv2.Canny(mask * 255, 100, 200)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        boundary = cv2.dilate(edge, kernel) / 255.0  # 归一化到 [0, 1]

        # 4. 转为 PyTorch Tensor 并归一化
        img_tensor = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        mask_tensor = torch.from_numpy(mask).long()
        boundary_tensor = torch.from_numpy(boundary).unsqueeze(0).float()

        return img_tensor, mask_tensor, boundary_tensor