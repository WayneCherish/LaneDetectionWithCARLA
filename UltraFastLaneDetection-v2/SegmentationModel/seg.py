import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# 1. PIDNet 基础模块组件 (Basic Block, PagFM, PAPPM, Bag)
# =====================================================================

class BasicBlock(nn.Module):
    """标准的 ResNet 基础残差块"""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class PagFM(nn.Module):
    """Pixel-attention guided Fusion Module (像素注意力引导融合模块)
    用于连接 P 支路（高分辨率）和 I 支路（深层语义上下文）
    """
    def __init__(self, in_channels, mid_channels):
        super(PagFM, self).__init__()
        self.f_p = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels)
        )
        self.f_i = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels)
        )
        self.f_s = nn.Sequential(
            nn.Conv2d(mid_channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

    def forward(self, p, i):
        # 将 I 支路上采样到与 P 支路相同的空间尺度
        i_up = F.interpolate(i, size=p.shape[2:], mode='bilinear', align_corners=True)
        p_feat = self.f_p(p)
        i_feat = self.f_i(i_up)
        # 计算空间注意力权重
        att = self.f_s(p_feat - i_feat)
        # 加权融合
        return p * att + i_up * (1 - att)


class PAPPM(nn.Module):
    """Parallel Aggregation Pyramid Pooling Module (并行聚合金字塔池化模块)
    置于 I 支路末端，用于高效捕获多尺度全局上下文信息
    """
    def __init__(self, in_channels, mid_channels, out_channels):
        super(PAPPM, self).__init__()
        self.scale1 = nn.Sequential(nn.AvgPool2d(kernel_size=5, stride=2, padding=2),
                                    nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True),
                                    nn.Conv2d(in_channels, mid_channels, 1, bias=False))
        self.scale2 = nn.Sequential(nn.AvgPool2d(kernel_size=9, stride=4, padding=4),
                                    nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True),
                                    nn.Conv2d(in_channels, mid_channels, 1, bias=False))
        self.scale3 = nn.Sequential(nn.AvgPool2d(kernel_size=17, stride=8, padding=8),
                                    nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True),
                                    nn.Conv2d(in_channels, mid_channels, 1, bias=False))
        self.scale4 = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)),
                                    nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True),
                                    nn.Conv2d(in_channels, mid_channels, 1, bias=False))
        self.scale0 = nn.Sequential(nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True),
                                    nn.Conv2d(in_channels, mid_channels, 1, bias=False))
        
        self.compression = nn.Sequential(
            nn.BatchNorm2d(mid_channels * 5),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels * 5, out_channels, 1, bias=False)
        )
        self.shortcut = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )

    def forward(self, x):
        h, w = x.shape[2:]
        x0 = self.scale0(x)
        x1 = F.interpolate(self.scale1(x), size=(h, w), mode='bilinear', align_corners=True)
        x2 = F.interpolate(self.scale2(x), size=(h, w), mode='bilinear', align_corners=True)
        x3 = F.interpolate(self.scale3(x), size=(h, w), mode='bilinear', align_corners=True)
        x4 = F.interpolate(self.scale4(x), size=(h, w), mode='bilinear', align_corners=True)
        
        out = self.compression(torch.cat([x0, x1, x2, x3, x4], dim=1)) + self.shortcut(x)
        return out


class Bag(nn.Module):
    """Boundary-attention Guided fusion module (边界注意力引导融合模块)
    利用 D 支路预测的边界特征图约束并融合 P 与 I 支路，生成最终的精细 Segmentation 结果
    """
    def __init__(self, in_channels, out_channels):
        super(Bag, self).__init__()
        self.conv_p = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )
        self.conv_i = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )

    def forward(self, p, i, d):
        edge_att = torch.sigmoid(d)
        # 边界区域倾向于使用高分辨率细节 P，非边界区域倾向于使用语义信息 I
        return self.conv_p(p * (1 - edge_att)) + self.conv_i(i * edge_att)


# =====================================================================
# 2. PIDNet 主干网络 (以 PIDNet-S 轻量化版本为例)
# =====================================================================

class PIDNet(nn.Module):
    def __init__(self, num_classes=2, m=2, n=3, planes=32, ppm_planes=96, head_planes=128):
        """
        Args:
            num_classes: 分割类别数（Freespace 二分类推荐设置为 2: Background, Freespace）
            planes: 通道基数 (PIDNet-S 设置为 32, PIDNet-M/L 可设为 64)
        """
        super(PIDNet, self).__init__()
        self.num_classes = num_classes

        # Stem 层：快速下采样至 1/4 尺度
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, planes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes, planes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True),
        )

        # Stage 1 & 2 (共享骨干)
        self.layer1 = self._make_layer(BasicBlock, planes, planes, m)
        self.layer2 = self._make_layer(BasicBlock, planes, planes * 2, stride=2)

        # P 支路 (高分辨率分支: 保持 1/8 分辨率)
        self.layer3_p = self._make_layer(BasicBlock, planes * 2, planes * 2, m)
        self.layer4_p = self._make_layer(BasicBlock, planes * 2, planes * 2, m)

        # I 支路 (深层语义分支: 逐步下采样至 1/16, 1/32)
        self.layer3_i = self._make_layer(BasicBlock, planes * 2, planes * 4, stride=2)
        self.layer4_i = self._make_layer(BasicBlock, planes * 4, planes * 8, stride=2)

        # D 支路 (边界检测分支)
        self.layer3_d = self._make_single_conv(planes * 2, planes * 2)
        self.layer4_d = self._make_single_conv(planes * 4, planes * 2)

        # 融合与上下文聚合模块
        self.pag3 = PagFM(planes * 2, planes * 2)
        self.pag4 = PagFM(planes * 2, planes * 2)
        self.pappm = PAPPM(planes * 8, ppm_planes, planes * 4)

        # 预测 Heads
        self.head_p = nn.Sequential(
            nn.BatchNorm2d(planes * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes * 2, head_planes, 3, padding=1, bias=False),
            nn.BatchNorm2d(head_planes),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_planes, num_classes, 1)
        )
        self.head_d = nn.Sequential(
            nn.BatchNorm2d(planes * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes * 2, head_planes, 3, padding=1, bias=False),
            nn.BatchNorm2d(head_planes),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_planes, 1, 1)  # 边界任务为单通道二分类
        )
        self.bag = Bag(planes * 2, head_planes)
        self.head_main = nn.Sequential(
            nn.BatchNorm2d(head_planes),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_planes, num_classes, 1)
        )

    def _make_layer(self, block, in_planes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes * block.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(in_planes, planes, stride, downsample)]
        in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(in_planes, planes))
        return nn.Sequential(*layers)

    def _make_single_conv(self, in_planes, out_planes):
        return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        h, w = x.shape[2:]

        # Stem & Stage 1, 2
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)  # 1/8 尺度特征图

        # Stage 3
        p = self.layer3_p(x)
        i = self.layer3_i(x)
        d = self.layer3_d(x)
        p = self.pag3(p, i)

        # Stage 4
        p = self.layer4_p(p)
        d = d + F.interpolate(self.layer4_d(i), size=d.shape[2:], mode='bilinear', align_corners=True)
        i = self.layer4_i(i)
        p = self.pag4(p, i)

        # PAPPM 全局上下文提取
        i = self.pappm(i)
        i = F.interpolate(i, size=p.shape[2:], mode='bilinear', align_corners=True)

        # 预测头计算
        out_d = self.head_d(d)
        out_p = self.head_p(p)
        out_main = self.head_main(self.bag(p, i, out_d))

        # 上采样还原至原始输入图像分辨率 (H, W)
        out_main = F.interpolate(out_main, size=(h, w), mode='bilinear', align_corners=True)

        if self.training:
            out_p = F.interpolate(out_p, size=(h, w), mode='bilinear', align_corners=True)
            out_d = F.interpolate(out_d, size=(h, w), mode='bilinear', align_corners=True)
            return out_p, out_main, out_d  # 训练阶段返回 3 个输出分支用于复合 Loss 计算
        
        return out_main  # 部署/推理时仅需主分割头输出


# =====================================================================
# 3. OHEM 交叉熵与 PIDNet 复合 Loss 实现
# =====================================================================

class OhemCrossEntropy(nn.Module):
    """带在线难例挖掘 (OHEM) 的 Cross Entropy Loss，改善远处小物体/难分割地面的效果"""
    def __init__(self, ignore_index=255, thresh=0.7, min_kept=100000):
        super(OhemCrossEntropy, self).__init__()
        self.ignore_index = ignore_index
        self.thresh = -torch.log(torch.tensor(thresh, dtype=torch.float))
        self.min_kept = min_kept
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='none')

    def forward(self, predict, target):
        loss = self.criterion(predict, target).view(-1)
        loss, _ = torch.sort(loss, descending=True)

        if loss[self.min_kept] > self.thresh:
            loss = loss[loss > self.thresh]
        else:
            loss = loss[:self.min_kept]
        return torch.mean(loss)


class PIDNetLoss(nn.Module):
    """PIDNet 专用的复合损失函数，结合主语义 Loss、辅助 P 支路 Loss 和 D 支路 Boundary Loss"""
    def __init__(self, lambda_main=1.0, lambda_p=0.4, lambda_d=20.0, ignore_index=255):
        super(PIDNetLoss, self).__init__()
        self.lambda_main = lambda_main
        self.lambda_p = lambda_p
        self.lambda_d = lambda_d
        
        self.ce_main = OhemCrossEntropy(ignore_index=ignore_index)
        self.ce_p = OhemCrossEntropy(ignore_index=ignore_index)
        self.bce_d = nn.BCEWithLogitsLoss(reduction='mean')

    def forward(self, preds, target_semantic, target_boundary):
        """
        Args:
            preds: PIDNet 训练模式下的输出元组 (out_p, out_main, out_d)
            target_semantic: 语义 Ground Truth，形状 [B, H, W]，取值为 0 或 1
            target_boundary: 边界 Ground Truth，形状 [B, 1, H, W]，取值为 0.0 或 1.0
        """
        out_p, out_main, out_d = preds

        # 1. 计算主分割输出 (Bag 融合后) 的 Loss
        loss_main = self.ce_main(out_main, target_semantic)

        # 2. 计算 P 支路辅助分割头的 Loss
        loss_p = self.ce_p(out_p, target_semantic)

        # 3. 计算 D 支路边界预测的 BCE Loss
        loss_d = self.bce_d(out_d, target_boundary.float())

        # 复合总损失
        total_loss = self.lambda_main * loss_main + self.lambda_p * loss_p + self.lambda_d * loss_d
        
        return total_loss, {
            'loss_total': total_loss.item(),
            'loss_main': loss_main.item(),
            'loss_p': loss_p.item(),
            'loss_d': loss_d.item()
        }


# =====================================================================
# 4. 示例：模型前向推理与训练步骤验证
# =====================================================================

if __name__ == '__main__':
    # 实例化模型与 Loss (假设 Freespace 二分类，num_classes=2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PIDNet(num_classes=2, planes=32).to(device)
    criterion = PIDNetLoss().to(device)

    # 模拟输入数据: BatchSize=2, 3通道, 720p 图像
    dummy_img = torch.randn(2, 3, 720, 1280).to(device)
    dummy_gt_semantic = torch.randint(0, 2, (2, 720, 1280)).long().to(device) # 0: Background, 1: Freespace
    dummy_gt_boundary = torch.randint(0, 2, (2, 1, 720, 1280)).float().to(device) # 边界 Mask

    # ------------------ 训练阶段测试 ------------------
    model.train()
    preds = model(dummy_img) # 输出 (out_p, out_main, out_d)
    loss, loss_dict = criterion(preds, dummy_gt_semantic, dummy_gt_boundary)
    
    print("=== 训练阶段测试通过 ===")
    print(f"输入图像尺寸: {dummy_img.shape}")
    print(f"主分割头输出: {preds[1].shape}")
    print(f"边界头输出:   {preds[2].shape}")
    print(f"总 Loss: {loss_dict['loss_total']:.4f} (Main: {loss_dict['loss_main']:.4f}, P: {loss_dict['loss_p']:.4f}, Boundary: {loss_dict['loss_d']:.4f})")

    # ------------------ 推理阶段测试 ------------------
    model.eval()
    with torch.no_grad():
        eval_out = model(dummy_img) # 仅返回主分割头 out_main
        preds_class = torch.argmax(eval_out, dim=1) # 得到预测类别 [2, 720, 1280]

    print("\n=== 推理阶段测试通过 ===")
    print(f"推理阶段最终分割 Mask 形状: {preds_class.shape}")