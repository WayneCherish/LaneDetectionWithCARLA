import torch
from torch.utils.data import DataLoader
from dataset import FreespaceDataset
from pidnet import PIDNet, PIDNetLoss  # 导入此前定义的模型与 Loss

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 加载数据
    train_dataset = FreespaceDataset(data_dir='./dataset', target_size=(720, 1280))
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=4, pin_memory=True)

    # 2. 实例化模型与损失函数
    model = PIDNet(num_classes=2, planes=32).to(device)
    criterion = PIDNetLoss(lambda_main=1.0, lambda_p=0.4, lambda_d=20.0).to(device)

    # 3. 优化器与学习率调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 50
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"开始训练 PIDNet，计算设备: {device}...")
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0.0
        for i, (imgs, masks, boundaries) in enumerate(train_loader):
            imgs = imgs.to(device)
            masks = masks.to(device)
            boundaries = boundaries.to(device)

            optimizer.zero_grad()
            preds = model(imgs) # 训练模式输出 (out_p, out_main, out_d)
            loss, loss_dict = criterion(preds, masks, boundaries)
            
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{epochs}] - Average Loss: {avg_loss:.4f} - LR: {scheduler.get_last_lr()[0]:.6f}")

        # 保存阶段性权重
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            torch.save(model.state_dict(), f'pidnet_freespace_epoch_{epoch+1}.pth')
            print(f"权重已保存为 pidnet_freespace_epoch_{epoch+1}.pth")

if __name__ == '__main__':
    train()