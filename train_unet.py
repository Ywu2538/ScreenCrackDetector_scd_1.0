#!/usr/bin/env python3
"""
U-Net 裂缝分割模型训练 - 稳定版
强制统一图片尺寸为 512x512
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class CrackSegmentationDataset(Dataset):
    def __init__(self, json_dir, img_size=512):
        self.json_dir = Path(json_dir)
        self.img_size = img_size
        self.samples = []
        
        json_files = list(self.json_dir.glob("*.json"))
        print(f"找到 {len(json_files)} 个JSON标注文件")
        
        for json_path in json_files:
            base = json_path.stem
            img_path = None
            for ext in ['.jpg', '.png', '.JPG', '.PNG', '.jpeg']:
                candidate = self.json_dir / (base + ext)
                if candidate.exists():
                    img_path = candidate
                    break
            if img_path and img_path.exists():
                self.samples.append((img_path, json_path))
        
        print(f"成功匹配 {len(self.samples)} 对图片和标注")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, json_path = self.samples[idx]
        
        # 读取图像
        image = cv2.imread(str(img_path))
        if image is None:
            image = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 读取标注生成掩码
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        
        for shape in data.get('shapes', []):
            if shape.get('label', '').lower() in ['crack', '裂缝']:
                points = np.array(shape.get('points', []), dtype=np.int32)
                if len(points) >= 3:
                    cv2.fillPoly(mask, [points], 1.0)
        
        # Resize到固定尺寸
        image = cv2.resize(image, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        
        # 转换为Tensor
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image.transpose(2, 0, 1))
        mask = torch.from_numpy(mask).unsqueeze(0)
        
        return image, mask


def train_unet(epochs=80):
    print("=== 开始训练 U-Net 裂缝分割模型 ===")
    print(f"训练轮数: {epochs} epochs")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    from models.unet import UNet
    model = UNet(n_channels=3, n_classes=1).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    # 数据集
    json_dir = r"C:\Users\46126\OneDrive - The University of Western Ontario\Desktop\Work\automatic_detection\fraction_3"
    dataset = CrackSegmentationDataset(json_dir, img_size=512)
    
    dataloader = DataLoader(
        dataset, 
        batch_size=4, 
        shuffle=True, 
        num_workers=0,
        pin_memory=True
    )
    
    print(f"数据集大小: {len(dataset)}")
    
    # 训练循环
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for images, masks in progress_bar:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs} 完成, 平均Loss: {avg_loss:.4f}")
        
        # 每20个epoch保存一次
        if (epoch + 1) % 20 == 0:
            torch.save(model.state_dict(), f"unet_crack_epoch_{epoch+1}.pth")
    
    # 保存最终模型
    torch.save(model.state_dict(), "best_unet_crack.pth")
    print("\n🎉 U-Net 训练完成！")
    print("最终模型已保存为: best_unet_crack.pth")
    
    return model


if __name__ == "__main__":
    train_unet(epochs=80)
