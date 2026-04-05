#!/usr/bin/env python3
"""
使用 fraction_3 labelme 数据训练 YOLOv8 模型
"""

from ultralytics import YOLO
import torch
import os
from pathlib import Path

def train_yolo():
    print("=== 开始训练 YOLOv8 模型 ===")
    print("使用数据集: yolo_labelme_dataset")
    
    # 检查GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"使用GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("使用CPU训练")
    
    # 加载预训练模型
    model = YOLO("yolov8n.pt")
    
    # 训练参数
    results = model.train(
        data="yolo_labelme_dataset/data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        name="crack_labelme",
        patience=30,
        device=device,
        workers=4,
        project="runs/detect",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )
    
    print("\n=== 训练完成 ===")
    print(f"最佳模型保存在: runs/detect/crack_labelme/weights/best.pt")
    
    # 验证模型
    print("\n正在验证模型...")
    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    
    return model

if __name__ == "__main__":
    # 设置环境变量解决OpenMP冲突
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    
    train_yolo()
