import os
import cv2
import numpy as np
import shutil
import random

# 数据集目录
train_dir = "dataset/train"
test_dir = "dataset/test"

# 确保目录存在
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

def create_crack_image(width=640, height=480, num_cracks=1):
    """创建带有裂缝的手机屏幕图像"""
    # 创建黑色背景（模拟手机屏幕）
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 添加一些噪声
    noise = np.random.randint(0, 50, (height, width, 3), dtype=np.uint8)
    image = cv2.add(image, noise)
    
    # 添加裂缝
    cracks = []
    for _ in range(num_cracks):
        # 随机裂缝位置和长度
        x1 = random.randint(50, width - 50)
        y1 = random.randint(50, height - 50)
        x2 = random.randint(50, width - 50)
        y2 = random.randint(50, height - 50)
        
        # 绘制裂缝
        thickness = random.randint(1, 3)
        cv2.line(image, (x1, y1), (x2, y2), (255, 255, 255), thickness)
        
        # 记录裂缝信息
        cracks.append({
            'start': (x1, y1),
            'end': (x2, y2),
            'length': np.sqrt((x2-x1)**2 + (y2-y1)**2),
            'thickness': thickness
        })
    
    return image, cracks

def create_no_crack_image(width=640, height=480):
    """创建没有裂缝的手机屏幕图像"""
    # 创建黑色背景（模拟手机屏幕）
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 添加一些噪声
    noise = np.random.randint(0, 50, (height, width, 3), dtype=np.uint8)
    image = cv2.add(image, noise)
    
    return image, []

def create_dataset(num_train=100, num_test=20):
    """创建训练集和测试集"""
    print("创建训练集...")
    # 创建训练集
    for i in range(num_train):
        # 随机决定是否添加裂缝
        has_crack = random.random() > 0.3  # 70%的概率有裂缝
        
        if has_crack:
            # 随机1-3条裂缝
            num_cracks = random.randint(1, 3)
            image, cracks = create_crack_image(num_cracks=num_cracks)
            label = 1  # 有裂缝
        else:
            image, cracks = create_no_crack_image()
            label = 0  # 无裂缝
        
        # 保存图像
        img_path = os.path.join(train_dir, f"image_{i}_{label}.jpg")
        cv2.imwrite(img_path, image)
        
        # 保存标签
        label_path = os.path.join(train_dir, f"image_{i}_{label}.txt")
        with open(label_path, 'w') as f:
            f.write(f"{label}\n")
            for crack in cracks:
                f.write(f"{crack['start'][0]},{crack['start'][1]},{crack['end'][0]},{crack['end'][1]},{crack['length']},{crack['thickness']}\n")
    
    print("创建测试集...")
    # 创建测试集
    for i in range(num_test):
        # 随机决定是否添加裂缝
        has_crack = random.random() > 0.3  # 70%的概率有裂缝
        
        if has_crack:
            # 随机1-3条裂缝
            num_cracks = random.randint(1, 3)
            image, cracks = create_crack_image(num_cracks=num_cracks)
            label = 1  # 有裂缝
        else:
            image, cracks = create_no_crack_image()
            label = 0  # 无裂缝
        
        # 保存图像
        img_path = os.path.join(test_dir, f"image_{i}_{label}.jpg")
        cv2.imwrite(img_path, image)
        
        # 保存标签
        label_path = os.path.join(test_dir, f"image_{i}_{label}.txt")
        with open(label_path, 'w') as f:
            f.write(f"{label}\n")
            for crack in cracks:
                f.write(f"{crack['start'][0]},{crack['start'][1]},{crack['end'][0]},{crack['end'][1]},{crack['length']},{crack['thickness']}\n")
    
    print(f"数据集创建完成！")
    print(f"训练集: {num_train} 张图像")
    print(f"测试集: {num_test} 张图像")

if __name__ == "__main__":
    create_dataset()
