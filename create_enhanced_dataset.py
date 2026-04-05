import os
import cv2
import numpy as np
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
    
    # 添加光照渐变 (模拟屏幕反光/不均匀光照)
    # 创建一个线性渐变
    gradient = np.tile(np.linspace(0, 50, width, dtype=np.uint8), (height, 1))
    gradient = cv2.merge([gradient, gradient, gradient])
    image = cv2.add(image, gradient)
    
    # 添加一些噪声
    noise = np.random.randint(0, 50, (height, width, 3), dtype=np.uint8)
    image = cv2.add(image, noise)
    
    # 添加屏幕边框
    cv2.rectangle(image, (10, 10), (width-10, height-10), (50, 50, 50), 2)
    
    # 添加裂缝
    cracks = []
    for _ in range(num_cracks):
        # 随机裂缝类型
        crack_type = random.choice(['straight', 'zigzag', 'curved'])
        
        if crack_type == 'straight':
            # 直线裂缝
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
                'thickness': thickness,
                'type': 'straight'
            })
        
        elif crack_type == 'zigzag':
            #  zigzag裂缝
            points = []
            num_points = random.randint(3, 5)
            for i in range(num_points):
                x = random.randint(50, width - 50)
                y = random.randint(50, height - 50)
                points.append((x, y))
            
            # 绘制裂缝
            thickness = random.randint(1, 3)
            for i in range(len(points)-1):
                cv2.line(image, points[i], points[i+1], (255, 255, 255), thickness)
            
            # 计算总长度
            total_length = 0
            for i in range(len(points)-1):
                x1, y1 = points[i]
                x2, y2 = points[i+1]
                total_length += np.sqrt((x2-x1)**2 + (y2-y1)**2)
            
            # 记录裂缝信息
            cracks.append({
                'start': points[0],
                'end': points[-1],
                'length': total_length,
                'thickness': thickness,
                'type': 'zigzag'
            })
        
        else:  # curved
            # 曲线裂缝
            x1 = random.randint(50, width - 50)
            y1 = random.randint(50, height - 50)
            x2 = random.randint(50, width - 50)
            y2 = random.randint(50, height - 50)
            x3 = random.randint(50, width - 50)
            y3 = random.randint(50, height - 50)
            
            # 绘制曲线
            thickness = random.randint(1, 3)
            cv2.ellipse(image, (x2, y2), (50, 50), 0, 0, 180, (255, 255, 255), thickness)
            
            # 计算长度
            length = np.sqrt((x1-x2)**2 + (y1-y2)**2) + np.sqrt((x2-x3)**2 + (y2-y3)**2)
            
            # 记录裂缝信息
            cracks.append({
                'start': (x1, y1),
                'end': (x3, y3),
                'length': length,
                'thickness': thickness,
                'type': 'curved'
            })
    
    return image, cracks

def create_no_crack_image(width=640, height=480):
    """创建没有裂缝的手机屏幕图像"""
    # 创建黑色背景（模拟手机屏幕）
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 添加一些噪声
    noise = np.random.randint(0, 50, (height, width, 3), dtype=np.uint8)
    image = cv2.add(image, noise)
    
    # 添加屏幕边框
    cv2.rectangle(image, (10, 10), (width-10, height-10), (50, 50, 50), 2)
    
    # 添加一些干扰元素（如灰尘、反光）
    for _ in range(random.randint(0, 5)):
        x = random.randint(20, width - 20)
        y = random.randint(20, height - 20)
        radius = random.randint(1, 3)
        cv2.circle(image, (x, y), radius, (100, 100, 100), -1)
    
    return image, []

def create_dataset(num_train=200, num_test=50):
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
                f.write(f"{crack['start'][0]},{crack['start'][1]},{crack['end'][0]},{crack['end'][1]},{crack['length']},{crack['thickness']},{crack['type']}\n")
    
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
                f.write(f"{crack['start'][0]},{crack['start'][1]},{crack['end'][0]},{crack['end'][1]},{crack['length']},{crack['thickness']},{crack['type']}\n")
    
    print(f"数据集创建完成！")
    print(f"训练集: {num_train} 张图像")
    print(f"测试集: {num_test} 张图像")

if __name__ == "__main__":
    create_dataset()
