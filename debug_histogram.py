import os
import cv2
import numpy as np
from screen_crack_detector import ScreenCrackDetector
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 创建检测器实例
detector = ScreenCrackDetector()

# 创建测试图像
def create_test_image():
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    img[:] = (100, 100, 100)
    
    # 绘制手机
    phone_x, phone_y, phone_w, phone_h = 200, 100, 400, 400
    cv2.rectangle(img, (phone_x, phone_y), (phone_x + phone_w, phone_y + phone_h), (0, 0, 0), -1)
    
    # 添加裂缝（白色线条）
    cv2.line(img, (phone_x + 50, phone_y + 50), (phone_x + 350, phone_y + 200), (255, 255, 255), 2)
    
    return img

def analyze_histogram():
    print("分析预处理图像的直方图...")
    
    # 创建测试图像
    img = create_test_image()
    test_dir = "debug_output"
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    
    img_path = os.path.join(test_dir, "test.jpg")
    cv2.imwrite(img_path, img)
    
    # 加载图像
    original = detector.load_image(img_path)
    
    # 检测屏幕区域
    screen_region, screen_image = detector.detect_screen(original)
    
    # 预处理
    processed = detector.preprocess_image(screen_image)
    
    # 计算直方图
    hist = cv2.calcHist([processed], [0], None, [256], [0, 256])
    
    # 保存直方图
    plt.figure(figsize=(10, 6))
    plt.plot(hist)
    plt.title('Histogram of Preprocessed Image')
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig(os.path.join(test_dir, 'histogram.png'))
    
    print(f"图像像素值范围: {processed.min()} - {processed.max()}")
    print(f"图像像素值均值: {processed.mean():.2f}")
    print(f"图像像素值中位数: {np.median(processed):.2f}")
    
    # 显示一些统计信息
    print(f"\n像素值分布:")
    for i in range(0, 256, 32):
        count = np.sum((processed >= i) & (processed < i + 32))
        print(f"  {i}-{i+31}: {count} pixels")

if __name__ == "__main__":
    analyze_histogram()
