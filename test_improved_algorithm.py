import os
import cv2
import numpy as np
from screen_crack_detector import ScreenCrackDetector

# 创建检测器实例
detector = ScreenCrackDetector()

# 创建测试图像目录
test_dir = "test_images_improved"
if not os.path.exists(test_dir):
    os.makedirs(test_dir)

def create_test_image_with_reflection():
    """创建带有光线反射的测试图像"""
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 添加背景色
    img[:] = (100, 100, 100)
    
    # 绘制一个矩形模拟手机
    phone_x, phone_y, phone_w, phone_h = 200, 100, 400, 400
    cv2.rectangle(img, (phone_x, phone_y), (phone_x + phone_w, phone_y + phone_h), (0, 0, 0), -1)
    
    # 添加真实裂缝
    cv2.line(img, (phone_x + 50, phone_y + 50), (phone_x + 350, phone_y + 200), (255, 255, 255), 2)
    cv2.line(img, (phone_x + 100, phone_y + 150), (phone_x + 300, phone_y + 350), (255, 255, 255), 2)
    
    # 添加光线反射（圆形亮斑）
    cv2.circle(img, (phone_x + 200, phone_y + 200), 30, (255, 255, 255), -1)
    cv2.circle(img, (phone_x + 300, phone_y + 100), 20, (255, 255, 255), -1)
    
    # 添加一些小的噪声点
    for _ in range(10):
        x = np.random.randint(phone_x, phone_x + phone_w)
        y = np.random.randint(phone_y, phone_y + phone_h)
        cv2.circle(img, (x, y), 3, (255, 255, 255), -1)
    
    return img

def create_test_image_clean():
    """创建干净的测试图像（只有裂缝）"""
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 添加背景色
    img[:] = (100, 100, 100)
    
    # 绘制一个矩形模拟手机
    phone_x, phone_y, phone_w, phone_h = 200, 100, 400, 400
    cv2.rectangle(img, (phone_x, phone_y), (phone_x + phone_w, phone_y + phone_h), (0, 0, 0), -1)
    
    # 添加真实裂缝
    cv2.line(img, (phone_x + 50, phone_y + 50), (phone_x + 350, phone_y + 200), (255, 255, 255), 2)
    cv2.line(img, (phone_x + 100, phone_y + 150), (phone_x + 300, phone_y + 350), (255, 255, 255), 2)
    
    return img

def test_improved_algorithm():
    print("开始测试改进后的算法...")
    print("=" * 50)
    
    # 测试1：带有光线反射的图像
    print("\n测试1：带有光线反射的图像")
    img_with_reflection = create_test_image_with_reflection()
    img_path1 = os.path.join(test_dir, "test_with_reflection.jpg")
    cv2.imwrite(img_path1, img_with_reflection)
    
    result1, analysis1 = detector.process_image(img_path1)
    print(f"检测到的裂缝数量: {analysis1['total_cracks']}")
    print(f"严重程度: {analysis1['severity']}")
    
    # 保存结果
    result_path1 = os.path.join(test_dir, "result_with_reflection.jpg")
    cv2.imwrite(result_path1, result1)
    print(f"结果已保存到: {result_path1}")
    
    # 测试2：干净的图像
    print("\n测试2：干净的图像（只有裂缝）")
    img_clean = create_test_image_clean()
    img_path2 = os.path.join(test_dir, "test_clean.jpg")
    cv2.imwrite(img_path2, img_clean)
    
    result2, analysis2 = detector.process_image(img_path2)
    print(f"检测到的裂缝数量: {analysis2['total_cracks']}")
    print(f"严重程度: {analysis2['severity']}")
    
    # 保存结果
    result_path2 = os.path.join(test_dir, "result_clean.jpg")
    cv2.imwrite(result_path2, result2)
    print(f"结果已保存到: {result_path2}")
    
    print("\n" + "=" * 50)
    print("测试完成！")
    print("\n算法改进说明：")
    print("1. 预处理：使用双边滤波替代高斯模糊，保留边缘的同时减少噪声")
    print("2. 预处理：使用CLAHE替代直方图均衡化，增强局部对比度")
    print("3. 边缘检测：使用自适应阈值替代Canny，更好处理光照不均匀")
    print("4. 边缘检测：使用顶帽变换增强暗细节（裂缝）")
    print("5. 裂缝检测：使用多特征过滤（矩形度、延伸率、圆形度、solidity）")
    print("6. 有效区分真实裂缝和光线反射")

if __name__ == "__main__":
    test_improved_algorithm()
