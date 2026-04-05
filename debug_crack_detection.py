import os
import cv2
import numpy as np
from screen_crack_detector import ScreenCrackDetector

# 创建检测器实例
detector = ScreenCrackDetector()

# 测试图像路径
image_path = "test_crack.jpg"

# 创建测试图像（如果不存在）
def create_test_image():
    # 这里使用用户提供的图像场景
    # 创建一个模拟手机屏幕的图像，包含裂缝
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 手机背景（黑色）
    phone_x, phone_y, phone_w, phone_h = 200, 100, 400, 400
    cv2.rectangle(img, (phone_x, phone_y), (phone_x + phone_w, phone_y + phone_h), (0, 0, 0), -1)
    
    # 添加裂缝
    cv2.line(img, (phone_x + 50, phone_y + 50), (phone_x + 350, phone_y + 200), (255, 255, 255), 2)  # 大裂缝
    cv2.line(img, (phone_x + 100, phone_y + 150), (phone_x + 300, phone_y + 350), (255, 255, 255), 1)  # 小裂缝
    
    cv2.imwrite(image_path, img)
    print(f"创建测试图像: {image_path}")

# 调试裂缝检测
def debug_crack_detection():
    print("开始调试裂缝检测...")
    
    # 创建测试图像
    if not os.path.exists(image_path):
        create_test_image()
    
    # 加载图像
    original = detector.load_image(image_path)
    print(f"原始图像尺寸: {original.shape}")
    
    # 检测屏幕区域
    screen_region, screen_image = detector.detect_screen(original)
    x, y, w, h = screen_region
    print(f"屏幕区域: {screen_region}")
    
    # 预处理
    processed = detector.preprocess_image(screen_image)
    print(f"预处理后图像范围: {processed.min()} - {processed.max()}")
    
    # 边缘检测
    edges = detector.detect_edges(processed)
    print(f"边缘图像非零像素数: {np.count_nonzero(edges)}")
    
    # 检测裂缝
    cracks, crack_mask = detector.detect_cracks(edges)
    print(f"检测到的裂缝数量: {len(cracks)}")
    
    # 分析每个轮廓
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"找到的总轮廓数: {len(contours)}")
    
    # 保存中间结果
    debug_dir = "debug_output"
    if not os.path.exists(debug_dir):
        os.makedirs(debug_dir)
    
    cv2.imwrite(os.path.join(debug_dir, "1_original.jpg"), original)
    cv2.imwrite(os.path.join(debug_dir, "2_screen.jpg"), screen_image)
    cv2.imwrite(os.path.join(debug_dir, "3_processed.jpg"), processed)
    cv2.imwrite(os.path.join(debug_dir, "4_edges.jpg"), edges)
    cv2.imwrite(os.path.join(debug_dir, "5_crack_mask.jpg"), crack_mask)
    
    # 显示检测结果
    result_image = original.copy()
    cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    for crack in cracks:
        crack_in_original = crack + [x, y]
        cv2.drawContours(result_image, [crack_in_original], -1, (0, 0, 255), 2)
    
    cv2.imwrite(os.path.join(debug_dir, "6_result.jpg"), result_image)
    
    print("\n调试完成！请查看debug_output目录中的中间结果")

if __name__ == "__main__":
    debug_crack_detection()
