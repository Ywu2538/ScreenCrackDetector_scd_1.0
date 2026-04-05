import os
import cv2
import numpy as np
from screen_crack_detector import ScreenCrackDetector

# 创建检测器实例
detector = ScreenCrackDetector()

# 创建测试图像
def create_test_image():
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    img[:] = (100, 100, 100)
    
    # 绘制手机
    phone_x, phone_y, phone_w, phone_h = 200, 100, 400, 400
    cv2.rectangle(img, (phone_x, phone_y), (phone_x + phone_w, phone_y + phone_h), (0, 0, 0), -1)
    
    # 添加裂缝
    cv2.line(img, (phone_x + 50, phone_y + 50), (phone_x + 350, phone_y + 200), (255, 255, 255), 2)
    
    return img

def debug_pipeline():
    print("开始调试算法流程...")
    
    # 创建测试图像
    img = create_test_image()
    test_dir = "debug_output"
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    
    img_path = os.path.join(test_dir, "test.jpg")
    cv2.imwrite(img_path, img)
    
    # 加载图像
    original = detector.load_image(img_path)
    print(f"原始图像尺寸: {original.shape}")
    
    # 检测屏幕区域
    screen_region, screen_image = detector.detect_screen(original)
    print(f"屏幕区域: {screen_region}")
    cv2.imwrite(os.path.join(test_dir, "1_screen.jpg"), screen_image)
    
    # 预处理
    processed = detector.preprocess_image(screen_image)
    print(f"预处理后图像范围: {processed.min()} - {processed.max()}")
    cv2.imwrite(os.path.join(test_dir, "2_processed.jpg"), processed)
    
    # 边缘检测
    edges = detector.detect_edges(processed)
    print(f"边缘图像非零像素数: {np.count_nonzero(edges)}")
    cv2.imwrite(os.path.join(test_dir, "3_edges.jpg"), edges)
    
    # 检测裂缝
    cracks, crack_mask = detector.detect_cracks(edges)
    print(f"检测到的裂缝数量: {len(cracks)}")
    cv2.imwrite(os.path.join(test_dir, "4_crack_mask.jpg"), crack_mask)
    
    # 分析每个轮廓
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"\n找到的总轮廓数: {len(contours)}")
    
    for i, contour in enumerate(contours):
        length = cv2.arcLength(contour, False)
        area = cv2.contourArea(contour)
        
        if length > 0:
            width = 2 * area / length
        else:
            width = 0
        
        x, y, w, h = cv2.boundingRect(contour)
        rect_area = w * h
        rectangularity = area / rect_area if rect_area > 0 else 0
        aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0
        
        if length > 0:
            circularity = 4 * np.pi * area / (length ** 2)
        else:
            circularity = 0
        
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        
        print(f"\n轮廓 {i+1}:")
        print(f"  长度: {length:.2f}, 宽度: {width:.2f}, 面积: {area:.2f}")
        print(f"  矩形度: {rectangularity:.3f}, 延伸率: {aspect_ratio:.3f}")
        print(f"  圆形度: {circularity:.3f}, solidity: {solidity:.3f}")

if __name__ == "__main__":
    debug_pipeline()
