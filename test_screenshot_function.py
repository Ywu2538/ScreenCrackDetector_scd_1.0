import os
import cv2
import numpy as np
from screen_crack_detector import ScreenCrackDetector

# 创建检测器实例
detector = ScreenCrackDetector()

# 创建测试图像目录
test_dir = "test_images"
if not os.path.exists(test_dir):
    os.makedirs(test_dir)

# 创建测试图像（包含手机和背景）
def create_test_image():
    # 创建一个包含背景的图像
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 添加背景色
    img[:] = (100, 100, 100)  # 灰色背景
    
    # 绘制一个矩形模拟手机
    phone_x, phone_y, phone_w, phone_h = 200, 100, 400, 400
    cv2.rectangle(img, (phone_x, phone_y), (phone_x + phone_w, phone_y + phone_h), (0, 0, 0), -1)
    
    # 在手机屏幕上添加一些线条模拟裂缝
    cv2.line(img, (phone_x + 50, phone_y + 50), (phone_x + 350, phone_y + 200), (255, 255, 255), 2)
    cv2.line(img, (phone_x + 100, phone_y + 150), (phone_x + 300, phone_y + 350), (255, 255, 255), 2)
    
    # 保存测试图像
    img_path = os.path.join(test_dir, "test_screenshot.jpg")
    cv2.imwrite(img_path, img)
    print(f"创建测试图像: {img_path}")
    return img_path

# 测试截图功能
def test_screenshot_function():
    print("\n开始截图功能测试...")
    
    # 创建测试图像
    image_path = create_test_image()
    
    # 加载原始图像
    original_image = detector.load_image(image_path)
    print(f"原始图像尺寸: {original_image.shape}")
    
    # 检测屏幕区域
    screen_region, screen_image = detector.detect_screen(original_image)
    x, y, w, h = screen_region
    
    print(f"检测到的屏幕区域: x={x}, y={y}, w={w}, h={h}")
    print(f"截取的屏幕图像尺寸: {screen_image.shape}")
    
    # 保存截取的屏幕图像
    screenshot_path = "test_screenshot_result.jpg"
    cv2.imwrite(screenshot_path, screen_image)
    print(f"截取的屏幕区域已保存到: {screenshot_path}")
    
    # 显示检测结果
    result_image = original_image.copy()
    cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # 保存检测结果
    detection_path = "screen_detection_with_screenshot.jpg"
    cv2.imwrite(detection_path, result_image)
    print(f"屏幕检测结果已保存到: {detection_path}")
    
    print("\n截图功能测试完成！")

if __name__ == "__main__":
    test_screenshot_function()
