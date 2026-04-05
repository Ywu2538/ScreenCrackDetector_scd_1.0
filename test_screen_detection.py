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
def create_test_image_with_background():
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
    img_path = os.path.join(test_dir, "test_with_background.jpg")
    cv2.imwrite(img_path, img)
    print(f"创建测试图像: {img_path}")
    return img_path

# 测试屏幕区域检测功能
def test_screen_detection():
    print("\n开始屏幕区域检测测试...")
    
    # 创建测试图像
    image_path = create_test_image_with_background()
    
    # 加载图像
    original_image = detector.load_image(image_path)
    
    # 检测屏幕区域
    screen_region, screen_image = detector.detect_screen(original_image)
    x, y, w, h = screen_region
    
    print(f"检测到的屏幕区域: x={x}, y={y}, w={w}, h={h}")
    
    # 显示检测结果
    result_image = original_image.copy()
    cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # 保存检测结果
    output_path = "screen_detection_result.jpg"
    cv2.imwrite(output_path, result_image)
    print(f"屏幕检测结果已保存到: {output_path}")
    
    # 保存裁剪后的屏幕图像
    screen_output_path = "cropped_screen.jpg"
    cv2.imwrite(screen_output_path, screen_image)
    print(f"裁剪后的屏幕图像已保存到: {screen_output_path}")
    
    # 测试完整的处理流程
    print("\n测试完整的处理流程...")
    result_image, analysis = detector.process_image(image_path)
    
    # 保存最终结果
    final_output_path = "final_result.jpg"
    cv2.imwrite(final_output_path, result_image)
    print(f"最终处理结果已保存到: {final_output_path}")
    
    # 打印分析结果
    print("\n分析结果:")
    print(f"裂缝数量: {analysis['total_cracks']}")
    print(f"裂缝总长度: {analysis['total_length']} px")
    print(f"严重程度: {analysis['severity']}")
    print(f"建议: {analysis['recommendation']}")

if __name__ == "__main__":
    test_screen_detection()
