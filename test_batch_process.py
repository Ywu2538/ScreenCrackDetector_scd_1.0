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

# 创建测试图像
for i in range(3):
    # 创建黑色背景
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # 添加一些线条模拟裂缝
    cv2.line(img, (100, 100), (300, 200), (255, 255, 255), 2)
    cv2.line(img, (200, 150), (400, 250), (255, 255, 255), 2)
    
    # 保存测试图像
    img_path = os.path.join(test_dir, f"test_{i+1}.jpg")
    cv2.imwrite(img_path, img)
    print(f"创建测试图像: {img_path}")

# 测试批量处理功能
def batch_process_test():
    print("\n开始批量处理测试...")
    
    # 收集测试图像路径
    image_paths = []
    for file in os.listdir(test_dir):
        if file.lower().endswith('.jpg'):
            image_paths.append(os.path.join(test_dir, file))
    
    # 创建输出目录
    output_dir = "batch_results"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 批量处理图像
    total_files = len(image_paths)
    processed_files = 0
    success_files = 0
    
    print(f"开始处理 {total_files} 个测试图像...")
    
    for image_path in image_paths:
        try:
            print(f"处理文件: {os.path.basename(image_path)}")
            
            # 处理图像
            result_image, analysis = detector.process_image(image_path)
            
            # 保存结果
            filename = os.path.basename(image_path)
            name, ext = os.path.splitext(filename)
            save_path = os.path.join(output_dir, f"{name}_result{ext}")
            
            cv2.imwrite(save_path, result_image)
            success_files += 1
            
            # 打印分析结果
            print(f"  裂缝数量: {analysis['total_cracks']}")
            print(f"  严重程度: {analysis['severity']}")
            print(f"  结果已保存到: {save_path}")
            
        except Exception as e:
            print(f"  处理失败: {e}")
        finally:
            processed_files += 1
            print(f"  进度: {processed_files}/{total_files}")
    
    # 显示处理结果
    print(f"\n批量处理测试完成！")
    print(f"总文件数: {total_files}")
    print(f"成功处理: {success_files}")
    print(f"失败: {total_files - success_files}")

if __name__ == "__main__":
    batch_process_test()
