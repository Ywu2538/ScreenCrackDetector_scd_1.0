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

# 创建输出目录
output_dir = "excel_test_results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 创建测试图像
def create_test_images():
    test_images = []
    
    for i in range(3):
        # 创建一个包含背景的图像
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        
        # 添加背景色
        img[:] = (100, 100, 100)
        
        # 绘制一个矩形模拟手机
        phone_x, phone_y, phone_w, phone_h = 200, 100, 400, 400
        cv2.rectangle(img, (phone_x, phone_y), (phone_x + phone_w, phone_y + phone_h), (0, 0, 0), -1)
        
        # 根据不同测试用例添加不同数量的裂缝
        if i == 0:
            cv2.line(img, (phone_x + 50, phone_y + 50), (phone_x + 150, phone_y + 100), (255, 255, 255), 2)
        elif i == 1:
            cv2.line(img, (phone_x + 50, phone_y + 50), (phone_x + 150, phone_y + 100), (255, 255, 255), 2)
            cv2.line(img, (phone_x + 100, phone_y + 150), (phone_x + 200, phone_y + 200), (255, 255, 255), 2)
        else:
            for j in range(6):
                cv2.line(img, 
                        (phone_x + 50 + j*30, phone_y + 50), 
                        (phone_x + 150 + j*30, phone_y + 150), 
                        (255, 255, 255), 2)
        
        # 保存测试图像
        img_path = os.path.join(test_dir, f"test_phone_{i+1}.jpg")
        cv2.imwrite(img_path, img)
        test_images.append(img_path)
        print(f"创建测试图像: {img_path}")
    
    return test_images

# 测试Excel报告功能
def test_excel_report():
    print("\n开始Excel报告功能测试...")
    
    # 创建测试图像
    test_images = create_test_images()
    
    # 收集检测结果
    results = []
    
    print("\n开始检测...")
    for i, image_path in enumerate(test_images):
        # 处理图像
        result_image, analysis = detector.process_image(image_path)
        
        filename = os.path.basename(image_path)
        
        # 收集结果
        results.append((filename, analysis['total_cracks'], analysis['severity'], analysis['recommendation']))
        
        print(f"\n{filename}:")
        print(f"  裂缝数量: {analysis['total_cracks']}")
        print(f"  严重程度: {analysis['severity']}")
        print(f"  建议: {analysis['recommendation']}")
    
    # 生成Excel报告
    excel_path = os.path.join(output_dir, "测试报告.xlsx")
    detector.generate_excel_report(results, excel_path)
    
    print(f"\nExcel报告已生成: {excel_path}")
    print("测试完成！")

if __name__ == "__main__":
    test_excel_report()
