import cv2
from screen_crack_detector import ScreenCrackDetector

# 创建检测器实例
detector = ScreenCrackDetector()

# 测试图像路径
# 从数据集中选择一张有裂缝的图像
test_image_path = "dataset/test/image_0_1.jpg"

print(f"测试图像: {test_image_path}")

# 处理图像
result_image, analysis = detector.process_image(test_image_path)

# 显示分析结果
print("\n检测结果:")
print(f"裂缝数量: {analysis['total_cracks']}")
print(f"裂缝总长度: {analysis['total_length']} px")
print(f"严重程度: {analysis['severity']}")
print(f"建议: {analysis['recommendation']}")

# 保存结果图像
result_path = "test_detection_result.jpg"
cv2.imwrite(result_path, result_image)
print(f"\n检测结果已保存到: {result_path}")

# 测试另一张图像
test_image_path2 = "dataset/test/image_16_0.jpg"  # 无裂缝的图像
print(f"\n测试图像: {test_image_path2}")

# 处理图像
result_image2, analysis2 = detector.process_image(test_image_path2)

# 显示分析结果
print("\n检测结果:")
print(f"裂缝数量: {analysis2['total_cracks']}")
print(f"裂缝总长度: {analysis2['total_length']} px")
print(f"严重程度: {analysis2['severity']}")
print(f"建议: {analysis2['recommendation']}")

# 保存结果图像
result_path2 = "test_detection_result2.jpg"
cv2.imwrite(result_path2, result_image2)
print(f"\n检测结果已保存到: {result_path2}")

print("\n测试完成！")
