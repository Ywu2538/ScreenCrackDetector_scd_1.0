#!/usr/bin/env python3
"""
手机屏幕裂缝检测工具测试脚本

本脚本测试屏幕裂缝检测工具的核心功能
"""

import cv2
import numpy as np
from screen_crack_detector import ScreenCrackDetector

# 创建检测器实例
detector = ScreenCrackDetector()

print("=== 手机屏幕裂缝检测工具测试 ===")
print()

# 测试1: 加载图像
print("测试1: 加载图像")
try:
    # 创建一个测试图像（黑色背景，白色裂缝）
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # 绘制几条裂缝
    cv2.line(test_image, (100, 100), (500, 100), (255, 255, 255), 2)
    cv2.line(test_image, (200, 200), (400, 300), (255, 255, 255), 2)
    cv2.line(test_image, (150, 350), (550, 400), (255, 255, 255), 2)
    
    # 保存测试图像
    test_image_path = "test_screen_crack.jpg"
    cv2.imwrite(test_image_path, test_image)
    print(f"  测试图像已创建: {test_image_path}")
    
    # 加载图像
    image = detector.load_image(test_image_path)
    print(f"  图像加载成功，尺寸: {image.shape}")
    
except Exception as e:
    print(f"  测试失败: {e}")
print()

# 测试2: 图像预处理
print("测试2: 图像预处理")
try:
    processed_image = detector.preprocess_image(image)
    print(f"  预处理成功，尺寸: {processed_image.shape}")
    print(f"  图像类型: {processed_image.dtype}")
except Exception as e:
    print(f"  测试失败: {e}")
print()

# 测试3: 边缘检测
print("测试3: 边缘检测")
try:
    edges = detector.detect_edges(processed_image)
    print(f"  边缘检测成功，尺寸: {edges.shape}")
    # 保存边缘图像
    cv2.imwrite("test_edges.jpg", edges)
    print("  边缘图像已保存: test_edges.jpg")
except Exception as e:
    print(f"  测试失败: {e}")
print()

# 测试4: 裂缝检测
print("测试4: 裂缝检测")
try:
    cracks, crack_mask = detector.detect_cracks(edges)
    print(f"  裂缝检测成功，发现 {len(cracks)} 条裂缝")
    # 保存裂缝掩码
    cv2.imwrite("test_crack_mask.jpg", crack_mask)
    print("  裂缝掩码已保存: test_crack_mask.jpg")
except Exception as e:
    print(f"  测试失败: {e}")
print()

# 测试5: 裂缝分析
print("测试5: 裂缝分析")
try:
    analysis = detector.analyze_cracks(cracks)
    print(f"  裂缝分析成功")
    print(f"  裂缝数量: {analysis['total_cracks']}")
    print(f"  裂缝总长度: {analysis['total_length']} px")
    print(f"  严重程度: {analysis['severity']}")
    print(f"  建议: {analysis['recommendation']}")
except Exception as e:
    print(f"  测试失败: {e}")
print()

# 测试6: 结果可视化
print("测试6: 结果可视化")
try:
    result_image = detector.visualize_result(image, cracks, analysis)
    print(f"  结果可视化成功，尺寸: {result_image.shape}")
    # 保存结果图像
    cv2.imwrite("test_result.jpg", result_image)
    print("  结果图像已保存: test_result.jpg")
except Exception as e:
    print(f"  测试失败: {e}")
print()

# 测试7: 完整处理流程
print("测试7: 完整处理流程")
try:
    result_image, analysis = detector.process_image(test_image_path)
    print(f"  完整处理流程成功")
    print(f"  裂缝数量: {analysis['total_cracks']}")
    print(f"  严重程度: {analysis['severity']}")
    print(f"  建议: {analysis['recommendation']}")
except Exception as e:
    print(f"  测试失败: {e}")
print()

print("=== 测试完成 ===")
print("测试图像和结果已保存到当前目录:")
print("- test_screen_crack.jpg: 测试图像")
print("- test_edges.jpg: 边缘检测结果")
print("- test_crack_mask.jpg: 裂缝掩码")
print("- test_result.jpg: 最终检测结果")
print()
print("您可以通过运行以下命令启动GUI界面:")
print("python screen_crack_detector.py")
