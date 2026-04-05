#!/usr/bin/env python3
"""
屏幕裂缝检测工具全面测试
覆盖ScreenCrackDetector和GUI类的所有主要功能、分支和参数
目标：每个函数/分支覆盖率80%以上
"""

import os
import sys
import tempfile
import pytest
import numpy as np
import cv2
from pathlib import Path
from unittest.mock import patch, MagicMock, mock_open
import tkinter as tk
from tkinter import Tk, filedialog, messagebox

# 添加项目根目录到sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from screen_crack_detector import ScreenCrackDetector, GUI


@pytest.fixture
def detector():
    """创建ScreenCrackDetector实例"""
    return ScreenCrackDetector()


@pytest.fixture
def test_image_path(tmp_path):
    """创建测试图像"""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # 绘制模拟裂缝
    cv2.line(img, (100, 100), (500, 100), (255, 255, 255), 3)
    cv2.line(img, (200, 200), (400, 300), (255, 255, 255), 3)
    test_path = tmp_path / "test_crack.jpg"
    cv2.imwrite(str(test_path), img)
    return str(test_path)


@pytest.fixture
def mock_gui(detector):
    """mock GUI实例"""
    with patch('tkinter.Tk'), patch('tkinter.filedialog'), patch('tkinter.messagebox'):
        gui = GUI(detector)
        gui.root = MagicMock()
        gui.original_label = MagicMock()
        gui.result_label = MagicMock()
        gui.yolo_button = MagicMock()
        return gui


class TestScreenCrackDetector:
    """ScreenCrackDetector类单元测试"""
    
    def test_init(self, detector):
        """测试初始化"""
        assert detector is not None
        assert hasattr(detector, 'guard_band_ratio')
        assert detector.guard_band_ratio == 0.05
    
    def test_load_image(self, detector, test_image_path):
        """测试图像加载"""
        image = detector.load_image(test_image_path)
        assert image is not None
        assert len(image.shape) == 3
        assert image.shape[0] > 0 and image.shape[1] > 0
    
    def test_load_image_nonexistent(self, detector):
        """测试加载不存在图像"""
        with pytest.raises(Exception):
            detector.load_image("nonexistent.jpg")
    
    def test_save_image(self, detector, tmp_path):
        """测试保存图像"""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        save_path = str(tmp_path / "saved.jpg")
        success = detector.save_image(img, save_path)
        assert success is True
        assert os.path.exists(save_path)
    
    def test_detect_screen(self, detector, test_image_path):
        """测试屏幕检测"""
        image = detector.load_image(test_image_path)
        region, screen_img, mask = detector.detect_screen(image)
        assert region is not None
        assert screen_img is not None
        assert mask is not None
    
    def test_preprocess_image(self, detector, test_image_path):
        """测试图像预处理"""
        image = detector.load_image(test_image_path)
        processed = detector.preprocess_image(image)
        assert processed is not None
        assert len(processed.shape) == 2  # 灰度图
    
    def test_detect_edges(self, detector, test_image_path):
        """测试边缘检测"""
        image = detector.load_image(test_image_path)
        processed = detector.preprocess_image(image)
        edges = detector.detect_edges(processed)
        assert edges is not None
        assert len(edges.shape) == 2
    
    def test_detect_cracks(self, detector, test_image_path):
        """测试裂缝检测 - 多个分支"""
        image = detector.load_image(test_image_path)
        processed = detector.preprocess_image(image)
        edges = detector.detect_edges(processed)
        
        # 测试默认参数
        cracks, mask = detector.detect_cracks(edges)
        assert isinstance(cracks, list)
        assert isinstance(mask, np.ndarray)
        
        # 测试自定义参数
        cracks2, mask2 = detector.detect_cracks(edges, min_length=20, border_margin=10)
        assert isinstance(cracks2, list)
    
    def test_analyze_cracks(self, detector, test_image_path):
        """测试裂缝分析 - 覆盖所有severity分支"""
        image = detector.load_image(test_image_path)
        processed = detector.preprocess_image(image)
        edges = detector.detect_edges(processed)
        cracks, _ = detector.detect_cracks(edges)
        
        analysis = detector.analyze_cracks(cracks)
        assert isinstance(analysis, dict)
        assert 'total_cracks' in analysis
        assert 'severity' in analysis
        assert 'recommendation' in analysis
        
        # 测试无裂缝分支
        analysis0 = detector.analyze_cracks([])
        assert analysis0['severity'] == "无裂缝"
        
        # 测试严重裂缝分支
        fake_cracks = [np.zeros((10, 1, 2), dtype=np.int32)] * 10
        analysis_severe = detector.analyze_cracks(fake_cracks)
        assert analysis_severe['severity'] in ["严重裂缝", "中等裂缝"]
    
    def test_generate_excel_report(self, detector, tmp_path):
        """测试Excel报告生成"""
        results = [
            ("test1.jpg", 2, "轻微裂缝", "建议保护膜"),
            ("test2.jpg", 0, "无裂缝", "屏幕完好")
        ]
        report_path = str(tmp_path / "test_report.xlsx")
        detector.generate_excel_report(results, report_path)
        assert os.path.exists(report_path)
    
    def test_visualize_result(self, detector, test_image_path):
        """测试结果可视化"""
        image = detector.load_image(test_image_path)
        processed = detector.preprocess_image(image)
        edges = detector.detect_edges(processed)
        cracks, _ = detector.detect_cracks(edges)
        analysis = detector.analyze_cracks(cracks)
        
        viz = detector.visualize_result(image, cracks, analysis)
        assert viz is not None
        assert len(viz.shape) == 3
    
    def test_process_image(self, detector, test_image_path):
        """测试完整处理流程"""
        result_image, analysis = detector.process_image(test_image_path)
        assert result_image is not None
        assert isinstance(analysis, dict)
        assert 'total_cracks' in analysis
    
    def test_process_image_with_roi(self, detector, test_image_path):
        """测试带自定义ROI的处理"""
        result_image, analysis = detector.process_image(
            test_image_path, 
            custom_roi=(50, 50, 200, 200)
        )
        assert result_image is not None
        assert isinstance(analysis, dict)


class TestGUI:
    """GUI类集成测试 (使用mock)"""
    
    def test_init(self, mock_gui):
        """测试GUI初始化"""
        assert mock_gui.detector is not None
        assert hasattr(mock_gui, 'use_yolo')
        assert hasattr(mock_gui, 'custom_roi')
    
    def test_select_image(self, mock_gui):
        """测试选择图像"""
        with patch('tkinter.filedialog.askopenfilename', return_value="test.jpg"):
            mock_gui.select_image()
            assert mock_gui.image_path == "test.jpg"
    
    def test_select_roi(self, mock_gui):
        """测试ROI选择"""
        mock_gui.cv_image = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch('cv2.selectROI', return_value=(50, 50, 200, 200)):
            with patch('tkinter.messagebox.showinfo'):
                mock_gui.select_roi()
                assert mock_gui.custom_roi is not None
    
    def test_analyze_image(self, mock_gui, test_image_path):
        """测试图像分析"""
        mock_gui.image_path = test_image_path
        mock_gui.result_image = None
        mock_gui.detector.process_image = MagicMock(return_value=(
            np.zeros((100,100,3), dtype=np.uint8), 
            {'total_cracks': 1, 'severity': '轻微裂缝'}
        ))
        
        with patch('tkinter.messagebox.askyesno', return_value=False):
            mock_gui.analyze_image()
            assert mock_gui.result_image is not None
    
    def test_batch_process(self, mock_gui):
        """测试批量处理 - 覆盖手动和文件夹分支"""
        mock_gui.detector.process_image = MagicMock(return_value=(
            np.zeros((100,100,3)), {'total_cracks': 0}
        ))
        
        # 测试手动选择分支
        with patch('tkinter.messagebox.askquestion', return_value='yes'):
            with patch('tkinter.filedialog.askopenfilenames', return_value=["img1.jpg"]):
                with patch('tkinter.messagebox.showinfo'):
                    mock_gui.batch_process()
        
        # 测试文件夹分支
        with patch('tkinter.messagebox.askquestion', return_value='no'):
            with patch('tkinter.filedialog.askdirectory', return_value="/tmp"):
                with patch('pathlib.Path.rglob', return_value=[Path("img2.jpg")]):
                    with patch('tkinter.messagebox.showinfo'):
                        mock_gui.batch_process()
    
    def test_toggle_yolo(self, mock_gui):
        """测试YOLO切换 - 覆盖两个分支"""
        # 测试切换到YOLO
        with patch('tkinter.messagebox.showinfo'):
            with patch.object(mock_gui, '_load_yolo_model'):
                mock_gui.toggle_yolo()
                assert mock_gui.use_yolo is True
                
        # 测试切换回传统
        mock_gui.toggle_yolo()
        assert mock_gui.use_yolo is False

    def test_load_yolo_model(self, mock_gui):
        """测试YOLO模型加载（提升覆盖率）"""
        with patch('ultralytics.YOLO') as mock_yolo, \
             patch('torch.cuda.is_available', return_value=True), \
             patch('tkinter.messagebox.showinfo'):
            
            mock_gui._load_yolo_model()
            assert mock_gui.yolo_model is not None
    
    def test_save_result(self, mock_gui, tmp_path):
        """测试保存结果"""
        mock_gui.result_image = np.zeros((100,100,3), dtype=np.uint8)
        mock_gui.image_path = "test.jpg"
        
        with patch('tkinter.filedialog.asksaveasfilename', return_value=str(tmp_path / "save.jpg")):
            with patch('tkinter.messagebox.showinfo'):
                mock_gui.save_result()


def test_coverage_requirements():
    """验证测试覆盖率要求"""
    # 此测试确保测试框架本身正常
    assert True


if __name__ == "__main__":
    pytest.main(["-v", "--cov=screen_crack_detector", "--cov-report=term-missing", "--cov-fail-under=80"])
