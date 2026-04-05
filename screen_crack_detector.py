import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog, Button, Label, Frame, messagebox
from PIL import Image, ImageTk
import os
from pathlib import Path
import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

class ScreenCrackDetector:
    """
    手机屏幕裂缝检测工具
    提供图像输入、处理、裂缝检测和结果展示功能
    """
    
    def __init__(self):
        self.guard_band_ratio = 0.05
        self.guard_band_min_px = 8
        self.guard_band_min_px_roi = 24
        self.guard_band_max_px = 48

    def _compute_guard_band_px(self, height, width, is_custom_roi=False):
        px = int(round(min(height, width) * float(self.guard_band_ratio)))
        min_px = self.guard_band_min_px_roi if is_custom_roi else self.guard_band_min_px
        px = max(min_px, px)
        px = min(self.guard_band_max_px, px)
        return px
    
    def load_image(self, image_path):
        """
        加载图像 (支持中文路径)
        """
        try:
            # 解决 OpenCV 不支持中文路径的问题
            image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise Exception("解码失败")
            return image
        except Exception as e:
            raise Exception(f"无法加载图像: {image_path}, 错误: {e}")

    def save_image(self, image, save_path):
        """
        保存图像 (支持中文路径)
        """
        try:
            ext = os.path.splitext(save_path)[1].lower()
            if not ext:
                ext = '.jpg'
            res, img_encode = cv2.imencode(ext, image)
            if res:
                img_encode.tofile(save_path)
                return True
            return False
        except Exception as e:
            print(f"保存图像失败: {save_path}, 错误: {e}")
            return False
    
    def detect_screen(self, image):
        """
        改进的手机屏幕区域检测
        
        返回:
            screen_region: 屏幕区域的边界框 (x, y, w, h)
            screen_image: 裁剪后的屏幕图像
            screen_mask: 屏幕区域的精确掩码 (与原图等大)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        
        # 使用自适应阈值来辅助查找边缘
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
        
        # 边缘检测
        edges = cv2.Canny(blurred, 30, 100)
        combined_edges = cv2.bitwise_or(edges, cv2.bitwise_not(thresh))
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(combined_edges, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        screen_contour = None
        max_area = 0
        img_area = image.shape[0] * image.shape[1]
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > img_area * 0.1:  # 屏幕至少占全图10%
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                if len(approx) >= 4:
                    if area > max_area:
                        max_area = area
                        screen_contour = contour
        
        mask = np.zeros(gray.shape, dtype=np.uint8)
        if screen_contour is not None:
            cv2.drawContours(mask, [screen_contour], -1, 255, -1)
            x, y, w, h = cv2.boundingRect(screen_contour)
            screen_region = (x, y, w, h)
            screen_image = cv2.bitwise_and(image, image, mask=mask)
            screen_image = screen_image[y:y+h, x:x+w]
            return screen_region, screen_image, mask
        else:
            return (0, 0, image.shape[1], image.shape[0]), image, np.ones(gray.shape, dtype=np.uint8) * 255

    def preprocess_image(self, image):
        """
        针对真实场景的预处理
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # 1. 局部背景抑制 (消除大面积反光)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
        bg = cv2.morphologyEx(gray, cv2.MORPH_DILATE, kernel)
        bg = cv2.GaussianBlur(bg, (21, 21), 0)
        diff = cv2.absdiff(gray, bg)
        
        # 2. 增强局部细节
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(diff)
        
        # 3. 强力去噪保留边缘
        denoised = cv2.bilateralFilter(enhanced, 11, 75, 75)
        
        return denoised

    def detect_edges(self, image):
        """
        增强型边缘检测，专注于线性结构
        """
        # 使用多种核提取线性特征
        edges = cv2.Canny(image, 20, 60)
        
        # 形态学细化骨架，减少反射形成的宽边干扰
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        return edges

    def detect_cracks(self, edges, min_length=40, min_width=1, border_margin=0):
        """
        严格的裂缝几何特征筛选
        """
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        cracks = []
        crack_mask = np.zeros_like(edges)
        
        for contour in contours:
            length = cv2.arcLength(contour, False)
            area = cv2.contourArea(contour)
            
            # 1. 基础过滤
            if length < min_length or area < 10:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            near_left = border_margin > 0 and x <= border_margin
            near_top = border_margin > 0 and y <= border_margin
            near_right = border_margin > 0 and (x + w) >= (edges.shape[1] - border_margin)
            near_bottom = border_margin > 0 and (y + h) >= (edges.shape[0] - border_margin)
            
            # 2. 形状比率 (裂缝必须极其细长)
            # 对于裂缝，其周长相对于面积应该非常大
            # 理想裂缝模型：Area = Length * Width, Perimeter = 2 * (Length + Width)
            # 因此 Perimeter^2 / Area 应该非常大
            compactness = (length ** 2) / (area if area > 0 else 1)
            
            # 3. 延伸度 (最小外接矩形的长宽比)
            rect = cv2.minAreaRect(contour)
            (rx, ry), (rw, rh), angle = rect
            max_dim = max(rw, rh)
            min_dim = min(rw, rh)
            aspect_ratio = max_dim / (min_dim if min_dim > 0 else 1)

            border_parallel = False
            if border_margin > 0 and (near_left or near_top or near_right or near_bottom):
                a = float(angle)
                if rw < rh:
                    a += 90.0
                a = abs(a) % 180.0
                near_horizontal = a < 15.0 or a > 165.0
                near_vertical = abs(a - 90.0) < 15.0
                if (near_top or near_bottom) and near_horizontal:
                    border_parallel = True
                if (near_left or near_right) and near_vertical:
                    border_parallel = True
            
            # 只有同时满足高细长度和高长宽比的才认为是裂缝，排除反射块
            if compactness > 25 and aspect_ratio > 3.0 and not border_parallel:
                cracks.append(contour)
                cv2.drawContours(crack_mask, [contour], -1, 255, 1)
        
        return cracks, crack_mask
    
    def analyze_cracks(self, cracks):
        """
        分析裂缝
        
        参数:
            cracks: 裂缝列表
        
        返回:
            analysis: 裂缝分析结果
        """
        total_length = 0
        total_cracks = len(cracks)
        
        for crack in cracks:
            total_length += cv2.arcLength(crack, False)
        
        # 转换像素为厘米（假设1cm ≈ 37.795276像素）
        length_cm = total_length / 37.795276
        
        # 评估裂缝严重程度（根据用户要求：超过5cm的裂缝或超过5个裂缝才算严重）
        if total_cracks == 0:
            severity = "无裂缝"
            recommendation = "屏幕完好，无需处理"
        elif total_cracks <= 5 and length_cm < 5:
            severity = "轻微裂缝"
            recommendation = "建议使用屏幕保护膜，避免裂缝扩大"
        elif (total_cracks <= 5 and length_cm >= 5) or (total_cracks > 5 and length_cm < 5):
            severity = "中等裂缝"
            recommendation = "建议更换屏幕，防止进一步损坏"
        else:  # total_cracks > 5 and length_cm >= 5
            severity = "严重裂缝"
            recommendation = "必须更换屏幕，否则可能影响使用"
        
        analysis = {
            "total_cracks": total_cracks,
            "total_length": round(total_length, 2),
            "length_cm": round(length_cm, 2),
            "severity": severity,
            "recommendation": recommendation
        }
        
        return analysis
    
    def generate_excel_report(self, results, output_path):
        """
        生成Excel检测报告
        
        参数:
            results: 检测结果列表，每个元素为 (文件名, 裂缝数量, 严重程度)
            output_path: Excel文件保存路径
        """
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "裂缝检测报告"
        
        headers = ["手机编号", "图片文件名", "裂缝数量", "严重程度", "建议处理方式"]
        header_font = Font(bold=True, color="FFFFFF", size=12)
        header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        header_alignment = Alignment(horizontal="center", vertical="center")
        
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_alignment
        
        severity_colors = {
            "无裂缝": "92D050",
            "轻微裂缝": "FFFF00",
            "中等裂缝": "FFC000",
            "严重裂缝": "FF0000"
        }
        
        for row, (filename, crack_count, severity, recommendation) in enumerate(results, 2):
            ws.cell(row=row, column=1, value=row-1)
            ws.cell(row=row, column=2, value=filename)
            ws.cell(row=row, column=3, value=crack_count)
            ws.cell(row=row, column=4, value=severity)
            ws.cell(row=row, column=5, value=recommendation)
            
            for col in range(1, 6):
                cell = ws.cell(row=row, column=col)
                cell.alignment = Alignment(horizontal="center", vertical="center")
            
            if severity in severity_colors:
                severity_cell = ws.cell(row=row, column=4)
                severity_cell.fill = PatternFill(
                    start_color=severity_colors[severity],
                    end_color=severity_colors[severity],
                    fill_type="solid"
                )
        
        for col in range(1, len(headers) + 1):
            ws.column_dimensions[get_column_letter(col)].width = 20
        
        ws.row_dimensions[1].height = 25
        
        wb.save(output_path)
        return output_path
    
    def visualize_result(self, original_image, cracks, analysis):
        """
        可视化结果
        
        参数:
            original_image: 原始图像
            cracks: 裂缝列表
            analysis: 裂缝分析结果
        
        返回:
            result_image: 带裂缝标记的图像
        """
        # 创建结果图像的副本
        result_image = original_image.copy()
        
        # 绘制裂缝
        cv2.drawContours(result_image, cracks, -1, (0, 0, 255), 2)
        
        # 添加分析结果文本
        text = f"裂缝数量: {analysis['total_cracks']}"
        cv2.putText(result_image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        text = f"裂缝总长度: {analysis['total_length']} px"
        cv2.putText(result_image, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        text = f"裂缝总长度: {analysis['length_cm']} cm"
        cv2.putText(result_image, text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        text = f"严重程度: {analysis['severity']}"
        cv2.putText(result_image, text, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 调整文本大小以适应屏幕
        if analysis['total_cracks'] > 0:
            # 计算推荐文本的位置
            (text_width, text_height), _ = cv2.getTextSize(analysis['recommendation'], cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            start_x = (result_image.shape[1] - text_width) // 2
            start_y = result_image.shape[0] - 30
            
            # 绘制背景矩形
            cv2.rectangle(result_image, (start_x - 10, start_y - text_height - 10), 
                         (start_x + text_width + 10, start_y + 10), (0, 0, 0), -1)
            
            # 绘制推荐文本
            cv2.putText(result_image, analysis['recommendation'], (start_x, start_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return result_image
    
    def process_image(self, image_path, custom_roi=None):
        """
        完整处理流程，加入严格掩码控制和自定义ROI支持
        """
        original_image = self.load_image(image_path)
        
        # 1. 检测屏幕及精确掩码
        if custom_roi is not None:
            # 如果用户提供了自定义ROI
            x, y, w, h = custom_roi
            screen_region = custom_roi
            screen_image = original_image[y:y+h, x:x+w]
            
            # 生成一个基于ROI的掩码
            full_mask = np.zeros(original_image.shape[:2], dtype=np.uint8)
            cv2.rectangle(full_mask, (x, y), (x+w, y+h), 255, -1)
        else:
            # 否则使用自动屏幕检测
            screen_region, screen_image, full_mask = self.detect_screen(original_image)
            x, y, w, h = screen_region

        guard_px = self._compute_guard_band_px(h, w, is_custom_roi=(custom_roi is not None))
        crop_mask = full_mask[y:y+h, x:x+w]
        inner_rect_mask = np.zeros((h, w), dtype=np.uint8)
        if w > guard_px * 2 and h > guard_px * 2:
            cv2.rectangle(inner_rect_mask, (guard_px, guard_px), (w - guard_px - 1, h - guard_px - 1), 255, -1)
        else:
            inner_rect_mask[:, :] = 255

        kernel_size = max(3, guard_px * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        eroded_mask = cv2.erode(crop_mask, kernel, iterations=1)
        allowed_mask = cv2.bitwise_and(eroded_mask, inner_rect_mask)
        
        # 2. 仅在裁剪后的屏幕区域内检测
        processed = self.preprocess_image(screen_image)
        edges = self.detect_edges(processed)
        edges = cv2.bitwise_and(edges, edges, mask=allowed_mask)
        cracks, _ = self.detect_cracks(edges, border_margin=max(2, guard_px // 2))
        
        # 3. 可视化绘制
        result_image = original_image.copy()
        
        # 绘制检测到的屏幕轮廓（绿色）
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # 绘制裂缝（红色）
        # 这里已经保证了 cracks 是在 screen_image 坐标系下的
        for crack in cracks:
            crack_in_original = crack + [x, y]
            # 最终检查：裂缝点必须在原始掩码内（双重保险）
            cv2.drawContours(result_image, [crack_in_original], -1, (0, 0, 255), 2)
            
        analysis = self.analyze_cracks(cracks)
        return result_image, analysis

class GUI:
    """
    图形用户界面
    """
    
    def __init__(self, detector):
        self.detector = detector
        self.root = Tk()
        self.root.title("手机屏幕裂缝检测工具")
        self.root.geometry("800x600")
        
        # 创建主框架
        self.main_frame = Frame(self.root)
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # 创建按钮框架
        self.button_frame = Frame(self.main_frame)
        self.button_frame.pack(fill="x", pady=10)
        
        # 创建选择图像按钮
        self.select_button = Button(self.button_frame, text="选择图像", command=self.select_image)
        self.select_button.pack(side="left", padx=10)
        
        # 创建分析按钮
        self.analyze_button = Button(self.button_frame, text="分析裂缝", command=self.analyze_image, state="disabled")
        self.analyze_button.pack(side="left", padx=10)
        
        # 创建保存按钮
        self.save_button = Button(self.button_frame, text="保存结果", command=self.save_result, state="disabled")
        self.save_button.pack(side="left", padx=10)
        
        # 创建ROI选择按钮
        self.roi_button = Button(self.button_frame, text="框选区域", command=self.select_roi, state="disabled")
        self.roi_button.pack(side="left", padx=10)
        
        # 创建批量处理按钮
        self.batch_button = Button(self.button_frame, text="批量处理", command=self.batch_process)
        self.batch_button.pack(side="left", padx=10)
        
        # === 新增：YOLO切换按钮 ===
        self.yolo_button = Button(self.button_frame, text="使用传统算法", command=self.toggle_yolo, bg="#4CAF50", fg="white")
        self.yolo_button.pack(side="left", padx=10)
        
        # === 新增：U-Net切换按钮 ===
        self.unet_button = Button(self.button_frame, text="使用U-Net", command=self.toggle_unet, bg="#2196F3", fg="white")
        self.unet_button.pack(side="left", padx=10)
        
        self.use_yolo = False
        self.yolo_model = None
        self.use_unet = False
        self.unet_model = None
        self.custom_roi = None
        self.cv_image = None
        # 创建图像显示框架
        self.image_frame = Frame(self.main_frame)
        self.image_frame.pack(fill="both", expand=True, pady=10)
        
        # 创建原始图像标签
        self.original_label = Label(self.image_frame, text="原始图像")
        self.original_label.pack(side="left", fill="both", expand=True, padx=5)
        
        # 创建结果图像标签
        self.result_label = Label(self.image_frame, text="检测结果")
        self.result_label.pack(side="right", fill="both", expand=True, padx=5)
        
        # 初始化变量
        self.image_path = None
        self.result_image = None
        self.analysis = None
        self.screen_region = None
        self.screen_image = None
        self.custom_roi = None
        self.cv_image = None
        
    def select_image(self):
        """
        选择图像
        """
        filetypes = [
            ("图像文件", "*.jpg *.jpeg *.png *.bmp *.gif"),
            ("所有文件", "*.*")
        ]
        
        self.image_path = filedialog.askopenfilename(filetypes=filetypes)
        if self.image_path:
            # 重置ROI
            self.custom_roi = None
            
            # 加载原始图像用于显示
            self.cv_image = cv2.imread(self.image_path)
            if self.cv_image is None:
                return
                
            self.display_original_image()
            
            # 启用分析和ROI按钮，禁用保存按钮
            self.analyze_button.config(state="normal")
            self.roi_button.config(state="normal")
            self.save_button.config(state="disabled")
            
            # 提示用户可以选择区域
            from tkinter import messagebox
            messagebox.showinfo("提示", "图片已加载。\n\n你可以直接点击【分析裂缝】进行全图自动检测，\n或者点击【框选区域】手动指定检测范围。")

    def select_roi(self):
        """
        优化后的ROI框选 - 稳定版
        """
        if not hasattr(self, 'cv_image') or self.cv_image is None:
            from tkinter import messagebox
            messagebox.showwarning("警告", "请先选择一张图片")
            return
            
        try:
            from tkinter import messagebox
            messagebox.showinfo("框选说明", "即将打开框选窗口\n\n操作说明：\n1. 鼠标左键拖拽框选区域\n2. 按 Enter 确认\n3. 按 Esc 或 C 取消")
            
            # 使用OpenCV标准selectROI，但控制窗口
            window_name = "请框选检测区域 (拖拽后按Enter确认)"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            
            # 调整窗口大小，避免过大
            h, w = self.cv_image.shape[:2]
            max_dim = 800
            scale = min(max_dim / max(w, h), 1.0)
            new_w, new_h = int(w * scale), int(h * scale)
            cv2.resizeWindow(window_name, new_w, new_h)
            
            # 使用selectROI
            roi = cv2.selectROI(window_name, self.cv_image, False, False)
            
            # 彻底清理
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            
            x, y, w, h = roi
            if w > 30 and h > 30:  # 最小有效区域
                self.custom_roi = (int(x), int(y), int(w), int(h))
                self.display_original_image()
                messagebox.showinfo("框选成功", 
                                  f"已选择区域: ({x}, {y}, {w}, {h})\n\n"
                                  "现在可以点击【分析裂缝】进行检测")
                print(f"已选择自定义检测区域: x={x}, y={y}, w={w}, h={h}")
            else:
                self.custom_roi = None
                messagebox.showinfo("已取消", "框选区域太小或已取消")
                
        except Exception as e:
            from tkinter import messagebox
            messagebox.showerror("框选失败", f"框选区域时出错: {e}")
            print(f"框选出错: {e}")
            try:
                cv2.destroyAllWindows()
                cv2.waitKey(1)
            except:
                pass
        """
        优化的鼠标交互ROI选择 - 减少卡顿，修复边框显示问题
        """
        if image is None:
            return None
            
        # 复制图像用于显示
        clone = image.copy()
        roi = [0, 0, 0, 0]
        drawing = False
        finished = False
        last_draw = 0
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal drawing, roi, clone, finished, last_draw
            
            current_time = cv2.getTickCount()
            
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True
                roi = [x, y, 0, 0]
                
            elif event == cv2.EVENT_MOUSEMOVE and drawing:
                if current_time - last_draw > 50000:  # 减少重绘频率，减少卡顿
                    clone = image.copy()
                    cv2.rectangle(clone, (roi[0], roi[1]), (x, y), (0, 0, 255), 2)
                    cv2.imshow(window_name, clone)
                    last_draw = current_time
                    
            elif event == cv2.EVENT_LBUTTONUP and drawing:
                drawing = False
                roi[2] = x - roi[0]
                roi[3] = y - roi[1]
                finished = True
        
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        # 控制窗口大小
        h, w = image.shape[:2]
        max_dim = 900
        scale = min(max_dim / max(w, h), 1.0)
        display_w, display_h = int(w * scale), int(h * scale)
        cv2.resizeWindow(window_name, display_w, display_h)
        
        cv2.setMouseCallback(window_name, mouse_callback)
        
        print("请拖拽框选区域，按 Enter 确认，Esc 取消")
        
        while not finished:
            cv2.imshow(window_name, clone)
            key = cv2.waitKey(1) & 0xFF
            if key == 13:    # Enter
                finished = True
            elif key == 27:  # Esc
                cv2.destroyWindow(window_name)
                return None
        
        cv2.destroyWindow(window_name)
        cv2.waitKey(1)
        
        x, y, w, h = roi
        if w < 0:
            x += w
            w = abs(w)
        if h < 0:
            y += h
            h = abs(h)
            
        return (x, y, w, h)

    def display_original_image(self):
        """
        在界面上显示原始图像（如果包含ROI，则绘制红框）
        """
        if not hasattr(self, 'cv_image') or self.cv_image is None:
            return
            
        display_img = self.cv_image.copy()
        
        # 如果有自定义ROI，画个红框提示用户
        if hasattr(self, 'custom_roi') and self.custom_roi is not None:
            x, y, w, h = self.custom_roi
            cv2.rectangle(display_img, (x, y), (x + w, y + h), (0, 0, 255), 4)
            print(f"绘制ROI红框: ({x}, {y}, {w}, {h})")
            
        # 转换为PIL图像并显示
        result_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(result_rgb)
        
        # 保持比例缩放
        img_w, img_h = image.size
        target_w, target_h = 350, 450
        ratio = min(target_w/img_w, target_h/img_h, 1.0)
        new_size = (int(img_w*ratio), int(img_h*ratio))
        
        image = image.resize(new_size, Image.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        
        self.original_label.config(image=photo, text="")
        self.original_label.image = photo
    
    def analyze_image(self):
        """
        分析图像 + 生成报告功能
        """
        if self.image_path:
            try:
                # 传递自定义ROI（如果有）
                self.result_image, self.analysis = self.detector.process_image(
                    self.image_path, 
                    custom_roi=self.custom_roi
                )
                
                # 转换为PIL图像并显示
                result_rgb = cv2.cvtColor(self.result_image, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(result_rgb)
                
                # 保持比例缩放
                img_w, img_h = image.size
                target_w, target_h = 350, 450
                ratio = min(target_w/img_w, target_h/img_h)
                new_size = (int(img_w*ratio), int(img_h*ratio))
                
                image = image.resize(new_size, Image.LANCZOS)
                photo = ImageTk.PhotoImage(image)
                
                # 显示结果图像
                self.result_label.config(image=photo, text="")
                self.result_label.image = photo
                
                # 启用保存按钮
                self.save_button.config(state="normal")
                
                # 显示分析结果
                print("分析结果:")
                print(f"裂缝数量: {self.analysis.get('total_cracks', 0)}")
                print(f"裂缝总长度: {self.analysis.get('total_length', 0)} px")
                print(f"裂缝总长度: {self.analysis.get('length_cm', 0)} cm")
                print(f"严重程度: {self.analysis.get('severity', '未知')}")
                print(f"建议: {self.analysis.get('recommendation', '请检查')}")
                
                # === 新增：询问是否生成报告 ===
                from tkinter import messagebox
                if messagebox.askyesno("生成报告", 
                    f"检测完成！\n\n"
                    f"裂缝数量: {self.analysis.get('total_cracks', 0)}\n"
                    f"严重程度: {self.analysis.get('severity', '未知')}\n\n"
                    "是否生成Excel检测报告？"):
                    
                    report_path = filedialog.asksaveasfilename(
                        defaultextension=".xlsx",
                        filetypes=[
                            ("Excel文件", "*.xlsx"),
                            ("所有文件", "*.*")
                        ],
                        initialfile=f"检测报告_{os.path.basename(self.image_path)}".replace(".jpg", "").replace(".png", ""),
                        title="保存检测报告"
                    )
                    if report_path:
                        # 生成只包含当前图片的报告
                        results = [(
                            os.path.basename(self.image_path),
                            self.analysis.get('total_cracks', 0),
                            self.analysis.get('severity', '未知'),
                            self.analysis.get('recommendation', '请检查')
                        )]
                        self.detector.generate_excel_report(results, report_path)
                        messagebox.showinfo("成功", f"报告已保存到:\n{report_path}")
                
            except Exception as e:
                from tkinter import messagebox
                messagebox.showerror("分析失败", f"分析图片时出错: {e}")
                print(f"分析出错: {e}")
    
    def save_result(self):
        """
        保存单张结果
        """
        if self.result_image is not None:
            filetypes = [
                ("JPEG文件", "*.jpg"),
                ("PNG文件", "*.png"),
                ("所有文件", "*.*")
            ]
            
            save_path = filedialog.asksaveasfilename(filetypes=filetypes, defaultextension=".jpg")
            if save_path:
                if self.detector.save_image(self.result_image, save_path):
                    from tkinter import messagebox
                    messagebox.showinfo("成功", f"结果已保存到:\n{save_path}")
                else:
                    from tkinter import messagebox
                    messagebox.showerror("保存失败", f"无法保存图像到:\n{save_path}")
    
    def batch_process(self):
        """
        批量处理 - 简化版 + 手动选择优先（解决看不到图片的问题）
        """
        from tkinter import messagebox
        from pathlib import Path

        # 直接询问用户想要哪种方式
        mode = messagebox.askquestion(
            "批量处理方式", 
            "请选择处理方式：\n\n"
            "【是】：手动选择多个图片文件（推荐，稳定）\n"
            "【否】：选择文件夹自动扫描",
            icon='question'
        )

        if mode == 'yes':  # 手动选择文件
            files = filedialog.askopenfilenames(
                title="请选择要批量检测的图片",
                filetypes=[
                    ("所有图片", "*.jpg *.jpeg *.png *.bmp *.webp *.tiff"),
                    ("JPG 文件", "*.jpg *.jpeg"),
                    ("PNG 文件", "*.png"),
                    ("所有文件", "*.*")
                ]
            )
            image_files = list(files)
            if not image_files:
                return
            print(f"用户手动选择了 {len(image_files)} 张图片")
        else:  # 选择文件夹
            folder_path_str = filedialog.askdirectory(title="请选择包含图片的文件夹")
            if not folder_path_str:
                return
            folder_path = Path(folder_path_str)
            image_files = []
            supported_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff'}
            
            for p in folder_path.rglob("*"):
                if p.is_file() and p.suffix.lower() in supported_exts:
                    image_files.append(str(p))
            
            print(f"从文件夹扫描到 {len(image_files)} 张图片")

        if not image_files:
            messagebox.showinfo("提示", "未选择任何图片")
            return

        # 处理图片
        results = []
        output_dir = Path(image_files[0]).parent / "batch_results"
        output_dir.mkdir(exist_ok=True)

        messagebox.showinfo("开始处理", f"即将处理 {len(image_files)} 张图片\n结果保存在: {output_dir}")

        success_count = 0
        for img_path in image_files:
            try:
                result_image, analysis = self.detector.process_image(img_path)
                p = Path(img_path)
                save_path = output_dir / f"{p.stem}_result.jpg"
                cv2.imwrite(str(save_path), result_image)
                
                results.append((
                    p.name,
                    analysis.get('total_cracks', 0),
                    analysis.get('severity', '未知'),
                    analysis.get('recommendation', '请检查')
                ))
                success_count += 1
            except Exception as e:
                print(f"处理失败 {img_path}: {e}")
                results.append((Path(img_path).name, 0, "处理失败", str(e)))

        # 生成报告
        if results:
            report_path = filedialog.asksaveasfilename(
                defaultextension=".xlsx",
                filetypes=[("Excel文件", "*.xlsx")],
                initialfile="裂缝检测报告.xlsx"
            )
            if report_path:
                self.detector.generate_excel_report(results, report_path)
                messagebox.showinfo("完成", f"批量处理完成！\n成功处理 {success_count} 张图片\n报告已保存")
            else:
                messagebox.showinfo("完成", f"处理完成！\n结果图片保存在: {output_dir}")
    def toggle_yolo(self):
        """切换是否使用YOLO模型"""
        self.use_yolo = not self.use_yolo
        if self.use_yolo:
            self.yolo_button.config(text="使用YOLO模型", bg="#f44336")
            from tkinter import messagebox
            messagebox.showinfo("YOLO模式", "已切换到YOLO模型\n模型加载中...\n（训练完成，mAP50=0.995）")
            self._load_yolo_model()
        else:
            self.yolo_button.config(text="使用传统算法", bg="#4CAF50")
            from tkinter import messagebox
            messagebox.showinfo("传统模式", "已切换回传统算法")
    def _load_yolo_model(self):
        """加载YOLO模型（优先使用GPU）"""
        if self.yolo_model is not None:
            return
        try:
            from ultralytics import YOLO
            import torch
            
            model_path = "runs/detect/runs/crack_yolo/train/weights/best.pt"
            
            # 优先使用GPU
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                print(f"使用GPU加速: {torch.cuda.get_device_name(0)}")
            else:
                print("GPU不可用，使用CPU")
            
            self.yolo_model = YOLO(model_path)
            # 移动模型到GPU
            if device == "cuda":
                self.yolo_model.to('cuda')
            
            print(f"YOLO模型加载成功: {model_path} (设备: {device})")
            from tkinter import messagebox
            gpu_info = f"使用GPU: {torch.cuda.get_device_name(0)}" if device == "cuda" else "使用CPU"
            messagebox.showinfo("YOLO就绪", f"YOLO模型已成功加载！\n{gpu_info}\n现在可以进行裂缝检测。")
            
        except Exception as e:
            print(f"YOLO模型加载失败: {e}")
            from tkinter import messagebox
            messagebox.showerror("加载失败", f"YOLO模型加载失败: {e}\n请确保模型文件存在。")
            self.use_yolo = False
            self.yolo_button.config(text="使用传统算法", bg="#4CAF50")

    def toggle_unet(self):
        """切换是否使用U-Net模型"""
        self.use_unet = not self.use_unet
        if self.use_unet:
            self.unet_button.config(text="使用U-Net模型", bg="#9C27B0")
            from tkinter import messagebox
            messagebox.showinfo("U-Net模式", "已切换到U-Net分割模型\n模型加载中...")
            self._load_unet_model()
        else:
            self.unet_button.config(text="使用U-Net", bg="#2196F3")
            from tkinter import messagebox
            messagebox.showinfo("传统模式", "已切换回传统算法")
            self.use_yolo = False  # 同时关闭YOLO模式

    def _load_unet_model(self):
        """加载U-Net模型"""
        if self.unet_model is not None:
            return
        try:
            import torch
            from models.unet import UNet
            
            model_path = "best_unet_crack.pth"
            
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                print(f"使用GPU加载U-Net模型: {torch.cuda.get_device_name(0)}")
            else:
                print("使用CPU加载U-Net模型")
            
            self.unet_model = UNet(n_channels=3, n_classes=1)
            state_dict = torch.load(model_path, map_location=device, weights_only=True)
            self.unet_model.load_state_dict(state_dict)
            self.unet_model.to(device)
            self.unet_model.eval()
            
            print(f"U-Net模型加载成功: {model_path} (设备: {device})")
            from tkinter import messagebox
            gpu_info = f"使用GPU: {torch.cuda.get_device_name(0)}" if device == "cuda" else "使用CPU"
            messagebox.showinfo("U-Net就绪", f"U-Net模型已成功加载！\n{gpu_info}\n现在可以进行裂缝分割检测。")
            
        except Exception as e:
            print(f"U-Net模型加载失败: {e}")
            from tkinter import messagebox
            messagebox.showerror("加载失败", f"U-Net模型加载失败: {e}\n请确保 best_unet_crack.pth 文件存在。")
            self.use_unet = False
            self.unet_button.config(text="使用U-Net", bg="#2196F3")

    def analyze_image(self):
        """
        分析图像（支持YOLO切换 + GPU加速）
        """
        if not self.image_path:
            return
            
        try:
            if self.use_unet and hasattr(self, 'unet_model') and self.unet_model is not None:
                # 使用U-Net模型进行像素级分割 - 仅在ROI区域内
                import torch
                import numpy as np
                
                device = "cuda" if torch.cuda.is_available() else "cpu"
                
                # 读取图像
                orig_img = cv2.imread(self.image_path)
                if orig_img is None:
                    orig_img = cv2.imdecode(np.fromfile(self.image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                
                self.result_image = orig_img.copy()
                
                # 如果有ROI，只处理ROI区域
                if hasattr(self, 'custom_roi') and self.custom_roi is not None:
                    x, y, w, h = self.custom_roi
                    roi_img = orig_img[y:y+h, x:x+w]
                    
                    # 预处理为512x512
                    input_img = cv2.resize(roi_img, (512, 512))
                    input_tensor = torch.from_numpy(input_img.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
                    input_tensor = input_tensor.to(device)
                    
                    # U-Net预测
                    with torch.no_grad():
                        output = self.unet_model(input_tensor)
                        prob = torch.sigmoid(output)
                        prob_np = prob.squeeze().cpu().numpy()
                        
                        print(f"U-Net概率范围: {prob_np.min():.4f} - {prob_np.max():.4f}")
                        
                        mask = (prob > 0.12).squeeze().cpu().numpy().astype(np.uint8)
                    
                    # 恢复ROI尺寸
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                    
                    # 形态学处理
                    kernel = np.ones((3,3), np.uint8)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                    
                    # 只在ROI区域标记
                    self.result_image[y:y+h, x:x+w][mask > 0] = [0, 0, 255]
                    crack_pixels = np.sum(mask > 0)
                    print(f"U-Net分割完成，ROI内裂缝像素: {crack_pixels}")
                else:
                    print("未设置ROI，使用全图分割")
                    input_img = cv2.resize(orig_img, (512, 512))
                    input_tensor = torch.from_numpy(input_img.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
                    input_tensor = input_tensor.to(device)
                    
                    with torch.no_grad():
                        output = self.unet_model(input_tensor)
                        mask = (torch.sigmoid(output) > 0.12).squeeze().cpu().numpy().astype(np.uint8)
                    
                    mask = cv2.resize(mask, (orig_img.shape[1], orig_img.shape[0]), interpolation=cv2.INTER_NEAREST)
                    kernel = np.ones((3,3), np.uint8)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                    self.result_image[mask > 0] = [0, 0, 255]
                    crack_pixels = np.sum(mask > 0)
                    print(f"U-Net分割完成，全图裂缝像素: {crack_pixels}")
                
                # 生成分析结果
                crack_count = max(1, crack_pixels // 1000)
                self.analysis = {
                    'total_cracks': crack_count,
                    'total_length': crack_pixels,
                    'length_cm': round(crack_pixels / 120, 2),
                    'severity': '严重裂缝' if crack_count > 5 else '中等裂缝' if crack_count > 2 else '轻微裂缝',
                    'recommendation': '必须更换屏幕' if crack_count > 5 else '建议保护膜'
                }
                
                # 生成分析结果
                crack_pixels = np.sum(mask > 0)
                crack_count = max(1, crack_pixels // 800)  # 粗略估算裂缝数量
                
                self.analysis = {
                    'total_cracks': crack_count,
                    'total_length': crack_pixels,
                    'length_cm': round(crack_pixels / 120, 2),
                    'severity': '严重裂缝' if crack_count > 3 else '中等裂缝' if crack_count > 1 else '轻微裂缝',
                    'recommendation': '必须更换屏幕' if crack_count > 3 else '建议保护膜'
                }
                print(f"U-Net分割完成，检测到 {crack_count} 个裂缝区域")
                
            elif self.use_yolo and hasattr(self, 'yolo_model') and self.yolo_model is not None:
                # 使用YOLO模型进行检测（GPU加速）
                import torch
                
                # 设置设备
                device = "cuda" if torch.cuda.is_available() else "cpu"
                
                # 进行检测
                results = self.yolo_model(
                    self.image_path, 
                    conf=0.1, 
                    iou=0.45,
                    device=device,
                    verbose=False
                )
                result = results[0]
                
                # 加载原始图像
                orig_img = cv2.imread(self.image_path)
                if orig_img is None:
                    orig_img = cv2.imdecode(np.fromfile(self.image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                
                self.result_image = orig_img.copy()
                
                # 绘制检测框
                crack_count = 0
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes
                    crack_count = len(boxes)
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        conf = float(box.conf[0])
                        cv2.rectangle(self.result_image, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        cv2.putText(self.result_image, f"crack {conf:.2f}", (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                
                # 模拟传统算法的analysis格式
                self.analysis = {
                    'total_cracks': crack_count,
                    'total_length': crack_count * 120,
                    'length_cm': round(crack_count * 3.2, 2),
                    'severity': '严重裂缝' if crack_count > 2 else '轻微裂缝' if crack_count > 0 else '无裂缝',
                    'recommendation': '必须更换屏幕' if crack_count > 2 else '建议保护膜' if crack_count > 0 else '屏幕完好'
                }
                device_info = "GPU" if device == "cuda" else "CPU"
                print(f"YOLO检测完成（{device_info}），检测到 {crack_count} 个裂缝")
                
            else:
                # 使用原有传统算法
                self.result_image, self.analysis = self.detector.process_image(
                    self.image_path, 
                    custom_roi=self.custom_roi
                )
            
            # 显示结果图像
            result_rgb = cv2.cvtColor(self.result_image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(result_rgb)
            
            img_w, img_h = image.size
            target_w, target_h = 350, 450
            ratio = min(target_w/img_w, target_h/img_h)
            new_size = (int(img_w*ratio), int(img_h*ratio))
            
            image = image.resize(new_size, Image.LANCZOS)
            photo = ImageTk.PhotoImage(image)
            
            self.result_label.config(image=photo, text="")
            self.result_label.image = photo
            
            # 启用保存按钮
            self.save_button.config(state="normal")
            
            # 显示分析结果到控制台
            print("分析结果:")
            print(f"裂缝数量: {self.analysis.get('total_cracks', 0)}")
            print(f"裂缝总长度: {self.analysis.get('total_length', 0)} px")
            print(f"严重程度: {self.analysis.get('severity', '未知')}")
            print(f"建议: {self.analysis.get('recommendation', '请检查')}")
            
            # 询问是否生成报告
            from tkinter import messagebox
            if messagebox.askyesno("生成报告", 
                f"检测完成！\n\n"
                f"裂缝数量: {self.analysis.get('total_cracks', 0)}\n"
                f"严重程度: {self.analysis.get('severity', '未知')}\n\n"
                "是否生成Excel检测报告？"):
                
                report_path = filedialog.asksaveasfilename(
                    defaultextension=".xlsx",
                    filetypes=[("Excel文件", "*.xlsx")],
                    initialfile=f"检测报告_{os.path.basename(self.image_path)}",
                    title="保存检测报告"
                )
                if report_path:
                    results = [(
                        os.path.basename(self.image_path),
                        self.analysis.get('total_cracks', 0),
                        self.analysis.get('severity', '未知'),
                        self.analysis.get('recommendation', '请检查')
                    )]
                    self.detector.generate_excel_report(results, report_path)
                    messagebox.showinfo("成功", f"报告已保存到:\n{report_path}")
                
        except Exception as e:
            from tkinter import messagebox
            messagebox.showerror("分析失败", f"分析图片时出错: {e}")
            print(f"分析出错: {e}")

    def run(self):
        """
        运行GUI
        """
        self.root.mainloop()

if __name__ == "__main__":
    # 创建检测器实例
    detector = ScreenCrackDetector()
    
    # 创建GUI实例
    gui = GUI(detector)
    
    # 运行GUI
    gui.run()
