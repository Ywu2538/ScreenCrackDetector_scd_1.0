#!/usr/bin/env python3
"""
将 labelme JSON 标注转换为 YOLO 格式
支持 fraction_2 文件夹中的 labelme 数据
"""

import json
import shutil
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np
from tqdm import tqdm

class LabelMeToYOLOConverter:
    def __init__(self, json_dir: str, output_dir: str = "yolo_dataset"):
        self.json_dir = Path(json_dir)
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.labels_dir = self.output_dir / "labels"
        
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        
        self.class_map = {"crack": 0}
    
    def convert_polygon_to_yolo(self, points: List[List[float]], img_width: int, img_height: int) -> Tuple[float, float, float, float]:
        """将多边形点转换为YOLO格式的边界框 (x_center, y_center, width, height)"""
        if not points or len(points) < 2:
            return 0, 0, 0, 0
            
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        x_center = (x_min + x_max) / 2 / img_width
        y_center = (y_min + y_max) / 2 / img_height
        width = (x_max - x_min) / img_width
        height = (y_max - y_min) / img_height
        
        return x_center, y_center, width, height
    
    def process_json(self, json_path: Path) -> bool:
        """处理单个JSON文件"""
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 尝试多种图片后缀
            base_name = json_path.stem
            possible_extensions = ['.jpg', '.png', '.jpeg', '.JPG', '.PNG']
            image_path = None
            
            for ext in possible_extensions:
                candidate = self.json_dir / (base_name + ext)
                if candidate.exists():
                    image_path = candidate
                    break
            
            if image_path is None:
                # 从JSON中读取imagePath
                json_image_path = data.get('imagePath', '')
                if json_image_path:
                    image_path = self.json_dir / Path(json_image_path).name
            
            if not image_path.exists():
                print(f"  警告: 找不到对应图片 {image_path}")
                return False
            
            # 复制图片到数据集
            dest_image = self.images_dir / image_path.name
            shutil.copy2(image_path, dest_image)
            
            # 转换标注
            img = cv2.imread(str(image_path))
            if img is None:
                print(f"  无法读取图片: {image_path}")
                return False
                
            h, w = img.shape[:2]
            yolo_lines = []
            
            for shape in data.get('shapes', []):
                label = shape.get('label', '').lower()
                if label not in self.class_map:
                    continue
                    
                points = shape.get('points', [])
                if len(points) >= 2:
                    x, y, bw, bh = self.convert_polygon_to_yolo(points, w, h)
                    if bw > 0 and bh > 0:
                        yolo_lines.append(f"{self.class_map[label]} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
            
            # 保存标签
            label_path = self.labels_dir / f"{image_path.stem}.txt"
            with open(label_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(yolo_lines))
            
            print(f"  ✓ 处理完成: {image_path.name} -> {len(yolo_lines)} 个标注")
            return True
            
        except Exception as e:
            print(f"  ✗ 处理失败 {json_path.name}: {e}")
            return False
    
    def convert_all(self):
        """转换所有JSON文件"""
        json_files = list(self.json_dir.glob("*.json"))
        print(f"找到 {len(json_files)} 个JSON标注文件")
        
        success = 0
        for json_file in tqdm(json_files, desc="转换进度"):
            if self.process_json(json_file):
                success += 1
        
        print(f"\n转换完成！成功处理 {success}/{len(json_files)} 个文件")
        print(f"数据集保存在: {self.output_dir}")
        
        # 创建data.yaml
        self.create_yaml()
    
    def create_yaml(self):
        """创建YOLO配置文件"""
        yaml_content = f"""path: {self.output_dir.absolute()}
train: images
val: images

names:
  0: crack
"""
        yaml_path = self.output_dir / "data.yaml"
        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)
        print(f"已创建配置文件: {yaml_path}")


if __name__ == "__main__":
    json_dir = r"C:\Users\46126\OneDrive - The University of Western Ontario\Desktop\Work\automatic_detection\fraction_3"
    
    print(f"使用路径: {json_dir}")
    converter = LabelMeToYOLOConverter(json_dir, "yolo_labelme_dataset")
    converter.convert_all()
