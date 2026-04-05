"""
将 crack_picture/#1 中的红色框转换为 YOLO 格式标签
红色框 -> class 0 (crack)
"""
import argparse
import cv2
import numpy as np
import sys
from pathlib import Path
from typing import List, Tuple

# Fix Windows console encoding for Chinese output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except:
        pass


def extract_red_boxes(image_path: Path) -> List[Tuple[float, float, float, float]]:
        """从图像中提取红色矩形框，返回 YOLO 格式的归一化坐标 (x_center, y_center, w, h)"""
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"无法读取图像: {image_path}")
            return []
    
        h, w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
        # 更宽松的红色范围 (降低饱和度和亮度阈值)
        lower1 = np.array([0, 40, 40])      # 降低饱和度和亮度
        upper1 = np.array([15, 255, 255])
        lower2 = np.array([165, 40, 40])    # 降低饱和度和亮度
        upper2 = np.array([180, 255, 255])
    
        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask = cv2.bitwise_or(mask1, mask2)
    
        # 更强的形态学处理
        kernel = np.ones((7,7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        boxes = []
        min_area = w * h * 0.0005  # 降低最小面积要求
    
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            # 转换为YOLO格式 (中心点 + 宽高，归一化到0-1)
            x_center = (x + bw/2) / w
            y_center = (y + bh/2) / h
            width = bw / w
            height = bh / h
            boxes.append((x_center, y_center, width, height))
            print(f"  检测到框: 位置({x},{y}) 面积={area:.0f} 置信框大小=({bw},{bh})")
        
        return boxes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=r"C:\Users\46126\OneDrive - The University of Western Ontario\Desktop\Work\automatic_detection\crack_picture", help="crack_picture路径")
    parser.add_argument("--out", default="ml/yolo/raw", help="输出raw目录")
    args = parser.parse_args()

    src_dir = Path(args.src)
    out_dir = Path(args.out)
    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    pos_dir = src_dir / "#1"
    neg_dir = src_dir / "#0"

    if not pos_dir.exists() or not neg_dir.exists():
        print("错误：未找到 #0 或 #1 文件夹")
        return 1

    # 处理正样本 (#1)
    print("正在处理有裂缝图片 (#1)...")
    pos_count = 0
    for img_file in pos_dir.iterdir():
        if img_file.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        boxes = extract_red_boxes(img_file)
        dest_img = images_dir / img_file.name
        dest_label = labels_dir / (img_file.stem + ".txt")
        
        # 复制图片
        import shutil
        shutil.copy2(img_file, dest_img)
        
        # 写入YOLO标签
        with open(dest_label, "w") as f:
            if boxes:
                for box in boxes:
                    f.write(f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n")
                pos_count += 1
            else:
                f.write("")  # 空文件表示无目标
                print(f"警告: 未检测到红色框 - {img_file.name}")

    # 处理负样本 (#0) - 只需要空标签文件
    print("正在处理无裂缝图片 (#0)...")
    neg_count = 0
    for img_file in neg_dir.iterdir():
        if img_file.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        dest_img = images_dir / img_file.name
        dest_label = labels_dir / (img_file.stem + ".txt")
        import shutil
        shutil.copy2(img_file, dest_img)
        dest_label.write_text("", encoding="utf-8")
        neg_count += 1

    print(f"\n转换完成！")
    print(f"正样本 (有裂缝): {pos_count} 张")
    print(f"负样本 (无裂缝): {neg_count} 张")
    print(f"输出目录: {out_dir}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
