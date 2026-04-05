"""Create minimal crack_picture/#0 and #1 for pipeline smoke test."""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
CRACK = os.path.normpath(os.path.join(ROOT, "crack_picture"))


def main() -> int:
    d0 = os.path.join(CRACK, "#0")
    d1 = os.path.join(CRACK, "#1")
    os.makedirs(d0, exist_ok=True)
    os.makedirs(d1, exist_ok=True)
    rng = np.random.default_rng(42)
    for i in range(8):
        img = np.zeros((480, 640, 3), np.uint8)
        img[:] = rng.integers(20, 60, (480, 640, 3), dtype=np.uint8)
        cv2.imwrite(os.path.join(d0, f"nocrack_{i}.jpg"), img)
    for i in range(8):
        img = np.zeros((480, 640, 3), np.uint8)
        img[:] = rng.integers(20, 60, (480, 640, 3), dtype=np.uint8)
        cv2.line(img, (100 + i * 20, 200), (400 + i * 10, 280), (255, 255, 255), 2)
        cv2.rectangle(img, (80, 150), (520, 350), (0, 0, 255), 3)
        cv2.imwrite(os.path.join(d1, f"crack_{i}.jpg"), img)
    print("demo crack_picture written to", CRACK)
    return 0


if __name__ == "__main__":
    sys.exit(main())
