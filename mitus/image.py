"""Đưa mọi kiểu đầu vào về ảnh xám uint8 [cao, rộng]."""
import os

import cv2
import numpy as np


def to_gray(img):
    if isinstance(img, (str, os.PathLike)):
        path, img = img, cv2.imdecode(np.fromfile(img, np.uint8), cv2.IMREAD_GRAYSCALE)  # imread hỏng với đường dẫn có dấu
        if img is None:
            raise ValueError(f"Không đọc được ảnh: {path}")
        return img
    if hasattr(img, "convert"):
        return np.asarray(img.convert("L"))
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
