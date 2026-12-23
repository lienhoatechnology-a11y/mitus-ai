"""Đưa mọi kiểu đầu vào về ảnh xám uint8 [cao, rộng]."""
import os

import cv2
import numpy as np


def _decode(buf, name):
    if not buf.size:
        raise ValueError(f"Tệp ảnh rỗng (0 byte): {name}")
    try:
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    except cv2.error as e:                   # quá số điểm ảnh OpenCV cho phép, dữ liệu hỏng...
        raise ValueError(f"Không đọc được ảnh: {name} ({e.err or e})") from None
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {name}")
    return img


def to_gray(img):
    if isinstance(img, (str, os.PathLike)):
        return _decode(np.fromfile(img, np.uint8), os.fspath(img))   # imread hỏng với đường dẫn có dấu
    if isinstance(img, (bytes, bytearray, memoryview)):
        return _decode(np.frombuffer(img, np.uint8), f"{len(img)} byte")
    if hasattr(img, "convert"):
        return np.asarray(img.convert("L"))
    if hasattr(img, "read"):
        return to_gray(img.read())
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Ảnh phải là đường dẫn, bytes, tệp đang mở, mảng numpy hoặc ảnh PIL, đang nhận {type(img).__name__}")
    if img.ndim not in (2, 3) or not img.size:
        raise ValueError(f"Mảng ảnh phải là [cao, rộng] hoặc [cao, rộng, kênh] và không rỗng, đang nhận {img.shape}")
    if img.ndim == 2:
        return img
    if img.shape[2] == 1:
        return img[..., 0]
    if img.shape[2] not in (3, 4):
        raise ValueError(f"Số kênh phải là 1, 3 hoặc 4, đang nhận {img.shape}; mảng [kênh, cao, rộng] cần transpose(1, 2, 0)")
    return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
