"""Xếp các dòng đã dò theo thứ tự đọc. Mỗi dòng là (tâm, (rộng, cao), góc độ)."""
import math

import numpy as np


def group_rows(boxes, page=None):
    """Gom các ô chữ cùng độ cao thành hàng, hàng từ trên xuống, trong hàng từ trái sang. page: góc nghiêng của trang."""
    if page is None:
        page = float(np.median([b[2] for b in boxes])) if boxes else 0.
    t = math.radians(page)
    y = lambda b: b[0][1] * math.cos(t) - b[0][0] * math.sin(t)
    rows = []
    for b in sorted(boxes, key=y):
        if rows and y(b) - y(rows[-1][-1]) < .4 * min(b[1][1], rows[-1][-1][1][1]):
            rows[-1].append(b)
        else:
            rows.append([b])
    return [sorted(r, key=lambda b: b[0][0]) for r in rows]
