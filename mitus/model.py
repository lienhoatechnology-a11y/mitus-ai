"""Hai mạng tích chập nhỏ. Chỉ dùng Conv/BN/ReLU để GPU đời thấp chạy nhanh và ONNX chạy được ở mọi nơi."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .charset import NUM_CLASSES


def cbr(i, o, k=3, s=1, g=1):
    k = (k, k) if isinstance(k, int) else k
    return nn.Sequential(nn.Conv2d(i, o, k, s, (k[0] // 2, k[1] // 2), groups=g, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Block(nn.Module):
    """Depthwise + 2 lớp 1x1, có nối tắt."""

    def __init__(self, c, k=3, e=2):
        super().__init__()
        k = (k, k) if isinstance(k, int) else k
        self.f = nn.Sequential(
            nn.Conv2d(c, c, k, 1, (k[0] // 2, k[1] // 2), groups=c, bias=False), nn.BatchNorm2d(c),
            nn.Conv2d(c, c * e, 1, bias=False), nn.BatchNorm2d(c * e), nn.ReLU(inplace=True),
            nn.Conv2d(c * e, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return x + self.f(x)


class MitusRec(nn.Module):
    """Đọc một dòng chữ: ảnh xám [N,1,32,W] (0..1) -> logits [N, W/4, số lớp]."""

    def __init__(self, drop=0.1):
        super().__init__()
        self.body = nn.Sequential(
            cbr(1, 32, 3, 2), cbr(32, 48),                               # 16 x W/2
            cbr(48, 96, 3, 2), Block(96), Block(96),                     # 8 x W/4
            cbr(96, 160, 3, (2, 1)), Block(160, 5), Block(160, 5), Block(160, 5),   # 4
            cbr(160, 224, 3, (2, 1)), Block(224, (3, 7)), Block(224, (3, 7)),       # 2
            nn.Conv2d(224, 224, (2, 1), bias=False), nn.BatchNorm2d(224), nn.ReLU(inplace=True),  # 1
            Block(224, (1, 11)), Block(224, (1, 11)))
        self.drop = nn.Dropout(drop)
        self.head = nn.Conv2d(224, NUM_CLASSES, 1)

    def forward(self, x):
        return self.head(self.drop(self.body((x - 0.5) * 2))).squeeze(2).transpose(1, 2)


class MitusDet(nn.Module):
    """Dò dòng chữ: ảnh xám [N,1,H,W] (bội của 32) -> bản đồ lõi dòng chữ [N,1,H/4,W/4] (logits)."""

    def __init__(self, w=48):
        super().__init__()
        self.s4 = nn.Sequential(cbr(1, 16, 3, 2), cbr(16, 32, 3, 2), Block(32), Block(32))
        self.s8 = nn.Sequential(cbr(32, 64, 3, 2), Block(64), Block(64))
        self.s16 = nn.Sequential(cbr(64, 96, 3, 2), Block(96, 5), Block(96, 5))
        self.s32 = nn.Sequential(cbr(96, 128, 3, 2), Block(128, 5), Block(128, 5))
        self.lat = nn.ModuleList(nn.Conv2d(c, w, 1) for c in (32, 64, 96, 128))
        self.mix = nn.ModuleList(Block(w, 3) for _ in range(3))
        self.head = nn.Sequential(cbr(w, 32), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        a = self.s4((x - 0.5) * 2)
        b = self.s8(a)
        c = self.s16(b)
        y = self.lat[3](self.s32(c))
        for lat, mix, f in zip((self.lat[2], self.lat[1], self.lat[0]), self.mix, (c, b, a)):
            y = mix(F.interpolate(y, scale_factor=2.0, mode="nearest") + lat(f))
        return self.head(y)


class RecExport(nn.Module):
    """Gộp softmax + argmax vào mạng để chỉ phải chép rất ít dữ liệu từ GPU về."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        p, i = self.m(x).softmax(-1).max(-1)
        return i.to(torch.int32), p


class DetExport(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x).sigmoid()
