"""Chất lượng và các tuỳ chọn của MitusOCR.read()."""
import cv2
import numpy as np
import pytest
from conftest import SAMPLES

import bench


def texts(res):
    return [r["text"] for r in res]


def accuracy(res, name):
    gold = [g for g in map(bench.norm, (SAMPLES / f"{name}.txt").read_text("utf-8").splitlines()) if g]
    return 1 - bench.score(texts(res), gold)[0] / sum(map(len, gold))


def shrink(g, k):
    return cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def test_small_text(ocr, bill):
    from mitus.ocr import to_gray
    para = to_gray(SAMPLES / "02_doan_van.png")
    assert accuracy(ocr.read(shrink(bill, .67)), "01_hoa_don") > .975
    assert accuracy(ocr.read(shrink(para, .5)), "02_doan_van") > .95


def test_crop_far_down_a_long_image(ocr, bill):
    from mitus.ocr import crop
    long = np.full((40000, 640), 255, np.uint8)
    long[39000:39650] = bill
    for (c, size, a), want in zip(ocr.detect(bill), texts(ocr.read(bill))):
        line = crop(long, (c + [0, 39000], size, a))[1]
        assert ocr.recognize([line])[0][0] == want
