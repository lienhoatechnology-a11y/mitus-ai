import cv2
import numpy as np
import pytest
from conftest import SAMPLES
from PIL import Image

from mitus.image import to_gray

BILL = SAMPLES / "01_hoa_don.png"


def close(a, b, tol=2):
    """Hai ảnh xám giống nhau, cho lệch do làm tròn."""
    return a.dtype == np.uint8 and a.shape == b.shape and np.abs(a.astype(int) - b.astype(int)).mean() < tol


def test_unicode_path(tmp_path, bill):
    p = tmp_path / "hoá đơn số 1.png"
    p.write_bytes(BILL.read_bytes())
    assert close(to_gray(p), bill)
    assert close(to_gray(str(p)), bill)


def test_empty_file(tmp_path):
    p = tmp_path / "rong.png"
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="rỗng"):
        to_gray(p)


def test_not_an_image(tmp_path):
    p = tmp_path / "sai.png"
    p.write_bytes(b"khong phai anh")
    with pytest.raises(ValueError, match="sai.png"):
        to_gray(p)
