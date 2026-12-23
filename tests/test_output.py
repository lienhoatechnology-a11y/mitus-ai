"""Các định dạng xuất, kiểm bằng kết quả giả để không cần model."""
from mitus.output import as_text

BOX = [[10., 20.], [110., 20.], [110., 40.], [10., 40.]]
RES = [{"text": "Bánh <mì> & sữa", "conf": .98, "row": 0, "box": BOX}, {"text": "12.000", "conf": .9, "row": 0, "box": BOX}]


def test_text():
    assert as_text("a.png", RES, (100, 200), False) == "Bánh <mì> & sữa\n12.000\n"
    assert as_text("a.png", RES, (100, 200), True).startswith("== a.png\n")
