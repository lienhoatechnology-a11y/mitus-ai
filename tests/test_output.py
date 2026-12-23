"""Các định dạng xuất, kiểm bằng kết quả giả để không cần model."""
from mitus.output import as_text, as_tsv, rect

BOX = [[10., 20.], [110., 20.], [110., 40.], [10., 40.]]
RES = [{"text": "Bánh <mì> & sữa", "conf": .98, "row": 0, "box": BOX}, {"text": "12.000", "conf": .9, "row": 0, "box": BOX}]


def test_text():
    assert as_text("a.png", RES, (100, 200), False) == "Bánh <mì> & sữa\n12.000\n"
    assert as_text("a.png", RES, (100, 200), True).startswith("== a.png\n")


def test_tsv():
    assert rect([[1.2, 2.5], [9.1, 2], [9, 8], [1, 8.4]]) == (1, 2, 9, 7)
    assert as_tsv("a.png", RES, (100, 200), True).splitlines()[1] == "a.png\t0\t0.9\t10\t20\t100\t20\t12.000"
