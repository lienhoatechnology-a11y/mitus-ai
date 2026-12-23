import pytest

import bench
from mitus.metrics import distance


@pytest.mark.parametrize("a,b,d", [("", "", 0), ("", "abc", 3), ("kitten", "sitting", 3), ("Hoá đơn", "Hóa đơn", 2), ("ab", "ba", 2)])
def test_distance(a, b, d):
    assert distance(a, b) == distance(b, a) == d


def test_score():
    assert bench.score(["b", "a"], ["a", "b"]) == (0, 2)                 # không xét thứ tự
    assert bench.score(["abx"], ["abc", "de"]) == (3, 0)                 # sai 1, thiếu 2
    assert bench.score(["abc", "thừa"], ["abc"]) == (4, 1)
