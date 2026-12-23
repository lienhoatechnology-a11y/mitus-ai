import numpy as np

from mitus.layout import group_rows


def box(x, y, w=100, h=20, a=0.):
    """Ô chữ có góc trên trái (x, y)."""
    return np.array([x + w / 2, y + h / 2]), (w, h), a


def corner(b):
    return round(b[0][0] - b[1][0] / 2), round(b[0][1] - b[1][1] / 2)


def test_rows():
    rows = group_rows([box(300, 52), box(0, 0), box(0, 50), box(150, 1)])
    assert [[corner(b) for b in r] for r in rows] == [[(0, 0), (150, 1)], [(0, 50), (300, 52)]]
    assert group_rows([]) == []


def test_tilted_page():
    t = np.radians(5)
    turn = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    boxes = [(turn @ c, s, 5.) for c, s, _ in (box(x, y) for y in (0, 40, 80) for x in (0, 400))]
    assert [len(r) for r in group_rows(boxes)] == [2, 2, 2]
