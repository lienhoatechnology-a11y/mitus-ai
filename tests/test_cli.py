import json
import shutil

import pytest
from conftest import SAMPLES

import mitus.ocr
from mitus.cli import main

CARD = str(SAMPLES / "05_danh_thiep.png")


@pytest.fixture(autouse=True)
def shared_model(monkeypatch, ocr):
    """Dùng chung một model cho nhanh; made giữ các tham số mà dòng lệnh truyền vào."""
    made = []
    monkeypatch.setattr(mitus.ocr, "MitusOCR", lambda **kw: made.append(kw) or ocr)
    return made


def run(capsys, *args):
    code = main([str(a) for a in args])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_text(capsys):
    code, out, err = run(capsys, CARD)
    assert code == 0 and not err and out.splitlines()[1] == "Trần Thị Ví Dụ"


def test_json(capsys):
    code, out, _ = run(capsys, CARD, "--json")
    assert code == 0 and len(json.loads(out)[CARD]) == 7
