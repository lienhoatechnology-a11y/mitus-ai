"""Xuất ONNX từ weights/*.pt phải ra đúng kết quả như model đang phát hành."""
import numpy as np
import pytest
from conftest import ROOT

torch = pytest.importorskip("torch")
import onnxruntime as ort  # noqa: E402

import export  # noqa: E402


def test_same_as_published(tmp_path):
    m = export.MitusRec()
    m.load_state_dict(torch.load(ROOT / "weights" / "rec.pt", map_location="cpu"))
    export.export("rec", export.RecExport(m).eval(), torch.rand(2, 1, 32, 320), str(tmp_path / "rec.onnx"))
    x = np.random.default_rng(0).random((3, 1, 32, 192), np.float32)
    a, b = (ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"x": x}) for p in (tmp_path / "rec.onnx", ROOT / "weights" / "rec.onnx"))
    assert (a[0] == b[0]).mean() > .99 and np.abs(a[1] - b[1]).max() < .02


def test_main_without_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.chdir(tmp_path)
    export.main(["--out", str(tmp_path / "ra")])
    assert sorted(p.name for p in (tmp_path / "ra").iterdir()) == ["det.fp16.onnx", "det.onnx", "rec.fp16.onnx", "rec.onnx"]
    s = ort.InferenceSession(str(tmp_path / "ra" / "rec.fp16.onnx"), providers=["CPUExecutionProvider"])
    assert s.get_inputs()[0].type == "tensor(float16)"
