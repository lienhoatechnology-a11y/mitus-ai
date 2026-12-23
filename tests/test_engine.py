"""Phần chọn thiết bị và quản lý phiên của MitusOCR. GPU được giả lập để chạy được trên mọi máy."""
import onnxruntime as ort
import pytest
from conftest import SAMPLES

import mitus.ocr as mod
from mitus.ocr import MitusOCR

REAL = ort.InferenceSession


def spy(monkeypatch, make=None):
    """Ghi lại mọi phiên được mở: [(tên tệp, SessionOptions, providers)]."""
    log = []

    def session(path, opts, providers, **kw):
        assert kw == {"enable_fallback": 0}
        log.append((str(path), opts, providers))
        return make(path, opts, providers) if make else REAL(path, opts, ["CPUExecutionProvider"])
    monkeypatch.setattr(mod.ort, "InferenceSession", session)
    return log


def test_cpu_does_not_spin(monkeypatch):
    log = spy(monkeypatch)
    MitusOCR(device="cpu")
    assert all(o.get_session_config_entry("session.intra_op.allow_spinning") == "0" for _, o, _ in log)


def test_threads(monkeypatch):
    log = spy(monkeypatch)
    MitusOCR(device="cpu", threads=2)
    assert log[0][1].intra_op_num_threads == 2


def test_unknown_device():
    with pytest.raises(ValueError, match="auto, cuda, dml, cpu"):
        MitusOCR(device="gpu")


def test_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match="det.onnx"):
        MitusOCR(weights=tmp_path, device="cpu")


@pytest.mark.parametrize("n", [0, -5, 10, 100000])
def test_det_size(n):
    with pytest.raises(ValueError, match="det_size"):
        MitusOCR(device="cpu", det_size=n)


def fake_gpu(monkeypatch, fail):
    """Máy có DirectML nhưng fail(path) quyết định phiên GPU nào hỏng. Phiên GPU còn lại chạy thật trên CPU."""
    class Session:
        def __init__(self, path, opts, dml):
            if dml and fail(str(path)):
                raise RuntimeError("DML hỏng giả lập")
            self.s, self.dml = REAL(path, opts, ["CPUExecutionProvider"]), dml
            self.run = self.s.run

        def get_providers(self):
            return ["DmlExecutionProvider"] if self.dml else self.s.get_providers()
    monkeypatch.setattr(mod.ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    return spy(monkeypatch, lambda p, o, ep: Session(p, o, "Dml" in str(ep)))


def test_auto_falls_back_to_cpu(monkeypatch):
    fake_gpu(monkeypatch, lambda path: True)
    m = MitusOCR()
    assert m.device == "CPUExecutionProvider" and not m.gpu
    assert len(m.read(SAMPLES / "05_danh_thiep.png")) == 7
    assert "giả lập" in m.why["dml"]
    with pytest.raises(RuntimeError, match="dml: RuntimeError: DML hỏng giả lập"):
        MitusOCR(device="dml")


def test_nan_gpu_is_skipped(monkeypatch):
    import numpy as np
    fake_gpu(monkeypatch, lambda path: False)
    make = mod.ort.InferenceSession

    def session(path, opts, ep, **kw):
        s = make(path, opts, ep, **kw)
        if s.dml:
            s.run = lambda *a: [np.zeros((8, 80), np.int32), np.full((8, 80), np.nan, np.float16)]
        return s
    monkeypatch.setattr(mod.ort, "InferenceSession", session)
    m = MitusOCR()
    assert not m.gpu and "NaN" in m.why["dml"]


def test_gpu_without_fp16_uses_fp32(monkeypatch):
    log = fake_gpu(monkeypatch, lambda path: "fp16" in path)
    m = MitusOCR()
    assert m.gpu and not m.half
    assert len(m.read(SAMPLES / "05_danh_thiep.png")) == 7
    assert not any("fp16" in p for p, *_ in log[1:])
