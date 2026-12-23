"""Mitus AI: OCR tiếng Việt/Anh nhẹ, chạy bằng ONNX Runtime."""
__version__ = "0.2.0"
__all__ = ["MitusOCR"]


def __getattr__(name):
    if name in __all__:                      # nạp trễ: train/synth không cần onnxruntime
        from . import ocr
        return getattr(ocr, name)
    raise AttributeError(f"module 'mitus' không có {name!r}")
