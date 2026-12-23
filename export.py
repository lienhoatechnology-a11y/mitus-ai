"""Xuất weights/*.pt sang ONNX fp32 và fp16.  python export.py [--out DIR]"""
import argparse
import os

import torch

from mitus.model import DetExport, MitusDet, MitusRec, RecExport

try:
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils   # PyTorch 2.9 trở lên
except ImportError:
    from torch.onnx._internal import onnx_proto_utils

# Bộ xuất cũ chỉ cần gói `onnx` cho toán tử onnxscript tự chế, ở đây không có cái nào.
onnx_proto_utils._add_onnxscript_fn = lambda model, _: model


def export(kind, m, x, path):
    out = ["ids", "probs"] if kind == "rec" else ["map"]
    ax = {"x": {0: "n", 3: "w"}} if kind == "rec" else {"x": {0: "n", 2: "h", 3: "w"}}  # rec luôn cao 32
    ax |= {o: {0: "n", 1: "t"} if kind == "rec" else {0: "n", 2: "h4", 3: "w4"} for o in out}
    torch.onnx.export(m, x, path, input_names=["x"], output_names=out, dynamic_axes=ax, opset_version=17, dynamo=False)
    print(path, f"{os.path.getsize(path) / 1e6:.1f} MB")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="weights")
    out = a.parse_args().out
    os.makedirs(out, exist_ok=True)
    for kind, net, wrap, shape in (("rec", MitusRec, RecExport, (2, 1, 32, 320)), ("det", MitusDet, DetExport, (1, 1, 320, 320))):
        m = net()
        m.load_state_dict(torch.load(f"weights/{kind}.pt", map_location="cpu"))
        m, x = wrap(m).eval(), torch.rand(shape)
        export(kind, m, x, f"{out}/{kind}.onnx")
        export(kind, m.half().cuda(), x.half().cuda(), f"{out}/{kind}.fp16.onnx")
