"""python -m mitus anh.png [thêm ảnh] [--json] [--device auto|cuda|dml|cpu] [--det-size N]"""
import argparse
import json
import sys

from .ocr import MitusOCR

a = argparse.ArgumentParser(prog="mitus")
a.add_argument("images", nargs="+")
a.add_argument("--json", action="store_true")
a.add_argument("--device", default="auto", choices=["auto", "cuda", "dml", "cpu"])
a.add_argument("--det-size", type=int, default=960)
a = a.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
ocr = MitusOCR(device=a.device, det_size=a.det_size)
res = {p: ocr.read(p) for p in a.images}
if a.json:
    print(json.dumps(res, ensure_ascii=False))
else:
    for p, r in res.items():
        if len(res) > 1:
            print(f"== {p}")
        print("\n".join(l["text"] for l in r))
