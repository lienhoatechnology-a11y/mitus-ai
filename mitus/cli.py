"""Dòng lệnh: python -m mitus anh.png [thêm ảnh] [--json]. Xem --help."""
import argparse
import json
import sys


def parser():
    ap = argparse.ArgumentParser(prog="mitus", description="Đọc chữ tiếng Việt và tiếng Anh trong ảnh.")
    ap.add_argument("images", nargs="+", help="ảnh cần đọc")
    ap.add_argument("--json", action="store_true", help="in một đối tượng JSON {tên ảnh: các dòng}")
    ap.add_argument("--device", choices=["auto", "cuda", "dml", "cpu"], help="mặc định: tự chọn CUDA > DirectML > CPU")
    ap.add_argument("--det-size", type=int, default=960, help="cỡ ô dò, giảm để nhanh hơn khi chữ to (mặc định 960)")
    return ap


def main(argv=None):
    for s in (sys.stdout, sys.stderr):                       # cmd cũ của Windows không in được tiếng Việt
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    a = parser().parse_args(argv)
    from .ocr import MitusOCR                                # sau parse_args để --help không phải chờ nạp onnxruntime
    ocr = MitusOCR(device=a.device, det_size=a.det_size)
    res, bad = {}, 0
    for p in a.images:
        try:
            r = ocr.read(p)
        except (OSError, ValueError) as e:
            bad += 1
            print(f"mitus: {p}: {e}", file=sys.stderr)
            continue
        if a.json:
            res[p] = r
            continue
        if len(a.images) > 1:
            print(f"== {p}")
        print("\n".join(l["text"] for l in r), flush=True)
    if a.json:
        print(json.dumps(res, ensure_ascii=False))
    return 1 if bad else 0
