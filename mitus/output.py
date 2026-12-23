"""Chuyển kết quả của MitusOCR.read() sang các định dạng khác."""
import json
import math


def as_text(name, res, size, many):
    head = f"== {name}\n" if many else ""
    return head + "\n".join(r["text"] for r in res) + "\n"


def as_jsonl(name, res, size, many):
    return json.dumps({"image": name, "width": size[1], "height": size[0], "lines": res}, ensure_ascii=False) + "\n"


def rect(box):
    """Khung đứng (x, y, rộng, cao) bao quanh 4 góc."""
    xs, ys = zip(*box)
    x, y = math.floor(min(xs)), math.floor(min(ys))
    return x, y, math.ceil(max(xs)) - x, math.ceil(max(ys)) - y


TSV_HEAD = "image\trow\tconf\tx\ty\twidth\theight\ttext\n"


def as_tsv(name, res, size, many):
    return "".join("\t".join(map(str, (name, r["row"], r["conf"], *rect(r["box"]), r["text"]))) + "\n" for r in res)


STREAM = {"text": as_text, "jsonl": as_jsonl, "tsv": as_tsv}                # ghi được ngay sau mỗi ảnh
