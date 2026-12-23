"""Chuyển kết quả của MitusOCR.read() sang các định dạng khác."""
import json


def as_text(name, res, size, many):
    head = f"== {name}\n" if many else ""
    return head + "\n".join(r["text"] for r in res) + "\n"


def as_jsonl(name, res, size, many):
    return json.dumps({"image": name, "width": size[1], "height": size[0], "lines": res}, ensure_ascii=False) + "\n"


STREAM = {"text": as_text, "jsonl": as_jsonl}                # ghi được ngay sau mỗi ảnh
