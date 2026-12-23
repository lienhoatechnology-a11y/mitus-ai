"""Bảng ký tự của Mitus AI: tiếng Việt đầy đủ dấu, ASCII và ký hiệu hay gặp. Chỉ số 0 là blank của CTC."""
import string

_VI = ("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")
_SYM = "₫€£°–—“”‘’…•×±²³©®"
CHARS = " " + string.digits + string.ascii_letters + string.punctuation + _VI + _VI.upper() + _SYM
CHAR2ID = {c: i + 1 for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1


def encode(text):
    return [CHAR2ID[c] for c in text]


def decode(ids, probs=None):
    """Giải mã CTC tham lam. Trả về (chữ, độ tin cậy trung bình)."""
    out, conf, prev = [], [], 0
    for k, i in enumerate(ids):
        i = int(i)
        if i and i != prev:
            out.append(CHARS[i - 1])
            if probs is not None:
                conf.append(float(probs[k]))
        prev = i
    return "".join(out).strip(), (sum(conf) / len(conf) if conf else 0.0)
