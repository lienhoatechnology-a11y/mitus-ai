# Mitus AI

Model OCR đọc chữ in tiếng Việt và tiếng Anh, thiết kế để chạy nhanh trên GPU đời thấp.

- **MitusDet** (~0,5 triệu tham số) dò các dòng chữ, **MitusRec** (~1,9 triệu tham số) đọc từng dòng.
- Chỉ dùng Conv/BatchNorm/ReLU, chạy fp16 trên GPU, đọc 8 dòng một lượt.
- Chạy qua ONNX Runtime: DirectML (GPU NVIDIA, AMD, Intel có DirectX 12), CUDA, hoặc CPU.
- Train từ đầu bằng ảnh chữ tự sinh (`mitus/synth.py`), không dùng trọng số của bên khác.

## Dùng

```
pip install -r requirements.txt
python -m mitus anh.png
python -m mitus anh.png --json --device dml
```

```python
from mitus.ocr import MitusOCR
ocr = MitusOCR()                  # tự chọn CUDA > DirectML > CPU
for d in ocr.read("anh.png"):
    print(d["text"], d["conf"], d["box"])
```

Ảnh ít chữ hoặc chữ to: giảm `--det-size` (ví dụ 640) để nhanh hơn. Lần đọc đầu với một cỡ ảnh mới chậm hơn vì GPU phải biên dịch.

## Train và đo

```
python train.py det --steps 4000 --resume
python train.py rec --steps 16000 --resume
python export.py
python bench.py --runs 20
```

Train cần PyTorch bản CUDA. Nên chạy lần lượt từng mạng để không hết RAM; `--resume` train tiếp lượt đang dở.

## Kết quả

9 ảnh trong `samples/` (213 dòng, dàn trang bằng HTML, 2 ảnh làm nghiêng/mờ/nhiễu), đo bằng `bench.py`:

| | Ký tự đúng | Dòng đúng hoàn toàn | ms mỗi ảnh (trung vị) |
|---|---|---|---|
| RTX 2060, DirectML fp16 | 99,3% | 89,2% | 18 |
| CPU i5-12400F | 99,3% | 88,7% | 230 |

Cách cắt dòng và dữ liệu train đã được chỉnh sau khi xem lỗi trên chính bộ ảnh này, nên độ đúng trên ảnh lạ có thể thấp hơn.

## Giới hạn

- Chưa học chữ viết tay, chữ dọc, chữ nghiêng quá 45°.
- Chưa được kiểm trên ảnh chụp bằng điện thoại, và chưa đo trên GPU yếu hơn RTX 2060.

## Giấy phép

[MIT](LICENSE), áp dụng cho cả mã nguồn và trọng số trong `weights/`.
