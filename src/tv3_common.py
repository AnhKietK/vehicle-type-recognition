"""Phần dùng chung của TV3. Model Keras nhận ảnh RGB 224x224 giá trị 0-255."""
import csv
import numpy as np
from .preprocessing import PROJECT_ROOT, load_rgb, resize_rgb, gaussian_blur, apply_clahe

CLASSES = ["motorcycle", "car", "truck", "bus"]

def prep(image, name):
    """Tiền xử lý giống hệt nhau khi train, đánh giá và demo (chọn theo tên model)."""
    x = resize_rgb(image)
    if name.endswith("blur"):
        x = gaussian_blur(x)
    elif name.endswith("clahe"):
        x = apply_clahe(x)
    return x

def samples(split):
    with (PROJECT_ROOT / "data/splits.csv").open(encoding="utf-8-sig", newline="") as f:
        return [(r["image_path"], CLASSES.index(r["label"])) for r in csv.DictReader(f) if r["split"] == split]
