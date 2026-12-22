"""Đánh giá mọi model .keras trong models/. Dùng --split val để chọn, rồi test một lần."""
import argparse, csv, time
import numpy as np
from tensorflow import keras
from .preprocessing import PROJECT_ROOT, load_rgb
from .tv3_common import CLASSES, prep, samples

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], default="val")
    split = p.parse_args().split
    items = samples(split)
    metrics, preds = [], []
    for path in sorted((PROJECT_ROOT / "models").glob("*.keras")):
        model, name = keras.models.load_model(path), path.stem
        model(np.zeros((1, 224, 224, 3), "float32"))  # khởi động để đo thời gian đúng
        matrix, seconds = np.zeros((4, 4), int), 0.0
        for image_path, label in items:
            image = load_rgb(PROJECT_ROOT / image_path)
            start = time.perf_counter()
            probs = model(prep(image, name)[None].astype("float32"), training=False).numpy()[0]
            seconds += time.perf_counter() - start
            pred = int(probs.argmax())
            matrix[label, pred] += 1
            preds.append([name, image_path, CLASSES[label], CLASSES[pred], f"{probs[pred]:.4f}"])
        tp = matrix.diagonal()
        precision = tp / np.maximum(matrix.sum(0), 1)
        recall = tp / np.maximum(matrix.sum(1), 1)
        f1 = 2 * tp / np.maximum(matrix.sum(0) + matrix.sum(1), 1)
        ms = 1000 * seconds / len(items)
        metrics.append([name, split, tp.sum() / len(items), precision.mean(), recall.mean(), f1.mean(), ms, 1000 / ms])
    out = PROJECT_ROOT / "results"
    out.mkdir(exist_ok=True)
    suffix = "" if split == "test" else "_val"
    for fname, header, rows in [
        ("metrics", "model,split,accuracy,macro_precision,macro_recall,macro_f1,ms_per_image,fps", metrics),
        ("predictions", "model,image_path,label,predicted,confidence", preds)]:
        with (out / f"{fname}{suffix}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header.split(","))
            w.writerows(rows)
    for row in metrics:
        print(row[0], f"acc={row[2]:.4f} f1={row[5]:.4f} {row[6]:.1f}ms")

if __name__ == "__main__":
    main()
