"""Compare a trained model on clean and perturbed copies of the test images."""

import argparse
import csv
import importlib
import io
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .prepare_dataset import LABELS, atomic_write
from .preprocessing import PROJECT_ROOT, load_rgb


MANIFEST = PROJECT_ROOT / "data/splits.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "results/robustness/metrics.csv"
CLASS_INDEX = {label: index for index, label in enumerate(LABELS.values())}


def read_test_samples() -> list[tuple[str, str]]:
    samples = []
    seen_paths = set()
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            image_path = row["image_path"]
            label = row["label"]
            split = row["split"]
            if not image_path or label not in CLASS_INDEX or split not in {"train", "val", "test"}:
                raise ValueError(f"Invalid row in splits.csv: {row}")
            resolved = (PROJECT_ROOT / image_path).resolve()
            if not resolved.is_relative_to(PROJECT_ROOT) or resolved in seen_paths:
                raise ValueError(f"Image path is outside the project or appears twice: {image_path}")
            seen_paths.add(resolved)
            if split == "test":
                samples.append((image_path, label))

    if {label for _, label in samples} != CLASS_INDEX.keys():
        raise ValueError("The test split must contain all four vehicle classes")
    return sorted(samples)


def variants(image: np.ndarray, rng: np.random.Generator):
    """Yield each perturbation independently at the source image size."""
    height, width = image.shape[:2]

    yield "clean", "original RGB", image.copy()
    for offset in (-35, 35):
        shifted = np.clip(image.astype(np.int16) + offset, 0, 255).astype(np.uint8)
        yield f"brightness_{offset:+d}", f"offset={offset:+d}", shifted

    noise = rng.normal(0.0, 15.0, size=image.shape)
    noisy = np.clip(np.rint(image + noise), 0, 255).astype(np.uint8)
    yield "gaussian_noise", "mean=0, std=15", noisy

    blurred = cv2.GaussianBlur(image, (7, 7), sigmaX=1.8, sigmaY=1.8)
    yield "gaussian_blur", "kernel=7x7, sigma=1.8", blurred

    center = ((width - 1) / 2, (height - 1) / 2)
    for angle in (-10, 10):
        transform = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image, transform, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        yield f"rotation_{angle:+d}", f"degrees={angle:+d}", rotated

    reduced = cv2.resize(image, (max(1, width // 2), max(1, height // 2)), interpolation=cv2.INTER_AREA)
    restored = cv2.resize(reduced, (width, height), interpolation=cv2.INTER_LINEAR)
    yield "low_resolution", "half width and height, upsample to original size", restored


def scores(matrix: np.ndarray) -> tuple[float, float]:
    correct = matrix.diagonal()
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1_by_class = np.divide(2 * correct, denominator, out=np.zeros(len(CLASS_INDEX)), where=denominator != 0)
    return float(correct.sum() / matrix.sum()), float(f1_by_class.mean())


def evaluate(samples, predictor, seed):
    rng = np.random.default_rng(seed)
    size = len(CLASS_INDEX)
    matrices = defaultdict(lambda: np.zeros((size, size), dtype=np.int64))
    counts = Counter()
    parameters = {}
    for image_path, label in samples:
        image = load_rgb(PROJECT_ROOT / image_path)
        for condition, description, pixels in variants(image, rng):
            if pixels.shape != image.shape or pixels.dtype != np.uint8:
                raise ValueError(f"Invalid output for {condition} on {image_path}")
            parameters[condition] = description
            counts[condition] += 1
            if predictor is None:
                continue
            predicted = predictor(pixels)
            if not isinstance(predicted, str) or predicted not in CLASS_INDEX:
                raise ValueError(f"Unknown predicted label {predicted!r} for {condition} on {image_path}")
            matrices[condition][CLASS_INDEX[label], CLASS_INDEX[predicted]] += 1
    return counts, parameters, matrices


def write_report(output, parameters, matrices, seed, predictor_name):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([
        "condition", "parameters", "samples", "accuracy", "macro_f1",
        "accuracy_drop_pp", "macro_f1_drop_pp", "seed", "predictor",
    ])
    clean_accuracy, clean_f1 = scores(matrices["clean"])
    for condition, matrix in matrices.items():
        accuracy, macro_f1 = scores(matrix)
        writer.writerow([
            condition, parameters[condition], int(matrix.sum()),
            f"{accuracy:.6f}", f"{macro_f1:.6f}",
            f"{100 * (clean_accuracy - accuracy):.4f}", f"{100 * (clean_f1 - macro_f1):.4f}",
            seed, predictor_name,
        ])
    atomic_write(output, buffer.getvalue().encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="Validate test variants without running a model")
    mode.add_argument("--predictor", help="module:function taking source-size uint8 RGB and returning a class label")
    parser.add_argument("--seed", type=int, default=42, help="Seed for Gaussian noise (default: 42)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Metrics CSV path in predictor mode")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    predictor = None
    output = args.output.resolve()
    try:
        if args.predictor:
            if output.suffix.lower() != ".csv" or output == MANIFEST.resolve():
                parser.error("--output must be a CSV path different from data/splits.csv")
            module, separator, function = args.predictor.partition(":")
            if not separator or not module or not function:
                parser.error("--predictor must be in module:function form")
            predictor = getattr(importlib.import_module(module), function)
            if not callable(predictor):
                parser.error("--predictor must refer to a callable")

        samples = read_test_samples()
        counts, parameters, matrices = evaluate(samples, predictor, args.seed)
        for condition, count in counts.items():
            print(f"{condition}: {count} images ({parameters[condition]})")
        if predictor is not None:
            write_report(output, parameters, matrices, args.seed, args.predictor)
            print(f"Wrote {output}")
    except (OSError, ValueError, KeyError, ImportError, AttributeError, cv2.error) as error:
        parser.exit(1, f"Robustness evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
