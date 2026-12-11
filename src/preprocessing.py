"""Preprocess RGB vehicle images and export side-by-side illustrations."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


IMAGE_SIZE = (224, 224)  # Width, height in OpenCV.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a three-channel OpenCV image or camera frame to RGB."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_rgb(path: str | Path) -> np.ndarray:
    """Read an image as uint8 RGB, including files at Unicode paths."""
    path = Path(path)
    payload = path.read_bytes()
    if not payload:
        raise ValueError(f"Empty image file: {path}")
    bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode image: {path}")
    return bgr_to_rgb(bgr)


def resize_rgb(image: np.ndarray) -> np.ndarray:
    """Resize a uint8 RGB image to 224 × 224 pixels."""
    height, width = image.shape[:2]
    shrinks = width >= IMAGE_SIZE[0] and height >= IMAGE_SIZE[1]
    interpolation = cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR
    return cv2.resize(image, IMAGE_SIZE, interpolation=interpolation)


def gaussian_blur(image: np.ndarray) -> np.ndarray:
    """Smooth RGB channels with a 5 × 5 Gaussian kernel."""
    return cv2.GaussianBlur(image, (5, 5), sigmaX=0)


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """Enhance local contrast on the LAB lightness channel and return RGB."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    adjusted = cv2.merge((clahe.apply(lightness), a, b))
    return cv2.cvtColor(adjusted, cv2.COLOR_LAB2RGB)


def canny_edges(image: np.ndarray) -> np.ndarray:
    """Produce a single-channel edge map for illustration."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, threshold1=50, threshold2=150)


def preprocess_for_split(
    image: np.ndarray, *, split: str, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Resize RGB for any split and apply random augmentation only to train."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split!r}. Expected train, val, or test.")

    resized = resize_rgb(image)
    if split != "train":
        return resized

    if rng is None:
        rng = np.random.default_rng()
    if rng.random() < 0.5:
        resized = cv2.flip(resized, 1)

    width, height = IMAGE_SIZE
    angle = rng.uniform(-10.0, 10.0)
    scale = rng.uniform(0.95, 1.05)
    transform = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, scale)
    transform[:, 2] += rng.uniform(-0.04, 0.04, size=2) * (width, height)
    warped = cv2.warpAffine(
        resized, transform, IMAGE_SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )

    contrast = rng.uniform(0.9, 1.1)
    brightness = rng.uniform(-18.0, 18.0)
    adjusted = (warped.astype(np.float32) - 127.5) * contrast + 127.5 + brightness
    return np.clip(np.rint(adjusted), 0, 255).astype(np.uint8)


def save_comparison(image: np.ndarray, path: Path) -> None:
    """Save the source and four independently derived preprocessing panels."""
    resized = resize_rgb(image)
    height, width = image.shape[:2]
    panels = (
        ("Original", f"{width} x {height} px", image),
        ("RGB Resize", "224 x 224 px", resized),
        ("Gaussian Blur", "Kernel 5 x 5", gaussian_blur(resized)),
        ("CLAHE", "LAB L, clip 2.0, grid 8 x 8", apply_clahe(resized)),
        ("Canny", "Thresholds 50 / 150", canny_edges(resized)),
    )
    _save_panels(panels, path)


def _save_panels(panels, path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    panel_width, panel_height = IMAGE_SIZE
    margin, gutter = 16, 12
    panel_top = 68
    canvas_width = 2 * margin + len(panels) * panel_width + (len(panels) - 1) * gutter
    canvas = Image.new("RGB", (canvas_width, panel_top + panel_height + margin), "#f0f3f6")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.load_default(size=20)
    caption = ImageFont.load_default(size=13)

    for i, (name, description, pixels) in enumerate(panels):
        x = margin + i * (panel_width + gutter)
        draw.text((x, 13), name, font=heading, fill="#162232")
        draw.text((x, 42), description, font=caption, fill="#405169")
        panel = ImageOps.contain(Image.fromarray(pixels), IMAGE_SIZE, Image.Resampling.LANCZOS)
        background = Image.new("RGB", IMAGE_SIZE, "#202a35")
        background.paste(panel, ((panel_width - panel.width) // 2, (panel_height - panel.height) // 2))
        canvas.paste(background, (x, panel_top))

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")


def _split_from_manifest(image_path: Path) -> str:
    image = image_path.resolve()
    if not image.is_relative_to(PROJECT_ROOT):
        raise ValueError("Augmentation previews require an image listed in data/splits.csv")

    relative_path = image.relative_to(PROJECT_ROOT).as_posix()
    with (PROJECT_ROOT / "data/splits.csv").open(encoding="utf-8", newline="") as manifest:
        splits = [row["split"] for row in csv.DictReader(manifest) if row["image_path"] == relative_path]
    if len(splits) != 1:
        raise ValueError(f"Expected one manifest row for {relative_path}, found {len(splits)}")
    return splits[0]


def save_augmentation_comparison(image_path: Path, output: Path, *, seed: int = 42) -> None:
    """Export three augmentations of a source image verified as train."""
    split = _split_from_manifest(image_path)
    if split != "train":
        raise ValueError(f"Augmentation previews require train images. {image_path.name} is in {split!r}.")

    image = load_rgb(image_path)
    rng = np.random.default_rng(seed)
    panels = [("Before", "RGB, 224 x 224 px", resize_rgb(image))]
    for i in range(1, 4):
        augmented = preprocess_for_split(image, split=split, rng=rng)
        panels.append((f"After {i}", f"Train augmentation, seed {seed}", augmented))
    _save_panels(panels, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Source image path")
    parser.add_argument("--output", type=Path, required=True, help="Destination PNG path")
    parser.add_argument("--augmentation", action="store_true", help="Show three variants of a train image")
    parser.add_argument("--seed", type=int, help="Random seed for augmentation previews (default: 42)")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must have a .png extension")
    if args.image.resolve() == args.output.resolve():
        parser.error("--output must differ from the input image")
    if args.seed is not None and (not args.augmentation or args.seed < 0):
        parser.error("--seed requires --augmentation and must be nonnegative")
    try:
        if args.augmentation:
            seed = 42 if args.seed is None else args.seed
            save_augmentation_comparison(args.image, args.output, seed=seed)
        else:
            save_comparison(load_rgb(args.image), args.output)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Could not create comparison: {error}\n")


if __name__ == "__main__":
    main()
