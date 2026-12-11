"""Preprocess RGB vehicle images and export side-by-side illustrations."""

import argparse
from pathlib import Path

import cv2
import numpy as np


IMAGE_SIZE = (224, 224)  # Width, height in OpenCV.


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


def save_comparison(image: np.ndarray, path: Path) -> None:
    """Save the source and four independently derived preprocessing panels."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    resized = resize_rgb(image)
    height, width = image.shape[:2]
    panels = (
        ("Original", f"{width} x {height} px", image),
        ("RGB Resize", "224 x 224 px", resized),
        ("Gaussian Blur", "Kernel 5 x 5", gaussian_blur(resized)),
        ("CLAHE", "LAB L, clip 2.0, grid 8 x 8", apply_clahe(resized)),
        ("Canny", "Thresholds 50 / 150", canny_edges(resized)),
    )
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Source image path")
    parser.add_argument("--output", type=Path, required=True, help="Destination PNG path")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must have a .png extension")
    if args.image.resolve() == args.output.resolve():
        parser.error("--output must differ from the input image")
    try:
        save_comparison(load_rgb(args.image), args.output)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Could not create comparison: {error}\n")


if __name__ == "__main__":
    main()
