"""Small OpenCV helpers for loading and preparing inspection images.

OpenCV loads color images in BGR order. Convert to RGB before passing an
image to a library that expects RGB, such as a plotting library.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def load_color_image(image_path: str | Path) -> np.ndarray:
    """Load an image as a three-channel BGR NumPy array."""
    path = Path(image_path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image

# core prepocessing functions for computer vision tasks
def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a three-channel OpenCV BGR image to RGB."""
    _validate_color_image(image_bgr)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def to_grayscale(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a three-channel BGR image to a single-channel grayscale image."""
    _validate_color_image(image_bgr)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

# resize image to a specific width and height
# core preprocessing function for computer vision tasks
def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize an image to (width, height), choosing interpolation by scale."""
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("image must be a 2D grayscale or 3D color NumPy array")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive integers")

    shrinking = width < image.shape[1] or height < image.shape[0]
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interpolation)


def _validate_color_image(image: np.ndarray) -> None:
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError("image must be a 3-channel color NumPy array")


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect an image and save a grayscale preview."
    )
    parser.add_argument("image", type=Path, help="Path to the input image")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/grayscale_preview.png"),
        help="Where to save the grayscale image (default: %(default)s)",
    )
    args = parser.parse_args()

    image_bgr = load_color_image(args.image)
    height, width, channels = image_bgr.shape
    print(f"Input: {args.image}")
    print(f"Dimensions: {width} x {height} pixels")
    print(f"Array shape: {image_bgr.shape}")
    print(f"Data type: {image_bgr.dtype}")
    print(f"Channels: {channels} (BGR order)")

    grayscale = to_grayscale(image_bgr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), grayscale):
        raise OSError(f"Could not write output image: {args.output}")
    print(f"Grayscale preview saved to: {args.output}")


if __name__ == "__main__":
    _main()
