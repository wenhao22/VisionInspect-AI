"""Run pretrained YOLO object detection on an image."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
from ultralytics import YOLO

from .preprocessing import load_color_image
from .visualization import draw_detections


@dataclass(frozen=True)
class Detection:
    """One detected object and its pixel-coordinate bounding box."""

    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


def detections_from_result(result) -> list[Detection]:
    """Convert one Ultralytics result into simple Python detection records."""
    if result.boxes is None:
        return []

    boxes = result.boxes.cpu()
    names = result.names
    detections: list[Detection] = []

    for coordinates, score, class_id_value in zip(
        boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
    ):
        class_id = int(class_id_value)
        label = (
            names[class_id]
            if isinstance(names, list)
            else names.get(class_id, str(class_id))
        )
        detections.append(
            Detection(
                label=label,
                confidence=float(score),
                bbox_xyxy=tuple(float(value) for value in coordinates),
            )
        )

    return detections


def run_detection(
    image_path: str | Path,
    model_name: str = "yolo26n.pt",
    confidence: float = 0.25,
) -> list[Detection]:
    """Run YOLO on an image and return labels, scores, and xyxy boxes."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0")

    model = YOLO(model_name)
    results = model.predict(source=str(path), conf=confidence, verbose=False)
    if not results:
        return []
    return detections_from_result(results[0])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run YOLO on an image and save an annotated copy."
    )
    parser.add_argument("image", type=Path, help="Path to an image file")
    parser.add_argument(
        "--model",
        default="yolo26n.pt",
        help="YOLO model or weights path (default: %(default)s)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum detection confidence from 0 to 1 (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output image path (default: data/processed/<input>_annotated.jpg)",
    )
    args = parser.parse_args()

    input_path = args.image
    detections = run_detection(input_path, args.model, args.confidence)
    output_path = args.output or (
        Path("data/processed") / f"{input_path.stem}_annotated.jpg"
    )

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output path must differ from the input image path")

    image_bgr = load_color_image(input_path)
    annotated = draw_detections(image_bgr, detections)

    if not detections:
        print("No objects detected above the confidence threshold; saved an unmarked copy.")
    else:
        for number, detection in enumerate(detections, start=1):
            x1, y1, x2, y2 = detection.bbox_xyxy
            print(
                f"{number}. {detection.label} | "
                f"confidence={detection.confidence:.3f} | "
                f"box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), annotated):
        raise OSError(f"Could not save annotated image: {output_path}")
    print(f"Annotated image saved to: {output_path}")


if __name__ == "__main__":
    main()
