"""Run pretrained YOLO object detection on an image."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO


@dataclass(frozen=True)
class Detection:
    """One detected object and its pixel-coordinate bounding box."""

    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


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
    if not results or results[0].boxes is None:
        return []

    result = results[0]
    boxes = result.boxes.cpu()
    names = result.names
    detections: list[Detection] = []

    for coordinates, score, class_id_value in zip(
        boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
    ):
        class_id = int(class_id_value)
        label = names[class_id] if isinstance(names, list) else names.get(class_id, str(class_id))
        detections.append(
            Detection(
                label=label,
                confidence=float(score),
                bbox_xyxy=tuple(float(value) for value in coordinates),
            )
        )

    return detections


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a pretrained YOLO detector on one image."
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
    args = parser.parse_args()

    detections = run_detection(args.image, args.model, args.confidence)
    if not detections:
        print("No objects detected above the confidence threshold.")
        return

    for number, detection in enumerate(detections, start=1):
        x1, y1, x2, y2 = detection.bbox_xyxy
        print(
            f"{number}. {detection.label} | "
            f"confidence={detection.confidence:.3f} | "
            f"box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
        )


if __name__ == "__main__":
    main()
