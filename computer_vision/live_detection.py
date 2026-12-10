"""Run live YOLO object detection from a webcam."""

from __future__ import annotations

import argparse

import cv2
from ultralytics import YOLO

from .detection import detections_from_result
from .visualization import draw_detections


def run_webcam(
    camera_index: int = 0,
    model_name: str = "yolo26n.pt",
    confidence: float = 0.25,
) -> None:
    """Open a webcam, detect objects in each frame, and show the live view."""
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0")

    # Load weights once; reloading the model for every frame would be very slow.
    model = YOLO(model_name)
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open camera {camera_index}. Check that it is connected, "
            "not in use by another app, and allowed in Windows camera privacy settings."
        )

    print("Live detection started. Press q or Esc in the video window to quit.")
    try:
        while True:
            frame_read, frame = camera.read()
            if not frame_read:
                print("Could not read a camera frame; stopping the live feed.")
                break

            results = model.predict(source=frame, conf=confidence, verbose=False)
            detections = (
                detections_from_result(results[0]) if results else []
            )
            annotated = draw_detections(frame, detections)
            cv2.imshow("Anima-AI — Live YOLO Detection", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Camera released; live detection stopped.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run live YOLO detection from a webcam."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: %(default)s; try 1 if 0 is unavailable)",
    )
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

    try:
        run_webcam(args.camera, args.model, args.confidence)
    except RuntimeError as error:
        raise SystemExit(f"Camera error: {error}") from error


if __name__ == "__main__":
    main()
