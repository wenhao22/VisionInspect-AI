"""Draw object detections on OpenCV images."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

if TYPE_CHECKING:
    from .detection import Detection


def draw_detections(
    image_bgr: np.ndarray,
    detections: Sequence[Detection],
) -> np.ndarray:
    """Return a copy of an image with boxes, labels, and scores drawn on it."""
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
    ):
        raise ValueError("image_bgr must be a 3-channel color NumPy array")

    annotated = image_bgr.copy()
    box_color = (0, 255, 0)  # OpenCV uses BGR; this tuple is green.

    for detection in detections:
        x1, y1, x2, y2 = (round(value) for value in detection.bbox_xyxy)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, thickness=2)

        label = f"{detection.label} {detection.confidence:.2f}"
        text_y = max(y1 - 8, 20)
        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    return annotated
