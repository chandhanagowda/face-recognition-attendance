"""Phase 2: face detection.

Answers the question "WHERE are the faces in this frame?" (not WHO they are).

Input:  a camera frame, a BGR image as a NumPy array of shape (height, width, 3)
Output: a list of FaceDetection objects, one per face, each with a bounding box,
        a confidence score and 5 rough keypoints (eyes, nose, mouth corners)

Two interchangeable detectors share one interface (`detect(frame)`):

* YuNetFaceDetector (default): a small convolutional neural network (~230 KB) built
  into OpenCV as cv2.FaceDetectorYN. Fast on a CPU, robust to tilted and partly
  turned faces, and gives a confidence score per face.
* HaarFaceDetector (fallback): the classic Viola-Jones Haar-cascade detector (2001)
  that ships with OpenCV. No download, but more false detections and misses on
  tilted faces. Used only if the YuNet model cannot be loaded.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

# Names of YuNet's 5 keypoints, in output order. "right"/"left" are from the PERSON's
# point of view, so the person's right eye appears on the LEFT of the image.
KEYPOINT_NAMES = ("right_eye", "left_eye", "nose_tip", "mouth_right", "mouth_left")


@dataclass(frozen=True)
class FaceDetection:
    """One detected face.

    box:       (x, y, width, height) in pixels, clipped to the frame
    score:     detector confidence from 0 to 1 (Haar has no real score: always 1.0)
    keypoints: rough positions of eyes, nose and mouth corners, or None (Haar)
    """

    box: tuple[int, int, int, int]
    score: float
    keypoints: dict[str, tuple[float, float]] | None = None

    @property
    def area(self) -> int:
        return self.box[2] * self.box[3]


class FaceDetector(Protocol):
    """Anything with a detect(frame) method can be used as a face detector."""

    def detect(self, frame: np.ndarray) -> list[FaceDetection]: ...


def _validate_frame(frame: np.ndarray) -> None:
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("Expected a BGR image: a NumPy array of shape (height, width, 3)")


def _clip_box(x: float, y: float, w: float, h: float, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Keep a box inside the frame (detectors can return slightly negative or oversized boxes)."""
    x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
    x1, y1 = min(frame_w, int(round(x + w))), min(frame_h, int(round(y + h)))
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


class YuNetFaceDetector:
    """CNN face detector (OpenCV's FaceDetectorYN)."""

    def __init__(
        self,
        model_path: Path,
        score_threshold: float = settings.face_detection_threshold,
        nms_threshold: float = 0.3,
        min_face_size: int = settings.min_face_size,
        top_k: int = 5000,
        max_side: int = settings.detection_max_side,
    ) -> None:
        if not 0.0 < score_threshold < 1.0:
            raise ValueError("score_threshold must be between 0 and 1")
        self.min_face_size = min_face_size
        self.max_side = max_side
        # nms_threshold: Non-Maximum Suppression merges overlapping boxes for the same face;
        # boxes overlapping by more than 30% (IoU) are treated as duplicates.
        self._detector = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold, nms_threshold, top_k
        )
        self._input_size: tuple[int, int] | None = None

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        _validate_frame(frame)
        h, w = frame.shape[:2]
        # Large images: detect on a smaller copy (YuNet underrates very large faces),
        # then scale the results back to the original image.
        scale = min(1.0, self.max_side / max(h, w)) if self.max_side else 1.0
        small = frame if scale == 1.0 else cv2.resize(frame, (round(w * scale), round(h * scale)),
                                                      interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        if self._input_size != (sw, sh):  # the network must be told the frame size
            self._detector.setInputSize((sw, sh))
            self._input_size = (sw, sh)

        _, faces = self._detector.detect(small)
        if faces is None:  # OpenCV returns None, not an empty array, when there are no faces
            return []

        detections = []
        for row in faces:
            row = row.copy()
            row[:14] /= scale                # boxes and keypoints back to full-image pixels
            box = _clip_box(*row[:4], w, h)
            if min(box[2], box[3]) < self.min_face_size:
                continue
            points = row[4:14].reshape(5, 2)
            keypoints = {name: (float(px), float(py)) for name, (px, py) in zip(KEYPOINT_NAMES, points)}
            detections.append(FaceDetection(box=box, score=float(row[14]), keypoints=keypoints))
        return sorted(detections, key=lambda d: d.area, reverse=True)  # largest (nearest) face first


class HaarFaceDetector:
    """Classic Viola-Jones Haar-cascade detector (fallback; no download needed)."""

    def __init__(self, min_face_size: int = settings.min_face_size, min_neighbors: int = 5) -> None:
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(str(path))
        if self._cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {path}")
        self.min_face_size = min_face_size
        # min_neighbors: how many overlapping raw hits are needed to accept a face.
        # Higher means fewer false positives but more missed faces.
        self.min_neighbors = min_neighbors

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        _validate_frame(frame)
        h, w = frame.shape[:2]
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))  # Haar works on grayscale
        boxes = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=self.min_neighbors, minSize=(self.min_face_size,) * 2
        )
        detections = [FaceDetection(box=_clip_box(*b, w, h), score=1.0) for b in boxes]
        return sorted(detections, key=lambda d: d.area, reverse=True)


def create_face_detector(kind: str | None = None) -> FaceDetector:
    """Build the configured detector, falling back to Haar if YuNet is unavailable."""
    kind = (kind or settings.face_detector).lower()
    if kind == "haar":
        return HaarFaceDetector()
    if kind != "yunet":
        raise ValueError(f"Unknown face detector {kind!r}; use 'yunet' or 'haar'")

    from app.model_files import ModelDownloadError, ensure_model_file

    try:
        return YuNetFaceDetector(ensure_model_file("yunet"))
    except (ModelDownloadError, cv2.error) as exc:
        logger.warning("YuNet unavailable (%s); falling back to the Haar cascade detector", exc)
        return HaarFaceDetector()


def crop_face(frame: np.ndarray, detection: FaceDetection, margin: float = 0.2) -> np.ndarray:
    """Cut a face out of the frame, with extra margin around the box.

    The margin keeps the forehead, chin and ears, which the later alignment step
    needs when it rotates the face (a tight crop would get its corners cut off).
    Returns a copy, so drawing on the crop never changes the original frame.
    """
    _validate_frame(frame)
    x, y, w, h = detection.box
    if w == 0 or h == 0:
        raise ValueError("Detection has an empty box")
    dx, dy = int(w * margin), int(h * margin)
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(fw, x + w + dx), min(fh, y + h + dy)
    return frame[y0:y1, x0:x1].copy()


def draw_detections(frame: np.ndarray, detections: list[FaceDetection]) -> np.ndarray:
    """Return a copy of the frame with boxes, scores and keypoints drawn on it."""
    out = frame.copy()
    for i, det in enumerate(detections, start=1):
        x, y, w, h = det.box
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), 2)
        label = f"Face {i}" + (f"  {det.score:.2f}" if det.keypoints is not None else "")
        cv2.putText(out, label, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
        for px, py in (det.keypoints or {}).values():
            cv2.circle(out, (int(px), int(py)), 3, (0, 255, 255), -1)
    if not detections:
        cv2.putText(out, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out
