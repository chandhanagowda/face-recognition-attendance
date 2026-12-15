"""Phase 3: facial landmark detection with MediaPipe FaceLandmarker.

WHAT are facial landmarks?
    Fixed, named points on a face: the corners of the eyes, the tip of the nose,
    the edge of the lips, the line of the jaw. Point number 1 is always the nose tip
    and point 152 is always the chin, on every face. That consistency is what makes
    them useful: code can ask "where is the left eye?" on any face.

WHAT they are NOT:
    An identity. Landmarks describe face geometry and expression, which change with
    pose, expression and camera distance, and many people have similar geometry.
    Recognition (Phase 5) uses a deep-learning embedding of the whole face instead.

WHY we need them here:
    1. Alignment (Phase 4): the two eye positions give the angle the head is tilted at,
       so the face can be rotated upright before recognition.
    2. Liveness (Phase 9): eyelid points show when the eyes close (a blink); a printed
       photo never blinks.

HOW MediaPipe finds them:
    A small neural network looks at the face and directly predicts 478 (x, y, z)
    coordinates: 468 points spread over the face surface as a mesh, plus 5 per iris.
    It was trained on many faces with known landmark positions. z is relative depth
    (smaller = closer to the camera), on roughly the same scale as x.

Input:  a BGR frame (and optionally a face box from Phase 2)
Output: FaceLandmarks objects: a (478, 3) array of pixel coordinates in frame space,
        with helpers to get named regions (eyes, nose, lips, jaw outline, ...).
"""
from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")  # silence MediaPipe's C++ start-up messages

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from app.config import settings
from app.detection.face_detector import FaceDetection, _validate_frame

logger = logging.getLogger(__name__)

NUM_LANDMARKS = 478

_C = mp.tasks.vision.FaceLandmarksConnections


def _indices(connections) -> tuple[int, ...]:
    return tuple(sorted({i for c in connections for i in (c.start, c.end)}))


# Named regions, built from MediaPipe's official connection lists (not hand-typed numbers).
# "left"/"right" are from the PERSON's point of view: their left eye appears on the
# right of an un-mirrored image.
REGION_CONNECTIONS = {
    "face_oval": _C.FACE_LANDMARKS_FACE_OVAL,  # jaw line and face outline
    "left_eyebrow": _C.FACE_LANDMARKS_LEFT_EYEBROW,
    "right_eyebrow": _C.FACE_LANDMARKS_RIGHT_EYEBROW,
    "left_eye": _C.FACE_LANDMARKS_LEFT_EYE,
    "right_eye": _C.FACE_LANDMARKS_RIGHT_EYE,
    "left_iris": _C.FACE_LANDMARKS_LEFT_IRIS,
    "right_iris": _C.FACE_LANDMARKS_RIGHT_IRIS,
    "nose": _C.FACE_LANDMARKS_NOSE,
    "lips": _C.FACE_LANDMARKS_LIPS,
}
REGIONS: dict[str, tuple[int, ...]] = {name: _indices(conns) for name, conns in REGION_CONNECTIONS.items()}

# Individual points used by later phases (checked against a real face in the tests).
KEY_POINTS = {
    "right_eye_outer": 33,
    "right_eye_inner": 133,
    "left_eye_inner": 362,
    "left_eye_outer": 263,
    "right_iris_center": 468,
    "left_iris_center": 473,
    "nose_tip": 1,
    "chin": 152,
    "forehead": 10,
}

# BGR colours for drawing each region
REGION_COLORS = {
    "face_oval": (200, 200, 200),
    "left_eyebrow": (0, 165, 255),
    "right_eyebrow": (0, 165, 255),
    "left_eye": (0, 255, 0),
    "right_eye": (0, 255, 0),
    "left_iris": (255, 255, 0),
    "right_iris": (255, 255, 0),
    "nose": (255, 0, 255),
    "lips": (0, 0, 255),
}


@dataclass(frozen=True)
class FaceLandmarks:
    """478 landmarks of one face, in pixel coordinates of the frame they came from."""

    points: np.ndarray  # shape (478, 3): x, y in pixels; z relative depth (same scale as x)

    def __post_init__(self) -> None:
        if self.points.shape != (NUM_LANDMARKS, 3):
            raise ValueError(f"Expected {NUM_LANDMARKS} landmarks of 3 values, got {self.points.shape}")

    def point(self, name: str) -> np.ndarray:
        """(x, y) of a named key point, e.g. 'nose_tip'."""
        return self.points[KEY_POINTS[name], :2]

    def region(self, name: str) -> np.ndarray:
        """(N, 2) pixel coordinates of every point in a named region, e.g. 'left_eye'."""
        return self.points[list(REGIONS[name]), :2]

    def eye_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """(right_eye, left_eye) centres from the iris landmarks: the most stable eye
        position, used by alignment in Phase 4."""
        return self.point("right_iris_center"), self.point("left_iris_center")

    def bounding_box(self) -> tuple[int, int, int, int]:
        """(x, y, w, h) of the box around all landmarks."""
        x0, y0 = self.points[:, :2].min(axis=0)
        x1, y1 = self.points[:, :2].max(axis=0)
        return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


class FaceLandmarkDetector:
    """Wraps MediaPipe FaceLandmarker. Use as a context manager, or call close(),
    to free the model's native resources."""

    def __init__(
        self,
        model_path: Path,
        max_faces: int = 5,
        min_confidence: float = settings.landmark_min_confidence,
    ) -> None:
        if not 0.0 < min_confidence < 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            # IMAGE mode treats every call independently. Each call gets a different face
            # crop, so the frame-to-frame tracking of VIDEO mode would not apply.
            running_mode=vision.RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, image: np.ndarray) -> list[FaceLandmarks]:
        """Landmarks of every face in a BGR image, largest face first."""
        _validate_frame(image)
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV uses BGR, MediaPipe expects RGB
        result = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

        faces = []
        for face in result.face_landmarks:
            # MediaPipe returns x, y normalised to 0..1; convert to pixels. z is scaled like x.
            points = np.array([[p.x * w, p.y * h, p.z * w] for p in face], dtype=np.float32)
            faces.append(FaceLandmarks(points))
        return sorted(faces, key=lambda f: f.bounding_box()[2] * f.bounding_box()[3], reverse=True)

    def detect_for_face(
        self,
        frame: np.ndarray,
        detection: FaceDetection,
        margin: float = settings.landmark_crop_margin,
    ) -> FaceLandmarks | None:
        """Landmarks for ONE face found by the Phase 2 detector.

        Crops the face (with margin) from the frame, finds landmarks in the crop and
        shifts them back into frame coordinates. Two reasons to crop first:
          * every box stays paired with its own landmarks when several people are in view;
          * MediaPipe's built-in face finder shrinks the whole image to a small square,
            so faces that are small within a wide frame get missed (in testing, two
            90-px faces in a 1024x512 image gave 0 results full-frame, but were both
            found from their crops).
        Returns None if the landmark model does not accept the crop as a face.
        """
        _validate_frame(frame)
        x, y, w, h = detection.box
        if w == 0 or h == 0:
            return None
        fh, fw = frame.shape[:2]
        dx, dy = int(w * margin), int(h * margin)
        x0, y0 = max(0, x - dx), max(0, y - dy)
        x1, y1 = min(fw, x + w + dx), min(fh, y + h + dy)

        found = self.detect(frame[y0:y1, x0:x1])
        if not found:
            return None
        points = found[0].points.copy()  # largest face in the crop is the one we cropped for
        points[:, 0] += x0
        points[:, 1] += y0
        return FaceLandmarks(points)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceLandmarkDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def create_landmark_detector(**kwargs) -> FaceLandmarkDetector:
    """Build a detector with the pinned FaceLandmarker model (downloaded on first use)."""
    from app.model_files import ensure_model_file

    return FaceLandmarkDetector(ensure_model_file("face_landmarker"), **kwargs)


def draw_landmarks(
    frame: np.ndarray, faces: list[FaceLandmarks], show_mesh: bool = False
) -> np.ndarray:
    """Return a copy of the frame with landmarks drawn.

    show_mesh=False: outline each region in its own colour (eyes, brows, nose, lips, jaw)
    show_mesh=True:  also draw every one of the 478 points
    """
    out = frame.copy()
    for face in faces:
        if show_mesh:
            for x, y, _ in face.points:
                cv2.circle(out, (int(x), int(y)), 1, (180, 180, 180), -1)
        for name, conns in REGION_CONNECTIONS.items():
            color = REGION_COLORS[name]
            for c in conns:
                p0 = face.points[c.start, :2].astype(int)
                p1 = face.points[c.end, :2].astype(int)
                cv2.line(out, tuple(p0), tuple(p1), color, 1, cv2.LINE_AA)
        for center in face.eye_centers():
            cv2.circle(out, tuple(center.astype(int)), 2, (255, 255, 0), -1)
    return out
