"""Phase 4: face alignment and preprocessing.

WHAT problem does it solve?
    The same person can appear tilted, near or far, and anywhere in the frame. A
    recognition model compares images, so these differences would make two photos of
    the same person look different to it. Alignment removes them: every face comes
    out the same size, upright, with the eyes in the same place.

HOW it works (a "similarity transform": rotate + scale + shift):
    1. Take the two eye centres (iris landmarks from Phase 3).
    2. Angle of the line between them = how much the head is tilted (roll).
    3. Rotate by that angle so the eyes are level.
    4. Scale so the distance between the eyes is always the same number of pixels.
    5. Shift so the eyes land at fixed positions in a 160x160 output image.
    All three steps are combined into one 2x3 matrix and applied with a single
    cv2.warpAffine call, so the image is only resampled once (sharper result).

    Pipeline:  face -> landmarks -> eye positions -> rotation/scale/shift -> 160x160 face

WHAT it does NOT fix:
    Head turned left/right (yaw) or up/down (pitch). A 2D transform cannot show the
    hidden side of a face; the embedding model has to tolerate those. Registration
    later captures several samples to cover small pose changes.

Input:  the frame and that face's FaceLandmarks
Output: AlignedFace: a 160x160 BGR image (uint8), the transform used, and the
        landmarks moved into the aligned image's coordinates
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from app.config import settings
from app.detection.face_detector import _validate_frame
from app.landmarks.face_landmarks import FaceLandmarks

NormalizeMode = Literal["standardize", "minus_one_to_one", "zero_to_one"]


@dataclass(frozen=True)
class AlignedFace:
    image: np.ndarray          # (size, size, 3) BGR uint8, eyes level and at fixed positions
    matrix: np.ndarray         # (2, 3) affine transform: frame coordinates -> aligned coordinates
    roll_degrees: float        # head tilt that was removed (positive = person's left eye lower)
    eye_distance: float        # distance between the eye centres in the ORIGINAL frame, in pixels
    landmarks: np.ndarray      # (478, 2) landmark positions inside the aligned image


def eye_line(landmarks: FaceLandmarks) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return (right_eye, left_eye, angle_degrees, distance) for the line between the eyes.

    The person's right eye is on the image's left for an upright face, so for a level
    face the angle is 0; it is positive when the line slopes down to the image's right.
    """
    right_eye, left_eye = (p.astype(np.float64) for p in landmarks.eye_centers())
    dx, dy = left_eye - right_eye
    return right_eye, left_eye, math.degrees(math.atan2(dy, dx)), math.hypot(dx, dy)


def alignment_matrix(
    landmarks: FaceLandmarks,
    output_size: int = settings.aligned_face_size,
    eye_x: float = settings.aligned_eye_x,
    eye_y: float = settings.aligned_eye_y,
) -> tuple[np.ndarray, float, float]:
    """Build the 2x3 rotate+scale+shift matrix. Returns (matrix, roll_degrees, eye_distance)."""
    if output_size < 32:
        raise ValueError("output_size must be at least 32 pixels")
    if not 0.0 < eye_x < 0.5 or not 0.0 < eye_y < 1.0:
        raise ValueError("eye_x must be in (0, 0.5) and eye_y in (0, 1)")

    right_eye, left_eye, angle, distance = eye_line(landmarks)
    if distance < 1.0:
        raise ValueError("Eye landmarks are on top of each other; cannot align this face")

    desired_distance = (1.0 - 2.0 * eye_x) * output_size
    scale = desired_distance / distance
    eyes_center = (right_eye + left_eye) / 2.0

    # Rotate by `angle` and scale around the midpoint between the eyes...
    matrix = cv2.getRotationMatrix2D((float(eyes_center[0]), float(eyes_center[1])), angle, scale)
    # ...then shift that midpoint to its fixed place in the output image.
    matrix[0, 2] += output_size * 0.5 - eyes_center[0]
    matrix[1, 2] += output_size * eye_y - eyes_center[1]
    return matrix, angle, distance


def align_face(
    frame: np.ndarray,
    landmarks: FaceLandmarks,
    output_size: int = settings.aligned_face_size,
    eye_x: float = settings.aligned_eye_x,
    eye_y: float = settings.aligned_eye_y,
) -> AlignedFace:
    """Rotate, scale and crop one face so the eyes are level and at fixed positions."""
    _validate_frame(frame)
    matrix, angle, distance = alignment_matrix(landmarks, output_size, eye_x, eye_y)
    image = cv2.warpAffine(
        frame,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,          # bilinear interpolation: smooth and fast
        borderMode=cv2.BORDER_CONSTANT,  # areas outside the frame become black
        borderValue=(0, 0, 0),
    )
    points = np.hstack([landmarks.points[:, :2], np.ones((len(landmarks.points), 1))]) @ matrix.T
    return AlignedFace(image=image, matrix=matrix, roll_degrees=angle, eye_distance=distance, landmarks=points)


def preprocess_for_model(aligned: np.ndarray, mode: NormalizeMode = "standardize") -> np.ndarray:
    """Turn an aligned BGR uint8 face into the float RGB array a neural network expects.

    Converts BGR -> RGB (OpenCV stores Blue-Green-Red, models are trained on RGB) and
    normalises pixel values. The right mode is the one the model was trained with:

    * "standardize":       (x - mean) / std of THIS image. Removes overall brightness and
                           contrast differences; the classic FaceNet "prewhitening".
    * "minus_one_to_one":  x / 127.5 - 1, values in [-1, 1].
    * "zero_to_one":       x / 255, values in [0, 1].

    Returns float32 with shape (H, W, 3). Add a batch axis (np.expand_dims) before predict().
    """
    if not isinstance(aligned, np.ndarray) or aligned.ndim != 3 or aligned.shape[2] != 3:
        raise ValueError("Expected an aligned BGR face of shape (H, W, 3)")
    rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)

    if mode == "standardize":
        mean, std = rgb.mean(), rgb.std()
        # Guard against a flat image (std 0), e.g. a fully black frame: avoid dividing by ~0.
        std_adjusted = max(std, 1.0 / math.sqrt(rgb.size))
        return (rgb - mean) / std_adjusted
    if mode == "minus_one_to_one":
        return rgb / 127.5 - 1.0
    if mode == "zero_to_one":
        return rgb / 255.0
    raise ValueError(f"Unknown normalisation mode {mode!r}")
