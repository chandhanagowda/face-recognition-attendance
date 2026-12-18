"""Face quality checks: is this face good enough to store as a registration sample?

A stored sample is the reference every future recognition is compared with, so a
blurry, dark or turned-away sample would make recognition worse for that person
every day. Each check returns a human-readable problem the user can fix.

Every threshold comes from app/config.py, where the measurement behind it is noted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from app.config import Settings, settings


def sharpness(image: np.ndarray) -> float:
    """Contrast-normalised sharpness of a BGR image (higher = sharper).

    The Laplacian responds to edges; its variance is high when edges are crisp and low
    when blurred. Dividing by the image's own variance removes the effect of contrast:
    without it a dark (but sharp) face scored as low as a badly blurred one.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var() / max(gray.var(), 1e-6) * 100)


def brightness(aligned: np.ndarray) -> float:
    """Mean brightness (0-255) of the central face area of an aligned face
    (ignores the corners, which may be background or black border)."""
    h, w = aligned.shape[:2]
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    return float(gray[int(h * 0.25):int(h * 0.94), int(w * 0.19):int(w * 0.81)].mean())


def yaw_ratio(landmarks) -> float:
    """Where the nose tip sits between the two eyes: 0.5 = looking straight at the camera,
    lower/higher = head turned to one side. A simple, explainable stand-in for full
    3D head-pose estimation. Measured along the eye line, so head TILT does not change
    it (an earlier x-only version read a 20-degree tilt as a head turn: 0.46 -> 0.71)."""
    from app.liveness.liveness_detector import head_yaw

    return head_yaw(landmarks)


@dataclass
class QualityReport:
    sharpness: float
    brightness: float
    yaw_ratio: float
    roll_degrees: float
    eye_distance: float
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def assess_face(face, config: Settings = settings) -> QualityReport:
    """Check one FaceResult from the pipeline against the registration quality gates."""
    aligned = face.aligned
    report = QualityReport(
        sharpness=sharpness(aligned.image),
        brightness=brightness(aligned.image),
        yaw_ratio=yaw_ratio(face.landmarks),
        roll_degrees=aligned.roll_degrees,
        eye_distance=aligned.eye_distance,
    )
    if report.eye_distance < config.registration_min_eye_distance:
        report.problems.append("Move closer to the camera")
    if report.brightness < config.registration_min_brightness:
        report.problems.append("Too dark: add light in front of you")
    elif report.brightness > config.registration_max_brightness:
        report.problems.append("Too bright: avoid direct light on the face")
    if report.sharpness < config.registration_min_sharpness:
        report.problems.append("Image is blurry: hold still")
    if abs(report.roll_degrees) > config.registration_max_roll:
        report.problems.append("Keep your head straight (it is tilted)")
    if not config.registration_yaw_min <= report.yaw_ratio <= config.registration_yaw_max:
        report.problems.append("Look at the camera (head is turned)")
    return report
