"""Shared test fixtures.

tests/fixtures/astronaut.jpg is NASA's public-domain portrait of astronaut Eileen
Collins (the same image scikit-image ships as sample data). Using a public test
image means no real user's face is ever stored in the repository.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"

# Where the face is in astronaut.jpg (x, y, w, h), measured once with YuNet.
ASTRONAUT_FACE_BOX = (178, 63, 90, 114)


@pytest.fixture(scope="session")
def face_image() -> np.ndarray:
    image = cv2.imread(str(FIXTURES / "astronaut.jpg"))
    assert image is not None, "tests/fixtures/astronaut.jpg is missing"
    return image


@pytest.fixture(scope="session")
def yunet_detector():
    from app.detection.face_detector import YuNetFaceDetector
    from app.model_files import ModelDownloadError, ensure_model_file

    try:
        path = ensure_model_file("yunet")
    except ModelDownloadError as exc:
        pytest.skip(f"YuNet model not available offline: {exc}")
    return YuNetFaceDetector(path)


@pytest.fixture(scope="session")
def haar_detector():
    from app.detection.face_detector import HaarFaceDetector

    return HaarFaceDetector()


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-Union: how much two boxes overlap (1 = identical, 0 = disjoint)."""
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)
