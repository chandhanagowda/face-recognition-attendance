"""Webcam access shared by all demos and the dashboard."""
from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager

import cv2
import numpy as np

from app.config import settings
from app.errors import AppError


class CameraError(AppError, RuntimeError):
    """The webcam could not be opened or stopped returning frames."""


@contextmanager
def open_camera(index: int | None = None) -> Iterator[cv2.VideoCapture]:
    """Open the webcam and always release it afterwards (even after an error).

    Releasing matters: on Windows a camera that is not released stays locked
    and other apps (or the next run) cannot use it.
    """
    index = settings.camera_index if index is None else index
    # DirectShow opens much faster than the default backend on Windows.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        raise CameraError(f"Could not open camera {index}. Is it connected, or in use by another app?")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.frame_height)
    try:
        yield cap
    finally:
        cap.release()


def read_frame(cap: cv2.VideoCapture, mirror: bool = True) -> np.ndarray:
    """Read one BGR frame. Mirroring makes the preview behave like a mirror for the user."""
    ok, frame = cap.read()
    if not ok or frame is None:
        raise CameraError("The camera stopped returning frames.")
    return cv2.flip(frame, 1) if mirror else frame
