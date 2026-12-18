"""Phase 9: basic liveness detection from facial landmarks.

IMPORTANT: this is a BASIC liveness mechanism, not production-grade anti-spoofing.
It stops a still printed photo, or a photo moved or tilted in front of the camera.
It does NOT stop a video of the person played on a phone (the video blinks), a
realistic 3D mask, or a skilled attacker. Production systems add depth/infrared
cameras or trained anti-spoofing networks.

WHAT problem does it solve?
    Recognition answers "whose face is this?", but a photo of an employee has their
    face too. Liveness answers "is a living person actually here?" by looking for
    things a flat photo cannot do over several frames.

SIGNAL 1: BLINK, using the Eye Aspect Ratio (EAR, Soukupova & Cech, 2016)
           p2   p3
      p1 -----------  p4        EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|)
           p6   p5
    Eyelid height divided by eye width: ~0.3 when open, close to 0 when shut.
    A blink is EAR falling well below the person's OWN open-eye baseline and then
    recovering. Comparing to their own baseline works across people and cameras
    better than one fixed number.
    Guard: tipping a photo backwards also shrinks the eyes vertically, so a blink
    only counts if the whole face's shape (forehead-chin height / eye distance)
    stays stable. A real blink moves only the eyelids.

SIGNAL 2: HEAD MOVEMENT (turning left/right)
    The nose sticks out in 3D. When a real head turns, the nose tip shifts along the
    line between the eyes. A flat photo moved, tilted or turned keeps the nose at the
    same relative position (flat transformations preserve those proportions), which
    was confirmed in testing: at most 0.025 change versus 0.08 required.

Input:  one face's landmarks per frame, with a timestamp
Output: LivenessState: "checking" -> "live" (or "failed" after the timeout, which
        can still turn into "live" if the person then blinks or turns their head)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.config import Settings, settings
from app.landmarks.face_landmarks import FaceLandmarks

# Six landmarks per eye in EAR order (p1..p6): corner, upper lid x2, corner, lower lid x2.
# p2 pairs with p6 and p3 with p5 (vertically opposite points; checked on a real face).
RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)


def eye_aspect_ratio(landmarks: FaceLandmarks, eye: tuple[int, ...]) -> float:
    p = landmarks.points[list(eye), :2]
    width = np.linalg.norm(p[0] - p[3])
    if width < 1e-6:
        return 0.0
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * width))


def mean_ear(landmarks: FaceLandmarks) -> float:
    """Average of both eyes (people blink with both eyes; averaging reduces noise)."""
    return (eye_aspect_ratio(landmarks, RIGHT_EYE_EAR) + eye_aspect_ratio(landmarks, LEFT_EYE_EAR)) / 2.0


def head_yaw(landmarks: FaceLandmarks) -> float:
    """Nose tip's position along the line from the right eye (0) to the left eye (1).
    ~0.5 when facing the camera. Projecting onto the eye line makes it independent of
    head tilt and photo rotation (a plain x-coordinate ratio was not)."""
    right, left = (np.asarray(p, np.float64) for p in landmarks.eye_centers())
    v = left - right
    denom = float(v @ v)
    return 0.5 if denom < 1e-9 else float((landmarks.point("nose_tip") - right) @ v / denom)


def face_shape(landmarks: FaceLandmarks) -> float:
    """Forehead-to-chin height divided by eye distance (changes when a photo is tipped)."""
    right, left = landmarks.eye_centers()
    eye_distance = float(np.linalg.norm(left - right))
    height = float(np.linalg.norm(landmarks.point("forehead") - landmarks.point("chin")))
    return 0.0 if eye_distance < 1e-6 else height / eye_distance


@dataclass(frozen=True)
class LivenessState:
    status: Literal["checking", "live", "failed"]
    message: str
    blinks: int
    yaw_range: float
    ear: float

    @property
    def is_live(self) -> bool:
        return self.status == "live"


class LivenessDetector:
    """Liveness for ONE tracked face. Feed it every frame's landmarks."""

    def __init__(self, config: Settings = settings) -> None:
        if config.liveness_mode not in ("blink", "movement", "either"):
            raise ValueError("liveness_mode must be 'blink', 'movement' or 'either'")
        self.config = config
        self.start: float | None = None
        self.ears: deque[float] = deque(maxlen=30)    # ~2 s of open-eye history for the baseline
        self.shapes: deque[float] = deque(maxlen=30)
        self.yaw_min, self.yaw_max = np.inf, -np.inf
        self.blinks = 0
        self._closed_since: float | None = None
        self._closed_shape_ok = True
        self.passed = False

    def baseline_ear(self) -> float | None:
        if len(self.ears) < self.config.liveness_baseline_frames:
            return None
        return float(np.median(self.ears))

    def update(self, landmarks: FaceLandmarks, now: float) -> LivenessState:
        cfg = self.config
        if self.start is None:
            self.start = now
        ear, shape, yaw = mean_ear(landmarks), face_shape(landmarks), head_yaw(landmarks)

        # --- head movement: range of nose positions seen so far ---
        self.yaw_min, self.yaw_max = min(self.yaw_min, yaw), max(self.yaw_max, yaw)
        moved = self.yaw_max - self.yaw_min >= cfg.liveness_yaw_change

        # --- blink: open -> closed (below baseline x drop) -> open again ---
        baseline = self.baseline_ear()
        if baseline is not None and baseline > 0:
            shape_baseline = float(np.median(self.shapes))
            shape_stable = abs(shape - shape_baseline) <= cfg.liveness_shape_tolerance * shape_baseline
            if ear < baseline * cfg.liveness_ear_drop:
                if self._closed_since is None:
                    self._closed_since, self._closed_shape_ok = now, shape_stable
                else:
                    self._closed_shape_ok = self._closed_shape_ok and shape_stable
            elif ear > baseline * cfg.liveness_ear_reopen:
                if self._closed_since is not None:
                    duration = now - self._closed_since
                    if duration <= cfg.liveness_max_blink_s and self._closed_shape_ok and shape_stable:
                        self.blinks += 1
                    self._closed_since = None
        # Only "open" frames feed the baseline, so blinks do not drag it down.
        if self._closed_since is None and (baseline is None or ear > baseline * cfg.liveness_ear_reopen):
            self.ears.append(ear)
            self.shapes.append(shape)

        signals = {"blink": self.blinks > 0, "movement": moved}
        if cfg.liveness_mode == "either":
            self.passed = self.passed or signals["blink"] or signals["movement"]
        else:
            self.passed = self.passed or signals[cfg.liveness_mode]

        yaw_range = 0.0 if not np.isfinite(self.yaw_max - self.yaw_min) else self.yaw_max - self.yaw_min
        if self.passed:
            return LivenessState("live", "Live person verified", self.blinks, yaw_range, ear)
        prompt = {"blink": "Please blink", "movement": "Please turn your head slightly",
                  "either": "Please blink or turn your head"}[cfg.liveness_mode]
        status = "failed" if now - self.start > cfg.liveness_timeout_s else "checking"
        return LivenessState(status, prompt, self.blinks, yaw_range, ear)
