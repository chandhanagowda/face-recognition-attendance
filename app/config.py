"""Central configuration.

Every tunable value lives here and can be overridden with an environment variable
(or a local .env file), so nothing is hard-coded inside the modules. Later phases
add their own settings here (recognition threshold, liveness and attendance
cooldown), each with an explanation of how its default was chosen.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")  # optional; .env is gitignored


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    try:
        return int(value) if value not in (None, "") else default
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {value!r}") from exc


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    try:
        return float(value) if value not in (None, "") else default
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {value!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Application settings. Frozen so nothing can change them at runtime by accident."""

    # Paths
    models_dir: Path = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models"))
    data_dir: Path = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))

    # Database (SQLite file by default; any SQLAlchemy URL works)
    database_url: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{(PROJECT_ROOT / 'data' / 'attendance.db').as_posix()}"
    )

    # Camera: 0 is the built-in webcam; use 1, 2, ... for external cameras
    camera_index: int = _env_int("CAMERA_INDEX", 0)
    frame_width: int = _env_int("FRAME_WIDTH", 640)
    frame_height: int = _env_int("FRAME_HEIGHT", 480)

    # --- Face detection (Phase 2) ---
    # "yunet" (default, CNN-based) or "haar" (classic fallback, no download needed).
    face_detector: str = os.getenv("FACE_DETECTOR", "yunet")
    # YuNet gives every candidate box a confidence score from 0 to 1. Real, clearly
    # visible faces typically score 0.9+, while false detections (patterns in the
    # background) score lower. 0.8 keeps slightly turned or dimly lit faces while
    # rejecting most false detections. Raise it if you see boxes on non-faces.
    face_detection_threshold: float = _env_float("FACE_DETECTION_THRESHOLD", 0.8)
    # Faces smaller than this (in pixels) are ignored: they are too far away to give the
    # recognition model enough detail (it works on 160x160 images).
    min_face_size: int = _env_int("MIN_FACE_SIZE", 40)

    # --- Facial landmarks (Phase 3) ---
    # MediaPipe's own confidence that the crop really contains a face before it places
    # landmarks. 0.5 is MediaPipe's documented default; YuNet has already filtered out
    # non-faces at 0.8, so this only needs to reject clearly bad crops.
    landmark_min_confidence: float = _env_float("LANDMARK_MIN_CONFIDENCE", 0.5)
    # Extra space around the YuNet box when cropping for the landmark model: the model
    # needs to see the whole head outline (jaw, forehead) to place the points accurately.
    landmark_crop_margin: float = _env_float("LANDMARK_CROP_MARGIN", 0.25)

    # --- Face alignment (Phase 4) ---
    # Size of the aligned face image. 160x160 is the input size of FaceNet models (Phase 5).
    aligned_face_size: int = _env_int("ALIGNED_FACE_SIZE", 160)
    # Where the eyes are placed in the aligned image, as fractions of its size.
    # 0.35 puts the eyes 30% of the width apart (0.35 -> 0.65), and 0.40 puts them a bit
    # above the middle, which leaves room for the forehead above and the chin below,
    # so the whole face fits, similar to the crops FaceNet models are trained on.
    aligned_eye_x: float = _env_float("ALIGNED_EYE_X", 0.35)
    aligned_eye_y: float = _env_float("ALIGNED_EYE_Y", 0.40)

    # --- Face embeddings (Phase 5) ---
    # Which pretrained FaceNet weights to use ("facenet128" or "facenet512") and how to
    # normalise pixels for it. Chosen by measurement on the 1,000 LFW test pairs through
    # the full pipeline (evaluation/RESULTS.md): facenet512 + minus_one_to_one scored
    # best (ROC AUC 0.9987, 99.2% accuracy). Normalisation must match how the weights
    # were trained: the same 512-d model drops to 97.3% with "standardize".
    # Use "standardize" if you switch to facenet128 (its best setting: 98.8%).
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "facenet512")
    embedding_normalization: str = os.getenv("EMBEDDING_NORMALIZATION", "minus_one_to_one")

    log_level: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()
