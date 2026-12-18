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

from app.errors import ConfigError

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
    # Images larger than this (longest side, pixels) are scaled down for DETECTION only;
    # boxes are mapped back and everything else uses the full image. Measured: faces
    # filling a 960 px photo score only 0.69-0.81 at full size (one fell below 0.8 and
    # was missed) but 0.90-0.96 at 640 px; webcam frames (640x480) are unaffected.
    # 0 = never scale.
    detection_max_side: int = _env_int("DETECTION_MAX_SIDE", 640)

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

    # --- Recognition threshold (Phase 7) ---
    # Two faces whose embeddings have cosine similarity >= this are the same person.
    # Chosen on 5,990 LFW pairs (evaluation/RESULTS.md). The most ACCURATE threshold is
    # ~0.44, but 0.50 is used because false accepts matter more than false rejects:
    #   0.45 -> 0.27% false accepts, 1.0% false rejects
    #   0.50 -> 0.07% false accepts, 2.1% false rejects   (4x fewer strangers let in)
    #   0.55 -> 0.07% false accepts, 4.5% false rejects   (no gain, twice the rejects)
    # A stranger is compared with EVERY user (1:N), so per-pair false accepts add up
    # with the number of users. A false reject only costs another camera frame.
    recognition_threshold: float = _env_float("RECOGNITION_THRESHOLD", 0.5)
    # If the best two users are both above the threshold and closer than this, the face
    # is reported as Unknown instead of guessing between them. A safety design choice
    # (not a measured value): with distinct registered people this case should be rare.
    recognition_ambiguity_margin: float = _env_float("RECOGNITION_AMBIGUITY_MARGIN", 0.05)

    # --- Decisions over time and unknown-person handling (Phase 8) ---
    # A face is followed across frames by how much its box overlaps the previous one
    # (IoU, intersection over union). Webcam faces move only a little between frames at
    # ~15 fps, so 0.3 overlap reliably means "the same face".
    track_iou_threshold: float = _env_float("TRACK_IOU_THRESHOLD", 0.3)
    # A track is forgotten when its face has not been seen for this long.
    track_max_missing_s: float = _env_float("TRACK_MAX_MISSING_S", 1.0)
    # Decide Known/Unknown only when this many consecutive frames agree (~0.2 s at 15 fps).
    # One bad frame then cannot flip a decision. (Frames of one person are correlated, so
    # this mostly removes flicker; it does not multiply the false-accept rate down.)
    decision_frames: int = _env_int("DECISION_FRAMES", 3)
    # Write at most one recognition-log row per tracked face per this many seconds, so a
    # person standing in view does not create a row every frame.
    log_cooldown_s: float = _env_float("LOG_COOLDOWN_S", 60)

    # --- Attendance (Phase 10) ---
    # After a person's attendance is marked, it is not marked again for this many minutes.
    # Checked against the DATABASE (their last record), not memory, so it still holds when
    # they walk away and come back, or the app restarts. 60 = at most one record per hour
    # (a door camera sees people come and go all day); 720 or more = roughly once per working day.
    attendance_cooldown_minutes: float = _env_float("ATTENDANCE_COOLDOWN_MINUTES", 60)

    # --- Basic liveness (Phase 9) --- NOT production-grade anti-spoofing.
    liveness_enabled: bool = os.getenv("LIVENESS_ENABLED", "true").lower() in ("1", "true", "yes")
    # Which signal proves a live person: "blink", "movement" or "either".
    liveness_mode: str = os.getenv("LIVENESS_MODE", "either")
    # Blink = Eye Aspect Ratio falls below this fraction of the person's own open-eye
    # baseline, then recovers. Open eyes measured ~0.31 on the test photo; tipping a
    # printed photo backwards lowered EAR by at most 21% (to 0.79x), so 0.65x needs a
    # genuine eyelid closure. (Typical closed-eye EAR is well under half the open value;
    # this is from the EAR literature, not measured here: the webcam was unavailable.)
    liveness_ear_drop: float = _env_float("LIVENESS_EAR_DROP", 0.65)
    liveness_ear_reopen: float = _env_float("LIVENESS_EAR_REOPEN", 0.85)
    # A blink lasts ~0.1-0.4 s; allow up to 1 s for a deliberate slow blink.
    liveness_max_blink_s: float = _env_float("LIVENESS_MAX_BLINK_S", 1.0)
    # Guard against tipping a photo: a real blink changes only the eyes, so the face's
    # height-to-eye-distance shape must stay within 10% of its baseline. Tipping a photo
    # changed it by 11-27% in testing.
    liveness_shape_tolerance: float = _env_float("LIVENESS_SHAPE_TOLERANCE", 0.10)
    # Head movement = the nose's position along the eye line changes by this much. Moving,
    # tilting or turning a flat photo changed it by at most 0.025 in testing; 0.08 is ~3x
    # that. Geometrically about an 11-degree head turn (estimate, not measured on video).
    liveness_yaw_change: float = _env_float("LIVENESS_YAW_CHANGE", 0.08)
    # Frames needed to learn the person's open-eye baseline before blinks can be judged.
    liveness_baseline_frames: int = _env_int("LIVENESS_BASELINE_FRAMES", 5)
    # People blink every ~3-4 s on average, so 5 s gives most a natural blink; after that
    # the screen asks them to blink (they can still pass later).
    liveness_timeout_s: float = _env_float("LIVENESS_TIMEOUT_S", 5.0)

    # --- Registration (Phase 6) ---
    # Several samples cover small changes in pose and expression; 5 takes ~3 seconds.
    registration_samples: int = _env_int("REGISTRATION_SAMPLES", 5)
    # Minimum time between accepted samples, so they are not near-identical frames.
    registration_interval_s: float = _env_float("REGISTRATION_INTERVAL_S", 0.5)
    # Quality gates for a registration sample. Measured on the test photo (Phase 6 notes):
    # * sharpness (contrast-normalised Laplacian variance): sharp = 8.9; below 1.0 the
    #   embedding drops under ~0.95 similarity to the sharp photo; at 0.3 it falls to 0.56.
    registration_min_sharpness: float = _env_float("REGISTRATION_MIN_SHARPNESS", 1.0)
    # * eye distance in the camera frame: alignment scales the face so the eyes are 48 px
    #   apart; below 30 px that means enlarging the face by more than 1.6x (blurry input).
    registration_min_eye_distance: float = _env_float("REGISTRATION_MIN_EYE_DISTANCE", 30)
    # * mean brightness of the face (0-255): outside this range the camera is too dark
    #   (sensor noise) or overexposed (details clipped to white).
    registration_min_brightness: float = _env_float("REGISTRATION_MIN_BRIGHTNESS", 40)
    registration_max_brightness: float = _env_float("REGISTRATION_MAX_BRIGHTNESS", 220)
    # * head pose. Roll (tilt) is corrected by alignment but large tilts make landmarks
    #   less reliable. Yaw (turning left/right) cannot be corrected: the nose position
    #   between the eyes is 0.5 for a frontal face; 0.3-0.7 allows a modest turn.
    registration_max_roll: float = _env_float("REGISTRATION_MAX_ROLL", 25)
    registration_yaw_min: float = _env_float("REGISTRATION_YAW_MIN", 0.3)
    registration_yaw_max: float = _env_float("REGISTRATION_YAW_MAX", 0.7)
    # * consistency: every sample must match the samples collected so far at least this
    #   well. Different photos of the same person average 0.78 on LFW (often years apart);
    #   darkened/blurred copies of one photo stay at 0.91+; different people average 0.04.
    #   0.6 catches a different person stepping in mid-registration while tolerating
    #   normal changes in pose and expression.
    registration_consistency: float = _env_float("REGISTRATION_CONSISTENCY", 0.6)

    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()

    def __post_init__(self) -> None:
        """Check every value once, at start-up, and report all problems together.
        A wrong value in .env should stop the app with a clear message, not cause odd
        behaviour later (e.g. a threshold of 5 would silently make everyone Unknown)."""
        problems = []

        def check(ok: bool, name: str, rule: str) -> None:
            if not ok:
                problems.append(f"{name.upper()}={getattr(self, name)!r}: {rule}")

        def between(name: str, lo: float, hi: float) -> None:
            check(lo <= getattr(self, name) <= hi, name, f"must be between {lo} and {hi}")

        def at_least(name: str, lo: float) -> None:
            check(getattr(self, name) >= lo, name, f"must be at least {lo}")

        def one_of(name: str, *options: str) -> None:
            check(getattr(self, name) in options, name, f"must be one of {', '.join(options)}")

        at_least("camera_index", 0)
        at_least("frame_width", 160)
        at_least("frame_height", 120)
        one_of("face_detector", "yunet", "haar")
        between("face_detection_threshold", 0, 1)
        at_least("min_face_size", 1)
        at_least("detection_max_side", 0)
        between("landmark_min_confidence", 0, 1)
        between("landmark_crop_margin", 0, 1)
        at_least("aligned_face_size", 32)
        between("aligned_eye_x", 0.05, 0.45)
        between("aligned_eye_y", 0.05, 0.95)
        between("recognition_threshold", -1, 1)
        between("recognition_ambiguity_margin", 0, 1)
        between("track_iou_threshold", 0, 1)
        at_least("track_max_missing_s", 0)
        at_least("decision_frames", 1)
        at_least("log_cooldown_s", 0)
        at_least("attendance_cooldown_minutes", 0)
        one_of("liveness_mode", "blink", "movement", "either")
        between("liveness_ear_drop", 0, 1)
        between("liveness_ear_reopen", 0, 1)
        check(self.liveness_ear_drop < self.liveness_ear_reopen, "liveness_ear_drop",
              "must be below LIVENESS_EAR_REOPEN (eyes must close further than they reopen)")
        at_least("liveness_max_blink_s", 0.1)
        between("liveness_shape_tolerance", 0, 1)
        between("liveness_yaw_change", 0, 1)
        at_least("liveness_baseline_frames", 1)
        at_least("liveness_timeout_s", 0)
        at_least("registration_samples", 1)
        at_least("registration_interval_s", 0)
        at_least("registration_min_sharpness", 0)
        at_least("registration_min_eye_distance", 0)
        between("registration_min_brightness", 0, 255)
        between("registration_max_brightness", 0, 255)
        check(self.registration_min_brightness < self.registration_max_brightness, "registration_min_brightness",
              "must be below REGISTRATION_MAX_BRIGHTNESS")
        between("registration_max_roll", 0, 90)
        between("registration_yaw_min", 0, 1)
        between("registration_yaw_max", 0, 1)
        check(self.registration_yaw_min < self.registration_yaw_max, "registration_yaw_min",
              "must be below REGISTRATION_YAW_MAX")
        between("registration_consistency", -1, 1)
        one_of("log_level", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
        if problems:
            raise ConfigError("Invalid settings (check your .env file):\n  " + "\n  ".join(problems))


settings = Settings()
