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

    log_level: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()
