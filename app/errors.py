"""Error types and logging set-up shared by the whole project (Phase 13).

Two kinds of failure:
    AppError        EXPECTED problems the user can fix: no camera, model download failed,
                    bad setting, old database file, invalid registration details.
                    Shown as a short message, no traceback.
    anything else   a bug: logged with its full traceback so it can be fixed.

Every specific error (CameraError, ModelDownloadError, ...) is a subclass of AppError,
so the dashboard and the demos need one `except AppError` instead of a list.
"""
from __future__ import annotations

import logging


class AppError(Exception):
    """An expected failure whose message tells the user what to do."""


class ConfigError(AppError, ValueError):
    """A setting (usually from .env) has a value the system cannot work with."""


LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def configure_logging(level: str | None = None) -> None:
    """Send log messages (model downloads, fallbacks, errors) to the console at LOG_LEVEL."""
    if level is None:
        from app.config import settings

        level = settings.log_level
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S")
    logging.getLogger().setLevel(level)
