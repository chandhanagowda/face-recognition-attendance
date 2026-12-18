"""Command-line demos, one per phase.

Importing this package (which `python -m demos.<name>` does first) checks the settings
and turns on logging. Each demo runs through `run_demo`, so expected problems (no
camera, failed model download, bad setting, ...) print one clear line instead of a
traceback, and unexpected ones are logged in full.
"""
from __future__ import annotations

import logging
import sys
from collections.abc import Callable

from app.errors import AppError, configure_logging

try:
    configure_logging()          # also loads the settings, which may be invalid
except AppError as exc:
    print(f"Error: {exc}", file=sys.stderr)
    sys.exit(2)

logger = logging.getLogger("demos")


def run_demo(main: Callable[[], int | None]) -> int:
    """Run a demo's main() and turn failures into an exit code."""
    from sqlalchemy.exc import SQLAlchemyError

    try:
        return main() or 0
    except AppError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        logger.exception("Database error")
        print(f"Database error: {exc.__class__.__name__}. Is another program using the database file?",
              file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
