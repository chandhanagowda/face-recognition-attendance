"""Register people from photo files instead of the webcam (demo data, testing).

Run:  python -m demos.register_from_photos data/demo_faces/people.json --database sqlite:///data/demo.db

people.json is a list of {"photo", "name", "email", "employee_id"} (photo paths are
relative to the JSON file). Each photo goes through the SAME registration as the
webcam: quality gates, consistency, duplicate email / employee ID / face checks.
A webcam gives slightly different frames; a photo is one frame, so each sample is
the photo with a small change in brightness and position (like camera frames).
People already registered (same email) are skipped, so the command can be re-run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from app.config import settings
from app.database import repository
from app.database.database import Database
from app.services.face_pipeline import FacePipeline
from app.services.registration_service import RegistrationError, RegistrationSession, validate_user_info
from demos import run_demo

MAX_FRAMES = 20


def camera_like_frames(photo: np.ndarray, count: int):
    """`count` versions of the photo with small brightness and position changes."""
    rng = np.random.default_rng(0)
    for _ in range(count):
        gain = rng.uniform(0.92, 1.08)
        dx, dy = rng.integers(-3, 4, size=2)
        shifted = cv2.warpAffine(photo, np.float32([[1, 0, dx], [0, 1, dy]]), (photo.shape[1], photo.shape[0]),
                                 borderMode=cv2.BORDER_REPLICATE)
        yield np.clip(shifted.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def register(pipeline: FacePipeline, db: Database, person: dict, folder: Path) -> str:
    user = validate_user_info(person["name"], person["email"], person["employee_id"])
    with db.session() as s:
        if repository.email_exists(s, user.email):
            return "already registered"
    photo = cv2.imread(str(folder / person["photo"]))
    if photo is None:
        raise RegistrationError(f"Cannot read {person['photo']}")
    session = RegistrationSession(pipeline, user)
    feedback = None
    for i, frame in enumerate(camera_like_frames(photo, MAX_FRAMES)):
        feedback = session.add_frame(frame, timestamp=i * (settings.registration_interval_s + 0.1))
        if feedback.done:
            break
    if feedback is None or not feedback.done:
        raise RegistrationError(f"Not enough good samples: {feedback.message if feedback else 'no frames'}")
    saved = session.complete(db)
    return f"registered as id {saved.id} ({len(session.embeddings)} samples)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Register people from photos")
    parser.add_argument("people", type=Path, help="JSON list of people")
    parser.add_argument("--database", help="SQLAlchemy URL (default: DATABASE_URL / data/attendance.db)")
    args = parser.parse_args()

    people = json.loads(args.people.read_text(encoding="utf-8"))
    db = Database(args.database)
    print(f"Database: {db.engine.url}")
    failures = 0
    with FacePipeline() as pipeline:
        for person in people:
            try:
                result = register(pipeline, db, person, args.people.parent)
            except RegistrationError as exc:
                result, failures = f"FAILED: {exc}", failures + 1
            print(f"  {person['name']:<20} {person['employee_id']:<8} {result}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run_demo(main))
