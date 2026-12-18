"""Phase 6: user registration.

Flow:
    admin enters name, email, employee ID  ->  validate_user_info()
    camera frames  ->  RegistrationSession.add_frame()  (repeated until enough samples)
        each frame: exactly one face? -> quality OK? -> consistent with earlier samples?
                    -> waited long enough since the last sample?  -> accept
    RegistrationSession.complete()
        -> representative embedding = mean of samples, re-normalised to length 1
        -> reject if this face is already registered under someone else
        -> save user + sample embeddings (never the images)

The session does not touch the camera: it accepts frames from any source (the
webcam script, Streamlit, tests), which keeps the rules testable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from app.config import Settings, settings
from app.errors import AppError
from app.database import repository
from app.database.database import Database
from app.database.models import User
from app.recognition.face_quality import QualityReport, assess_face
from app.services.face_pipeline import FacePipeline

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
EMPLOYEE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,50}$")


class RegistrationError(AppError, ValueError):
    """Registration cannot go ahead (invalid details, duplicate, too few samples...)."""


@dataclass(frozen=True)
class UserInfo:
    name: str
    email: str
    employee_id: str


def validate_user_info(name: str, email: str, employee_id: str) -> UserInfo:
    """Clean and check the admin's input. Returns normalised values or raises
    RegistrationError listing every problem at once."""
    name = " ".join((name or "").split())
    email = (email or "").strip().lower()
    employee_id = (employee_id or "").strip()
    problems = []
    if not 2 <= len(name) <= 100:
        problems.append("Name must be 2-100 characters")
    if not EMAIL_RE.match(email) or len(email) > 254:
        problems.append("Email address is not valid")
    if not EMPLOYEE_ID_RE.match(employee_id):
        problems.append("Employee ID may only contain letters, digits, '-' and '_' (max 50)")
    if problems:
        raise RegistrationError("; ".join(problems))
    return UserInfo(name, email, employee_id)


def representative_embedding(samples: np.ndarray) -> np.ndarray:
    """Mean of the (unit-length) sample embeddings, scaled back to length 1.

    Averaging cancels out what differs between samples (small pose, expression and
    lighting changes) and keeps what they share: the person's identity. Re-normalising
    keeps it comparable with cosine similarity like every other embedding.
    """
    mean = np.asarray(samples, dtype=np.float32).mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm < 1e-6:
        raise RegistrationError("Samples are inconsistent: their average is empty")
    return (mean / norm).astype(np.float32)


@dataclass
class SampleFeedback:
    """What happened to one frame; `message` is meant to be shown to the person."""

    accepted: bool
    message: str
    samples_collected: int
    samples_needed: int
    quality: QualityReport | None = None

    @property
    def done(self) -> bool:
        return self.samples_collected >= self.samples_needed


@dataclass
class RegistrationSession:
    """Collects good face samples for one new user."""

    pipeline: FacePipeline
    user: UserInfo
    config: Settings = settings
    embeddings: list[np.ndarray] = field(default_factory=list)
    sharpness: list[float] = field(default_factory=list)
    _last_accept_time: float | None = None

    @property
    def needed(self) -> int:
        return self.config.registration_samples

    def _feedback(self, accepted: bool, message: str, quality: QualityReport | None = None) -> SampleFeedback:
        return SampleFeedback(accepted, message, len(self.embeddings), self.needed, quality)

    def add_frame(self, frame: np.ndarray, timestamp: float) -> SampleFeedback:
        """Try to take a sample from this frame. `timestamp` is in seconds
        (time.monotonic() from the caller), which keeps the timing testable."""
        if len(self.embeddings) >= self.needed:
            return self._feedback(False, "All samples collected")

        faces = self.pipeline.process(frame)
        if not faces:
            return self._feedback(False, "No face found: look at the camera")
        if len(faces) > 1:
            # Business rule: never guess which person is registering.
            return self._feedback(False, "More than one face: only the person registering should be in view")

        face = faces[0]
        quality = assess_face(face, self.config)
        if not quality.ok:
            return self._feedback(False, quality.problems[0], quality)

        if self.embeddings:
            similarity = float(face.embedding @ representative_embedding(np.stack(self.embeddings)))
            if similarity < self.config.registration_consistency:
                return self._feedback(
                    False, f"Face does not match the earlier samples ({similarity:.2f}): same person only", quality
                )
        if self._last_accept_time is not None and timestamp - self._last_accept_time < self.config.registration_interval_s:
            return self._feedback(False, "Hold on...", quality)

        self.embeddings.append(face.embedding)
        self.sharpness.append(quality.sharpness)
        self._last_accept_time = timestamp
        message = "Done!" if len(self.embeddings) >= self.needed else "Sample taken: move your head slightly"
        return self._feedback(True, message, quality)

    def complete(self, db: Database) -> User:
        """Save the user. Raises RegistrationError if anything prevents it."""
        if len(self.embeddings) < self.needed:
            raise RegistrationError(f"Only {len(self.embeddings)} of {self.needed} samples collected")
        embedding = representative_embedding(np.stack(self.embeddings))

        with db.session() as session:
            if repository.email_exists(session, self.user.email):
                raise RegistrationError(f"Email {self.user.email} is already registered")
            if repository.employee_id_exists(session, self.user.employee_id):
                raise RegistrationError(f"Employee ID {self.user.employee_id} is already registered")
            # Business rule: one face, one account. Stops the same person being
            # registered twice under different IDs (e.g. to mark attendance for both).
            for existing in repository.load_faces(session, self.pipeline.model_name):
                similarity = float(embedding @ existing.embedding)
                if similarity >= self.config.recognition_threshold:
                    raise RegistrationError(
                        f"This face is already registered as {existing.name} "
                        f"({existing.employee_id}), similarity {similarity:.2f}"
                    )
            return repository.create_user(
                session,
                name=self.user.name,
                email=self.user.email,
                employee_id=self.user.employee_id,
                embedding=embedding,
                model_name=self.pipeline.model_name,
                samples=list(zip(self.embeddings, self.sharpness)),
            )
