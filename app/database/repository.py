"""User database operations (kept out of the services so SQL lives in one place)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.models import FaceSample, RecognitionLog, User, encode_embedding


@dataclass(frozen=True)
class StoredFace:
    """What recognition needs about a user, detached from the database session."""

    user_id: int
    name: str
    employee_id: str
    embedding: np.ndarray        # representative embedding (length 1)
    samples: np.ndarray          # (n_samples, dim) individual sample embeddings


def create_user(
    session: Session,
    *,
    name: str,
    email: str,
    employee_id: str,
    embedding: np.ndarray,
    model_name: str,
    samples: list[tuple[np.ndarray, float]],
) -> User:
    """Insert a user with their representative embedding and sample embeddings."""
    user = User(
        name=name,
        email=email,
        employee_id=employee_id,
        embedding=encode_embedding(embedding),
        embedding_model=model_name,
        embedding_dim=int(embedding.shape[0]),
        samples=[FaceSample(embedding=encode_embedding(vec), sharpness=float(sharp)) for vec, sharp in samples],
    )
    session.add(user)
    session.flush()  # assigns user.id (and raises on duplicate email/employee ID) now
    return user


def email_exists(session: Session, email: str) -> bool:
    return session.scalar(select(func.count()).where(func.lower(User.email) == email.lower())) > 0


def employee_id_exists(session: Session, employee_id: str) -> bool:
    return session.scalar(select(func.count()).where(User.employee_id == employee_id)) > 0


def list_users(session: Session) -> list[User]:
    return list(session.scalars(select(User).order_by(User.name)))


def get_user(session: Session, user_id: int) -> User | None:
    return session.get(User, user_id)


def delete_user(session: Session, user_id: int) -> bool:
    """Delete a user and (by cascade) all their face samples. Returns False if not found."""
    user = session.get(User, user_id)
    if user is None:
        return False
    session.delete(user)
    return True


def load_faces(session: Session, model_name: str) -> list[StoredFace]:
    """All users' embeddings for one model. Embeddings from another model are skipped:
    they live in a different embedding space and cannot be compared."""
    users = session.scalars(select(User).where(User.embedding_model == model_name)).all()
    faces = []
    for user in users:
        samples = np.stack([s.vector(user.embedding_dim) for s in user.samples]) if user.samples else \
            user.embedding_vector[None, :]
        faces.append(StoredFace(user.id, user.name, user.employee_id, user.embedding_vector, samples))
    return faces


def add_recognition_log(
    session: Session, *, user_id: int | None, timestamp, similarity: float, result: str, reason: str = ""
) -> RecognitionLog:
    if result not in ("known", "unknown", "liveness_failed"):
        raise ValueError("result must be 'known', 'unknown' or 'liveness_failed'")
    if (result != "unknown") != (user_id is not None):
        raise ValueError("A known or liveness_failed result needs a user_id; an unknown result must not have one")
    log = RecognitionLog(user_id=user_id, timestamp=timestamp, similarity_score=float(similarity),
                         result=result, reason=reason)
    session.add(log)
    session.flush()
    return log


def list_recognition_logs(session: Session, result: str | None = None, limit: int = 100) -> list[RecognitionLog]:
    """Newest first; optionally only 'known' or 'unknown'."""
    query = select(RecognitionLog)
    if result:
        query = query.where(RecognitionLog.result == result)
    query = query.order_by(RecognitionLog.timestamp.desc(), RecognitionLog.id.desc()).limit(limit)
    return list(session.scalars(query))
