"""Database operations (kept out of the services so SQL lives in one place)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.models import (
    RECOGNITION_RESULTS,
    Attendance,
    FaceSample,
    RecognitionLog,
    User,
    encode_embedding,
)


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
    if result not in RECOGNITION_RESULTS:
        raise ValueError("result must be 'known', 'unknown' or 'liveness_failed'")
    if (result != "unknown") != (user_id is not None):
        raise ValueError("A known or liveness_failed result needs a user_id; an unknown result must not have one")
    log = RecognitionLog(user_id=user_id, timestamp=timestamp, similarity_score=float(similarity),
                         result=result, reason=reason)
    session.add(log)
    session.flush()
    return log


def list_recognition_logs(
    session: Session,
    result: str | None = None,
    limit: int | None = 100,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> list[RecognitionLog]:
    """Newest first; optionally one result type and a time range (`start` inclusive, `end` exclusive)."""
    query = select(RecognitionLog)
    if result:
        query = query.where(RecognitionLog.result == result)
    if start is not None:
        query = query.where(RecognitionLog.timestamp >= start)
    if end is not None:
        query = query.where(RecognitionLog.timestamp < end)
    query = query.order_by(RecognitionLog.timestamp.desc(), RecognitionLog.id.desc())
    if limit is not None:
        query = query.limit(limit)
    return list(session.scalars(query))


def count_recognitions(session: Session, start: datetime, end: datetime) -> dict[str, int]:
    """Number of recognition-log entries per result in [start, end), every result present (0 if none)."""
    rows = session.execute(
        select(RecognitionLog.result, func.count())
        .where(RecognitionLog.timestamp >= start, RecognitionLog.timestamp < end)
        .group_by(RecognitionLog.result)
    ).all()
    counts = dict.fromkeys(RECOGNITION_RESULTS, 0)
    counts.update({result: n for result, n in rows})
    return counts



def add_attendance(session: Session, *, user_id: int, name: str, timestamp: datetime, similarity: float,
                   status: str = "present") -> Attendance:
    if timestamp.tzinfo is None:
        raise ValueError("Attendance timestamp must be timezone-aware")
    record =Attendance(user_id=user_id, name=name, timestamp=timestamp, similarity_score=float(similarity),
                        status=status)
    session.add(record)
    session.flush()
    return record


def last_attendance(session: Session, user_id: int) -> Attendance | None:
    """The user's most recent attendance record (used for the duplicate check)."""
    query = (select(Attendance).where(Attendance.user_id == user_id)
             .order_by(Attendance.timestamp.desc(), Attendance.id.desc()).limit(1))
    return session.scalar(query)


def list_attendance(
    session: Session,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    user_id: int | None = None,
    search: str | None = None,
    limit: int | None = 1000,
) -> list[Attendance]:
    """Newest first. `start` inclusive, `end` exclusive (timezone-aware); `search` matches
    the name case-insensitively."""
    query = select(Attendance)
    if start is not None:
        query = query.where(Attendance.timestamp >= start)
    if end is not None:
        query = query.where(Attendance.timestamp < end)
    if user_id is not None:
        query = query.where(Attendance.user_id == user_id)
    if search:
        query = query.where(func.lower(Attendance.name).contains(search.strip().lower()))
    query = query.order_by(Attendance.timestamp.desc(), Attendance.id.desc())
    if limit is not None:
        query = query.limit(limit)
    return list(session.scalars(query))


def count_users(session: Session) -> int:
    return session.scalar(select(func.count()).select_from(User))


def attendance_summary(session: Session, start: datetime, end: datetime) -> tuple[int, int]:
    """(records, distinct people) marked in [start, end)."""
    records, people = session.execute(
        select(func.count(), func.count(func.distinct(Attendance.user_id)))
        .where(Attendance.timestamp >= start, Attendance.timestamp < end)
    ).one()
    return records, people


def users_without_attendance(session: Session, start: datetime, end: datetime) -> list[User]:
    """Registered users with no attendance record in [start, end) ("absent today")."""
    present = select(Attendance.user_id).where(
        Attendance.timestamp >= start, Attendance.timestamp < end, Attendance.user_id.is_not(None)
    )
    return list(session.scalars(select(User).where(User.id.not_in(present)).order_by(User.name)))
