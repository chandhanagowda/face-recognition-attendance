"""Database tables.

How embeddings are stored (serialisation):
    An embedding is 512 float32 numbers. It is stored as raw bytes in a BLOB column:
    numpy's .tobytes() with an explicit little-endian float32 dtype ("<f4"), so the
    bytes mean the same thing on every machine. 512 x 4 bytes = 2 KB per embedding.
    The model name and dimension are stored next to it, because embeddings from
    different models live in different "spaces" and must never be compared.

    Why not JSON text? About 3x larger, slower to parse, and rounding can change values.
    Why not pickle? Unpickling data can execute code: unsafe for anything stored.

Times: every timestamp is stored in UTC and read back timezone-aware (UTCDateTime).
SQLite has no timezone type: plain DateTime silently drops the offset, so 09:42 IST
would be stored as "09:42" and later read as 09:42 UTC (5.5 hours wrong). Pages show
local time; storage stays UTC.

Privacy: no face images are stored, only embeddings (numbers that cannot easily be
turned back into a photo). Deleting a user deletes their samples (ON DELETE CASCADE).
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, LargeBinary, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

EMBEDDING_DTYPE = np.dtype("<f4")  # little-endian float32

# Allowed values (also enforced by CHECK constraints in the database itself)
RECOGNITION_RESULTS = ("known", "unknown", "liveness_failed")
ATTENDANCE_STATUSES = ("present",)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def encode_embedding(vector: np.ndarray) -> bytes:
    """1-D float vector -> bytes for a BLOB column."""
    vector = np.asarray(vector)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("An embedding must be a non-empty 1-D array of finite numbers")
    return vector.astype(EMBEDDING_DTYPE).tobytes()


def decode_embedding(data: bytes, dim: int) -> np.ndarray:
    """Bytes from the database -> float32 vector, checking the length matches."""
    if len(data) != dim * EMBEDDING_DTYPE.itemsize:
        raise ValueError(f"Stored embedding has {len(data)} bytes, expected {dim} x 4")
    return np.frombuffer(data, dtype=EMBEDDING_DTYPE).astype(np.float32)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """Store datetimes as UTC; always return them timezone-aware (UTC).
    Naive datetimes are rejected: their timezone is unknown, so storing them would be a guess."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("Timestamps must be timezone-aware (e.g. datetime.now(timezone.utc))")
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def process_result_value(self, value, dialect):
        return None if value is None else value.replace(tzinfo=timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    """A registered person and their representative face embedding."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    employee_id: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    # Mean of the sample embeddings, re-normalised to length 1 (see registration_service)
    embedding: Mapped[bytes] = mapped_column(LargeBinary)
    embedding_model: Mapped[str] = mapped_column(String(50))
    embedding_dim: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now)

    samples: Mapped[list[FaceSample]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )

    @property
    def embedding_vector(self) -> np.ndarray:
        return decode_embedding(self.embedding, self.embedding_dim)

    def __repr__(self) -> str:
        return f"User(id={self.id}, name={self.name!r}, employee_id={self.employee_id!r})"


class FaceSample(Base):
    """One registration sample's embedding (kept so recognition can also compare
    against individual samples, and so the representative can be recomputed)."""

    __tablename__ = "face_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    embedding: Mapped[bytes] = mapped_column(LargeBinary)
    sharpness: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now)

    user: Mapped[User] = relationship(back_populates="samples")

    def vector(self, dim: int) -> np.ndarray:
        return decode_embedding(self.embedding, dim)


class RecognitionLog(Base):
    """One recognition decision (known or unknown), for the dashboard and audits.

    Deliberately minimal: no face image and no embedding. For an unknown person only
    the time, the best similarity score and the reason are kept, which is enough to
    see "someone unregistered was at the camera at 09:42" without collecting their
    biometric data.
    """

    __tablename__ = "recognition_logs"
    __table_args__ = (
        # Dashboard: "unknown faces today" = filter by result, then a time range
        Index("ix_recognition_logs_result_timestamp", "result", "timestamp"),
        CheckConstraint(_in("result", RECOGNITION_RESULTS), name="ck_recognition_logs_result"),
        CheckConstraint("similarity_score BETWEEN -1 AND 1", name="ck_recognition_logs_similarity"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # NULL for unknown people; SET NULL keeps the log if the user is later deleted
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime(), index=True)  # when the face was seen
    similarity_score: Mapped[float] = mapped_column(Float)
    result: Mapped[str] = mapped_column(String(20))   # "known", "unknown" or "liveness_failed"
    reason: Mapped[str] = mapped_column(String(100), default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now)  # when the row was written

    user: Mapped[User | None] = relationship()


class Attendance(Base):
    """One attendance record: a known AND live person was seen (Phase 10).

    Date and time are both in `timestamp` (UTC; shown in local time), so they can never
    disagree. `name` is a copy taken at marking time: attendance is a history record,
    so it must still say who attended if the user is renamed or deleted later
    (deleting a user sets user_id to NULL but keeps the record).
    Like the recognition log, no image and no embedding are stored.
    """

    __tablename__ = "attendance"
    __table_args__ = (
        # The duplicate check runs "this user's latest record" on every new visit:
        # one index on (user_id, timestamp) answers it without scanning the table.
        Index("ix_attendance_user_id_timestamp", "user_id", "timestamp"),
        CheckConstraint(_in("status", ATTENDANCE_STATUSES), name="ck_attendance_status"),
        CheckConstraint("similarity_score BETWEEN -1 AND 1", name="ck_attendance_similarity"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    name: Mapped[str] = mapped_column(String(100))
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime(), index=True)
    similarity_score: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(20), default="present")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now)

    user: Mapped[User | None] = relationship()

    def __repr__(self) -> str:
        return f"Attendance(id={self.id}, name={self.name!r}, timestamp={self.timestamp:%Y-%m-%d %H:%M})"
