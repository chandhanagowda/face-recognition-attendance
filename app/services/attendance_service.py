"""Attendance (Phase 10): mark a known AND live person present, without duplicates.

Rule: a person's attendance is marked at most once per cooldown
(settings.attendance_cooldown_minutes). The check uses their last record in the
DATABASE, so it holds even when they leave and come back (a new face track), when
two cameras/tracks see them at once, or after the app restarts. Recognition calls
this only for faces that are recognised and passed the liveness check.

    mark(user_id, name, similarity, when)
        last record within cooldown?  -> "already_marked" (nothing written)
        otherwise                     -> new row, "marked"
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Literal

from app.config import Settings, settings
from app.database import repository
from app.database.database import Database
from app.database.models import Attendance


def local_time(ts: datetime) -> datetime:
    """A stored UTC time in this computer's timezone (for display and 'today')."""
    return ts.astimezone()


def format_time(ts: datetime) -> str:
    """09:42 AM (local time)."""
    return local_time(ts).strftime("%I:%M %p")


def local_day_range(day: date) -> tuple[datetime, datetime]:
    """[start, end) of a LOCAL calendar day, as timezone-aware datetimes for querying.
    'Today' means the local day: in India, 02:00 IST on the 5th is 20:30 UTC on the 4th."""
    start = datetime.combine(day, time.min).astimezone()   # local midnight, with the local offset
    end = datetime.combine(day + timedelta(days=1), time.min).astimezone()
    return start, end


@dataclass(frozen=True)
class AttendanceResult:
    status: Literal["marked", "already_marked"]
    user_id: int
    name: str
    timestamp: datetime        # the new record's time, or the earlier record's time if already marked
    similarity: float

    @property
    def marked_now(self) -> bool:
        return self.status == "marked"

    @property
    def line(self) -> str:
        """The text shown on screen."""
        when = format_time(self.timestamp)
        return f"Attendance Marked {when}" if self.marked_now else f"Already marked at {when}"


class AttendanceService:
    def __init__(self, db: Database, config: Settings = settings) -> None:
        if config.attendance_cooldown_minutes < 0:
            raise ValueError("attendance_cooldown_minutes cannot be negative")
        self.db = db
        self.cooldown = timedelta(minutes=config.attendance_cooldown_minutes)

    def mark(self, user_id: int, name: str, similarity: float, when: datetime | None = None) -> AttendanceResult:
        """Mark attendance unless the user was already marked within the cooldown."""
        when = when or datetime.now(timezone.utc)
        if when.tzinfo is None:
            raise ValueError("`when` must be timezone-aware")
        with self.db.session() as session:
            last = repository.last_attendance(session, user_id)
            # `when < last` (clock moved back) also counts as already marked: never create a
            # record that looks earlier than one already stored.
            if last is not None and when - last.timestamp < self.cooldown:
                return AttendanceResult("already_marked", user_id, last.name, last.timestamp, last.similarity_score)
            record = repository.add_attendance(session, user_id=user_id, name=name, timestamp=when,
                                               similarity=round(float(similarity), 4))
            return AttendanceResult("marked", user_id, record.name, record.timestamp, record.similarity_score)

    def for_day(self, day: date | None = None, search: str | None = None) -> list[Attendance]:
        """Records of one local day (default: today), newest first."""
        start, end = local_day_range(day or datetime.now().date())
        with self.db.session() as session:
            return repository.list_attendance(session, start=start, end=end, search=search, limit=None)

    def history(self, start: date | None = None, end: date | None = None, search: str | None = None,
                limit: int | None = 1000) -> list[Attendance]:
        """Records between two local days (both inclusive), newest first."""
        lo = local_day_range(start)[0] if start else None
        hi = local_day_range(end)[1] if end else None
        with self.db.session() as session:
            return repository.list_attendance(session, start=lo, end=hi, search=search, limit=limit)
