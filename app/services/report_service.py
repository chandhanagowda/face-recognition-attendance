"""Summary numbers for the dashboard (Phase 11).

The dashboard (Phase 12) only calls these functions; it never writes SQL itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

from app.database import repository
from app.database.database import Database
from app.services.attendance_service import local_day_range


@dataclass(frozen=True)
class DashboardStats:
    day: date
    total_users: int
    present: int                 # distinct people with attendance that day
    attendance_records: int      # records that day (> present if the cooldown allowed repeats)
    known: int                   # recognition-log entries that day, by result
    unknown: int
    liveness_failed: int
    absent: list[str] = field(default_factory=list)   # registered users not marked that day

    @property
    def attendance_rate(self) -> float:
        """Share of registered users marked present (0 when nobody is registered)."""
        return self.present / self.total_users if self.total_users else 0.0


def dashboard_stats(db: Database, day: date | None = None) -> DashboardStats:
    """Numbers for one local day (default: today)."""
    day = day or datetime.now().date()
    start, end = local_day_range(day)
    with db.session() as session:
        records, present = repository.attendance_summary(session, start, end)
        counts = repository.count_recognitions(session, start, end)
        return DashboardStats(
            day=day,
            total_users=repository.count_users(session),
            present=present,
            attendance_records=records,
            known=counts["known"],
            unknown=counts["unknown"],
            liveness_failed=counts["liveness_failed"],
            absent=[u.name for u in repository.users_without_attendance(session, start, end)],
        )
