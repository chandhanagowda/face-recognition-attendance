"""Summary numbers and table rows for the dashboard (Phases 11-12).

The dashboard (Phase 12) only calls these functions; it never writes SQL itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

from app.database import repository
from app.database.database import Database
from app.services.attendance_service import local_day_range, local_time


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


# ---- table rows for the dashboard (local times, plain values) -----------------------------------

RESULT_LABELS = {"known": "Known", "unknown": "Unknown", "liveness_failed": "Liveness failed"}


def attendance_rows(records) -> list[dict]:
    """Attendance records -> rows with local date and time."""
    rows = []
    for r in records:
        ts = local_time(r.timestamp)
        rows.append({"Name": r.name, "Date": ts.strftime("%Y-%m-%d"), "Time": ts.strftime("%I:%M %p"),
                     "Similarity": round(r.similarity_score, 2), "Status": r.status.capitalize()})
    return rows


def recognition_counts(db: Database, start: date, end: date) -> dict[str, int]:
    """Number of log entries per result between two local days, both inclusive (counted in
    the database, so it is right however many rows the table shows)."""
    with db.session() as session:
        return repository.count_recognitions(session, local_day_range(start)[0], local_day_range(end)[1])


def recognition_log_rows(
    db: Database,
    result: str | None = None,
    start: date | None = None,
    end: date | None = None,
    limit: int | None = 500,
) -> list[dict]:
    """Recognition-log rows (newest first) between two local days, both inclusive.
    Names are looked up inside the session; unknown people have none."""
    lo = local_day_range(start)[0] if start else None
    hi = local_day_range(end)[1] if end else None
    with db.session() as session:
        logs = repository.list_recognition_logs(session, result, limit, start=lo, end=hi)
        rows = []
        for log in logs:
            ts = local_time(log.timestamp)
            name = log.user.name if log.user is not None else ("Unknown Person" if log.result == "unknown"
                                                                 else "(deleted user)")
            rows.append({"Date": ts.strftime("%Y-%m-%d"), "Time": ts.strftime("%I:%M:%S %p"),
                         "Result": RESULT_LABELS.get(log.result, log.result), "Name": name,
                         "Similarity": round(log.similarity_score, 2), "Reason": log.reason})
        return rows


def decision_rows(decisions) -> list[dict]:
    """Current faces in the live recognition view."""
    return [{
        "Face": d.track_id,
        "Name": d.name if d.status == "known" else ("Unknown Person" if d.status == "unknown" else "Checking..."),
        "Similarity": round(d.similarity, 2),
        "Status": d.status.capitalize(),
        "Liveness": d.liveness.capitalize(),
        "Access": d.access,
        "Attendance": d.attendance.line if d.attendance else "",
    } for d in decisions]
