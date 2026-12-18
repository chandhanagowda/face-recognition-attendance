"""Phase 11 tests: schema setup, constraints, indexes and dashboard numbers."""
from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from app.database import repository
from app.database.database import SCHEMA_VERSION, Database, SchemaError, schema_version
from app.database.models import Attendance, RecognitionLog
from app.services.report_service import dashboard_stats

DAY = date(2026, 1, 5)


def at(hour: int, minute: int = 0, day: date = DAY) -> datetime:
    """A local time on a day, timezone-aware."""
    return datetime(day.year, day.month, day.day, hour, minute).astimezone()


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def db(db_path):
    database = Database(f"sqlite:///{db_path.as_posix()}")
    with database.session() as s:
        for i, name in enumerate(["Asha", "Ravi", "Meena"], start=1):
            repository.create_user(s, name=name, email=f"{name.lower()}@example.com", employee_id=f"EMP00{i}",
                                   embedding=np.eye(3, dtype=np.float32)[i - 1], model_name="fake", samples=[])
    return database


# ---- schema ------------------------------------------------------------------------------------

def test_all_tables_exist(db):
    assert set(inspect(db.engine).get_table_names()) >= {"users", "face_samples", "recognition_logs", "attendance"}


def test_lookup_indexes_exist(db):
    names = {i["name"] for t in ("attendance", "recognition_logs") for i in inspect(db.engine).get_indexes(t)}
    assert {"ix_attendance_user_id_timestamp", "ix_recognition_logs_result_timestamp"} <= names


def test_duplicate_check_uses_the_index(db):
    with db.engine.connect() as conn:
        plan = conn.execute(text(
            "EXPLAIN QUERY PLAN SELECT * FROM attendance WHERE user_id = 1 ORDER BY timestamp DESC LIMIT 1"
        )).all()
    assert "ix_attendance_user_id_timestamp" in " ".join(str(row) for row in plan)


def test_schema_version_and_sqlite_settings(db):
    assert schema_version(db.engine) == SCHEMA_VERSION
    with db.engine.connect() as conn:
        assert conn.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1
        assert conn.execute(text("PRAGMA busy_timeout")).scalar() == 5000


def test_reopening_keeps_data(db, db_path):
    again = Database(f"sqlite:///{db_path.as_posix()}")
    with again.session() as s:
        assert repository.count_users(s) == 3


def test_missing_index_is_added_to_existing_database(db, db_path):
    db.engine.dispose()
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP INDEX ix_attendance_user_id_timestamp")
    reopened = Database(f"sqlite:///{db_path.as_posix()}")
    assert "ix_attendance_user_id_timestamp" in {i["name"] for i in inspect(reopened.engine).get_indexes("attendance")}


def test_old_database_missing_a_column_fails_clearly(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:   # an "older" recognition_logs table without `reason`
        conn.execute("CREATE TABLE recognition_logs (id INTEGER PRIMARY KEY, user_id INTEGER, timestamp DATETIME,"
                     " similarity_score FLOAT, result VARCHAR(20), created_at DATETIME)")
    with pytest.raises(SchemaError, match="recognition_logs: missing reason"):
        Database(f"sqlite:///{path.as_posix()}")


# ---- constraints (enforced by the database itself, even if the repository is bypassed) ----------------

@pytest.mark.parametrize("row", [
    RecognitionLog(user_id=None, timestamp=at(9), similarity_score=0.3, result="maybe"),
    RecognitionLog(user_id=None, timestamp=at(9), similarity_score=1.5, result="unknown"),
    Attendance(user_id=1, name="Asha", timestamp=at(9), similarity_score=0.9, status="late"),
    Attendance(user_id=1, name="Asha", timestamp=at(9), similarity_score=-2.0, status="present"),
    Attendance(user_id=99, name="Ghost", timestamp=at(9), similarity_score=0.9, status="present"),  # no such user
])
def test_invalid_rows_are_rejected(db, row):
    with pytest.raises(IntegrityError):
        with db.session() as s:
            s.add(row)


def test_deleting_user_keeps_logs_and_attendance(db):
    with db.session() as s:
        repository.add_recognition_log(s, user_id=1, timestamp=at(9), similarity=0.9, result="known")
        repository.add_attendance(s, user_id=1, name="Asha", timestamp=at(9), similarity=0.9)
        repository.delete_user(s, 1)
    with db.session() as s:
        assert repository.list_recognition_logs(s)[0].user_id is None
        assert repository.list_attendance(s)[0].name == "Asha"


# ---- dashboard queries --------------------------------------------------------------------------

@pytest.fixture
def busy_day(db):
    with db.session() as s:
        repository.add_attendance(s, user_id=1, name="Asha", timestamp=at(9), similarity=0.95)
        repository.add_attendance(s, user_id=1, name="Asha", timestamp=at(14), similarity=0.93)   # after cooldown
        repository.add_attendance(s, user_id=2, name="Ravi", timestamp=at(10), similarity=0.88)
        repository.add_attendance(s, user_id=3, name="Meena", timestamp=at(10, day=DAY - timedelta(days=1)),
                                  similarity=0.9)                                                    # yesterday
        for result, uid, hour in [("known", 1, 9), ("known", 2, 10), ("unknown", None, 11),
                                  ("unknown", None, 12), ("liveness_failed", 3, 13)]:
            repository.add_recognition_log(s, user_id=uid, timestamp=at(hour), similarity=0.5, result=result)
    return db


def test_dashboard_stats(busy_day):
    stats = dashboard_stats(busy_day, DAY)
    assert (stats.total_users, stats.present, stats.attendance_records) == (3, 2, 3)
    assert (stats.known, stats.unknown, stats.liveness_failed) == (2, 2, 1)
    assert stats.absent == ["Meena"]
    assert stats.attendance_rate == pytest.approx(2 / 3)


def test_dashboard_stats_empty_day(db):
    stats = dashboard_stats(db, DAY)
    assert (stats.present, stats.attendance_records, stats.known, stats.unknown) == (0, 0, 0, 0)
    assert stats.absent == ["Asha", "Meena", "Ravi"]


def test_dashboard_stats_with_no_users(tmp_path):
    stats = dashboard_stats(Database(f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"), DAY)
    assert stats.total_users == 0 and stats.attendance_rate == 0.0


def test_recognition_logs_filtered_by_time(busy_day):
    start, end = at(10), at(12)
    with busy_day.session() as s:
        logs = repository.list_recognition_logs(s, start=start, end=end, limit=None)
        unknown = repository.list_recognition_logs(s, result="unknown")
    assert [log.result for log in logs] == ["unknown", "known"]       # 11:00 and 10:00, newest first
    assert len(unknown) == 2
