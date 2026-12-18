"""Phase 10 tests: attendance marking, duplicate prevention (cooldown), days and timezones."""
from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import settings
from app.database import repository
from app.database.database import Database
from app.database.repository import StoredFace
from app.recognition.face_matcher import FaceMatcher
from app.services.attendance_service import AttendanceService, format_time, local_day_range
from app.services.recognition_service import RecognitionService

IST = timezone(timedelta(hours=5, minutes=30))
T0 = datetime(2026, 1, 5, 9, 42, tzinfo=IST)
CONFIG = replace(settings, attendance_cooldown_minutes=60, liveness_enabled=False, decision_frames=3,
                 log_cooldown_s=60, track_max_missing_s=1.0, track_iou_threshold=0.3)
ASHA = np.array([1, 0, 0], np.float32)
RAVI = np.array([0, 1, 0], np.float32)
STRANGER = np.array([0.38, 0, 0.925], np.float32)


@pytest.fixture
def db(tmp_path):
    database = Database(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    with database.session() as s:
        for name, emp, vec in (("Asha", "EMP001", ASHA), ("Ravi", "EMP002", RAVI)):
            repository.create_user(s, name=name, email=f"{name.lower()}@example.com", employee_id=emp,
                                   embedding=vec, model_name="fake", samples=[])
    return database


@pytest.fixture
def attendance(db):
    return AttendanceService(db, CONFIG)


def count(db) -> int:
    with db.session() as s:
        return len(repository.list_attendance(s))


# ---- timestamps ----------------------------------------------------------------------------------

def test_timestamps_round_trip_as_the_same_instant(db):
    with db.session() as s:
        repository.add_attendance(s, user_id=1, name="Asha", timestamp=T0, similarity=0.9)
    with db.session() as s:
        stored = repository.list_attendance(s)[0].timestamp
    assert stored.tzinfo is not None
    assert stored == T0                                     # same moment...
    assert stored.utcoffset() == timedelta(0)               # ...returned in UTC (04:12)


def test_naive_timestamps_are_rejected(db):
    with pytest.raises(ValueError, match="timezone-aware"):
        with db.session() as s:
            repository.add_attendance(s, user_id=1, name="Asha", timestamp=datetime(2026, 1, 5, 9, 42),
                                      similarity=0.9)


def test_format_time():
    assert format_time(T0) == T0.astimezone().strftime("%I:%M %p")
    assert format_time(datetime(2026, 1, 5, 4, 12, tzinfo=timezone.utc).astimezone(IST)).endswith(("AM", "PM"))


# ---- duplicate prevention --------------------------------------------------------------------------

def test_first_sighting_marks_attendance(attendance, db):
    result = attendance.mark(1, "Asha", 0.97, T0)
    assert result.status == "marked" and result.marked_now
    assert result.line == f"Attendance Marked {format_time(T0)}"
    with db.session() as s:
        record = repository.list_attendance(s)[0]
    assert (record.user_id, record.name, record.status, record.similarity_score) == (1, "Asha", "present", 0.97)


def test_within_cooldown_is_not_marked_again(attendance, db):
    attendance.mark(1, "Asha", 0.97, T0)
    again = attendance.mark(1, "Asha", 0.95, T0 + timedelta(minutes=59))
    assert again.status == "already_marked"
    assert again.timestamp == T0 and again.line == f"Already marked at {format_time(T0)}"
    assert count(db) == 1


def test_after_cooldown_is_marked_again(attendance, db):
    attendance.mark(1, "Asha", 0.97, T0)
    assert attendance.mark(1, "Asha", 0.96, T0 + timedelta(minutes=60)).marked_now   # boundary counts
    assert count(db) == 2


def test_clock_moving_backwards_does_not_create_a_record(attendance, db):
    attendance.mark(1, "Asha", 0.97, T0)
    assert attendance.mark(1, "Asha", 0.97, T0 - timedelta(minutes=5)).status == "already_marked"
    assert count(db) == 1


def test_users_are_independent(attendance, db):
    attendance.mark(1, "Asha", 0.97, T0)
    assert attendance.mark(2, "Ravi", 0.91, T0 + timedelta(seconds=1)).marked_now
    assert count(db) == 2


def test_cooldown_survives_restart(db):
    AttendanceService(db, CONFIG).mark(1, "Asha", 0.97, T0)
    restarted = AttendanceService(db, CONFIG)               # new service = app restarted
    assert restarted.mark(1, "Asha", 0.97, T0 + timedelta(minutes=10)).status == "already_marked"


def test_zero_cooldown_marks_every_time(db):
    svc = AttendanceService(db, replace(CONFIG, attendance_cooldown_minutes=0))
    svc.mark(1, "Asha", 0.97, T0)
    svc.mark(1, "Asha", 0.97, T0)
    assert count(db) == 2


def test_invalid_input(db, attendance):
    with pytest.raises(ValueError):
        AttendanceService(db, replace(CONFIG, attendance_cooldown_minutes=-1))
    with pytest.raises(ValueError):
        attendance.mark(1, "Asha", 0.97, datetime(2026, 1, 5, 9, 42))


def test_record_survives_user_deletion(attendance, db):
    attendance.mark(1, "Asha", 0.97, T0)
    with db.session() as s:
        repository.delete_user(s, 1)
    with db.session() as s:
        record = repository.list_attendance(s)[0]
    assert record.user_id is None and record.name == "Asha"   # history keeps the name


# ---- days, history, search -----------------------------------------------------------------------

def test_local_day_range_is_one_local_day():
    start, end = local_day_range(date(2026, 1, 5))
    assert start.astimezone().date() == date(2026, 1, 5) and start.astimezone().hour == 0
    assert timedelta(hours=23) <= end - start <= timedelta(hours=25)       # DST days are 23/25 h


def test_for_day_uses_local_days(attendance):
    day = date(2026, 1, 5)
    local = lambda h, m=0: datetime(day.year, day.month, day.day, h, m).astimezone()  # noqa: E731
    attendance.mark(1, "Asha", 0.9, local(0, 5))                         # just after local midnight
    attendance.mark(2, "Ravi", 0.9, local(23, 55))                       # just before the next one
    attendance.mark(1, "Asha", 0.9, local(0, 5) - timedelta(minutes=600))  # previous day
    records = attendance.for_day(day)
    assert [r.name for r in records] == ["Ravi", "Asha"]                 # newest first, that day only


def test_history_and_search(attendance):
    for i, (uid, name) in enumerate([(1, "Asha"), (2, "Ravi"), (1, "Asha")]):
        attendance.mark(uid, name, 0.9, T0 + timedelta(days=i))
    assert len(attendance.history()) == 3
    assert [r.name for r in attendance.history(search="ash")] == ["Asha", "Asha"]
    first_day = T0.astimezone().date()
    assert len(attendance.history(start=first_day, end=first_day)) == 1
    assert len(attendance.history(start=first_day + timedelta(days=1))) == 2


# ---- inside recognition ------------------------------------------------------------------------------

BOX_A, BOX_B = (100, 100, 120, 120), (400, 100, 120, 120)


class FakePipeline:
    """A 'frame' is a list of (box, embedding) pairs."""

    def process(self, frame):
        return [SimpleNamespace(detection=SimpleNamespace(box=box), landmarks=None, embedding=emb)
                for box, emb in frame]


def make_service(db, config=CONFIG):
    gallery = [StoredFace(1, "Asha", "EMP001", ASHA, ASHA[None, :]), StoredFace(2, "Ravi", "EMP002", RAVI, RAVI[None, :])]
    return RecognitionService(FakePipeline(), FaceMatcher(gallery, threshold=0.5), db, config)


def run(svc, frame, seconds, start=0.0, fps=10):
    out = []
    for i in range(int(seconds * fps)):
        t = start + i / fps
        out = svc.process(frame, t, T0 + timedelta(seconds=t))
    return out


def test_person_standing_in_view_is_marked_once(db):
    svc = make_service(db)
    calls = []
    original = svc.attendance.mark
    svc.attendance.mark = lambda *a, **k: calls.append(a) or original(*a, **k)
    (d,) = run(svc, [(BOX_A, ASHA)], seconds=120)                       # 2 minutes, 1200 frames
    assert d.lines == ["Asha", "Similarity: 1.00", "Access: Granted", f"Attendance Marked {format_time(T0)}"]
    assert count(db) == 1
    assert len(calls) == 1                                               # one database check, not one per frame


def test_leaving_and_returning_within_cooldown(db):
    svc = make_service(db)
    run(svc, [(BOX_A, ASHA)], seconds=5)
    run(svc, [], seconds=5, start=5)                                     # walks away (track ends)
    (d,) = run(svc, [(BOX_A, ASHA)], seconds=5, start=10)                # comes back: new track
    assert d.attendance.status == "already_marked"
    assert d.lines[-1] == f"Already marked at {format_time(T0)}"
    assert count(db) == 1


def test_standing_longer_than_cooldown_marks_again(db):
    svc = make_service(db, replace(CONFIG, attendance_cooldown_minutes=1))
    run(svc, [(BOX_A, ASHA)], seconds=130, fps=2)                        # > 2 cooldowns
    assert count(db) == 3                                                # t = 1 s, 61 s, 121 s


def test_two_people_each_marked(db):
    svc = make_service(db)
    run(svc, [(BOX_A, ASHA), (BOX_B, RAVI)], seconds=3)
    with db.session() as s:
        assert sorted(r.name for r in repository.list_attendance(s)) == ["Asha", "Ravi"]


def test_unknown_person_gets_no_attendance(db):
    (d,) = run(make_service(db), [(BOX_A, STRANGER)], seconds=3)
    assert d.status == "unknown" and d.attendance is None and count(db) == 0


def test_no_database_means_no_attendance():
    svc = RecognitionService(FakePipeline(), make_service(None).matcher, None, CONFIG)
    (d,) = run(svc, [(BOX_A, ASHA)], seconds=1)
    assert d.granted and d.attendance is None and d.lines[-1] == "Access: Granted"


def test_attendance_can_be_switched_off(db):
    svc = RecognitionService(FakePipeline(), make_service(db).matcher, db, CONFIG, mark_attendance=False)
    run(svc, [(BOX_A, ASHA)], seconds=1)
    assert count(db) == 0
