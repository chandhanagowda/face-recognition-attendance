"""Phase 8 tests: tracking, stable decisions, unknown-person display and logging."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import inspect

from app.config import settings
from app.database import repository
from app.database.database import Database
from app.database.repository import StoredFace
from app.recognition.face_matcher import FaceMatcher, MatchResult
from app.services.face_tracker import FaceTracker, Track, iou
from app.services.recognition_service import RecognitionService
from app.visualization import draw_decisions

# Liveness is tested separately (test_liveness.py); these fake faces have no landmarks.
CONFIG = replace(settings, decision_frames=3, log_cooldown_s=60, track_max_missing_s=1.0, track_iou_threshold=0.3,
                 liveness_enabled=False)
ASHA = np.array([1, 0, 0], np.float32)
STRANGER = np.array([0.38, 0.0, 0.925], np.float32)  # similarity ~0.38 to Asha: below 0.5


def gallery():
    return FaceMatcher([StoredFace(1, "Asha", "EMP001", ASHA, ASHA[None, :])], threshold=0.5)


class FakePipeline:
    """A 'frame' is a list of (box, embedding) pairs, so tests control exactly what is seen."""

    def process(self, frame):
        return [SimpleNamespace(detection=SimpleNamespace(box=box), embedding=emb) for box, emb in frame]


@pytest.fixture
def db(tmp_path):
    return Database(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")


def run(service, frames, fps=15, start=0.0):
    """Feed frames at a fixed rate; return the last frame's decisions."""
    decisions = []
    for i, frame in enumerate(frames):
        decisions = service.process(frame, start + i / fps, datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc))
    return decisions


BOX = (100, 100, 120, 120)


# ---- IoU and tracking --------------------------------------------------------------------

def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_moving_face_keeps_its_track():
    tracker = FaceTracker(frames_needed=3)
    first = tracker.update([BOX], 0.0)[0]
    moved = tracker.update([(108, 104, 120, 120)], 0.07)[0]  # small movement between frames
    assert moved.track_id == first.track_id


def test_two_people_keep_separate_tracks():
    tracker = FaceTracker(frames_needed=3)
    a, b = tracker.update([(50, 100, 100, 100), (300, 100, 100, 100)], 0.0)
    b2, a2 = tracker.update([(305, 100, 100, 100), (55, 100, 100, 100)], 0.07)  # order changed
    assert (a2.track_id, b2.track_id) == (a.track_id, b.track_id)
    assert a.track_id != b.track_id


def test_face_that_left_gets_a_new_track_when_it_returns():
    tracker = FaceTracker(max_missing_s=1.0, frames_needed=3)
    first = tracker.update([BOX], 0.0)[0]
    tracker.update([], 0.5)
    assert tracker.update([BOX], 0.9)[0].track_id == first.track_id   # gone 0.9 s: same track
    tracker.update([], 1.5)
    assert tracker.update([BOX], 2.5)[0].track_id != first.track_id   # gone 1.6 s: new person


def test_far_away_box_is_a_new_track():
    tracker = FaceTracker(frames_needed=3)
    first = tracker.update([BOX], 0.0)[0]
    assert tracker.update([(400, 300, 120, 120)], 0.07)[0].track_id != first.track_id


# ---- decision rule ---------------------------------------------------------------------------

known = MatchResult("known", 0.8, 1, "Asha", "EMP001")
unknown = MatchResult("unknown", 0.3, reason="below threshold")


def test_needs_n_agreeing_frames():
    track = Track(1, BOX, 0.0)
    for _ in range(2):
        track.add_result(known, 3)
        assert track.decision is None          # still checking
    track.add_result(known, 3)
    assert track.decision.status == "known" and track.decision.name == "Asha"


def test_single_bad_frame_does_not_flip_decision():
    track = Track(1, BOX, 0.0)
    for result in (known, known, known, unknown, known):
        track.add_result(result, 3)
    assert track.decision.status == "known"


def test_decision_changes_after_n_consistent_frames():
    track = Track(1, BOX, 0.0)
    for result in [known] * 3 + [unknown] * 3:
        track.add_result(result, 3)
    assert track.decision.status == "unknown"


def test_decision_similarity_is_the_average():
    track = Track(1, BOX, 0.0)
    for s in (0.6, 0.7, 0.8):
        track.add_result(MatchResult("known", s, 1, "Asha", "EMP001"), 3)
    assert track.decision.similarity == pytest.approx(0.7)


# ---- service: display and logging -----------------------------------------------------------------

def test_unknown_person_display():
    service = RecognitionService(FakePipeline(), gallery(), None, CONFIG)
    decision = run(service, [[(BOX, STRANGER)]] * 3)[0]
    assert decision.status == "unknown"
    assert decision.lines == ["Unknown Person", f"Similarity: {decision.similarity:.2f}", "Access: Denied"]
    assert decision.similarity == pytest.approx(0.38, abs=0.01)


def test_known_person_display():
    decision = run(RecognitionService(FakePipeline(), gallery(), None, CONFIG), [[(BOX, ASHA)]] * 3)[0]
    assert decision.lines == ["Asha", "Similarity: 1.00", "Access: Granted"]


def test_checking_before_enough_frames():
    decision = run(RecognitionService(FakePipeline(), gallery(), None, CONFIG), [[(BOX, ASHA)]])[0]
    assert decision.status == "checking" and decision.access == "Checking..."


def test_stranger_in_view_for_10_seconds_is_logged_once(db):
    service = RecognitionService(FakePipeline(), gallery(), db, CONFIG)
    run(service, [[(BOX, STRANGER)]] * 150)                # 10 s at 15 fps = 150 frames
    with db.session() as s:
        logs = repository.list_recognition_logs(s)
    assert len(logs) == 1
    assert logs[0].result == "unknown" and logs[0].user_id is None
    assert logs[0].reason == "below threshold"
    assert logs[0].similarity_score == pytest.approx(0.38, abs=0.01)


def test_logged_again_after_cooldown(db):
    service = RecognitionService(FakePipeline(), gallery(), db, CONFIG)
    run(service, [[(BOX, STRANGER)]] * (15 * 70))          # 70 s in view, cooldown 60 s
    with db.session() as s:
        assert len(repository.list_recognition_logs(s, "unknown")) == 2


def test_known_person_logged_with_user_id(db):
    with db.session() as s:  # the user must exist for the foreign key
        repository.create_user(s, name="Asha", email="a@example.com", employee_id="EMP001",
                               embedding=ASHA, model_name="fake", samples=[])
    service = RecognitionService(FakePipeline(), gallery(), db, CONFIG)
    run(service, [[(BOX, ASHA)]] * 30)
    with db.session() as s:
        logs = repository.list_recognition_logs(s)
    assert [(l.result, l.user_id) for l in logs] == [("known", 1)]


def test_two_people_logged_separately(db):
    service = RecognitionService(FakePipeline(), gallery(), db, CONFIG)
    frame = [((50, 100, 100, 100), STRANGER), ((300, 100, 100, 100), STRANGER)]
    run(service, [frame] * 30)
    with db.session() as s:
        assert len(repository.list_recognition_logs(s, "unknown")) == 2


def test_no_database_means_no_logging():
    service = RecognitionService(FakePipeline(), gallery(), None, CONFIG)
    assert run(service, [[(BOX, STRANGER)]] * 10)[0].status == "unknown"


def test_no_registered_users_everyone_unknown():
    service = RecognitionService(FakePipeline(), FaceMatcher([]), None, CONFIG)
    decision = run(service, [[(BOX, ASHA)]] * 3)[0]
    assert decision.status == "unknown" and decision.reason == "no users registered"


# ---- privacy and repository -----------------------------------------------------------------------

def test_recognition_log_stores_no_biometric_data(db):
    columns = {c["name"] for c in inspect(db.engine).get_columns("recognition_logs")}
    assert columns == {"id", "user_id", "timestamp", "similarity_score", "result", "reason", "created_at"}


def test_log_validation(db):
    now = datetime.now(timezone.utc)
    with db.session() as s:
        with pytest.raises(ValueError):
            repository.add_recognition_log(s, user_id=None, timestamp=now, similarity=0.9, result="known")
        with pytest.raises(ValueError):
            repository.add_recognition_log(s, user_id=1, timestamp=now, similarity=0.3, result="unknown")
        with pytest.raises(ValueError):
            repository.add_recognition_log(s, user_id=None, timestamp=now, similarity=0.3, result="maybe")


def test_deleting_user_keeps_their_logs_anonymised(db):
    with db.session() as s:
        user = repository.create_user(s, name="Asha", email="a@example.com", employee_id="EMP001",
                                      embedding=ASHA, model_name="fake", samples=[])
        repository.add_recognition_log(s, user_id=user.id, timestamp=datetime.now(timezone.utc),
                                       similarity=0.9, result="known")
    with db.session() as s:
        repository.delete_user(s, 1)
    with db.session() as s:
        log = repository.list_recognition_logs(s)[0]
        assert log.user_id is None and log.result == "known"


def test_logs_newest_first_and_filtered(db):
    with db.session() as s:
        for minute, result in [(1, "unknown"), (2, "unknown"), (3, "unknown")]:
            repository.add_recognition_log(s, user_id=None, timestamp=datetime(2026, 1, 5, 9, minute, tzinfo=timezone.utc),
                                           similarity=0.2, result=result)
    with db.session() as s:
        logs = repository.list_recognition_logs(s, "unknown", limit=2)
        assert [l.timestamp.minute for l in logs] == [3, 2]
        assert repository.list_recognition_logs(s, "known") == []


# ---- drawing --------------------------------------------------------------------------------------

def test_draw_decisions_does_not_modify_input():
    frame = np.zeros((480, 640, 3), np.uint8)
    decisions = run(RecognitionService(FakePipeline(), gallery(), None, CONFIG), [[(BOX, STRANGER)]] * 3)
    out = draw_decisions(frame, decisions)
    assert not frame.any() and out.any()
    assert (out[100, 100] == (0, 0, 220)).all()  # red box corner for Unknown
