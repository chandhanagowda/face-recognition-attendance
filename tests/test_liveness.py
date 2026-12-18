"""Phase 9 tests: Eye Aspect Ratio, head yaw, blink / movement liveness and the access rule.

Real blinks and head turns could not be recorded (no webcam footage), so sequences are
simulated from the REAL landmarks of the test photo: eyelid points moved together for a
blink, the nose tip moved along the eye line for a head turn, the whole face squashed
for a photo being tipped backwards.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.config import settings
from app.database import repository
from app.database.database import Database
from app.database.repository import StoredFace
from app.landmarks.face_landmarks import FaceLandmarks, create_landmark_detector
from app.liveness.liveness_detector import (
    LEFT_EYE_EAR,
    RIGHT_EYE_EAR,
    LivenessDetector,
    eye_aspect_ratio,
    face_shape,
    head_yaw,
    mean_ear,
)
from app.recognition.face_matcher import FaceMatcher
from app.services.recognition_service import RecognitionService

FPS = 15
CONFIG = replace(settings, liveness_enabled=True, liveness_mode="either", liveness_timeout_s=5.0,
                 decision_frames=3, log_cooldown_s=60)


@pytest.fixture(scope="module")
def open_face(face_image, yunet_detector) -> FaceLandmarks:
    with create_landmark_detector() as lm:
        return lm.detect_for_face(face_image, yunet_detector.detect(face_image)[0])


# ---- simulated changes to real landmarks ---------------------------------------------------

def closed_eyes(face: FaceLandmarks, amount: float = 0.85) -> FaceLandmarks:
    """Move each upper-lid point `amount` of the way to its lower-lid partner."""
    pts = face.points.copy()
    for eye in (RIGHT_EYE_EAR, LEFT_EYE_EAR):
        for upper, lower in ((eye[1], eye[5]), (eye[2], eye[4])):
            pts[upper, :2] += amount * (pts[lower, :2] - pts[upper, :2])
    return FaceLandmarks(pts)


def turned_head(face: FaceLandmarks, shift: float) -> FaceLandmarks:
    """Move the nose tip along the eye line by `shift` x eye distance (a 3D head turn)."""
    pts = face.points.copy()
    right, left = face.eye_centers()
    pts[1, :2] += shift * (left - right)
    return FaceLandmarks(pts)


def tipped_photo(face: FaceLandmarks, factor: float = 0.7) -> FaceLandmarks:
    """Squash the whole face vertically, as when a printed photo is tipped backwards."""
    pts = face.points.copy()
    cy = pts[:, 1].mean()
    pts[:, 1] = cy + (pts[:, 1] - cy) * factor
    return FaceLandmarks(pts)


def feed(detector, frames, start=0.0):
    state = None
    for i, face in enumerate(frames):
        state = detector.update(face, start + i / FPS)
    return state


# ---- measurements --------------------------------------------------------------------------------

def test_ear_of_open_eyes(open_face):
    for eye in (RIGHT_EYE_EAR, LEFT_EYE_EAR):
        assert 0.25 < eye_aspect_ratio(open_face, eye) < 0.4  # measured ~0.31


def test_ear_drops_when_eyes_close(open_face):
    assert mean_ear(closed_eyes(open_face)) < 0.3 * mean_ear(open_face)


def test_ear_formula_on_simple_points():
    pts = np.zeros((478, 3), np.float32)
    # Eye 4 wide, lids 1 apart: EAR = (1 + 1) / (2 * 4) = 0.25
    for idx, xy in zip(RIGHT_EYE_EAR, [(0, 0), (1, -0.5), (3, -0.5), (4, 0), (3, 0.5), (1, 0.5)]):
        pts[idx, :2] = xy
    assert eye_aspect_ratio(FaceLandmarks(pts), RIGHT_EYE_EAR) == pytest.approx(0.25)


def test_head_yaw_is_about_half_when_facing_camera(open_face):
    assert head_yaw(open_face) == pytest.approx(0.5, abs=0.05)


def test_head_yaw_ignores_photo_rotation(face_image, yunet_detector, open_face):
    """Tilting a photo must not look like a head turn (the x-only measure failed this)."""
    h, w = face_image.shape[:2]
    rotated = cv2.warpAffine(face_image, cv2.getRotationMatrix2D((w / 2, h / 2), 25, 1), (w, h))
    with create_landmark_detector() as lm:
        tilted = lm.detect_for_face(rotated, yunet_detector.detect(rotated)[0])
    assert abs(head_yaw(tilted) - head_yaw(open_face)) < settings.liveness_yaw_change / 2


def test_face_shape_changes_when_photo_tipped(open_face):
    assert face_shape(tipped_photo(open_face, 0.7)) < 0.8 * face_shape(open_face)


# ---- liveness decisions ----------------------------------------------------------------------------

def test_still_photo_never_passes(open_face):
    detector = LivenessDetector(CONFIG)
    assert feed(detector, [open_face] * FPS * 3).status == "checking"       # 3 s
    state = feed(detector, [open_face] * FPS * 4, start=3.0)                  # 7 s total
    assert state.status == "failed" and state.blinks == 0
    assert "blink" in state.message


def test_blink_passes(open_face):
    frames = [open_face] * 10 + [closed_eyes(open_face)] * 3 + [open_face] * 3
    state = feed(LivenessDetector(CONFIG), frames)
    assert state.is_live and state.blinks == 1


def test_eyes_closing_without_reopening_is_not_a_blink(open_face):
    state = feed(LivenessDetector(CONFIG), [open_face] * 10 + [closed_eyes(open_face)] * 5)
    assert not state.is_live


def test_eyes_closed_too_long_is_not_a_blink(open_face):
    frames = [open_face] * 10 + [closed_eyes(open_face)] * int(FPS * 1.5) + [open_face] * 3  # 1.5 s closed
    assert feed(LivenessDetector(CONFIG), frames).blinks == 0


def test_tipping_a_photo_is_not_a_blink(open_face):
    frames = [open_face] * 10 + [tipped_photo(open_face, 0.6)] * 3 + [open_face] * 3
    state = feed(LivenessDetector(CONFIG), frames)
    assert state.blinks == 0 and not state.is_live


def test_blink_before_baseline_is_ignored(open_face):
    frames = [open_face] * 2 + [closed_eyes(open_face)] * 2 + [open_face] * 2  # only 2 baseline frames
    assert feed(LivenessDetector(CONFIG), frames).blinks == 0


def test_head_turn_passes(open_face):
    frames = [open_face] * 5 + [turned_head(open_face, s) for s in np.linspace(0, 0.12, 8)]
    state = feed(LivenessDetector(CONFIG), frames)
    assert state.is_live and state.yaw_range >= 0.08


def test_small_jitter_is_not_movement(open_face):
    frames = [turned_head(open_face, s) for s in [0, 0.02, -0.02, 0.025, 0] * 6]  # photo-like wobble
    assert not feed(LivenessDetector(CONFIG), frames).is_live


def test_blink_only_mode_ignores_head_movement(open_face):
    detector = LivenessDetector(replace(CONFIG, liveness_mode="blink"))
    frames = [open_face] * 5 + [turned_head(open_face, s) for s in np.linspace(0, 0.15, 8)]
    assert not feed(detector, frames).is_live


def test_movement_only_mode_ignores_blinks(open_face):
    detector = LivenessDetector(replace(CONFIG, liveness_mode="movement"))
    frames = [open_face] * 10 + [closed_eyes(open_face)] * 3 + [open_face] * 3
    assert not feed(detector, frames).is_live


def test_failed_can_still_pass_later(open_face):
    detector = LivenessDetector(CONFIG)
    assert feed(detector, [open_face] * FPS * 6).status == "failed"
    blink = [closed_eyes(open_face)] * 3 + [open_face] * 3
    assert feed(detector, blink, start=6.0).is_live


def test_invalid_mode():
    with pytest.raises(ValueError):
        LivenessDetector(replace(CONFIG, liveness_mode="smile"))


# ---- access rule inside the recognition service --------------------------------------------------

ASHA = np.array([1, 0, 0], np.float32)
BOX = (100, 100, 120, 120)


class FakePipeline:
    """A 'frame' is a list of (landmarks, embedding) pairs."""

    def process(self, frame):
        return [SimpleNamespace(detection=SimpleNamespace(box=BOX), landmarks=lm, embedding=emb) for lm, emb in frame]


@pytest.fixture
def db(tmp_path):
    database = Database(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    with database.session() as s:
        repository.create_user(s, name="Asha", email="a@example.com", employee_id="EMP001",
                               embedding=ASHA, model_name="fake", samples=[])
    return database


def service(db):
    matcher = FaceMatcher([StoredFace(1, "Asha", "EMP001", ASHA, ASHA[None, :])], threshold=0.5)
    return RecognitionService(FakePipeline(), matcher, db, CONFIG)


def run(svc, faces, start=0.0):
    out = None
    for i, lm in enumerate(faces):
        out = svc.process([(lm, ASHA)], start + i / FPS, datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc))[0]
    return out


def test_recognised_photo_is_not_granted(db, open_face):
    """A registered person's PHOTO: recognised, but never live -> denied and logged once."""
    svc = service(db)
    early = run(svc, [open_face] * FPS * 2)
    assert early.status == "known" and early.access == "Checking..."
    assert "Please blink or turn your head" in early.lines

    late = run(svc, [open_face] * FPS * 5, start=2.0)
    assert late.liveness == "failed" and late.access == "Denied" and not late.granted
    with db.session() as s:
        logs = repository.list_recognition_logs(s)
    assert [(l.result, l.user_id) for l in logs] == [("liveness_failed", 1)]
    assert logs[0].reason == "no blink or head movement"


def test_live_person_is_granted(db, open_face):
    svc = service(db)
    d = run(svc, [open_face] * 10 + [closed_eyes(open_face)] * 3 + [open_face] * 3)
    assert d.granted and d.access == "Granted"
    assert d.lines[:3] == ["Asha", "Similarity: 1.00", "Access: Granted"]
    assert d.lines[3].startswith("Attendance Marked")          # live -> attendance (Phase 10)
    with db.session() as s:
        assert [(l.result, l.user_id) for l in repository.list_recognition_logs(s)] == [("known", 1)]
        assert len(repository.list_attendance(s)) == 1


def test_recognised_photo_gets_no_attendance(db, open_face):
    run(service(db), [open_face] * FPS * 7)    # recognised, never live
    with db.session() as s:
        assert repository.list_attendance(s) == []


def test_nothing_logged_while_still_checking(db, open_face):
    run(service(db), [open_face] * FPS * 2)  # 2 s, within the 5 s timeout
    with db.session() as s:
        assert repository.list_recognition_logs(s) == []


@pytest.mark.parametrize("first", [np.array([0, 1, 0], np.float32),    # another registered employee
                                   np.array([0, 0, 1], np.float32)])   # an unregistered person
def test_liveness_does_not_carry_over_to_a_photo_held_up_in_the_same_place(db, open_face, first):
    """Someone live in view (blinks), then holds a photo of Asha where their face was:
    the tracker keeps the same track, but Asha's face has not proven it is live."""
    with db.session() as s:
        repository.create_user(s, name="Ravi", email="r@example.com", employee_id="EMP002",
                               embedding=first, model_name="fake", samples=[])
    matcher = FaceMatcher([StoredFace(1, "Asha", "EMP001", ASHA, ASHA[None, :]),
                           StoredFace(2, "Ravi", "EMP002", first, first[None, :])][: 2 if first[1] else 1],
                          threshold=0.5)
    svc = RecognitionService(FakePipeline(), matcher, db, CONFIG)
    when = datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)
    blink = [open_face] * 10 + [closed_eyes(open_face)] * 3 + [open_face] * 3
    frames = [(lm, first) for lm in blink] + [(open_face, ASHA)] * FPS     # then 1 s of Asha's photo
    for i, (lm, emb) in enumerate(frames):
        d = svc.process([(lm, emb)], i / FPS, when)[0]
    assert d.name == "Asha" and not d.granted and d.access == "Checking..."
    with db.session() as s:
        assert all(a.user_id != 1 for a in repository.list_attendance(s))


def test_liveness_can_be_switched_off(db, open_face):
    svc = RecognitionService(FakePipeline(), service(db).matcher, None, replace(CONFIG, liveness_enabled=False))
    d = run(svc, [open_face] * 3)
    assert d.liveness == "off" and d.granted


# ---- end to end: the real test PHOTO is recognised but not live --------------------------------------

def test_real_photo_through_full_pipeline_is_not_live(face_image, tmp_path):
    from app.services.face_pipeline import FacePipeline

    database = Database(f"sqlite:///{(tmp_path / 'e2e.db').as_posix()}")
    with FacePipeline() as pipeline:
        reference = pipeline.process(face_image)[0].embedding
        with database.session() as s:
            repository.create_user(s, name="Eileen Collins", email="e@example.com", employee_id="N1",
                                   embedding=reference, model_name=pipeline.model_name, samples=[])
        svc = RecognitionService(pipeline, FaceMatcher.from_database(database, pipeline.model_name), database,
                                 replace(CONFIG, liveness_timeout_s=1.0))
        h, w = face_image.shape[:2]
        decision = None
        # Hold the "photo" in front of the camera, moving and tilting it slightly, for 2 s
        for i in range(FPS * 2):
            angle, dx = 4 * np.sin(i / 3), 6 * np.cos(i / 4)
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            m[0, 2] += dx
            decision = svc.process(cv2.warpAffine(face_image, m, (w, h)), i / FPS)[0]
    assert decision.name == "Eileen Collins"          # recognised...
    assert decision.liveness == "failed"              # ...but a moving photo is not live
    assert decision.access == "Denied"


def test_box_colour_follows_access(db, open_face):
    from app.visualization import COLORS, _color

    svc = service(db)
    assert _color(run(svc, [open_face] * FPS * 2)) == COLORS["Checking..."]     # recognised, not yet live
    assert _color(run(svc, [open_face] * FPS * 5, start=2.0)) == COLORS["Denied"]  # liveness failed
    live = run(service(db), [open_face] * 10 + [closed_eyes(open_face)] * 3 + [open_face] * 3)
    assert _color(live) == COLORS["Granted"]
