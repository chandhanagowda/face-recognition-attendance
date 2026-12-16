"""Phase 6 tests: input validation, quality checks and the registration session."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.config import settings
from app.database import repository
from app.database.database import Database
from app.recognition import face_quality
from app.services import registration_service as rs
from app.services.registration_service import (
    RegistrationError,
    RegistrationSession,
    UserInfo,
    representative_embedding,
    validate_user_info,
)

CONFIG = replace(settings, registration_samples=3, registration_interval_s=0.5)
USER = UserInfo("Test User", "test@example.com", "EMP001")


@pytest.fixture(scope="module")
def pipeline():
    from app.services.face_pipeline import FacePipeline

    with FacePipeline() as p:
        yield p


@pytest.fixture
def db(tmp_path):
    return Database(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")


def register(pipeline, db, frames, user=USER):
    session = RegistrationSession(pipeline, user, CONFIG)
    for i, frame in enumerate(frames):
        session.add_frame(frame, timestamp=i * 1.0)
    return session, session.complete(db)


# ---- user details -----------------------------------------------------------------

def test_valid_details_are_normalised():
    info = validate_user_info("  Asha   Rao ", " Asha@Example.COM ", " EMP-01 ")
    assert info == UserInfo("Asha Rao", "asha@example.com", "EMP-01")


def test_all_problems_reported_together():
    with pytest.raises(RegistrationError) as exc:
        validate_user_info("A", "not-an-email", "bad id!")
    message = str(exc.value)
    assert "Name" in message and "Email" in message and "Employee ID" in message


# ---- representative embedding ----------------------------------------------------------

def test_representative_is_unit_length_mean_direction():
    a, b = np.array([1.0, 0.0], np.float32), np.array([0.0, 1.0], np.float32)
    rep = representative_embedding(np.stack([a, b]))
    np.testing.assert_allclose(rep, [np.sqrt(0.5), np.sqrt(0.5)], atol=1e-6)


def test_opposite_samples_rejected():
    with pytest.raises(RegistrationError):
        representative_embedding(np.array([[1.0, 0.0], [-1.0, 0.0]]))


# ---- quality checks (real pipeline on the test photo) -----------------------------------

def test_good_photo_passes_quality(pipeline, face_image):
    report = face_quality.assess_face(pipeline.process(face_image)[0])
    assert report.ok, report.problems
    assert 0.4 < report.yaw_ratio < 0.6  # looking at the camera


@pytest.mark.parametrize(
    ("transform", "problem"),
    [
        (lambda im: cv2.GaussianBlur(im, (21, 21), 0), "blurry"),
        (lambda im: (im * 0.15).astype(np.uint8), "Too dark"),
        (lambda im: cv2.resize(im, None, fx=0.6, fy=0.6), "closer"),  # eyes ~26 px apart < 30
        (lambda im: cv2.warpAffine(im, cv2.getRotationMatrix2D((256, 256), 35, 1), (512, 512)), "tilted"),
    ],
    ids=["blurred", "dark", "far away", "tilted"],
)
def test_bad_photos_fail_quality(pipeline, face_image, transform, problem):
    faces = pipeline.process(transform(face_image))
    assert faces, "face should still be detected"
    report = face_quality.assess_face(faces[0])
    assert any(problem in p for p in report.problems), report.problems


def test_sharpness_ignores_contrast(face_image):
    darker = (face_image * 0.3).astype(np.uint8)
    blurred = cv2.GaussianBlur(face_image, (15, 15), 0)
    assert face_quality.sharpness(darker) > face_quality.sharpness(blurred) * 3


def test_yaw_ratio_geometry():
    def fake(nose_x):
        pts = {"nose_tip": np.array([nose_x, 50.0])}
        return SimpleNamespace(eye_centers=lambda: (np.array([40.0, 40]), np.array([80.0, 40])),
                               point=lambda name: pts[name])
    assert face_quality.yaw_ratio(fake(60)) == pytest.approx(0.5)   # frontal
    assert face_quality.yaw_ratio(fake(48)) == pytest.approx(0.2)   # turned


# ---- the registration session (real pipeline) ----------------------------------------------

def test_full_registration_saves_user_and_samples(pipeline, db, face_image):
    session, user = register(pipeline, db, [face_image] * 3)
    assert len(session.embeddings) == 3
    with db.session() as s:
        stored = repository.get_user(s, user.id)
        assert stored.employee_id == "EMP001" and len(stored.samples) == 3
        assert np.linalg.norm(stored.embedding_vector) == pytest.approx(1.0, abs=1e-5)
        assert stored.embedding_model == pipeline.model_name


def test_frame_feedback_messages(pipeline, face_image):
    session = RegistrationSession(pipeline, USER, CONFIG)
    assert session.add_frame(np.zeros((480, 640, 3), np.uint8), 0.0).message.startswith("No face")
    two = session.add_frame(np.hstack([face_image, face_image]), 0.1)
    assert not two.accepted and "More than one face" in two.message

    first = session.add_frame(face_image, 1.0)
    assert first.accepted and first.samples_collected == 1
    too_soon = session.add_frame(face_image, 1.2)          # within the 0.5 s interval
    assert not too_soon.accepted and too_soon.samples_collected == 1
    assert session.add_frame(face_image, 1.6).accepted
    last = session.add_frame(face_image, 2.2)
    assert last.accepted and last.done
    assert not session.add_frame(face_image, 3.0).accepted  # nothing more to collect


def test_blurry_frame_rejected_with_reason(pipeline, face_image):
    feedback = RegistrationSession(pipeline, USER, CONFIG).add_frame(cv2.GaussianBlur(face_image, (21, 21), 0), 0)
    assert not feedback.accepted and "blurry" in feedback.message


def test_too_few_samples(pipeline, db, face_image):
    session = RegistrationSession(pipeline, USER, CONFIG)
    session.add_frame(face_image, 0.0)
    with pytest.raises(RegistrationError, match="1 of 3"):
        session.complete(db)


def test_same_face_cannot_register_twice(pipeline, db, face_image):
    register(pipeline, db, [face_image] * 3)
    other_ids = UserInfo("Someone Else", "else@example.com", "EMP002")
    with pytest.raises(RegistrationError, match="already registered as Test User"):
        register(pipeline, db, [cv2.flip(face_image, 1)] * 3, user=other_ids)


@pytest.mark.parametrize(
    ("user", "message"),
    [(UserInfo("Other", "TEST@example.com", "EMP009"), "Email"),
     (UserInfo("Other", "other@example.com", "EMP001"), "Employee ID")],
)
def test_duplicate_details_rejected(pipeline, db, face_image, user, message, monkeypatch):
    register(pipeline, db, [face_image] * 3)
    monkeypatch.setattr(repository, "load_faces", lambda *a: [])  # isolate the details check
    with pytest.raises(RegistrationError, match=message):
        register(pipeline, db, [face_image] * 3, user=user)


# ---- consistency rule (fake pipeline: controlled embeddings) -----------------------------------

class FakePipeline:
    """Returns one 'face' per frame whose embedding is the frame itself."""

    model_name = "fake"

    def process(self, embedding):
        return [SimpleNamespace(embedding=embedding)]


def test_different_person_mid_registration_rejected(monkeypatch):
    monkeypatch.setattr(rs, "assess_face", lambda face, config: face_quality.QualityReport(5, 120, 0.5, 0, 50))
    person_a = np.array([1.0, 0.0, 0.0], np.float32)
    person_a2 = np.array([0.95, 0.31, 0.0], np.float32) / np.linalg.norm([0.95, 0.31, 0.0])
    person_b = np.array([0.0, 0.0, 1.0], np.float32)

    session = RegistrationSession(FakePipeline(), USER, CONFIG)
    assert session.add_frame(person_a, 0.0).accepted
    swapped = session.add_frame(person_b, 1.0)
    assert not swapped.accepted and "does not match" in swapped.message
    assert session.add_frame(person_a2, 2.0).accepted  # same person, slightly different pose
