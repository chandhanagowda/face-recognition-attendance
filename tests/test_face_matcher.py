"""Phase 7 tests: cosine similarity, threshold, 1:N matching and the ambiguity rule."""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from app.database import repository
from app.database.database import Database
from app.database.repository import StoredFace
from app.recognition.face_matcher import FaceMatcher, cosine_similarity


def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def stored(user_id: int, vector, name: str | None = None) -> StoredFace:
    v = unit(vector)
    return StoredFace(user_id, name or f"User {user_id}", f"EMP{user_id:03d}", v, v[None, :])


# ---- cosine similarity ---------------------------------------------------------------

@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [([1, 0], [1, 0], 1.0), ([1, 0], [0, 1], 0.0), ([1, 0], [-1, 0], -1.0), ([1, 1], [1, 0], np.sqrt(0.5))],
    ids=["identical", "orthogonal", "opposite", "45-degrees"],
)
def test_cosine_similarity_values(a, b, expected):
    assert cosine_similarity(a, b) == pytest.approx(expected)


def test_cosine_ignores_vector_length():
    assert cosine_similarity([3, 4], [30, 40]) == pytest.approx(1.0)


def test_cosine_edge_cases():
    assert cosine_similarity([0, 0], [1, 0]) == 0.0
    with pytest.raises(ValueError, match="different sizes"):
        cosine_similarity([1, 0, 0], [1, 0])


# ---- matching rules -----------------------------------------------------------------------

GALLERY = [stored(1, [1, 0, 0], "Asha"), stored(2, [0, 1, 0], "Ravi"), stored(3, [0, 0, 1], "Meera")]


def test_known_face_matches_best_user():
    result = FaceMatcher(GALLERY, threshold=0.5).match(unit([0.9, 0.2, 0.1]))
    assert result.is_known and result.name == "Asha" and result.user_id == 1
    assert result.similarity == pytest.approx(cosine_similarity([0.9, 0.2, 0.1], [1, 0, 0]), abs=1e-6)


def test_below_threshold_is_unknown_but_reports_similarity():
    result = FaceMatcher(GALLERY, threshold=0.8).match(unit([1, 1, 0.3]))  # ~0.69 to Asha and Ravi
    assert not result.is_known and result.label == "Unknown"
    assert result.reason == "below threshold"
    assert 0.6 < result.similarity < 0.8


def test_threshold_is_inclusive():
    query = unit([np.sqrt(0.5), np.sqrt(0.5), 0])
    score = cosine_similarity(query, [1, 0, 0])
    assert FaceMatcher(GALLERY[:1], threshold=score - 1e-6).match(query).is_known
    assert not FaceMatcher(GALLERY[:1], threshold=score + 1e-6).match(query).is_known


def test_two_near_equal_matches_are_ambiguous():
    lookalikes = [stored(1, [1, 0.10, 0], "Twin A"), stored(2, [1, 0.12, 0], "Twin B")]
    result = FaceMatcher(lookalikes, threshold=0.5, ambiguity_margin=0.05).match(unit([1, 0.11, 0]))
    assert not result.is_known and "ambiguous" in result.reason


def test_clear_winner_is_not_ambiguous():
    users = [stored(1, [1, 0, 0]), stored(2, [0.6, 0.8, 0])]  # second scores 0.6, best 1.0
    assert FaceMatcher(users, threshold=0.5, ambiguity_margin=0.05).match(unit([1, 0, 0])).user_id == 1


def test_margin_zero_disables_ambiguity_rule():
    lookalikes = [stored(1, [1, 0.10, 0]), stored(2, [1, 0.12, 0])]
    assert FaceMatcher(lookalikes, threshold=0.5, ambiguity_margin=0).match(unit([1, 0.115, 0])).is_known


def test_empty_gallery():
    result = FaceMatcher([], threshold=0.5).match(unit([1, 0, 0]))
    assert not result.is_known and result.reason == "no users registered"
    assert len(FaceMatcher([])) == 0


def test_query_need_not_be_unit_length():
    assert FaceMatcher(GALLERY).match(np.array([5.0, 0.1, 0])).name == "Asha"


def test_invalid_inputs():
    with pytest.raises(ValueError):
        FaceMatcher(GALLERY, threshold=1.5)
    with pytest.raises(ValueError):
        FaceMatcher(GALLERY, ambiguity_margin=-0.1)
    with pytest.raises(ValueError, match="mixes embedding sizes"):
        FaceMatcher([stored(1, [1, 0]), stored(2, [1, 0, 0])])
    with pytest.raises(ValueError, match="gallery uses 3"):
        FaceMatcher(GALLERY).match(unit([1, 0]))


def test_matching_thousands_of_users_is_fast():
    rng = np.random.default_rng(0)
    gallery = [stored(i, rng.normal(size=512)) for i in range(5000)]
    matcher = FaceMatcher(gallery)
    target = gallery[1234].embedding
    start = time.perf_counter()
    result = matcher.match(target)
    assert result.user_id == 1234
    assert time.perf_counter() - start < 0.05  # one matrix multiplication


# ---- end to end with the real pipeline and database ---------------------------------------------

@pytest.fixture(scope="module")
def pipeline():
    from app.services.face_pipeline import FacePipeline

    with FacePipeline() as p:
        yield p


def test_registered_face_recognised_and_strangers_not(pipeline, face_image, tmp_path):
    db = Database(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    reference = pipeline.process(face_image)[0].embedding
    with db.session() as s:
        repository.create_user(s, name="Eileen Collins", email="e@example.com", employee_id="NASA-1",
                               embedding=reference, model_name=pipeline.model_name, samples=[(reference, 5.0)])
    matcher = FaceMatcher.from_database(db, pipeline.model_name)

    # The same person under different conditions -> recognised
    for variant in (cv2.flip(face_image, 1), (face_image * 0.6).astype(np.uint8), cv2.GaussianBlur(face_image, (5, 5), 0)):
        result = matcher.match(pipeline.process(variant)[0].embedding)
        assert result.is_known and result.name == "Eileen Collins", result

    # Not a registered person -> Unknown
    noise = np.random.default_rng(1).integers(0, 256, (160, 160, 3), np.uint8)
    assert not matcher.match(pipeline.embedder.embed(noise)[0]).is_known


def test_users_of_other_models_are_ignored(tmp_path):
    db = Database(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    with db.session() as s:
        v = unit(np.ones(128))
        repository.create_user(s, name="Old", email="o@example.com", employee_id="OLD1",
                               embedding=v, model_name="facenet128", samples=[])
    assert len(FaceMatcher.from_database(db, "facenet512")) == 0
