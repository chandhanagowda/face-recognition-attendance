
"""Phase 6 tests: tables, embedding serialisation and user repository."""
from __future__ import annotations

import numpy as np
import pytest
from sqlalchemy.exc import IntegrityError

from app.database import repository
from app.database.database import Database
from app.database.models import FaceSample, decode_embedding, encode_embedding


@pytest.fixture
def db(tmp_path):
    return Database(f"sqlite:///{(tmp_path / 'sub' / 'test.db').as_posix()}")


def unit(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def add(session, n: int = 1, model: str = "facenet512", samples: int = 3):
    return repository.create_user(
        session, name=f"User {n}", email=f"user{n}@example.com", employee_id=f"EMP{n:03d}",
        embedding=unit(n), model_name=model, samples=[(unit(100 + n * 10 + i), 5.0) for i in range(samples)],
    )


# ---- serialisation ----------------------------------------------------------------

def test_embedding_round_trip_is_exact():
    v = unit(1)
    data = encode_embedding(v)
    assert isinstance(data, bytes) and len(data) == 512 * 4  # 2 KB
    np.testing.assert_array_equal(decode_embedding(data, 512), v)


def test_little_endian_float32_layout():
    assert encode_embedding(np.array([1.0])) == b"\x00\x00\x80\x3f"  # IEEE 754 1.0f, little-endian


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.array([]), np.array([1.0, np.nan]), np.array([np.inf])])
def test_invalid_embeddings_rejected(bad):
    with pytest.raises(ValueError):
        encode_embedding(bad)


def test_wrong_length_detected_on_decode():
    with pytest.raises(ValueError, match="expected 512"):
        decode_embedding(encode_embedding(unit(1, 128)), 512)


# ---- repository -----------------------------------------------------------------------

def test_create_and_read_user(db):
    with db.session() as s:
        user_id = add(s, 1).id
    with db.session() as s:
        user = repository.get_user(s, user_id)
        assert user.name == "User 1" and user.embedding_dim == 512
        assert len(user.samples) == 3
        np.testing.assert_array_equal(user.embedding_vector, unit(1))
        assert user.created_at is not None


def test_database_folder_is_created(tmp_path):
    Database(f"sqlite:///{(tmp_path / 'a' / 'b' / 'x.db').as_posix()}")
    assert (tmp_path / "a" / "b" / "x.db").exists()


@pytest.mark.parametrize("field", ["email", "employee_id"])
def test_duplicates_rejected_by_database(db, field):
    with db.session() as s:
        add(s, 1)
    with pytest.raises(IntegrityError):
        with db.session() as s:
            kwargs = dict(name="X", email="new@example.com", employee_id="NEW1",
                          embedding=unit(9), model_name="facenet512", samples=[])
            kwargs[field] = "user1@example.com" if field == "email" else "EMP001"
            repository.create_user(s, **kwargs)


def test_exists_checks(db):
    with db.session() as s:
        add(s, 1)
    with db.session() as s:
        assert repository.email_exists(s, "USER1@example.com")  # case-insensitive
        assert not repository.email_exists(s, "other@example.com")
        assert repository.employee_id_exists(s, "EMP001")
        assert not repository.employee_id_exists(s, "EMP999")


def test_delete_user_removes_samples(db):
    with db.session() as s:
        user_id = add(s, 1).id
    with db.session() as s:
        assert repository.delete_user(s, user_id)
    with db.session() as s:
        assert repository.get_user(s, user_id) is None
        assert s.query(FaceSample).count() == 0  # cascade removed the biometric samples
        assert not repository.delete_user(s, user_id)


def test_foreign_keys_enforced(db):
    with pytest.raises(IntegrityError):
        with db.session() as s:
            s.add(FaceSample(user_id=12345, embedding=encode_embedding(unit(1)), sharpness=1.0))


def test_failed_session_rolls_back(db):
    with pytest.raises(RuntimeError):
        with db.session() as s:
            add(s, 1)
            raise RuntimeError("something went wrong mid-way")
    with db.session() as s:
        assert repository.list_users(s) == []


def test_load_faces_only_returns_matching_model(db):
    with db.session() as s:
        add(s, 1, model="facenet512")
        add(s, 2, model="facenet128")
    with db.session() as s:
        faces = repository.load_faces(s, "facenet512")
    assert [f.name for f in faces] == ["User 1"]
    assert faces[0].samples.shape == (3, 512)


def test_load_faces_without_samples_uses_representative(db):
    with db.session() as s:
        add(s, 1, samples=0)
    with db.session() as s:
        face = repository.load_faces(s, "facenet512")[0]
    assert face.samples.shape == (1, 512)


def test_list_users_sorted_by_name(db):
    with db.session() as s:
        add(s, 2)
        add(s, 1)
    with db.session() as s:
        assert [u.name for u in repository.list_users(s)] == ["User 1", "User 2"]
