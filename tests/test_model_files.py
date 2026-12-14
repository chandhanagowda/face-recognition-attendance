"""Model download and checksum verification (network is faked: runs offline)."""
from __future__ import annotations

import hashlib
import io
from types import SimpleNamespace

import pytest

import app.model_files as mf

CONTENT = b"pretend model weights"


@pytest.fixture
def fake_model(monkeypatch):
    """Register a fake model and replace the network with an in-memory 'server'."""
    spec = mf.ModelFile("fake.onnx", "https://example.invalid/fake.onnx", hashlib.sha256(CONTENT).hexdigest(), "fake")
    monkeypatch.setitem(mf.MODEL_FILES, "fake", spec)
    server = SimpleNamespace(payload=CONTENT, calls=[])

    def fake_urlopen(url, timeout):
        server.calls.append(url)
        return io.BytesIO(server.payload)

    monkeypatch.setattr(mf.urllib.request, "urlopen", fake_urlopen)
    return server


def test_downloads_missing_file(fake_model, tmp_path):
    path = mf.ensure_model_file("fake", tmp_path)
    assert path.read_bytes() == CONTENT
    assert len(fake_model.calls) == 1


def test_existing_valid_file_is_not_downloaded_again(fake_model, tmp_path):
    (tmp_path / "fake.onnx").write_bytes(CONTENT)
    mf.ensure_model_file("fake", tmp_path)
    assert fake_model.calls == []


def test_corrupted_file_is_replaced(fake_model, tmp_path):
    (tmp_path / "fake.onnx").write_bytes(b"truncated")
    assert mf.ensure_model_file("fake", tmp_path).read_bytes() == CONTENT


def test_wrong_checksum_rejected_and_nothing_left_behind(fake_model, tmp_path):
    fake_model.payload = b"tampered"
    with pytest.raises(mf.ModelDownloadError, match="Checksum mismatch"):
        mf.ensure_model_file("fake", tmp_path)
    assert list(tmp_path.iterdir()) == []  # no half-written or bad file


def test_network_error_gives_helpful_message(monkeypatch, fake_model, tmp_path):
    def offline(url, timeout):
        raise OSError("no internet")

    monkeypatch.setattr(mf.urllib.request, "urlopen", offline)
    with pytest.raises(mf.ModelDownloadError, match="Download it manually"):
        mf.ensure_model_file("fake", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_real_yunet_model_matches_checksum():
    path = mf.ensure_model_file("yunet")
    assert path.stat().st_size > 100_000
