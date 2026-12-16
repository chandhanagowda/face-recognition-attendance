"""Phase 5 tests: FaceNet architecture, weight loading and embedding behaviour."""
from __future__ import annotations

import cv2
import h5py
import numpy as np
import pytest

from app.recognition.embedding_model import (
    EMBEDDING_MODELS,
    FaceEmbedder,
    WeightLoadError,
    l2_normalize,
    load_pretrained_weights,
)
from app.recognition.inception_resnet_v1 import build_inception_resnet_v1


@pytest.fixture(scope="module")
def weights_path():
    from app.model_files import ModelDownloadError, ensure_model_file

    try:
        return ensure_model_file("facenet128")
    except ModelDownloadError as exc:
        pytest.skip(f"FaceNet weights not available offline: {exc}")


@pytest.fixture(scope="module")
def embedder(weights_path):
    return FaceEmbedder("facenet128", "standardize", weights_path=weights_path)


@pytest.fixture(scope="module")
def aligned_face(face_image, yunet_detector):
    from app.alignment.face_alignment import align_face
    from app.landmarks.face_landmarks import create_landmark_detector

    with create_landmark_detector() as landmarker:
        lm = landmarker.detect_for_face(face_image, yunet_detector.detect(face_image)[0])
    return align_face(face_image, lm).image


# ---- architecture ------------------------------------------------------------

@pytest.mark.parametrize("size", [128, 512])
def test_architecture_input_and_output_shapes(size):
    model = build_inception_resnet_v1(size)
    assert model.input_shape == (None, 160, 160, 3)
    assert model.output_shape == (None, size)


def test_architecture_matches_weight_file_layer_for_layer(weights_path):
    model = build_inception_resnet_v1(128)
    with h5py.File(weights_path, "r") as f:
        file_names = {n.decode() for n in f.attrs["layer_names"] if len(f[n.decode()].attrs["weight_names"])}
    model_names = {layer.name for layer in model.layers if layer.weights}
    assert model_names == file_names
    assert len(model_names) == 245


def test_block_counts():
    import re

    names = [layer.name for layer in build_inception_resnet_v1(128).layers]
    blocks = {m.group(1) for n in names if (m := re.match(r"^(Block\d+_\d+)_", n))}
    count = lambda kind: sum(b.startswith(kind + "_") for b in blocks)
    assert count("Block35") == 5 and count("Block17") == 10 and count("Block8") == 6


# ---- weight loading ------------------------------------------------------------

def test_all_weights_load(weights_path):
    assert load_pretrained_weights(build_inception_resnet_v1(128), weights_path) == 245


def test_wrong_embedding_size_is_rejected(weights_path):
    with pytest.raises(WeightLoadError, match="Bottleneck"):
        load_pretrained_weights(build_inception_resnet_v1(512), weights_path)  # 128-d weights


def _copy_weights(src, dst, skip: str | None = None, rename: tuple[str, str] | None = None):
    with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
        names = []
        for raw in fin.attrs["layer_names"]:
            name = raw.decode()
            if name == skip:
                continue
            new = rename[1] if rename and name == rename[0] else name
            group = fout.create_group(new)
            wnames = []
            for w in fin[name].attrs["weight_names"]:
                wname = w.decode().replace(name, new)
                group.create_dataset(wname, data=fin[name][w.decode()][()])
                wnames.append(wname.encode())
            group.attrs["weight_names"] = wnames
            names.append(new.encode())
        fout.attrs["layer_names"] = names


def test_missing_layer_in_file_is_rejected(weights_path, tmp_path):
    broken = tmp_path / "missing.h5"
    _copy_weights(weights_path, broken, skip="Block17_3_Conv2d_1x1")
    with pytest.raises(WeightLoadError, match="Block17_3_Conv2d_1x1"):
        load_pretrained_weights(build_inception_resnet_v1(128), broken)


def test_unused_layer_in_file_is_rejected(weights_path, tmp_path):
    extra = tmp_path / "extra.h5"
    _copy_weights(weights_path, extra, rename=("Block17_3_Conv2d_1x1", "Mystery_Layer"))
    with pytest.raises(WeightLoadError):
        load_pretrained_weights(build_inception_resnet_v1(128), extra)


# ---- embeddings ------------------------------------------------------------------

def test_embedding_shape_and_unit_length(embedder, aligned_face):
    emb = embedder.embed(aligned_face)
    assert emb.shape == (1, 128) and emb.dtype == np.float32
    assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-5)


def test_embeddings_are_deterministic(embedder, aligned_face):
    np.testing.assert_allclose(embedder.embed(aligned_face), embedder.embed(aligned_face), atol=1e-6)


def test_batch_matches_single(embedder, aligned_face):
    other = cv2.flip(aligned_face, 1)
    batch = embedder.embed([aligned_face, other])
    assert batch.shape == (2, 128)
    np.testing.assert_allclose(batch[0], embedder.embed(aligned_face)[0], atol=1e-4)
    np.testing.assert_allclose(batch[1], embedder.embed(other)[0], atol=1e-4)


def test_empty_batch(embedder):
    assert embedder.embed([]).shape == (0, 128)


def cos(a, b):
    return float((a @ b.T).item())


def test_same_face_under_changes_stays_similar(embedder, aligned_face):
    ref = embedder.embed(aligned_face)
    assert cos(ref, embedder.embed((aligned_face * 0.6).astype(np.uint8))) > 0.98  # darker
    assert cos(ref, embedder.embed(cv2.flip(aligned_face, 1))) > 0.9               # mirrored
    blurred = cv2.GaussianBlur(aligned_face, (5, 5), 0)
    assert cos(ref, embedder.embed(blurred)) > 0.9                                 # slightly blurred


def test_face_is_not_similar_to_non_faces(embedder, aligned_face):
    ref = embedder.embed(aligned_face)
    noise = np.random.default_rng(0).integers(0, 256, aligned_face.shape, np.uint8)
    assert cos(ref, embedder.embed(noise)) < 0.3
    assert cos(ref, embedder.embed(np.zeros_like(aligned_face))) < 0.3


@pytest.mark.parametrize("bad", [np.zeros((112, 112, 3), np.uint8), np.zeros((160, 160), np.uint8), ["not an image"]])
def test_wrong_input_rejected(embedder, bad):
    with pytest.raises(ValueError, match="160x160x3"):
        embedder.embed(bad)


def test_unknown_model_rejected():
    with pytest.raises(ValueError, match="Unknown embedding model"):
        FaceEmbedder("vgg-face")


def test_registered_models():
    assert EMBEDDING_MODELS == {"facenet128": ("facenet128", 128), "facenet512": ("facenet512", 512)}


# ---- helpers ---------------------------------------------------------------------------

def test_l2_normalize():
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(out[0], [0.6, 0.8])
    assert np.isfinite(out).all() and (out[1] == 0).all()  # zero vector: no division by zero
