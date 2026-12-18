"""Phase 5: TensorFlow/Keras face embedding model (FaceNet).

WHAT problem does it solve?
    Phases 2-4 found and straightened the face. Now we need to know WHO it is. The
    model turns an aligned face into an embedding: a list of numbers (128 or 512)
    that describes the face's identity. Photos of the same person give embeddings
    that point in nearly the same direction; different people point elsewhere.

        aligned face (160x160x3) -> Inception-ResNet-v1 -> [0.12, -0.31, 0.72, ...]

WHY embeddings instead of predicting names directly?
    A classifier ("which of our 50 employees is this?") has a fixed list of outputs:
    every new employee would need retraining, and it always picks SOMEONE, even for a
    stranger. An embedding model was trained once, on a huge number of identities,
    to measure facial similarity in general. Registering a new person is just storing
    their embedding; recognising is comparing embeddings (cosine similarity, Phase 7);
    a stranger is simply "not similar enough to anyone" -> Unknown.

HOW was the network trained? (by its original authors, not by us)
    FaceNet's idea is triplet loss: show the network an anchor photo, another photo of
    the SAME person (positive) and a photo of a DIFFERENT person (negative), and adjust
    the weights so that distance(anchor, positive) + margin < distance(anchor, negative).
    After millions of such triplets, the embedding space groups faces by identity.
    We only run the trained network (inference); training needs millions of labelled
    faces and a lot of GPU time.

Input:  aligned faces from Phase 4: (160, 160, 3) BGR uint8 images
Output: (n, d) float32 array of L2-normalised embeddings (each row has length 1),
        so the cosine similarity of two faces is just their dot product.
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import logging
from pathlib import Path

import h5py
import keras
import numpy as np
import tensorflow as tf

from app.alignment.face_alignment import NormalizeMode, preprocess_for_model
from app.config import settings
from app.errors import AppError
from app.recognition.inception_resnet_v1 import build_inception_resnet_v1

logger = logging.getLogger(__name__)

# model name -> (weights key in app.model_files, embedding size)
EMBEDDING_MODELS = {
    "facenet128": ("facenet128", 128),
    "facenet512": ("facenet512", 512),
}
INPUT_SIZE = 160


class WeightLoadError(AppError, RuntimeError):
    """The weight file does not match the network architecture."""


def load_pretrained_weights(model: keras.Model, weights_path: Path) -> int:
    """Copy weights from a Keras HDF5 file into `model`, matching layers BY NAME.

    Every layer that has weights must be found in the file with exactly the same
    shapes, and every weighted layer in the file must be used. Any mismatch raises
    WeightLoadError: a wrongly built network fails loudly instead of silently giving
    meaningless embeddings. Returns the number of layers loaded.
    """
    def text(value) -> str:  # HDF5 attributes come back as bytes or str depending on the writer
        return value.decode() if isinstance(value, bytes) else str(value)

    with h5py.File(weights_path, "r") as f:
        file_layers = {
            text(name): [f[text(name)][text(w)][()] for w in f[text(name)].attrs["weight_names"]]
            for name in f.attrs["layer_names"]
        }
    file_layers = {name: weights for name, weights in file_layers.items() if weights}

    loaded = 0
    for layer in model.layers:
        if not layer.weights:
            continue
        if layer.name not in file_layers:
            raise WeightLoadError(f"Layer {layer.name!r} not found in {weights_path.name}")
        weights = file_layers.pop(layer.name)
        expected = [tuple(w.shape) for w in layer.get_weights()]
        actual = [w.shape for w in weights]
        if expected != actual:
            raise WeightLoadError(f"Shape mismatch in {layer.name!r}: model {expected}, file {actual}")
        layer.set_weights(weights)
        loaded += 1
    if file_layers:
        raise WeightLoadError(f"{len(file_layers)} layers in the file were not used, e.g. {next(iter(file_layers))!r}")
    return loaded


class FaceEmbedder:
    """Turns aligned faces into L2-normalised FaceNet embeddings."""

    def __init__(
        self,
        model_name: str = settings.embedding_model,
        normalization: NormalizeMode = settings.embedding_normalization,
        weights_path: Path | None = None,
    ) -> None:
        if model_name not in EMBEDDING_MODELS:
            raise ValueError(f"Unknown embedding model {model_name!r}; choose from {sorted(EMBEDDING_MODELS)}")
        weights_key, self.embedding_size = EMBEDDING_MODELS[model_name]
        self.model_name = model_name
        self.normalization = normalization

        if weights_path is None:
            from app.model_files import ensure_model_file

            weights_path = ensure_model_file(weights_key)
        self.model = build_inception_resnet_v1(self.embedding_size, INPUT_SIZE)
        count = load_pretrained_weights(self.model, Path(weights_path))
        logger.info("Loaded %s: %d weighted layers, %s parameters", model_name, count, f"{self.model.count_params():,}")

        # tf.function compiles the forward pass into a TensorFlow graph once, which is much
        # faster than model.predict() for the small batches (1-5 faces) of a live camera.
        self._forward = tf.function(lambda x: self.model(x, training=False), reduce_retracing=True)

    def embed(self, faces: np.ndarray | list[np.ndarray]) -> np.ndarray:
        """Embeddings for one aligned face (H, W, 3) or a batch (list or (n, H, W, 3)).

        Always returns shape (n, embedding_size), each row with length 1.
        """
        batch = [faces] if isinstance(faces, np.ndarray) and faces.ndim == 3 else list(faces)
        if not batch:
            return np.empty((0, self.embedding_size), np.float32)
        for face in batch:
            if not isinstance(face, np.ndarray) or face.shape != (INPUT_SIZE, INPUT_SIZE, 3):
                shape = getattr(face, "shape", type(face).__name__)
                raise ValueError(f"Each face must be an aligned {INPUT_SIZE}x{INPUT_SIZE}x3 image, got {shape}")

        x = np.stack([preprocess_for_model(face, self.normalization) for face in batch])
        raw = self._forward(tf.convert_to_tensor(x)).numpy()
        return l2_normalize(raw)


def l2_normalize(vectors: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Scale each row to length 1, so cosine similarity becomes a plain dot product
    and only the DIRECTION of the embedding matters, not its size."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, eps)).astype(np.float32)
