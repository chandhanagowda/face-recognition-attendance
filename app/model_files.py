"""Download pretrained model files on first use and verify them.

Model weights are not committed to Git (they are binary and can be large). Each file
is listed here with its official download URL and SHA-256 checksum; the checksum
guarantees the file is exactly the one this project was tested with (not truncated,
corrupted, or swapped for something else).
"""
from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from app.config import settings
from app.errors import AppError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelFile:
    filename: str
    url: str
    sha256: str
    description: str


MODEL_FILES: dict[str, ModelFile] = {
    "yunet": ModelFile(
        filename="face_detection_yunet_2023mar.onnx",
        url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        description="YuNet face detector (OpenCV Zoo)",
    ),
    "face_landmarker": ModelFile(
        filename="face_landmarker.task",
        # Pinned to version 1 (not "latest") so the checksum and behaviour never change silently.
        url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        description="MediaPipe FaceLandmarker (478 facial landmarks)",
    ),
    # Pretrained FaceNet (Inception-ResNet-v1) weights in Keras HDF5 format, as published
    # by the DeepFace project. Same network, different embedding size (last layer).
    "facenet128": ModelFile(
        filename="facenet_weights.h5",
        url="https://github.com/serengil/deepface_models/releases/download/v1.0/facenet_weights.h5",
        sha256="90659cc97bfda5999120f95d8e122f4d262cca11715a21e59ba024bcce816d5c",
        description="FaceNet Inception-ResNet-v1 weights, 128-d embeddings (~92 MB)",
    ),
    "facenet512": ModelFile(
        filename="facenet512_weights.h5",
        url="https://github.com/serengil/deepface_models/releases/download/v1.0/facenet512_weights.h5",
        sha256="3f76b5117a9ca574d536af8199e6720089eb4ad3dc7e93534496d88265de864f",
        description="FaceNet Inception-ResNet-v1 weights, 512-d embeddings (~95 MB)",
    ),
}


class ModelDownloadError(AppError, RuntimeError):
    """A model file could not be downloaded or failed its checksum."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model_file(key: str, models_dir: Path | None = None) -> Path:
    """Return the local path of a model file, downloading and verifying it if needed."""
    spec = MODEL_FILES[key]
    models_dir = Path(models_dir or settings.models_dir)
    path = models_dir / spec.filename

    if path.is_file():
        if _sha256(path) == spec.sha256:
            return path
        logger.warning("%s failed its checksum; downloading it again", path.name)

    models_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s ...", spec.description)
    # Download to a temporary file first so an interrupted download never leaves a broken model behind.
    with tempfile.NamedTemporaryFile(dir=models_dir, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
    try:
        with urllib.request.urlopen(spec.url, timeout=60) as response, tmp_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        actual = _sha256(tmp_path)
        if actual != spec.sha256:
            raise ModelDownloadError(f"Checksum mismatch for {spec.filename}: expected {spec.sha256}, got {actual}")
        tmp_path.replace(path)
    except ModelDownloadError:
        raise
    except Exception as exc:
        raise ModelDownloadError(
            f"Could not download {spec.filename} from {spec.url}: {exc}. "
            f"Download it manually into {models_dir}."
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
    return path
