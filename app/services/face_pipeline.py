"""The full per-frame pipeline from Phases 2-5, in one call:

    frame -> detect faces -> landmarks -> align -> embedding

Used by registration (Phase 6) and recognition (Phase 7). The heavy models are
loaded once, when the pipeline is created, and reused for every frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.alignment.face_alignment import AlignedFace, align_face
from app.detection.face_detector import FaceDetection, FaceDetector, create_face_detector
from app.landmarks.face_landmarks import FaceLandmarkDetector, FaceLandmarks, create_landmark_detector
from app.recognition.embedding_model import FaceEmbedder


@dataclass(frozen=True)
class FaceResult:
    """Everything the pipeline knows about one face in one frame."""

    detection: FaceDetection
    landmarks: FaceLandmarks
    aligned: AlignedFace
    embedding: np.ndarray  # (dim,), length 1


class FacePipeline:
    def __init__(
        self,
        detector: FaceDetector | None = None,
        landmarker: FaceLandmarkDetector | None = None,
        embedder: FaceEmbedder | None = None,
    ) -> None:
        self.detector = detector or create_face_detector()
        self.landmarker = landmarker or create_landmark_detector()
        self.embedder = embedder or FaceEmbedder()

    @property
    def model_name(self) -> str:
        return self.embedder.model_name

    def process(self, frame: np.ndarray) -> list[FaceResult]:
        """All faces in the frame, largest first. Faces whose landmarks cannot be
        found are skipped (they could not be aligned, so not recognised either)."""
        found = []
        for detection in self.detector.detect(frame):
            landmarks = self.landmarker.detect_for_face(frame, detection)
            if landmarks is not None:
                found.append((detection, landmarks, align_face(frame, landmarks)))
        if not found:
            return []
        embeddings = self.embedder.embed([aligned.image for _, _, aligned in found])  # one batch
        return [FaceResult(d, lm, al, emb) for (d, lm, al), emb in zip(found, embeddings)]

    def close(self) -> None:
        self.landmarker.close()

    def __enter__(self) -> "FacePipeline":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
