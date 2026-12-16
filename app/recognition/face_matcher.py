"""Phase 7: recognise a face by comparing its embedding with registered users.

COSINE SIMILARITY
    cos(a, b) = (a . b) / (|a| |b|)  = the cosine of the angle between two vectors.
      1.0  -> same direction (the model sees the same identity)
      0.0  -> unrelated (typical for two different people: LFW average 0.04)
     -1.0  -> opposite (rare in practice)
    Our embeddings already have length 1, so this is just the dot product a . b.
    Cosine ignores the vectors' length and compares only direction, which is what
    FaceNet-style models are trained to make meaningful.

1:N IDENTIFICATION
    The live face is compared with EVERY registered user in one matrix multiplication:
        similarities = gallery (N x 512)  @  face (512)   ->  N scores
    The best score wins, but only if it clears the threshold:
        best >= threshold  -> Known: that user
        otherwise          -> Unknown
    Note: with N users, a stranger gets N chances to match someone by accident, so the
    false-accept rate of a 1:N system grows with N. That is why the threshold is chosen
    with a low false-accept rate in mind (evaluation/RESULTS.md).

AMBIGUITY RULE (safety)
    If the two best users are BOTH above the threshold and almost equally similar, the
    system cannot tell them apart reliably: it reports Unknown rather than guessing
    (marking the wrong person present is worse than asking them to try again).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.config import settings
from app.database.repository import StoredFace


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine of the angle between two vectors (works for any length, not just unit vectors)."""
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Embeddings have different sizes: {a.shape[0]} vs {b.shape[0]}")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return 0.0 if denom == 0 else float(a @ b / denom)


@dataclass(frozen=True)
class MatchResult:
    status: Literal["known", "unknown"]
    similarity: float                 # best similarity found (shown even for Unknown)
    user_id: int | None = None
    name: str | None = None
    employee_id: str | None = None
    reason: str = ""                  # why it is Unknown: "below threshold", "ambiguous", "no users"

    @property
    def is_known(self) -> bool:
        return self.status == "known"

    @property
    def label(self) -> str:
        return self.name if self.is_known else "Unknown"


class FaceMatcher:
    """Holds every registered user's embedding in one matrix for fast 1:N search."""

    def __init__(
        self,
        gallery: list[StoredFace],
        threshold: float = settings.recognition_threshold,
        ambiguity_margin: float = settings.recognition_ambiguity_margin,
    ) -> None:
        if not -1.0 < threshold < 1.0:
            raise ValueError("threshold must be between -1 and 1")
        if ambiguity_margin < 0:
            raise ValueError("ambiguity_margin must be >= 0")
        self.threshold = threshold
        self.ambiguity_margin = ambiguity_margin
        self.users = list(gallery)
        dims = {face.embedding.shape[0] for face in self.users}
        if len(dims) > 1:
            raise ValueError(f"Gallery mixes embedding sizes {sorted(dims)}: they cannot be compared")
        self._matrix = (
            np.stack([face.embedding for face in self.users]).astype(np.float32)
            if self.users else np.empty((0, 0), np.float32)
        )

    @classmethod
    def from_database(cls, db, model_name: str, **kwargs) -> "FaceMatcher":
        """Load all users registered with `model_name` (call again after new registrations)."""
        from app.database import repository

        with db.session() as session:
            return cls(repository.load_faces(session, model_name), **kwargs)

    def __len__(self) -> int:
        return len(self.users)

    def similarities(self, embedding: np.ndarray) -> np.ndarray:
        """Cosine similarity of one (unit-length) embedding to every registered user."""
        if not self.users:
            return np.empty(0, np.float32)
        embedding = np.asarray(embedding, np.float32).ravel()
        if embedding.shape[0] != self._matrix.shape[1]:
            raise ValueError(f"Embedding has {embedding.shape[0]} values, gallery uses {self._matrix.shape[1]}")
        norm = np.linalg.norm(embedding)
        return self._matrix @ (embedding / norm) if norm > 0 else np.zeros(len(self.users), np.float32)

    def match(self, embedding: np.ndarray) -> MatchResult:
        """Identify one face: the best user above the threshold, or Unknown."""
        if not self.users:
            return MatchResult("unknown", 0.0, reason="no users registered")
        scores = self.similarities(embedding)
        order = np.argsort(scores)[::-1]
        best = int(order[0])
        best_score = float(scores[best])

        if best_score < self.threshold:
            return MatchResult("unknown", best_score, reason="below threshold")
        if len(order) > 1:
            second = float(scores[order[1]])
            if second >= self.threshold and best_score - second < self.ambiguity_margin:
                return MatchResult("unknown", best_score, reason="ambiguous: matches two users")

        user = self.users[best]
        return MatchResult("known", best_score, user.user_id, user.name, user.employee_id)
