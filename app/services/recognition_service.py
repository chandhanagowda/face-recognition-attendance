"""Recognition over time: pipeline + matcher + tracker + logging (Phases 7-8).

Per frame:
    faces = pipeline.process(frame)          detect, landmarks, align, embed
    tracks = tracker.update(boxes)           which person-in-view is each face?
    for each face: matcher.match(embedding)  -> track history -> stable decision
    log each decided track at most once per cooldown (and again if the decision changes)

Unknown people:
    Shown as "Unknown Person / Similarity: 0.41 / Access: Denied". The log keeps only
    the time, the score and the reason: no image and no embedding.

Phase 9 adds the liveness check and Phase 10 marks attendance; both plug in here.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

import numpy as np

from app.config import Settings, settings
from app.database import repository
from app.recognition.face_matcher import FaceMatcher, MatchResult
from app.services.face_pipeline import FacePipeline, FaceResult
from app.services.face_tracker import FaceTracker


@dataclass(frozen=True)
class FaceDecision:
    """What to show for one face in one frame."""

    track_id: int
    face: FaceResult
    status: Literal["known", "unknown", "checking"]
    similarity: float                 # this frame's similarity while checking, else the decision's average
    name: str | None = None
    employee_id: str | None = None
    user_id: int | None = None
    reason: str = ""

    @property
    def access(self) -> str:
        return {"known": "Granted", "unknown": "Denied", "checking": "Checking..."}[self.status]

    @property
    def lines(self) -> list[str]:
        """The text shown next to the face."""
        title = {"known": self.name, "unknown": "Unknown Person", "checking": "Checking..."}[self.status]
        return [title, f"Similarity: {self.similarity:.2f}", f"Access: {self.access}"]


class RecognitionService:
    def __init__(self, pipeline: FacePipeline, matcher: FaceMatcher, db=None, config: Settings = settings) -> None:
        self.pipeline = pipeline
        self.matcher = matcher
        self.db = db                    # None = do not log (e.g. demos without a database)
        self.config = config
        self.tracker = FaceTracker(config.track_iou_threshold, config.track_max_missing_s, config.decision_frames)

    def process(self, frame: np.ndarray, now: float, wall_time: datetime | None = None) -> list[FaceDecision]:
        """`now`: monotonic seconds (for timing); `wall_time`: real time for the log (default: now, UTC)."""
        faces = self.pipeline.process(frame)
        tracks = self.tracker.update([f.detection.box for f in faces], now)

        decisions = []
        for face, track in zip(faces, tracks):
            match = self.matcher.match(face.embedding)
            track.add_result(match, self.tracker.frames_needed)
            decision = track.decision
            if decision is None:
                decisions.append(FaceDecision(track.track_id, face, "checking", match.similarity))
                continue
            decisions.append(FaceDecision(
                track.track_id, face, decision.status, decision.similarity,
                decision.name, decision.employee_id, decision.user_id, decision.reason,
            ))
            self._maybe_log(track, decision, now, wall_time)
        return decisions

    def _maybe_log(self, track, decision: MatchResult, now: float, wall_time: datetime | None) -> None:
        """Log once per track per cooldown, or immediately if the decision changed."""
        if self.db is None:
            return
        key = (decision.status, decision.user_id)
        changed = track.logged_decision != key
        cooled_down = track.last_logged is None or now - track.last_logged >= self.config.log_cooldown_s
        if not (changed or cooled_down):
            return
        with self.db.session() as session:
            repository.add_recognition_log(
                session,
                user_id=decision.user_id if decision.is_known else None,
                timestamp=wall_time or datetime.now(timezone.utc),
                similarity=round(decision.similarity, 4),
                result=decision.status,
                reason=decision.reason,
            )
        track.last_logged, track.logged_decision = now, key
