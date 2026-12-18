"""Recognition over time: pipeline + matcher + tracker + liveness + logging (Phases 7-9).

Per frame:
    faces = pipeline.process(frame)          detect, landmarks, align, embed
    tracks = tracker.update(boxes)           which person-in-view is each face?
    for each face:
        matcher.match(embedding)             -> track history -> stable known/unknown decision
        liveness.update(landmarks)           -> checking / live / failed (per track)
    log each decided track at most once per cooldown (and again if the outcome changes)

Access rule (business logic):
    known + live            -> Granted   (Phase 10 marks attendance here)
    known + not yet live    -> "Please blink or turn your head" (nothing logged yet)
    known + liveness failed -> Denied, logged as "liveness_failed" (possible photo attack)
    unknown                 -> Denied, logged as "unknown" (no image, no embedding)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

import numpy as np

from app.config import Settings, settings
from app.database import repository
from app.liveness.liveness_detector import LivenessDetector, LivenessState
from app.recognition.face_matcher import FaceMatcher, MatchResult
from app.services.face_pipeline import FacePipeline, FaceResult
from app.services.face_tracker import FaceTracker, Track

LivenessStatus = Literal["live", "checking", "failed", "off"]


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
    liveness: LivenessStatus = "off"
    liveness_message: str = ""

    @property
    def granted(self) -> bool:
        return self.status == "known" and self.liveness in ("live", "off")

    @property
    def access(self) -> str:
        if self.status == "checking" or (self.status == "known" and self.liveness == "checking"):
            return "Checking..."
        return "Granted" if self.granted else "Denied"

    @property
    def lines(self) -> list[str]:
        """The text shown next to the face."""
        title = {"known": self.name, "unknown": "Unknown Person", "checking": "Checking..."}[self.status]
        lines = [title, f"Similarity: {self.similarity:.2f}"]
        if self.status == "known" and self.liveness in ("checking", "failed"):
            lines.append(self.liveness_message)
        lines.append(f"Access: {self.access}")
        return lines


class RecognitionService:
    def __init__(self, pipeline: FacePipeline, matcher: FaceMatcher, db=None, config: Settings = settings) -> None:
        self.pipeline = pipeline
        self.matcher = matcher
        self.db = db                    # None = do not log (e.g. demos without a database)
        self.config = config
        self.tracker = FaceTracker(config.track_iou_threshold, config.track_max_missing_s, config.decision_frames)
        self._liveness: dict[int, LivenessDetector] = {}

    def _liveness_for(self, track: Track, face: FaceResult, now: float) -> LivenessState | None:
        if not self.config.liveness_enabled:
            return None
        detector = self._liveness.setdefault(track.track_id, LivenessDetector(self.config))
        return detector.update(face.landmarks, now)

    def process(self, frame: np.ndarray, now: float, wall_time: datetime | None = None) -> list[FaceDecision]:
        """`now`: monotonic seconds (for timing); `wall_time`: real time for the log (default: now, UTC)."""
        faces = self.pipeline.process(frame)
        tracks = self.tracker.update([f.detection.box for f in faces], now)
        # Forget liveness state of faces that left the view (a returning face starts over)
        self._liveness = {tid: det for tid, det in self._liveness.items() if tid in self.tracker.tracks}

        decisions = []
        for face, track in zip(faces, tracks):
            match = self.matcher.match(face.embedding)
            track.add_result(match, self.tracker.frames_needed)
            live = self._liveness_for(track, face, now)
            liveness: LivenessStatus = live.status if live else "off"
            message = live.message if live else ""

            decision = track.decision
            if decision is None:
                decisions.append(FaceDecision(track.track_id, face, "checking", match.similarity,
                                              liveness=liveness, liveness_message=message))
                continue
            result = FaceDecision(
                track.track_id, face, decision.status, decision.similarity, decision.name,
                decision.employee_id, decision.user_id, decision.reason, liveness, message,
            )
            decisions.append(result)
            self._maybe_log(track, result, now, wall_time)
        return decisions

    @staticmethod
    def _log_outcome(d: FaceDecision) -> str | None:
        """What to write to the recognition log for this decision (None = nothing yet)."""
        if d.status == "unknown":
            return "unknown"
        if d.status == "known":
            if d.granted:
                return "known"
            if d.liveness == "failed":
                return "liveness_failed"
        return None  # still checking

    def _maybe_log(self, track: Track, d: FaceDecision, now: float, wall_time: datetime | None) -> None:
        """Log once per track per cooldown, or immediately if the outcome changed."""
        outcome = self._log_outcome(d)
        if self.db is None or outcome is None:
            return
        key = (outcome, d.user_id)
        changed = track.logged_decision != key
        cooled_down = track.last_logged is None or now - track.last_logged >= self.config.log_cooldown_s
        if not (changed or cooled_down):
            return
        with self.db.session() as session:
            repository.add_recognition_log(
                session,
                user_id=d.user_id if outcome != "unknown" else None,
                timestamp=wall_time or datetime.now(timezone.utc),
                similarity=round(d.similarity, 4),
                result=outcome,
                reason=d.reason or ("no blink or head movement" if outcome == "liveness_failed" else ""),
            )
        track.last_logged, track.logged_decision = now, key
