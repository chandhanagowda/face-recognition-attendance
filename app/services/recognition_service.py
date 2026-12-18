"""Recognition over time: pipeline + matcher + tracker + liveness + logging + attendance (Phases 7-10).

Per frame:
    faces = pipeline.process(frame)          detect, landmarks, align, embed
    tracks = tracker.update(boxes)           which person-in-view is each face?
    for each face:
        matcher.match(embedding)             -> track history -> stable known/unknown decision
        liveness.update(landmarks)           -> checking / live / failed (per track)
    log each decided track at most once per cooldown (and again if the outcome changes)
    granted faces -> attendance.mark() (once per track; duplicates blocked by the database cooldown)

Access rule (business logic):
    known + live            -> Granted, attendance marked ("Attendance Marked 09:42 AM")
    known + not yet live    -> "Please blink or turn your head" (nothing logged yet)
    known + liveness failed -> Denied, logged as "liveness_failed" (possible photo attack)
    unknown                 -> Denied, logged as "unknown" (no image, no embedding)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Literal

import numpy as np

from app.config import Settings, settings
from app.database import repository
from app.liveness.liveness_detector import LivenessDetector, LivenessState
from app.recognition.face_matcher import FaceMatcher, MatchResult
from app.services.attendance_service import AttendanceResult, AttendanceService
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
    attendance: AttendanceResult | None = None   # set only for granted faces (and only with a database)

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
        if self.granted and self.attendance is not None:
            lines.append(self.attendance.line)
        return lines


class RecognitionService:
    def __init__(self, pipeline: FacePipeline, matcher: FaceMatcher, db=None, config: Settings = settings,
                 mark_attendance: bool = True) -> None:
        self.pipeline = pipeline
        self.matcher = matcher
        self.db = db                    # None = no logs and no attendance (e.g. demos without a database)
        self.config = config
        self.tracker = FaceTracker(config.track_iou_threshold, config.track_max_missing_s, config.decision_frames)
        self.attendance = AttendanceService(db, config) if db is not None and mark_attendance else None
        self._liveness: dict[int, LivenessDetector] = {}
        # track_id -> (status, user_id) its liveness was gathered for; see _check_identity
        self._liveness_identity: dict[int, tuple] = {}
        # track_id -> (result, monotonic time it was checked): avoids a database query every frame
        self._attendance: dict[int, tuple[AttendanceResult, float]] = {}

    def _liveness_for(self, track: Track, face: FaceResult, now: float) -> LivenessState | None:
        if not self.config.liveness_enabled:
            return None
        detector = self._liveness.setdefault(track.track_id, LivenessDetector(self.config))
        return detector.update(face.landmarks, now)

    def _check_identity(self, track: Track) -> None:
        """Liveness belongs to the face that showed it. If a track's decision changes to a
        different person (e.g. someone blinks, then holds a photo of an employee where their
        face was, so the tracker keeps the same track), liveness starts over for the new face."""
        if track.decision is None:
            return
        identity = (track.decision.status, track.decision.user_id)
        if self._liveness_identity.setdefault(track.track_id, identity) != identity:
            self._liveness.pop(track.track_id, None)
            self._liveness_identity[track.track_id] = identity

    def process(self, frame: np.ndarray, now: float, wall_time: datetime | None = None) -> list[FaceDecision]:
        """`now`: monotonic seconds (for timing); `wall_time`: real time for the log (default: now, UTC)."""
        faces = self.pipeline.process(frame)
        tracks = self.tracker.update([f.detection.box for f in faces], now)
        # Forget liveness state of faces that left the view (a returning face starts over)
        self._liveness = {tid: det for tid, det in self._liveness.items() if tid in self.tracker.tracks}
        self._attendance = {tid: a for tid, a in self._attendance.items() if tid in self.tracker.tracks}
        self._liveness_identity = {tid: i for tid, i in self._liveness_identity.items() if tid in self.tracker.tracks}

        decisions = []
        for face, track in zip(faces, tracks):
            match = self.matcher.match(face.embedding)
            track.add_result(match, self.tracker.frames_needed)
            self._check_identity(track)
            live =self._liveness_for(track, face, now)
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
            if result.granted:
                result = replace(result, attendance=self._attendance_for(track, result, now, wall_time))
            decisions.append(result)
            self._maybe_log(track, result, now, wall_time)
        return decisions

    def _attendance_for(self, track: Track, d: FaceDecision, now: float,
                        wall_time: datetime | None) -> AttendanceResult | None:
        """Mark attendance the first time a track is granted, then reuse that result.
        Asks the database again only if the track's person changes or the cooldown has
        passed (someone standing in view for longer than the cooldown)."""
        if self.attendance is None:
            return None
        cached = self._attendance.get(track.track_id)
        if cached is not None:
            result, checked_at = cached
            if result.user_id == d.user_id and now - checked_at < self.attendance.cooldown.total_seconds():
                return result
        result = self.attendance.mark(d.user_id, d.name, d.similarity, wall_time or datetime.now(timezone.utc))
        self._attendance[track.track_id] = (result, now)
        return result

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
