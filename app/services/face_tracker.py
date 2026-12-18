"""Follow faces from frame to frame and make stable decisions (Phase 8).

WHY a tracker?
    Recognition runs on every frame (~15 per second). Without remembering which face
    is which across frames:
      * one person standing in view would be logged 15 times a second;
      * a single bad frame (blur, head turn) would make a known person flicker to
        "Unknown" and back.
    The tracker gives each face a stable track ID, so decisions and logs are made
    per person-in-view, not per frame.

HOW (IoU matching, the simplest kind of tracking):
    IoU (intersection over union) = overlap area of two boxes / their combined area.
    Each new box is matched to the existing track whose last box overlaps it most
    (if IoU >= 0.3). Unmatched boxes start new tracks; tracks not seen for 1 second
    are dropped. Greedy matching, highest IoU first, so two people side by side keep
    their own tracks.

DECISION RULE:
    A track's decision changes only when the last N frames (default 3) all agree:
        N x same known user -> Known (that user)
        N x unknown         -> Unknown
        anything else       -> keep the previous decision ("Checking..." at first)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import count

from app.config import settings
from app.recognition.face_matcher import MatchResult


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over union of two (x, y, w, h) boxes: 1 = identical, 0 = no overlap."""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    box: tuple[int, int, int, int]
    last_seen: float
    history: deque = field(default_factory=lambda: deque(maxlen=settings.decision_frames))
    decision: MatchResult | None = None      # None = still "Checking..."
    last_logged: float | None = None         # when this track was last written to the log
    logged_decision: tuple | None = None     # (status, user_id) of the last logged decision

    def add_result(self, result: MatchResult, frames_needed: int) -> None:
        """Record this frame's match and update the decision if the last N frames agree."""
        self.history.append(result)
        if len(self.history) < frames_needed:
            return
        recent = list(self.history)[-frames_needed:]
        keys = {(r.status, r.user_id) for r in recent}
        if len(keys) == 1:  # all agree
            mean_similarity = sum(r.similarity for r in recent) / len(recent)
            latest = recent[-1]
            self.decision = MatchResult(latest.status, mean_similarity, latest.user_id, latest.name,
                                        latest.employee_id, latest.reason)


class FaceTracker:
    def __init__(
        self,
        iou_threshold: float = settings.track_iou_threshold,
        max_missing_s: float = settings.track_max_missing_s,
        frames_needed: int = settings.decision_frames,
    ) -> None:
        if frames_needed < 1:
            raise ValueError("frames_needed must be at least 1")
        self.iou_threshold = iou_threshold
        self.max_missing_s = max_missing_s
        self.frames_needed = frames_needed
        self.tracks: dict[int, Track] = {}
        self._ids = count(1)

    def update(self, boxes: list[tuple[int, int, int, int]], now: float) -> list[Track]:
        """Assign each box (in order) to a track. Returns the tracks in the same order."""
        # Forget faces that left the view
        self.tracks = {tid: t for tid, t in self.tracks.items() if now - t.last_seen <= self.max_missing_s}

        # Greedy matching: best-overlapping (track, box) pairs first
        candidates = sorted(
            ((iou(t.box, box), tid, i) for tid, t in self.tracks.items() for i, box in enumerate(boxes)),
            reverse=True,
        )
        assigned: dict[int, int] = {}
        used_tracks: set[int] = set()
        for overlap, tid, i in candidates:
            if overlap < self.iou_threshold:
                break
            if tid in used_tracks or i in assigned:
                continue
            assigned[i] = tid
            used_tracks.add(tid)

        result = []
        for i, box in enumerate(boxes):
            if i in assigned:
                track = self.tracks[assigned[i]]
                track.box, track.last_seen = box, now
            else:
                track = Track(next(self._ids), box, now, deque(maxlen=max(self.frames_needed, 1)))
                self.tracks[track.track_id] = track
            result.append(track)
        return result
