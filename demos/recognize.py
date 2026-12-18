"""Live recognition demo (Phases 7-10): who is in front of the camera, are they live, mark attendance.

Run:  python -m demos.recognize [--no-log] [--no-liveness]
Keys: q or Esc = quit, r = reload users (after registering someone new)

Known + live:       name / Similarity / Access: Granted                       (green)
                    + "Attendance Marked 09:42 AM" (or "Already marked at ...")
Known, not yet live: name / Similarity / Please blink or turn your head        (orange)
Known, no liveness in 5 s: ... / Access: Denied, logged as liveness_failed      (red)
Unknown people:     Unknown Person / Similarity / Access: Denied               (red)
Each decision needs 3 agreeing frames ("Checking..." until then). Decisions are
written to the recognition log once per person per minute (no images, no embeddings).
Liveness is BASIC (blink / head turn), not production-grade anti-spoofing.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace

import cv2

from app.camera import open_camera, read_frame
from app.config import settings
from app.database.database import Database
from app.recognition.face_matcher import FaceMatcher
from app.services.face_pipeline import FacePipeline
from app.services.recognition_service import RecognitionService
from app.visualization import draw_decisions
from demos import run_demo

WINDOW = "Recognition (q: quit, r: reload users)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-log", action="store_true", help="do not write recognition logs or attendance")
    parser.add_argument("--no-liveness", action="store_true", help="grant access on recognition alone")
    args = parser.parse_args()
    config = replace(settings, liveness_enabled=False) if args.no_liveness else settings

    db = Database()
    with FacePipeline() as pipeline, open_camera() as cap:
        matcher = FaceMatcher.from_database(db, pipeline.model_name)
        service = RecognitionService(pipeline, matcher, None if args.no_log else db, config)
        print(f"{len(matcher)} registered users, threshold {matcher.threshold}")
        while True:
            frame = read_frame(cap)
            start = time.perf_counter()
            decisions = service.process(frame, time.monotonic())
            ms = (time.perf_counter() - start) * 1000

            out = draw_decisions(frame, decisions)
            liveness = config.liveness_mode if config.liveness_enabled else "off"
            status = (f"users: {len(matcher)} | threshold {config.recognition_threshold} | liveness: {liveness}"
                      f" | faces: {len(decisions)} | {ms:.0f} ms")
            cv2.putText(out, status, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(WINDOW, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                service.matcher = FaceMatcher.from_database(db, pipeline.model_name)
                print(f"Reloaded: {len(service.matcher)} users")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(run_demo(main))
