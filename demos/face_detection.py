"""Live demo for Phase 2: draw boxes around every face the webcam sees.

Run:  python -m demos.face_detection [--detector yunet|haar]
Keys: q or Esc = quit, s = save a snapshot to data/snapshots/, d = switch detector
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

import cv2

from app.camera import open_camera, read_frame
from app.config import settings
from app.detection.face_detector import create_face_detector, draw_detections
from demos import run_demo

WINDOW = "Phase 2 - Face detection (q: quit, s: snapshot, d: switch detector)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector", choices=["yunet", "haar"], default=settings.face_detector)
    args = parser.parse_args()

    kind = args.detector
    detector = create_face_detector(kind)
    fps, last = 0.0, time.perf_counter()

    with open_camera() as cap:
        while True:
            frame = read_frame(cap)
            start = time.perf_counter()
            detections = detector.detect(frame)
            detect_ms = (time.perf_counter() - start) * 1000

            out = draw_detections(frame, detections)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))  # smoothed frames per second
            last = now
            status = f"{type(detector).__name__} | faces: {len(detections)} | {detect_ms:.0f} ms | {fps:.0f} FPS"
            cv2.putText(out, status, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(WINDOW, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                folder = settings.data_dir / "snapshots"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"detection_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(path), out)
                print(f"Saved {path}")
            if key == ord("d"):
                kind = "haar" if kind == "yunet" else "yunet"
                detector = create_face_detector(kind)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(run_demo(main))
