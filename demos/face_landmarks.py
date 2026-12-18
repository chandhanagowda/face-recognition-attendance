"""Live demo for Phase 3: face boxes (Phase 2) + facial landmarks (Phase 3).

Run:  python -m demos.face_landmarks
Keys: q or Esc = quit, m = show/hide all 478 mesh points, s = save a snapshot
"""
from __future__ import annotations

import sys
import time
from datetime import datetime

import cv2

from app.camera import open_camera, read_frame
from app.config import settings
from app.detection.face_detector import create_face_detector, draw_detections
from app.landmarks.face_landmarks import create_landmark_detector, draw_landmarks
from demos import run_demo

WINDOW = "Phase 3 - Facial landmarks (q: quit, m: mesh, s: snapshot)"


def main() -> None:
    detector = create_face_detector()
    show_mesh = False
    with create_landmark_detector() as landmarker, open_camera() as cap:
        while True:
            frame = read_frame(cap)
            start = time.perf_counter()
            detections = detector.detect(frame)
            faces = [lm for d in detections if (lm := landmarker.detect_for_face(frame, d)) is not None]
            ms = (time.perf_counter() - start) * 1000

            out = draw_landmarks(draw_detections(frame, detections), faces, show_mesh=show_mesh)
            status = f"faces: {len(detections)} | with landmarks: {len(faces)} | {ms:.0f} ms"
            cv2.putText(out, status, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(WINDOW, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("m"):
                show_mesh = not show_mesh
            if key == ord("s"):
                folder = settings.data_dir / "snapshots"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"landmarks_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(path), out)
                print(f"Saved {path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(run_demo(main))
