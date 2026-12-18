"""Live demo for Phase 4: raw face crop vs aligned face, side by side.

Run:  python -m demos.face_alignment
Keys: q or Esc = quit, s = save a snapshot. Tilt your head: the aligned face stays upright.
"""
from __future__ import annotations

import sys
from datetime import datetime

import cv2
import numpy as np

from app.alignment.face_alignment import align_face
from app.camera import open_camera, read_frame
from app.config import settings
from app.detection.face_detector import create_face_detector, crop_face, draw_detections
from app.landmarks.face_landmarks import create_landmark_detector
from demos import run_demo

WINDOW = "Phase 4 - Face alignment (q: quit, s: snapshot)"
PANEL = settings.aligned_face_size


def _label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return out


def main() -> None:
    detector = create_face_detector()
    with create_landmark_detector() as landmarker, open_camera() as cap:
        while True:
            frame = read_frame(cap)
            detections = detector.detect(frame)
            out = draw_detections(frame, detections)

            panels = []
            for det in detections[:3]:  # show up to 3 faces
                lm = landmarker.detect_for_face(frame, det)
                if lm is None:
                    continue
                aligned = align_face(frame, lm)
                raw = cv2.resize(crop_face(frame, det), (PANEL, PANEL))
                panels.append(np.hstack([
                    _label(raw, "raw crop"),
                    _label(aligned.image, f"aligned (roll {aligned.roll_degrees:+.0f})"),
                ]))
                # Draw the eye line that was levelled
                (rx, ry), (lx, ly) = lm.eye_centers()
                cv2.line(out, (int(rx), int(ry)), (int(lx), int(ly)), (255, 255, 0), 2)

            # Stack the face panels to the right of the camera image
            side = np.zeros((out.shape[0], PANEL * 2, 3), np.uint8)
            for i, panel in enumerate(panels):
                if (i + 1) * PANEL <= side.shape[0]:
                    side[i * PANEL:(i + 1) * PANEL] = panel
            view = np.hstack([out, side])
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                folder = settings.data_dir / "snapshots"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"alignment_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(path), view)
                print(f"Saved {path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(run_demo(main))
