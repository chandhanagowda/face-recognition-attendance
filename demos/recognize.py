"""Live recognition demo (Phase 7): who is in front of the camera?

Run:  python -m demos.recognize
Keys: q or Esc = quit, r = reload users (after registering someone new)

Register people first with  python -m demos.register_user ...
"""
from __future__ import annotations

import time

import cv2

from app.camera import open_camera, read_frame
from app.config import settings
from app.database.database import Database
from app.recognition.face_matcher import FaceMatcher
from app.services.face_pipeline import FacePipeline

WINDOW = "Recognition (q: quit, r: reload users)"
GREEN, RED = (0, 200, 0), (0, 0, 255)


def main() -> None:
    db = Database()
    with FacePipeline() as pipeline, open_camera() as cap:
        matcher = FaceMatcher.from_database(db, pipeline.model_name)
        print(f"{len(matcher)} registered users, threshold {matcher.threshold}")
        while True:
            frame = read_frame(cap)
            start = time.perf_counter()
            faces = pipeline.process(frame)
            results = [matcher.match(face.embedding) for face in faces]
            ms = (time.perf_counter() - start) * 1000

            out = frame.copy()
            for face, result in zip(faces, results):
                x, y, w, h = face.detection.box
                color = GREEN if result.is_known else RED
                cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
                cv2.putText(out, f"{result.label}  {result.similarity:.2f}", (x, max(15, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            status = f"users: {len(matcher)} | threshold {settings.recognition_threshold} | faces: {len(faces)} | {ms:.0f} ms"
            cv2.putText(out, status, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(WINDOW, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                matcher = FaceMatcher.from_database(db, pipeline.model_name)
                print(f"Reloaded: {len(matcher)} users")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
