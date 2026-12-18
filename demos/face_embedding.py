"""Live demo for Phase 5: face embeddings and cosine similarity.

Run:  python -m demos.face_embedding
Keys: r = use the largest face now as the reference, c = clear it, q or Esc = quit

Every face in view is turned into an embedding. After you press r, each face shows
its cosine similarity to the reference: try turning your head, changing the light,
or having someone else step in. The reference is kept in memory only, never saved.
"""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np

from app.alignment.face_alignment import align_face
from app.camera import open_camera, read_frame
from app.config import settings
from app.detection.face_detector import create_face_detector
from app.landmarks.face_landmarks import create_landmark_detector
from app.recognition.embedding_model import FaceEmbedder
from demos import run_demo

WINDOW = "Phase 5 - Face embeddings (r: set reference, c: clear, q: quit)"
# Colour cut-off: the configured recognition threshold (chosen in Phase 7, see app/config.py).
DEMO_THRESHOLD = settings.recognition_threshold


def main() -> None:
    detector = create_face_detector()
    embedder = FaceEmbedder()
    reference: np.ndarray | None = None
    print(f"Model: {embedder.model_name} ({embedder.embedding_size}-d), normalisation: {embedder.normalization}")

    with create_landmark_detector() as landmarker, open_camera() as cap:
        while True:
            frame = read_frame(cap)
            start = time.perf_counter()
            detections = detector.detect(frame)
            pairs = [(d, lm) for d in detections if (lm := landmarker.detect_for_face(frame, d)) is not None]
            aligned = [align_face(frame, lm).image for _, lm in pairs]
            embeddings = embedder.embed(aligned)
            ms = (time.perf_counter() - start) * 1000

            out = frame.copy()
            for (det, _), emb in zip(pairs, embeddings):
                x, y, w, h = det.box
                if reference is None:
                    color, text = (200, 200, 200), f"emb[:3]={np.round(emb[:3], 2).tolist()}"
                else:
                    similarity = float(emb @ reference)
                    color = (0, 200, 0) if similarity >= DEMO_THRESHOLD else (0, 0, 255)
                    text = f"similarity {similarity:.2f}"
                cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
                cv2.putText(out, text, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            status = f"{embedder.model_name} | faces: {len(pairs)} | {ms:.0f} ms | reference: {'set' if reference is not None else 'press r'}"
            cv2.putText(out, status, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(WINDOW, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r") and len(embeddings):
                reference = embeddings[0]  # largest face
                print("Reference set")
            if key == ord("c"):
                reference = None
    cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(run_demo(main))
