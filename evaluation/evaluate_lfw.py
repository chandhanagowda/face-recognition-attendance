"""Measure face-verification accuracy on LFW (Labeled Faces in the Wild).

LFW's test set has 1,000 pairs of photos: 500 of the same person (different photos)
and 500 of different people. For each pair we run the FULL pipeline
(detect -> landmarks -> align -> embed) on both photos and compute the cosine
similarity of the embeddings. A good model gives high similarity to same-person
pairs and low similarity to different-person pairs.

Reported per configuration (model x pixel normalisation):
  * ROC AUC:        probability that a random same-person pair scores higher than a
                    random different-person pair (1.0 = perfect, 0.5 = random guessing)
  * best accuracy:  accuracy at the best possible threshold, and that threshold
  * mean similarity of same-person and of different-person pairs

The data (~200 MB) is downloaded by scikit-learn into data/lfw/ (gitignored). LFW is
for research and benchmarking; it is used only to measure the model, never stored in
the repository or the attendance database.

Run:  python -m evaluation.evaluate_lfw [--pairs 1000]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.datasets import fetch_lfw_pairs
from sklearn.metrics import roc_auc_score, roc_curve

from app.alignment.face_alignment import align_face
from app.config import settings
from app.detection.face_detector import create_face_detector
from app.landmarks.face_landmarks import create_landmark_detector
from app.recognition.embedding_model import FaceEmbedder

CONFIGS = [
    ("facenet128", "standardize"),
    ("facenet128", "minus_one_to_one"),
    ("facenet512", "standardize"),
    ("facenet512", "minus_one_to_one"),
]


def load_pairs(limit: int | None):
    data = fetch_lfw_pairs(
        subset="test",
        data_home=str(settings.data_dir / "lfw"),
        color=True,
        resize=1.0,     # full resolution...
        slice_=None,    # ...and the whole 250x250 photo, not scikit-learn's tight centre crop
        download_if_missing=True,
    )
    pairs, labels = data.pairs, data.target  # labels: 1 = same person, 0 = different
    if limit:
        # Keep the classes balanced when using a subset
        idx = np.concatenate([np.where(labels == 1)[0][: limit // 2], np.where(labels == 0)[0][: limit // 2]])
        pairs, labels = pairs[idx], labels[idx]
    return pairs, labels


def align_all(images: np.ndarray):
    """Run detect -> landmarks -> align on every image. Returns aligned faces (None if failed)."""
    detector = create_face_detector()
    aligned = []
    with create_landmark_detector() as landmarker:
        for img in images:
            bgr = np.ascontiguousarray((img[..., ::-1] * (255 if img.max() <= 1 else 1)).astype(np.uint8))
            detections = detector.detect(bgr)
            if not detections:
                aligned.append(None)
                continue
            # LFW photos are centred on the labelled person: pick the face nearest the centre.
            h, w = bgr.shape[:2]
            det = min(detections, key=lambda d: (d.box[0] + d.box[2] / 2 - w / 2) ** 2 + (d.box[1] + d.box[3] / 2 - h / 2) ** 2)
            lm = landmarker.detect_for_face(bgr, det)
            aligned.append(None if lm is None else align_face(bgr, lm).image)
    return aligned


def evaluate(similarities: np.ndarray, labels: np.ndarray) -> dict:
    fpr, tpr, thresholds = roc_curve(labels, similarities)
    # accuracy at each threshold = (true positives + true negatives) / total
    pos, neg = labels.sum(), len(labels) - labels.sum()
    accuracy = (tpr * pos + (1 - fpr) * neg) / len(labels)
    best = int(np.argmax(accuracy))
    return {
        "roc_auc": round(float(roc_auc_score(labels, similarities)), 4),
        "best_accuracy": round(float(accuracy[best]), 4),
        "best_threshold": round(float(thresholds[best]), 3),
        "mean_same": round(float(similarities[labels == 1].mean()), 3),
        "mean_different": round(float(similarities[labels == 0].mean()), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=None, help="use a balanced subset of the 1000 test pairs")
    args = parser.parse_args()

    pairs, labels = load_pairs(args.pairs)
    print(f"LFW test pairs: {len(labels)} ({labels.sum()} same person, {len(labels) - labels.sum()} different)")

    start = time.perf_counter()
    flat = pairs.reshape(-1, *pairs.shape[2:])  # (2n, H, W, 3): both photos of every pair
    aligned = align_all(flat)
    ok = np.array([a is not None for a in aligned]).reshape(-1, 2).all(axis=1)
    print(f"Faces aligned in {time.perf_counter() - start:.0f}s; pairs where both faces were found: {ok.sum()}/{len(ok)}")

    faces = [a for a in aligned if a is not None]
    index = np.cumsum([a is not None for a in aligned]) - 1  # position of each image in `faces`
    results = {}
    for model_name, normalization in CONFIGS:
        embedder = FaceEmbedder(model_name, normalization)
        emb = np.concatenate([embedder.embed(faces[i:i + 32]) for i in range(0, len(faces), 32)])
        sims = np.array([
            float(emb[index[2 * i]] @ emb[index[2 * i + 1]]) for i in np.where(ok)[0]
        ])
        key = f"{model_name}/{normalization}"
        results[key] = evaluate(sims, labels[ok])
        print(f"{key:30s} {results[key]}")

    out = settings.data_dir / "lfw_evaluation.json"
    out.write_text(json.dumps({"pairs_evaluated": int(ok.sum()), "results": results}, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
