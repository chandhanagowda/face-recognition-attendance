"""Choose the recognition threshold with LFW's 10-fold protocol (Phase 7).

Why not just pick a number? The threshold decides the trade-off between two errors:
  * False accept (FAR): a different person scores above the threshold
                        -> a stranger is accepted as an employee (security failure)
  * False reject (FRR): the same person scores below the threshold
                        -> an employee is told "Unknown" and must try again (annoyance)
Raising the threshold lowers FAR and raises FRR.

Method:
  1. 6,000 LFW pairs (3,000 same person, 3,000 different), in LFW's 10 official folds.
  2. Run the full pipeline (detect -> landmarks -> align -> embed) on every photo.
  3. Cross-validation: for each fold, pick the most accurate threshold on the OTHER 9
     folds and measure accuracy on this fold. The threshold never sees the pairs it
     is tested on, so the accuracy is honest.
  4. FAR / FRR table for a range of thresholds over all 6,000 pairs.

Embeddings are cached in data/ so the analysis can be re-run quickly.
Run:  python -m evaluation.choose_threshold
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.datasets import fetch_lfw_pairs

from app.config import settings
from app.recognition.embedding_model import FaceEmbedder
from evaluation.evaluate_lfw import align_all

CACHE = settings.data_dir / "lfw_10fold_similarities.npz"
FOLDS = 10


def compute_similarities() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cosine similarity for every usable pair, its label and its fold number."""
    if CACHE.exists():
        data = np.load(CACHE)
        return data["similarities"], data["labels"], data["folds"]

    lfw = fetch_lfw_pairs(subset="10_folds", data_home=str(settings.data_dir / "lfw"),
                          color=True, resize=1.0, slice_=None)
    pairs, labels = lfw.pairs, lfw.target
    folds = np.arange(len(labels)) // (len(labels) // FOLDS)  # LFW lists the pairs fold by fold
    print(f"{len(labels)} pairs in {FOLDS} folds; aligning faces...")

    start = time.perf_counter()
    aligned = align_all(pairs.reshape(-1, *pairs.shape[2:]))
    ok = np.array([a is not None for a in aligned]).reshape(-1, 2).all(axis=1)
    print(f"Aligned in {time.perf_counter() - start:.0f}s; usable pairs: {ok.sum()}/{len(ok)}")

    embedder = FaceEmbedder()  # the configured default model and normalisation
    faces = [a for a in aligned if a is not None]
    index = np.cumsum([a is not None for a in aligned]) - 1
    start = time.perf_counter()
    emb = np.concatenate([embedder.embed(faces[i:i + 32]) for i in range(0, len(faces), 32)])
    print(f"Embedded {len(faces)} faces in {time.perf_counter() - start:.0f}s")

    use = np.where(ok)[0]
    sims = np.array([float(emb[index[2 * i]] @ emb[index[2 * i + 1]]) for i in use])
    np.savez(CACHE, similarities=sims, labels=labels[use], folds=folds[use])
    return sims, labels[use], folds[use]


def best_threshold(sims: np.ndarray, labels: np.ndarray) -> float:
    """The observed similarity value that, used as the threshold, gives the highest accuracy."""
    candidates = np.unique(np.round(sims, 4))
    accuracy = [((sims >= t) == labels).mean() for t in candidates]
    return float(candidates[int(np.argmax(accuracy))])


def main() -> None:
    sims, labels, folds = compute_similarities()
    labels = labels.astype(bool)

    # 1) 10-fold cross-validated accuracy
    fold_results = []
    for k in range(FOLDS):
        train, test = folds != k, folds == k
        t = best_threshold(sims[train], labels[train])
        fold_results.append((t, float(((sims[test] >= t) == labels[test]).mean())))
    thresholds, accuracies = map(np.array, zip(*fold_results))
    print(f"\n10-fold cross-validated accuracy: {accuracies.mean():.4f} +/- {accuracies.std():.4f}")
    print(f"Threshold chosen per fold: mean {thresholds.mean():.3f} (range {thresholds.min():.3f}-{thresholds.max():.3f})")

    # 2) FAR / FRR at fixed thresholds (all pairs)
    same, diff = sims[labels], sims[~labels]
    print(f"\nPairs: {labels.sum()} same person, {(~labels).sum()} different")
    print(f"{'threshold':>9} {'accuracy':>9} {'FAR':>8} {'FRR':>8}   (false accepts / false rejects)")
    table = []
    for t in np.arange(0.30, 0.80, 0.05):
        far, frr = float((diff >= t).mean()), float((same < t).mean())
        acc = float(((sims >= t) == labels).mean())
        table.append({"threshold": round(float(t), 2), "accuracy": round(acc, 4), "far": round(far, 5), "frr": round(frr, 4),
                      "false_accepts": int((diff >= t).sum()), "false_rejects": int((same < t).sum())})
        print(f"{t:9.2f} {acc:9.4f} {far:8.4f} {frr:8.4f}   ({(diff >= t).sum()} / {(same < t).sum()})")

    # 3) Lowest threshold with NO false accepts among the different-person pairs
    zero_far = float(diff.max()) + 1e-4
    print(f"\nHighest different-person similarity: {diff.max():.3f} -> zero false accepts at >= {zero_far:.3f} "
          f"(FRR there: {(same < zero_far).mean():.4f})")

    out = settings.data_dir / "threshold_analysis.json"
    out.write_text(json.dumps({
        "pairs": int(len(labels)),
        "cv_accuracy_mean": round(float(accuracies.mean()), 4), "cv_accuracy_std": round(float(accuracies.std()), 4),
        "cv_thresholds": [round(float(t), 4) for t in thresholds],
        "max_different_person_similarity": round(float(diff.max()), 4),
        "table": table,
    }, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
