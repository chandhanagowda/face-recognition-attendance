# Face verification results on LFW

Run with `python -m evaluation.evaluate_lfw` (Phase 5).

**Data:** the LFW test set, 1,000 pairs of photos (500 of the same person, 500 of different people).
LFW (Labeled Faces in the Wild) is the standard public benchmark for face verification. It is used
only to measure accuracy here and is never committed or added to the attendance database.

**Method:** both photos of each pair go through the full pipeline (YuNet detection → MediaPipe
landmarks → alignment → FaceNet embedding), and the score is the cosine similarity of the two
embeddings. 997 of the 1,000 pairs were usable (a face was found in both photos).

| Model / pixel normalisation | ROC AUC | Best accuracy | Best threshold | Mean similarity, same person | Mean similarity, different people |
|---|---|---|---|---|---|
| facenet128 / standardize | 0.9987 | 98.8% | 0.482 | 0.777 | 0.040 |
| facenet128 / minus_one_to_one | 0.9983 | 98.5% | 0.450 | 0.766 | 0.046 |
| facenet512 / standardize | 0.9966 | 97.3% | 0.405 | 0.714 | 0.099 |
| **facenet512 / minus_one_to_one (default)** | **0.9987** | **99.2%** | **0.495** | **0.776** | **0.040** |

## What the numbers mean

- **ROC AUC:** the probability that a random same-person pair scores higher than a random
  different-person pair. 1.0 is perfect; 0.5 is random guessing.
- **Best accuracy / threshold:** the accuracy if pairs above the threshold are called "same
  person". This threshold was chosen on the same 997 pairs it is measured on, so the accuracy
  is slightly optimistic. Phase 7 picks the production threshold more carefully.
- **Normalisation matters:** the same 512-d weights score 97.3% with per-image standardisation
  but 99.2% with [-1, 1] scaling, because input must be prepared the way the model was trained.

## Choosing the recognition threshold (Phase 7)

Run with `python -m evaluation.choose_threshold`. This uses LFW's full **10-fold protocol**:
6,000 pairs (5,990 usable). For each fold, the most accurate threshold is chosen on the other
9 folds and tested on the held-out fold, so the accuracy is measured on unseen pairs.

**10-fold cross-validated accuracy: 99.38% ± 0.47%** (the most accurate threshold per fold was
0.421–0.442).

Error rates over all 5,990 pairs (2,993 same person, 2,997 different):

| Threshold | Accuracy | False accept rate (FAR) | False reject rate (FRR) | False accepts / false rejects |
|---|---|---|---|---|
| 0.30 | 97.73% | 4.34% | 0.20% | 130 / 6 |
| 0.35 | 98.76% | 2.07% | 0.40% | 62 / 12 |
| 0.40 | 99.32% | 0.73% | 0.63% | 22 / 19 |
| 0.45 | 99.37% | 0.27% | 1.00% | 8 / 30 |
| **0.50 (default)** | **98.90%** | **0.07%** | **2.14%** | **2 / 64** |
| 0.55 | 97.73% | 0.07% | 4.48% | 2 / 134 |
| 0.60 | 95.73% | 0.07% | 8.49% | 2 / 254 |
| 0.65 | 92.75% | 0.03% | 14.47% | 1 / 433 |
| 0.70 | 87.58% | 0.03% | 24.82% | 1 / 743 |
| 0.75 | 81.10% | 0.00% | 37.82% | 0 / 1132 |

The highest different-person similarity was 0.740, so zero false accepts would need a threshold
of 0.74, which turns away 35% of genuine attempts.

**Why 0.50 and not the most accurate ~0.44:** for attendance and access, letting a stranger in
(false accept) is worse than asking an employee to try again (false reject). Moving from 0.45 to
0.50 cuts false accepts 4× (8 → 2) and only doubles false rejects (1% → 2%). Above 0.50, false
accepts stop falling until 0.65 while false rejects keep doubling, so 0.50 is the knee of the
trade-off.

**1:N matters:** in identification, a stranger is compared with every registered user, so the
chance of matching *someone* grows with the number of users (roughly N × FAR for small values).
With 50 users that is about 3.5% per attempt at 0.50 versus about 13.5% at 0.45. Liveness checks
(Phase 9) and requiring a match over several frames reduce this further.

## Limits of this measurement

- LFW is mostly frontal, well-lit photos of public figures. A webcam in an office (different
  lighting, angles, cameras and people) will usually score lower.
- 1,000 pairs is a small sample: differences of a few tenths of a percent between models are
  not meaningful.
