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

## Limits of this measurement

- LFW is mostly frontal, well-lit photos of public figures. A webcam in an office (different
  lighting, angles, cameras and people) will usually score lower.
- 1,000 pairs is a small sample: differences of a few tenths of a percent between models are
  not meaningful.
