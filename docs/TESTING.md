# Testing

```bash
pytest              # all 297 tests, about 2-3 minutes on a laptop CPU
pytest tests/test_attendance.py -v    # one area
```

The tests use real models on a public-domain test photo (`tests/fixtures/astronaut.jpg`)
and temporary databases. They never open the webcam and never touch `data/attendance.db`.
Model files are downloaded on the first run (checksums verified).

## What is tested

| Area (from the project requirements) | Tests | File |
|---|---|---|
| Face detection | 29 | `test_face_detection.py` |
| Landmark detection | 21 | `test_face_landmarks.py` |
| Face alignment | 26 | `test_face_alignment.py` |
| Embedding generation | 20 | `test_embedding_model.py` |
| Similarity calculation and recognition threshold | 18 | `test_face_matcher.py` |
| Unknown-face handling (tracking, decisions, logs) | 23 | `test_unknown_handling.py` |
| Liveness (blink, head movement, photo attacks) | 25 | `test_liveness.py` |
| Attendance duplicate prevention | 22 | `test_attendance.py` |
| Database operations | 18 + 17 | `test_database.py`, `test_database_integration.py` |
| Registration | 19 | `test_registration.py` |
| Dashboard (all five sections, headless) | 16 | `test_dashboard.py` |
| Error handling | 23 | `test_error_handling.py` |
| Environment and model files | 14 + 6 | `test_environment.py`, `test_model_files.py` |

Recognition accuracy is measured separately on the LFW benchmark, not in the unit tests:
see `evaluation/RESULTS.md` (99.2% on 1,000 pairs; 99.38% with 10-fold threshold selection).

## Error handling

Expected problems are subclasses of `AppError` (`app/errors.py`) and are shown as one
clear message: in the dashboard as a red box, in the demos as `Error: ...` with a
non-zero exit code. Anything else is a bug and keeps its full traceback.

| Problem | What the user sees |
|---|---|
| Invalid value in `.env` | `Invalid settings` listing every bad value; the app does not start |
| No camera / camera in use | `Could not open camera 0. Is it connected, or in use by another app?` |
| Camera stops sending frames | `The camera stopped returning frames.` |
| Camera image almost black | a warning that the lens may be covered |
| Model download fails | the URL and the folder to put the file in manually |
| Corrupted model file | detected by checksum and downloaded again |
| Database file from an older version | the missing columns and what to do |
| Database busy or failing | `Database error (...)` in the page; full details in the log |
| Invalid registration details or duplicate face | the reason, e.g. `This face is already registered as ...` |

## Not covered by automated tests

- **Real webcam footage**: blink and head-turn thresholds are tested with simulated
  landmark sequences; they have not been checked on recorded video of real people.
- **Camera hardware**: the capture loop in the dashboard needs a real camera; its parts
  (pipeline, services, error paths) are tested separately.
- **Demographic fairness**: the model's accuracy across groups of people was not measured.
