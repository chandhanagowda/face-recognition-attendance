# AI-Based Face Recognition and Secure Attendance System

Real-time webcam attendance using **OpenCV** (face detection), **MediaPipe Face Mesh** (facial landmarks),
landmark-based **face alignment**, a **TensorFlow/Keras FaceNet-style** embedding model, **cosine similarity**
matching, basic **liveness detection**, **SQLite/SQLAlchemy** storage and a **Streamlit** dashboard.

> Work in progress: built phase by phase. A full README (architecture, explanations, screenshots) comes in Phase 14.

## Pipeline

```text
Webcam → Face detection → Landmarks → Alignment → Preprocessing → Keras model → Embedding
       → Cosine similarity → Known / Unknown → Liveness check → Attendance → SQLite → Streamlit
```

## Setup

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # optional: change camera index etc.

python -m app.check_environment --camera   # verify libraries + webcam
python -m pytest                           # run tests
```

## Progress

- [x] Phase 1 – Environment setup and project structure
- [x] Phase 2 – Face detection (OpenCV YuNet, Haar fallback) · demo: `python -m demos.face_detection`
- [x] Phase 3 – Facial landmarks (MediaPipe FaceLandmarker, 478 points) · demo: `python -m demos.face_landmarks`
- [x] Phase 4 – Face alignment (eye-based similarity transform, 160x160) · demo: `python -m demos.face_alignment`
- [x] Phase 5 – TensorFlow/Keras FaceNet embeddings (Inception-ResNet-v1, 512-d; 99.2% on LFW, see [evaluation/RESULTS.md](evaluation/RESULTS.md)) · demo: `python -m demos.face_embedding`
- [x] Phase 6 – User registration (quality-checked samples, embeddings in SQLite) · `python -m demos.register_user --name ... --email ... --employee-id ...`, `python -m demos.manage_users list`
- [x] Phase 7 – Recognition (cosine similarity, 1:N; threshold 0.50 from LFW 10-fold, 99.38% CV accuracy) · demo: `python -m demos.recognize`
- [x] Phase 8 – Unknown-person handling (face tracking, 3-frame decisions, recognition log with cooldown; no biometrics stored for unknowns)
- [x] Phase 9 – Basic liveness detection (blink via Eye Aspect Ratio, or head turn; recognised but not live = access denied). A basic mechanism, **not** production-grade anti-spoofing: a video replay or a 3D mask can pass it.
- [x] Phase 10 – Attendance (known + live only; duplicate prevention with a configurable cooldown checked in the database) · `python -m demos.attendance [--history]`
- [x] Phase 11 – SQLite/SQLAlchemy integration (indexes, database-level checks, schema check on start-up, dashboard queries; see [docs/DATABASE.md](docs/DATABASE.md))
- [x] Phase 12 – Streamlit dashboard (Dashboard, Registration, Recognition, Attendance, Recognition Logs) · `streamlit run streamlit_app.py`
- [x] Phase 13 – Testing and error handling (settings validated at start-up, clear messages for expected failures; see [docs/TESTING.md](docs/TESTING.md))
- [ ] Phase 14 – Documentation and GitHub cleanup
