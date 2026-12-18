# AI-Based Face Recognition and Secure Attendance System

A webcam attendance system that recognises registered employees by their face, checks that a
**live person** (not a photo) is in front of the camera, and records attendance without duplicates.
Built with **Python, TensorFlow/Keras, OpenCV, MediaPipe facial landmarks, SQLite/SQLAlchemy and Streamlit**.

![Recognition: three registered employees granted, one unregistered face denied](docs/images/recognition.jpg)

*Real output of the system. All faces in this README are AI-generated people who do not exist
(public domain, see [Image credits](#image-credits)).*

---

## Contents

1. [Project overview](#project-overview)
2. [Problem statement](#problem-statement)
3. [Features](#features)
4. [Architecture](#architecture)
5. [Technologies used](#technologies-used)
6. [Face detection](#face-detection)
7. [Facial landmarks](#facial-landmarks)
8. [Face alignment](#face-alignment)
9. [TensorFlow model](#tensorflow-model)
10. [Face embeddings](#face-embeddings)
11. [Cosine similarity and the threshold](#cosine-similarity-and-the-threshold)
12. [Liveness detection](#liveness-detection)
13. [Database design](#database-design)
14. [Installation](#installation)
15. [How to run](#how-to-run)
16. [Screenshots](#screenshots)
17. [Testing](#testing)
18. [Limitations](#limitations)
19. [Future improvements](#future-improvements)

---

## Project overview

Each camera frame goes through a pipeline: find the faces, place 478 landmarks on each one,
straighten the face, turn it into a 512-number **embedding** with a pretrained FaceNet model, and
compare that embedding with the embeddings of registered employees. A face is accepted only if
it matches someone closely enough **and** shows signs of life (a blink or a head turn). Then the
person's attendance is marked once, and everything can be followed in a Streamlit dashboard.

Measured accuracy of the recognition step on the standard **LFW** benchmark: **99.38%**
(10-fold cross-validation, [evaluation/RESULTS.md](evaluation/RESULTS.md)).

## Problem statement

Manual attendance (registers, ID cards, fingerprint scanners) is slow, can be faked by a
colleague ("buddy punching"), and fingerprint readers need physical contact. A camera-based
system is contactless and fast, but brings its own problems that this project addresses:

| Problem | How this project handles it |
|---|---|
| A stranger is mistaken for an employee | Strict, measured threshold (0.07% false accepts on LFW) and an "ambiguous" rule |
| Someone holds up a photo of an employee | Liveness check: blink or head movement required |
| The same person is recorded every frame | Attendance cooldown, checked in the database |
| Storing people's faces is a privacy risk | No images stored; unknown visitors leave no biometric data |
| One flickering frame changes the decision | A decision needs 3 agreeing frames |

## Features

- **Registration** from the webcam (or photo files): 5 quality-checked samples (sharpness,
  brightness, face size, head pose, consistency), with checks for duplicate email, employee ID
  **and duplicate face**.
- **Real-time recognition** of several faces at once, with bounding boxes, landmarks, name,
  similarity score and Known / Unknown status.
- **Unknown-person handling**: "Unknown Person / Access: Denied", logged with time and score only.
- **Basic liveness detection** (blink or head turn); a recognised photo is denied.
- **Attendance** with duplicate prevention (configurable cooldown).
- **Streamlit dashboard**: Dashboard, Registration, Recognition, Attendance, Recognition Logs.
- **Configurable**: every threshold is in [app/config.py](app/config.py) with an explanation of
  how it was chosen, and can be changed in `.env`. Settings are validated at start-up.
- **302 automated tests** and clear error messages for expected problems (no camera, model
  download failed, bad setting).

## Architecture

```mermaid
flowchart LR
    CAM[Webcam frame] --> DET[Face detection<br/>OpenCV YuNet]
    DET --> LM[Facial landmarks<br/>MediaPipe, 478 points]
    LM --> AL[Face alignment<br/>eyes level, 160x160]
    AL --> EMB[FaceNet model<br/>TensorFlow/Keras]
    EMB --> VEC[512-d embedding]
    VEC --> CMP{Cosine similarity<br/>vs registered users}
    CMP -- below threshold --> UNK[Unknown Person<br/>Access denied]
    CMP -- match --> TRK[3 agreeing frames]
    LM --> LIV[Liveness<br/>blink / head turn]
    TRK --> DEC{Live?}
    LIV --> DEC
    DEC -- no --> DEN[Access denied<br/>logged as liveness_failed]
    DEC -- yes --> ATT[Attendance<br/>with cooldown]
    ATT --> DB[(SQLite)]
    UNK --> DB
    DEN --> DB
    DB --> UI[Streamlit dashboard]
```

Code layout:

```text
app/
├── detection/face_detector.py        YuNet (Haar fallback)
├── landmarks/face_landmarks.py       MediaPipe FaceLandmarker
├── alignment/face_alignment.py       similarity transform + preprocessing
├── recognition/
│   ├── inception_resnet_v1.py        the FaceNet network, defined in Keras
│   ├── embedding_model.py            loads pretrained weights, produces embeddings
│   ├── face_matcher.py               cosine similarity, threshold, 1:N matching
│   └── face_quality.py               registration quality checks
├── liveness/liveness_detector.py     blink (EAR) and head-movement checks
├── database/                         SQLAlchemy models, repository (all SQL), engine
├── services/                         pipeline, registration, tracking, recognition,
│                                     attendance and dashboard reports
├── dashboard/                        Streamlit pages
├── config.py                         every setting, explained and validated
└── errors.py                         error types and logging
streamlit_app.py                      dashboard entry point
demos/                                command-line tools, one per phase
evaluation/                           LFW accuracy and threshold selection
tests/                                pytest suite
docs/                                 database and testing documentation
```

## Technologies used

| Technology | Used for | Why |
|---|---|---|
| Python 3.11 | everything | |
| TensorFlow 2.22 / Keras 3.16 | FaceNet embedding model | Required deep-learning framework; the network is defined in Keras and loads pretrained weights |
| OpenCV 5.1 | camera, YuNet face detector, image processing | Fast, CPU-only, includes a modern CNN face detector |
| MediaPipe 1.4 | 478 facial landmarks | Accurate landmarks (incl. iris) in a few milliseconds on CPU |
| NumPy | vectors and similarity | |
| scikit-learn | ROC / accuracy metrics in the evaluation | |
| SQLAlchemy 2.1 + SQLite | users, embeddings, attendance, logs | No server to install; SQLAlchemy allows switching to PostgreSQL |
| Streamlit 1.68 | dashboard | A web UI in plain Python |
| pytest | tests | |

Not used, on purpose: **InsightFace** (excluded by the project requirements).

## Face detection

**Problem:** find where each face is in the frame.
**How:** [OpenCV's YuNet](app/detection/face_detector.py), a small convolutional network that
returns a box, 5 key points (eyes, nose, mouth corners) and a confidence score for each face.
Boxes scoring below **0.8** are ignored, and faces smaller than 40 px are skipped (too far away
to recognise). Overlapping boxes for the same face are merged (non-maximum suppression).

Two practical details found by measurement:

- Large faces in big photos score lower (0.69–0.81 for faces filling a 960 px photo, one was
  missed), but 0.90–0.96 at 640 px. Images larger than 640 px are therefore detected on a
  scaled-down copy and the boxes are mapped back. Webcam frames (640×480) are not affected.
- If the YuNet model cannot be downloaded, a classic Haar cascade detector is used instead.

## Facial landmarks

**Problem:** know exactly where the eyes, nose, lips and jaw are.
**How:** [MediaPipe FaceLandmarker](app/landmarks/face_landmarks.py) places **478 points** on
each face, including the iris centres. It is run on each face's crop (with a 25% margin) rather
than the whole frame: on the full frame it missed small faces in wide images.

The landmarks are used three times: to align the face, to measure registration quality (head
turn, tilt), and for liveness (eye opening, head movement).

## Face alignment

**Problem:** the recognition model expects faces in a standard position; a tilted or off-centre
face gives a different embedding.
**How:** a [similarity transform](app/alignment/face_alignment.py) (rotation + uniform scale +
shift, so the face is not distorted) moves the two eye centres to fixed positions in a
**160×160** image: (56, 64) and (104, 64). The result is a face with level eyes, the same size
and the same position every time, which is what FaceNet models are trained on.

## TensorFlow model

**Problem:** turn a face image into numbers that describe *who* it is, not the lighting or pose.
**How:** the **FaceNet Inception-ResNet-v1** network, defined layer by layer in Keras
([inception_resnet_v1.py](app/recognition/inception_resnet_v1.py)), with **pretrained weights**
published by the [DeepFace](https://github.com/serengil/deepface_models) project (512-d output,
about 23.5 million parameters). The weights are downloaded on first use and verified with a
SHA-256 checksum; every layer is checked for the right name and shape when loading.

Why pretrained: training a face model needs millions of labelled face images and many GPU-days.
Transfer learning reuses a network that has already learned what distinguishes faces. Nothing is
retrained here; registering a new person only stores their embedding.

Two measured details:

- **Pixel normalisation must match training:** the same weights reach 99.2% on LFW with pixels
  scaled to [-1, 1], but 97.3% with per-image standardisation.
- **Speed:** TensorFlow's oneDNN optimisation made this model about 250× slower on this
  machine's CPU (6.2 s per face). It is switched off in [app/\_\_init\_\_.py](app/__init__.py):
  **~38 ms per face** on a laptop CPU.

## Face embeddings

The model outputs **512 numbers** per face. They are scaled to length 1 (L2-normalised), so all
embeddings lie on a sphere and only their *direction* matters. Two photos of the same person point
in nearly the same direction; different people point in different directions.

At registration, 5 samples are averaged (and re-normalised) into one representative embedding.
The embedding is stored as 2 KB of raw float32 bytes; see [docs/DATABASE.md](docs/DATABASE.md).
An embedding cannot easily be turned back into a photo, and no face images are stored.

## Cosine similarity and the threshold

**Cosine similarity** measures the angle between two embeddings: 1 = same direction, 0 =
unrelated. For length-1 vectors it is simply the dot product. On LFW, same-person pairs average
**0.78** and different-person pairs **0.04**.

A face is recognised as a registered user if the similarity is at least the **threshold, 0.50**.
It was chosen on 5,990 LFW pairs ([evaluation/RESULTS.md](evaluation/RESULTS.md)):

| Threshold | False accepts (stranger let in) | False rejects (employee turned away) |
|---|---|---|
| 0.45 (most accurate) | 0.27% | 1.0% |
| **0.50 (used)** | **0.07%** | **2.1%** |
| 0.55 | 0.07% | 4.5% |

0.50 is used instead of the most accurate ~0.44 because letting a stranger in is worse than
asking an employee to look at the camera a moment longer, and because each stranger is compared
with **every** registered user (1:N), which multiplies the false-accept risk. If the two best
users are both above the threshold and within 0.05 of each other, the face is reported as Unknown
instead of guessing. The threshold is configurable (`RECOGNITION_THRESHOLD`).

## Liveness detection

> This is a **basic liveness mechanism, not production-grade anti-spoofing.** It stops a printed
> or on-screen **photo**. It does **not** stop a **video replay** (which contains real blinks) or
> a 3D mask.

A recognised face is granted access only after one of these signs of life
([liveness_detector.py](app/liveness/liveness_detector.py)):

- **Blink**, using the **Eye Aspect Ratio** (EAR): eye height divided by eye width, from 6
  landmarks per eye. The person's own open-eye EAR is learned first; a blink is the EAR dropping
  below 65% of it and coming back above 85% within 1 second.
- **Head turn**: where the nose sits between the eyes, measured along the eye line, must change by
  0.08. Measuring along the eye line means *tilting a photo* is not mistaken for a head turn.
- **Photo-tipping guard**: tipping a printed photo back also flattens the eyes (EAR -21%). A blink
  only counts if the face's height-to-width shape stays within 10%; tipping changed it by 11–27%.

Without a sign of life within 5 seconds the face is **denied** and logged as `liveness_failed`:

![A recognised photo is denied: Please blink or turn your head](docs/images/liveness_photo_denied.jpg)

*The thresholds come from the EAR literature and from simulated landmark sequences; they have
not been measured on recorded video of real people.*

## Database design

SQLite through SQLAlchemy, created automatically. Full details: [docs/DATABASE.md](docs/DATABASE.md).

```mermaid
erDiagram
    users ||--o{ face_samples : has
    users |o--o{ attendance : "marked for"
    users |o--o{ recognition_logs : "recognised as"
    users {
        int id PK
        string name
        string email UK
        string employee_id UK
        blob embedding "512 x float32"
        string embedding_model
        datetime created_at
    }
    face_samples {
        int id PK
        int user_id FK
        blob embedding
        float sharpness
    }
    attendance {
        int id PK
        int user_id FK "NULL if user deleted"
        string name
        datetime timestamp "UTC"
        float similarity_score
        string status "present"
    }
    recognition_logs {
        int id PK
        int user_id FK "NULL for unknown"
        datetime timestamp "UTC"
        float similarity_score
        string result "known / unknown / liveness_failed"
        string reason
    }
```

- **Duplicate attendance** is prevented by a cooldown (default 60 minutes) checked against the
  person's last record *in the database*, so it holds when they leave and come back, and after a
  restart. An index on `(user_id, timestamp)` makes that check instant.
- **Privacy:** no images anywhere; unknown visitors leave only a time and a score.
- **Times** are stored in UTC and shown in local time (SQLite has no timezone type).
- The database enforces its own rules (CHECK constraints, foreign keys) and runs in WAL mode so
  the dashboard can read while the camera writes.

## Installation

Requirements: **Python 3.11**, a webcam, and about 200 MB for the model files (downloaded
automatically on first use and checked with SHA-256).

```bash
git clone <this repository>
cd face_recognition_system

py -3.11 -m venv .venv                # macOS/Linux: python3.11 -m venv .venv
.venv\Scripts\activate                # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

copy .env.example .env                # optional (macOS/Linux: cp); all settings are explained inside
python -m app.check_environment --camera   # checks libraries, TensorFlow and the webcam
```

## How to run

**Dashboard** (everything in the browser):

```bash
streamlit run streamlit_app.py
```

Open http://localhost:8501, then:

1. **Registration**: enter name, email and employee ID, look at the camera; 5 samples are taken.
2. **Recognition**: turn on the camera; registered people are recognised, asked to blink, and
   their attendance is marked.
3. **Attendance** and **Recognition Logs**: today, history, search and filters.

**Command-line tools** (one per stage, useful for testing each part):

| Command | What it does |
|---|---|
| `python -m demos.face_detection` | live face boxes |
| `python -m demos.face_landmarks` | live 478-point landmarks |
| `python -m demos.face_alignment` | live aligned 160×160 faces |
| `python -m demos.face_embedding` | compare two faces |
| `python -m demos.register_user --name "..." --email ... --employee-id ...` | register from the webcam |
| `python -m demos.register_from_photos people.json --database sqlite:///data/demo.db` | register from photo files |
| `python -m demos.manage_users list` / `delete <id>` | manage users |
| `python -m demos.recognize [--no-liveness]` | live recognition + attendance |
| `python -m demos.attendance [--history] [--search name]` | show attendance |
| `python -m evaluation.evaluate_lfw` / `choose_threshold` | reproduce the accuracy numbers |

## Screenshots

Taken from a demo database with five fictional employees (AI-generated faces, see
[Image credits](#image-credits)). The demo records were produced by the real recognition code run
on their photos with a simulated clock; because each check used the same photo as registration,
similarities show as 1.00.

**Dashboard**: today's numbers, attendance, absentees and a liveness warning
![Dashboard](docs/images/dashboard.png)

**Registration**: details form and registered users
![Registration](docs/images/registration.png)

**Attendance**: today and history, with search
![Attendance](docs/images/attendance.png)

**Recognition Logs**: known, unknown and liveness-failed decisions with time and similarity
![Recognition Logs](docs/images/recognition_logs.png)

**Recognition**: settings at a glance; with the camera on, the live feed shows the overlays seen at the
top of this README
![Recognition](docs/images/recognition.png)

## Testing

```bash
pytest          # 302 tests, about 1-3 minutes on a laptop CPU
```

The tests run the real models on a public-domain test photo and on temporary databases; they
never open the webcam. They cover face detection, landmarks, alignment, embeddings, similarity and
threshold, unknown faces, liveness (including photo attacks), attendance duplicates, database
operations, registration, the dashboard (run headless) and error handling.
The map of requirement → tests, and the list of error messages, is in [docs/TESTING.md](docs/TESTING.md).

## Limitations

- **Liveness is basic**: a video replay or a 3D mask can pass it. Its thresholds were not tested
  on recorded video of real people.
- **Accuracy was measured on LFW**, mostly frontal, well-lit photos of public figures. An office
  webcam (lighting, angles, camera quality) will usually do somewhat worse. Accuracy across
  demographic groups was **not** measured.
- **1:N risk grows with the number of users**: with 50 users, roughly 3.5% of strangers'
  attempts could match someone at the 0.50 threshold (estimate from LFW rates); the multi-frame
  rule and liveness reduce this but it should be measured for a real deployment.
- **The dashboard has no login.** It only listens on this computer (`.streamlit/config.toml`);
  do not expose it on a network without adding authentication.
- **Embeddings are not encrypted** in the database file.
- **Single computer, single camera**; SQLite is not meant for many writers on many machines.
- Recognition speed depends on the CPU (about 38 ms per face for the embedding on a laptop).

## Future improvements

- A trained **anti-spoofing CNN** (texture / depth cues) or an infrared / depth camera instead of
  the basic blink check.
- **Authentication and roles** for the dashboard (admin vs. viewer).
- **Encrypt embeddings** at rest and add a data-retention policy for logs.
- **Measure on real webcam data** and across demographic groups; tune the threshold per site.
- Export the model to **TensorFlow Lite / ONNX** for faster inference on small devices.
- A vector index (e.g. FAISS) for very large numbers of users.
- **Check-in / check-out** times, reports and CSV export; PostgreSQL and Alembic migrations for
  multi-camera deployments.

---

## Image credits

All faces shown are AI-generated images of people who do not exist, from Wikimedia Commons,
in the **public domain**. Names, emails (`@example.com`) and employee IDs are fictional.

| Shown as | Source |
|---|---|
| Arjun Mehta | [Man 2.jpg](https://commons.wikimedia.org/wiki/File:Man_2.jpg) (StyleGAN) |
| Maya Johnson | [This Person Does Not Exist example.jpg](https://commons.wikimedia.org/wiki/File:This_Person_Does_Not_Exist_example.jpg) |
| Kenji Sato | [Portrait of a person in a business suit.PNG](https://commons.wikimedia.org/wiki/File:Portrait_of_a_person_in_a_business_suit.PNG) |
| Clara Novak | [Woman 1.jpg](https://commons.wikimedia.org/wiki/File:Woman_1.jpg) (StyleGAN) |
| Daniel Brooks | [Male facial morphology.jpg](https://commons.wikimedia.org/wiki/File:Male_facial_morphology.jpg) (middle face) |
| Unknown person | [MorganTuringProfile 20230401.png](https://commons.wikimedia.org/wiki/File:MorganTuringProfile_20230401.png) |

The test photo `tests/fixtures/astronaut.jpg` (astronaut Eileen Collins) is a NASA image in the
public domain, as distributed with scikit-image.

Model files are downloaded from their publishers at first use and are not included in this
repository: YuNet ([OpenCV Zoo](https://github.com/opencv/opencv_zoo)), FaceLandmarker
([MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)) and FaceNet
weights ([DeepFace models](https://github.com/serengil/deepface_models)).
