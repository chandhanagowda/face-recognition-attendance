# Database

SQLite file `data/attendance.db` (change it with `DATABASE_URL`), used through SQLAlchemy.
It is created automatically on first run. All SQL lives in `app/database/repository.py`.

## Tables

### users
| Column | Type | Notes |
|---|---|---|
| id | integer | primary key |
| name | text | |
| email | text | unique (checked case-insensitively at registration) |
| employee_id | text | unique |
| embedding | blob | representative face embedding, see *Embedding storage* |
| embedding_model | text | e.g. `facenet512`; only embeddings of the same model are compared |
| embedding_dim | integer | e.g. 512 |
| created_at | datetime (UTC) | |

### face_samples
One row per registration sample (5 by default): `id`, `user_id` (deleted with the user),
`embedding` (blob), `sharpness`, `created_at`. Used to compare against individual samples.

### attendance
| Column | Type | Notes |
|---|---|---|
| id | integer | primary key |
| user_id | integer, nullable | set to NULL if the user is deleted; the record is kept |
| name | text | copied at marking time, so history survives renames and deletions |
| timestamp | datetime (UTC) | date **and** time of attendance; shown in local time |
| similarity_score | float | between -1 and 1 (checked by the database) |
| status | text | `present` (checked by the database) |
| created_at | datetime (UTC) | when the row was written |

Index `(user_id, timestamp)` answers the duplicate check, "this user's latest record".

### recognition_logs
| Column | Type | Notes |
|---|---|---|
| id | integer | primary key |
| user_id | integer, nullable | NULL for unknown people |
| timestamp | datetime (UTC) | when the face was seen |
| similarity_score | float | best match score, between -1 and 1 |
| result | text | `known`, `unknown` or `liveness_failed` (checked by the database) |
| reason | text | e.g. `below threshold`, `no blink or head movement` |
| created_at | datetime (UTC) | when the row was written |

Index `(result, timestamp)` answers dashboard filters such as "unknown faces today".

## Embedding storage (serialisation)

An embedding is 512 float32 numbers, stored as raw bytes in a BLOB column:
`vector.astype("<f4").tobytes()`. `<f4` means little-endian 32-bit float, so the bytes
mean the same thing on every machine. 512 x 4 bytes = **2 KB per embedding**.
Reading checks the byte length against `embedding_dim` before decoding with `np.frombuffer`.

- Not JSON text: about 3x larger, slower to parse, and decimal rounding changes values.
- Not pickle: loading pickled data can execute code, so it is unsafe for stored data.

## Privacy

- No face images are stored anywhere; only embeddings of registered users.
- Unknown people: only time, similarity score and reason are logged. No image, no embedding.
- Attendance and logs never contain biometric data.
- Deleting a user deletes their embeddings and samples; attendance and logs keep the
  history without the link to the user.

## Times

Every timestamp is stored in UTC and read back timezone-aware (`UTCDateTime` in
`models.py`). SQLite has no timezone type: a plain datetime column drops the offset, so
09:42 IST would be read back as 09:42 UTC. Times without a timezone are rejected.
"Today" on the dashboard means the local calendar day.

## SQLite settings and upgrades

- `foreign_keys=ON`: SQLite ignores foreign keys unless this is switched on.
- `journal_mode=WAL`: the dashboard can read while the camera loop writes.
- `busy_timeout=5000`: wait up to 5 s for another writer instead of failing at once.
- On start-up, missing tables and indexes are created and the columns are checked. A
  database file from an older version stops with a clear `SchemaError` that names the
  missing columns. The schema version is kept in `PRAGMA user_version`.
