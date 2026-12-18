"""Database engine, sessions and schema setup (SQLite by default, via SQLAlchemy).

Tables (see docs/DATABASE.md): users, face_samples, recognition_logs, attendance.

SQLite settings applied to every connection:
    foreign_keys=ON     SQLite ignores FOREIGN KEY rules unless asked; without it, deleting
                        a user would leave their face samples behind.
    journal_mode=WAL    Readers do not block the writer: the Streamlit dashboard can read
                        while the camera loop writes attendance (file databases only).
    busy_timeout=5000   If another connection is writing, wait up to 5 s instead of failing
                        at once with "database is locked".

Schema upgrades: `init_db` creates missing tables and missing indexes, then checks that
every column the code expects exists. If an old database file lacks a column it stops
with a clear message instead of failing later in the middle of recognition. A project
with frequent schema changes would use migrations (Alembic); here the schema is small
and additive, so a version number (PRAGMA user_version) plus this check is enough.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, inspect, make_url, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.errors import AppError

SCHEMA_VERSION = 1


class SchemaError(AppError, RuntimeError):
    """The database file does not match what this version of the code expects."""


def make_engine(url: str | None = None) -> Engine:
    """Create an engine. For SQLite: create the folder, allow use from several threads
    (Streamlit runs callbacks in threads) and apply the connection settings above."""
    url = url or settings.database_url
    parsed = make_url(url)
    is_sqlite = parsed.get_backend_name() == "sqlite"
    is_file = is_sqlite and parsed.database not in (None, "", ":memory:")
    connect_args = {}
    if is_sqlite:
        connect_args["check_same_thread"] = False
        if is_file:
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, connect_args=connect_args)

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _configure_sqlite(dbapi_connection, _record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            if is_file:
                cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create missing tables and indexes, check columns, record the schema version."""
    from app.database.models import Base  # registers all tables

    Base.metadata.create_all(engine)       # new tables (with their indexes and constraints)
    for table in Base.metadata.sorted_tables:
        for index in table.indexes:        # indexes added to tables that already existed
            index.create(engine, checkfirst=True)
    check_schema(engine)
    if engine.dialect.name == "sqlite":
        with engine.begin() as conn:
            conn.execute(text(f"PRAGMA user_version={SCHEMA_VERSION}"))


def check_schema(engine: Engine) -> None:
    """Raise SchemaError if any table lacks a column the code uses."""
    from app.database.models import Base

    inspector = inspect(engine)
    problems = []
    for table in Base.metadata.sorted_tables:
        existing = {c["name"] for c in inspector.get_columns(table.name)}
        missing = [c.name for c in table.columns if c.name not in existing]
        if missing:
            problems.append(f"{table.name}: missing {', '.join(missing)}")
    if problems:
        raise SchemaError(
            f"The database at {engine.url} was created by an older version of this project "
            f"({'; '.join(problems)}). Back it up, then delete it (users must re-register) "
            "or add the columns manually."
        )


def schema_version(engine: Engine) -> int:
    with engine.connect() as conn:
        return conn.execute(text("PRAGMA user_version")).scalar_one()


class Database:
    """Owns the engine and hands out sessions."""

    def __init__(self, url: str | None = None) -> None:
        self.engine = make_engine(url)
        init_db(self.engine)
        self._sessions = sessionmaker(bind=self.engine, expire_on_commit=False)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """One unit of work: commit if everything succeeds, roll back on any error."""
        session = self._sessions()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
