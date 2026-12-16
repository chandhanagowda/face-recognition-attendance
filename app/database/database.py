"""Database engine and sessions (SQLite by default, via SQLAlchemy).

Phase 6 creates the user tables that registration needs; Phase 11 adds attendance
and recognition logs.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, make_url
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings


def make_engine(url: str | None = None) -> Engine:
    """Create an engine. For SQLite: create the folder, allow use from several threads
    (Streamlit runs callbacks in threads) and turn on foreign-key enforcement."""
    url = url or settings.database_url
    parsed = make_url(url)
    is_sqlite = parsed.get_backend_name() == "sqlite"
    connect_args = {}
    if is_sqlite:
        connect_args["check_same_thread"] = False
        if parsed.database not in (None, "", ":memory:"):
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, connect_args=connect_args)

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(dbapi_connection, _record):
            # SQLite ignores FOREIGN KEY rules unless this is switched on per connection;
            # without it, deleting a user would leave their face samples behind.
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create any missing tables."""
    from app.database.models import Base  # registers all tables

    Base.metadata.create_all(engine)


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
