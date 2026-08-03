"""SQLAlchemy engine/session setup.

The engine is created lazily-configured (via ``app.config.settings``) but
construction here does not open a connection -- ``create_engine`` is only a
factory, so importing this module never blocks on the database being
reachable. Actual connections are established per-session/per-request, so a
DB that isn't instantly available at process start (e.g. Postgres in
docker-compose still starting up) doesn't break import-time behavior; the
first request will simply retry via normal SQLAlchemy connection handling
once the DB is up.
"""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings

# ``check_same_thread`` is only meaningful for SQLite; it's ignored by other
# dialects, so it's safe to pass unconditionally via connect_args below.
_connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(settings.DATABASE_URL, connect_args=_connect_args, future=True)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a request-scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
