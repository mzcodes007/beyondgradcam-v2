"""SQLite persistence (SQLModel) for Explanation Arena votes and pathologist feedback."""
from __future__ import annotations

import datetime as dt
import threading

from sqlmodel import Field, Session, SQLModel, create_engine

from api.settings import DB_PATH


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class ArenaVote(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    case_id: str
    method_a: str
    method_b: str
    winner: str  # method name or "tie"
    created: dt.datetime = Field(default_factory=_now)


class Feedback(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    case_id: str = Field(index=True)
    r: int
    c: int
    kind: str  # correct | wrong | missed
    note: str | None = None
    created: dt.datetime = Field(default_factory=_now)


_LOCK = threading.Lock()
_ENGINE = None


def engine():
    """Create the engine and tables once; the lock prevents a create_all race between threads."""
    global _ENGINE
    with _LOCK:
        if _ENGINE is None:
            DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            e = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
            SQLModel.metadata.create_all(e)
            _ENGINE = e
    return _ENGINE


def session() -> Session:
    return Session(engine())
