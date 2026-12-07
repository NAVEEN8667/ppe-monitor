"""
repository.py
-------------
SQLite data access layer for sessions and violations.

Phase 3 — Database persistence

Schema:
    sessions  (id TEXT PK, name TEXT, started_at REAL, ended_at REAL, source TEXT)
    violations(id INTEGER PK, session_id TEXT FK, track_id INT, item TEXT,
               start_ts REAL, end_ts REAL, snapshot_path TEXT)

All SQL is contained in this module — no raw SQL in routes.
"""

from __future__ import annotations

import logging
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generator, List, Optional

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Session:
    id:         str
    name:       str
    started_at: float
    ended_at:   Optional[float]
    source:     str


@dataclass
class Violation:
    id:            int
    session_id:    str
    track_id:      int
    item:          str
    start_ts:      float
    end_ts:        Optional[float]
    snapshot_path: Optional[str]


# ---------------------------------------------------------------------------
# Repository
# ---------------------------------------------------------------------------

class Repository:
    """
    SQLite repository for sessions and violations.

    Args:
        db_path: Absolute path to the SQLite file.  Created on first use.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._init_db()

    # ---------------------------------------------------------------- context

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ---------------------------------------------------------------- schema

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id          TEXT PRIMARY KEY,
                    name        TEXT NOT NULL,
                    started_at  REAL NOT NULL,
                    ended_at    REAL,
                    source      TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS violations (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id     TEXT NOT NULL REFERENCES sessions(id),
                    track_id       INTEGER NOT NULL,
                    item           TEXT NOT NULL,
                    start_ts       REAL NOT NULL,
                    end_ts         REAL,
                    snapshot_path  TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_violations_session_ts
                    ON violations(session_id, start_ts);
            """)
        log.info("Database ready: %s", self._db_path)

    # ---------------------------------------------------------------- sessions

    def create_session(self, name: str, source: str, started_at: float) -> str:
        """Create a new monitoring session. Returns the session ID."""
        sid = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions(id, name, started_at, source) VALUES (?,?,?,?)",
                (sid, name, started_at, source),
            )
        log.info("Session created: %s (%s)", sid[:8], name)
        return sid

    def end_session(self, session_id: str, ended_at: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET ended_at=? WHERE id=?",
                (ended_at, session_id),
            )

    def get_session(self, session_id: str) -> Optional[Session]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id=?", (session_id,)
            ).fetchone()
        return Session(**dict(row)) if row else None

    def list_sessions(self) -> List[Session]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY started_at DESC"
            ).fetchall()
        return [Session(**dict(r)) for r in rows]

    # ---------------------------------------------------------------- violations

    def open_violation(
        self,
        session_id: str,
        track_id: int,
        item: str,
        start_ts: float,
        snapshot_path: Optional[str] = None,
    ) -> int:
        """Insert a new open violation. Returns its row id."""
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO violations(session_id, track_id, item, start_ts, snapshot_path)
                   VALUES (?,?,?,?,?)""",
                (session_id, track_id, item, start_ts, snapshot_path),
            )
            return cur.lastrowid  # type: ignore[return-value]

    def close_violation(self, violation_id: int, end_ts: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE violations SET end_ts=? WHERE id=?",
                (end_ts, violation_id),
            )

    def get_violations(self, session_id: str) -> List[Violation]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM violations WHERE session_id=? ORDER BY start_ts",
                (session_id,),
            ).fetchall()
        return [Violation(**dict(r)) for r in rows]

    def count_violations_by_item(self, session_id: str) -> dict:
        """Returns {item: count} for a session."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT item, COUNT(*) as cnt FROM violations WHERE session_id=? GROUP BY item",
                (session_id,),
            ).fetchall()
        return {r["item"]: r["cnt"] for r in rows}

    def violations_over_time(self, session_id: str, bucket_seconds: float = 10.0) -> List[dict]:
        """
        Returns a list of {time_bucket, count} for charting violations over time.
        """
        violations = self.get_violations(session_id)
        if not violations:
            return []

        from collections import Counter
        buckets: Counter = Counter()
        for v in violations:
            bucket = int(v.start_ts / bucket_seconds) * bucket_seconds
            buckets[bucket] += 1

        return [
            {"time": k, "count": v}
            for k, v in sorted(buckets.items())
        ]

    def violations_by_worker(self, session_id: str) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT track_id, COUNT(*) as cnt
                   FROM violations WHERE session_id=?
                   GROUP BY track_id ORDER BY cnt DESC""",
                (session_id,),
            ).fetchall()
        return [{"track_id": r["track_id"], "count": r["cnt"]} for r in rows]
