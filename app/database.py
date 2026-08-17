"""SQLite storage for user query history."""
import sqlite3
import threading
from datetime import datetime, timezone
from typing import List, Dict

from . import config

_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _lock, _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_history (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT NOT NULL,
                question    TEXT NOT NULL,
                answer      TEXT NOT NULL,
                created_at  TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_session "
            "ON query_history(session_id, id)"
        )


def add_query(session_id: str, question: str, answer: str) -> Dict:
    created_at = datetime.now(timezone.utc).isoformat()
    with _lock, _connect() as conn:
        cur = conn.execute(
            "INSERT INTO query_history (session_id, question, answer, created_at) "
            "VALUES (?, ?, ?, ?)",
            (session_id, question, answer, created_at),
        )
        row_id = cur.lastrowid
    return {
        "id": row_id,
        "session_id": session_id,
        "question": question,
        "answer": answer,
        "created_at": created_at,
    }


def get_history(session_id: str, limit: int = 100) -> List[Dict]:
    with _lock, _connect() as conn:
        rows = conn.execute(
            "SELECT id, session_id, question, answer, created_at "
            "FROM query_history WHERE session_id = ? ORDER BY id ASC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def recent_turns(session_id: str, limit: int = 6) -> List[Dict]:
    """Return the most recent Q&A turns (oldest-first) for conversation context."""
    with _lock, _connect() as conn:
        rows = conn.execute(
            "SELECT question, answer FROM query_history "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def clear_history(session_id: str) -> int:
    with _lock, _connect() as conn:
        cur = conn.execute(
            "DELETE FROM query_history WHERE session_id = ?", (session_id,)
        )
        return cur.rowcount
