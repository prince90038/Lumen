"""LangGraph Checkpointer (Memory) factory — Phase 2: SQLite persistence.

A checkpointer saves the graph's State after every step, keyed by `thread_id`.
Using `SqliteSaver` stores those checkpoints in `data/checkpoints.db` so your
conversations survive server restarts.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

# Anchor the database path to the project root so it works from any cwd.
DB_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "checkpoints.db"


def get_checkpointer(db_path: Path | None = None) -> SqliteSaver:
    """Open (or create) the SQLite checkpoint database and initialize tables."""
    target_path = db_path or DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # `check_same_thread=False` is required because Streamlit handles reruns
    # across worker threads; SqliteSaver guards access internally with a lock.
    conn = sqlite3.connect(str(target_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def list_threads(checkpointer: SqliteSaver) -> list[str]:
    """Return persisted thread IDs ordered by most recent checkpoint first."""
    with checkpointer.cursor() as cur:
        cur.execute(
            """
            SELECT thread_id
            FROM checkpoints
            GROUP BY thread_id
            ORDER BY MAX(checkpoint_id) DESC
            """
        )
        rows = cur.fetchall()
    return [row[0] for row in rows]


def delete_thread(checkpointer: SqliteSaver, thread_id: str) -> None:
    """Permanently remove all checkpoints for a conversation thread."""
    checkpointer.delete_thread(thread_id)
