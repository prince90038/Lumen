"""LangGraph Checkpointer (Memory) factory — Phase 2: SQLite persistence.

A checkpointer saves the graph's State after every step, keyed by `thread_id`.
Using `SqliteSaver` stores those checkpoints in `data/checkpoints.db` so your
conversations survive server restarts.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver

# Anchor the database path to the project root so it works from any cwd.
DB_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "checkpoints.db"


def make_scoped_thread_id(owner_id: str, chat_id: str | None = None) -> str:
    """Create a thread ID scoped to a specific browser/user owner."""
    return f"{owner_id}:{chat_id or uuid4()}"


def thread_belongs_to(thread_id: str, owner_id: str) -> bool:
    """Return True if `thread_id` is scoped to `owner_id`."""
    return thread_id.startswith(f"{owner_id}:")


def short_thread_label(thread_id: str, length: int = 6) -> str:
    """Return the short display ID for the chat portion of a scoped thread ID."""
    chat_part = thread_id.split(":", 1)[-1]
    return chat_part[:length]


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


def list_threads(
    checkpointer: SqliteSaver,
    owner_id: str | None = None,
) -> list[str]:
    """Return persisted thread IDs ordered by most recent checkpoint first.

    When `owner_id` is provided, only threads scoped to that browser/user
    (`<owner_id>:<chat_id>`) are returned.
    """
    with checkpointer.cursor() as cur:
        if owner_id is not None:
            prefix = f"{owner_id}:"
            cur.execute(
                """
                SELECT thread_id
                FROM checkpoints
                WHERE SUBSTR(thread_id, 1, ?) = ?
                GROUP BY thread_id
                ORDER BY MAX(checkpoint_id) DESC
                """,
                (len(prefix), prefix),
            )
        else:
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


def delete_thread(
    checkpointer: SqliteSaver,
    thread_id: str,
    owner_id: str | None = None,
) -> None:
    """Permanently remove all checkpoints for a conversation thread."""
    if owner_id is not None and not thread_belongs_to(thread_id, owner_id):
        raise ValueError("Cannot delete a thread that does not belong to this browser.")
    checkpointer.delete_thread(thread_id)
