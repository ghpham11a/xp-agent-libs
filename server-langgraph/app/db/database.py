import sqlite3
import logging

from pathlib import Path
from contextlib import contextmanager

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent.parent / "chat.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def get_db_connection():
    conn = get_db()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    schema = SCHEMA_PATH.read_text()
    with get_db_connection() as conn:
        conn.executescript(schema)
        _migrate(conn)
        _seed_default_agent(conn)
    logger.info(f"Database initialized at {DB_PATH}")


def _migrate(conn: sqlite3.Connection):
    msg_columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)").fetchall()}
    if "tool_calls" not in msg_columns:
        conn.execute("ALTER TABLE messages ADD COLUMN tool_calls TEXT")

    conv_columns = {row[1] for row in conn.execute("PRAGMA table_info(conversations)").fetchall()}
    if "agent_id" not in conv_columns:
        conn.execute("ALTER TABLE conversations ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'default'")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_conversations_agent ON conversations(agent_id)")


def _seed_default_agent(conn: sqlite3.Connection):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT OR IGNORE INTO agents (id, name, description, model, system_prompt, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("default", "Default Agent", "General-purpose assistant agent", "gemini-2.5-flash", "", now, now),
    )
