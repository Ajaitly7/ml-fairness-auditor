"""
database/connection.py
----------------------
SQLite connection manager with auto-migration on first run.
"""

import sqlite3
from pathlib import Path
from typing import Optional, List, Union

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = _PROJECT_ROOT / "fairness_audit.db"
SCHEMA_PATH     = _PROJECT_ROOT / "schema.sql"


class DatabaseConnection:
    """
    Context-manager SQLite wrapper with row_factory and FK enforcement.

    Usage:
        with DatabaseConnection() as db:
            db.execute("SELECT 1")
    """

    def __init__(self, db_path: Union[str, Path] = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self._conn: Optional[sqlite3.Connection] = None

    def connect(self) -> "DatabaseConnection":
        is_new = not self.db_path.exists()
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if is_new:
            self._apply_schema()
        return self

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        self._ensure_connected()
        return self._conn.execute(sql, params)

    def executemany(self, sql: str, params_seq) -> sqlite3.Cursor:
        self._ensure_connected()
        return self._conn.executemany(sql, params_seq)

    def commit(self) -> None:
        self._ensure_connected()
        self._conn.commit()

    def fetchall(self, sql: str, params: tuple = ()) -> List[sqlite3.Row]:
        return self.execute(sql, params).fetchall()

    def fetchone(self, sql: str, params: tuple = ()) -> Optional[sqlite3.Row]:
        return self.execute(sql, params).fetchone()

    def last_insert_id(self) -> int:
        return self.execute("SELECT last_insert_rowid()").fetchone()[0]

    def __enter__(self) -> "DatabaseConnection":
        return self.connect()

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is None:
            self.commit()
        self.close()
        return False

    def _ensure_connected(self) -> None:
        if self._conn is None:
            raise RuntimeError("Call connect() or use as context manager.")

    def _apply_schema(self) -> None:
        if not SCHEMA_PATH.exists():
            raise FileNotFoundError(f"Schema not found: {SCHEMA_PATH}")
        self._conn.executescript(SCHEMA_PATH.read_text())
        self._conn.commit()
        print(f"[db] Schema applied → {self.db_path}")
