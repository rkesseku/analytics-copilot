"""
db/sqlite.py

Read-only SQLite backend, used by the BIRD benchmark (whose databases ship as
SQLite files). It implements the same `Backend` protocol as the DuckDB and
Databricks adapters, opens files in read-only URI mode, and aborts statements
that run longer than a wall-clock budget.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from analytics_copilot.db.backend import QueryResult


class QueryTimeoutError(RuntimeError):
    """Raised when a statement exceeds the backend's time budget."""


class SQLiteBackend:
    """Read-only SQLite connection with a per-statement timeout."""

    def __init__(self, path: str | Path, *, timeout_s: float = 30.0) -> None:
        self._path = Path(path)
        self._timeout_s = timeout_s
        self._con: sqlite3.Connection | None = None
        self._deadline: float | None = None

    @property
    def dialect(self) -> str:
        return "sqlite"

    def __enter__(self) -> SQLiteBackend:  # noqa: PYI034 - py3.10 has no typing.Self
        self.connect()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def connect(self) -> None:
        if self._con is None:
            uri = f"file:{self._path.resolve().as_posix()}?mode=ro"
            self._con = sqlite3.connect(uri, uri=True, check_same_thread=False)
            # Some BIRD text columns hold bytes that are not valid UTF-8.
            self._con.text_factory = lambda b: b.decode("utf-8", errors="replace")
            self._con.set_progress_handler(self._check_deadline, 10_000)

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None

    def _check_deadline(self) -> int:
        # A non-zero return value makes SQLite abort the running statement.
        return int(self._deadline is not None and time.monotonic() > self._deadline)

    def query(self, sql: str, params: list[Any] | None = None) -> QueryResult:
        if self._con is None:
            raise RuntimeError("SQLiteBackend is not connected. Call connect() first.")
        self._deadline = time.monotonic() + self._timeout_s
        try:
            cursor = self._con.execute(sql, params or [])
            rows = cursor.fetchall()
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc):
                raise QueryTimeoutError(f"Query exceeded {self._timeout_s:.0f}s.") from exc
            raise
        finally:
            self._deadline = None
        columns = [d[0] for d in cursor.description] if cursor.description else []
        return QueryResult(columns=columns, rows=rows, row_count=len(rows))

    def list_columns(self) -> dict[str, list[tuple[str, str]]]:
        tables = self.query("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        out: dict[str, list[tuple[str, str]]] = {}
        for (table,) in tables.rows:
            info = self.query(f'PRAGMA table_info("{table}")')
            out[str(table)] = [(str(r[1]), str(r[2])) for r in info.rows]
        return out
