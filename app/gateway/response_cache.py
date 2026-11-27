"""SQLite-backed exact-match cache for explicitly approved public answers."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import sqlite3
import time
from pathlib import Path
from typing import Iterator


class SQLiteResponseCache:
    """Cache only explicitly approved, non-personalized responses."""

    def __init__(
        self,
        db_path: str | Path,
        ttl_seconds: int = 3600,
        cache_version: str = "enterprise-rag-v1",
        key_prefix: str = "enterprise-rag:llm-cache",
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than zero.")
        if not key_prefix.strip():
            raise ValueError("key_prefix must not be empty.")

        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_seconds
        self.cache_version = cache_version
        self.key_prefix = key_prefix.strip().rstrip(":")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_response_cache (
                    namespace TEXT NOT NULL,
                    cache_key TEXT NOT NULL,
                    response TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    PRIMARY KEY (namespace, cache_key)
                )
                """
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=30)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _make_key(self, prompt: str) -> str:
        normalized = " ".join(prompt.split()).casefold()
        source = f"{self.cache_version}:{normalized}"
        return hashlib.sha256(source.encode("utf-8")).hexdigest()

    def get(self, prompt: str) -> str | None:
        cache_key = self._make_key(prompt)
        now = time.time()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT response, expires_at
                FROM llm_response_cache
                WHERE namespace = ? AND cache_key = ?
                """,
                (self.key_prefix, cache_key),
            ).fetchone()
            if row is None:
                return None
            response, expires_at = row
            if expires_at <= now:
                connection.execute(
                    """
                    DELETE FROM llm_response_cache
                    WHERE namespace = ? AND cache_key = ?
                    """,
                    (self.key_prefix, cache_key),
                )
                return None
            return str(response)

    def set(self, prompt: str, response: str) -> None:
        if not prompt.strip():
            raise ValueError("Cannot cache a response for an empty prompt.")
        if not response.strip():
            raise ValueError("Cannot cache an empty response.")

        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO llm_response_cache
                    (namespace, cache_key, response, expires_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    self.key_prefix,
                    self._make_key(prompt),
                    response,
                    time.time() + self.ttl_seconds,
                ),
            )

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM llm_response_cache WHERE namespace = ?",
                (self.key_prefix,),
            )

    def close(self) -> None:
        """Connections are scoped to individual cache operations."""
