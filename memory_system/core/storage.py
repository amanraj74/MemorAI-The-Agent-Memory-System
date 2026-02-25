"""
Memory Storage Engine
=====================
SQLite-backed persistent storage with WAL mode for concurrent reads.

Design decisions:
- SQLite chosen for zero-setup, single-file deployment (perfect for hackathon).
- WAL mode enables concurrent reads without blocking writes.
- Indexed on `key` column for O(1) lookups.
- FTS5 virtual table for fast keyword search during retrieval.
- One active value per key: UPSERT enforces this invariant at the database level.
- Each session gets its own database file for isolation.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Optional

from memory_system.models.memory import MemorySlot, MemoryType
from memory_system.config import Config


class MemoryStorage:
    """
    Thread-safe SQLite storage for memory slots.

    Usage:
        storage = MemoryStorage(session_id="user_123")
        storage.upsert(slot)
        slot = storage.get_by_key("language_preference")
        all_slots = storage.get_all()
    """

    def __init__(self, session_id: str = "default"):
        """
        Initialize storage with a session-scoped database.

        Args:
            session_id: Unique session identifier. Each session gets its own DB file.
        """
        self._session_id = session_id
        self._db_path = Config.ensure_data_dir() / f"{session_id}.db"
        self._local = threading.local()  # Thread-local connection
        self._init_db()

    @property
    def _conn(self) -> sqlite3.Connection:
        """Get or create a thread-local database connection."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")       # Write-Ahead Logging
            conn.execute("PRAGMA synchronous=NORMAL")     # Balance safety vs speed
            conn.execute("PRAGMA cache_size=-8000")       # 8MB cache
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return self._local.conn

    def _init_db(self) -> None:
        """Create tables and indexes if they don't exist."""
        with self._conn:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS memories (
                    key             TEXT PRIMARY KEY,
                    type            TEXT NOT NULL,
                    value           TEXT NOT NULL,
                    origin_turn     INTEGER NOT NULL,
                    last_updated_turn INTEGER NOT NULL,
                    confidence      REAL DEFAULT 0.9
                );

                -- Index for type-based queries
                CREATE INDEX IF NOT EXISTS idx_memories_type
                    ON memories(type);

                -- FTS5 virtual table for keyword search
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    key, value, content=memories, content_rowid=rowid
                );

                -- Triggers to keep FTS in sync
                CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memories_fts(rowid, key, value)
                    VALUES (new.rowid, new.key, new.value);
                END;

                CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, key, value)
                    VALUES ('delete', old.rowid, old.key, old.value);
                END;

                CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, key, value)
                    VALUES ('delete', old.rowid, old.key, old.value);
                    INSERT INTO memories_fts(rowid, key, value)
                    VALUES (new.rowid, new.key, new.value);
                END;
            """)

    # ─────────────────────────────────────────────────────────
    # CRUD OPERATIONS
    # ─────────────────────────────────────────────────────────

    def upsert(self, slot: MemorySlot) -> None:
        """
        Insert or update a memory slot.
        If the key already exists, the value is OVERWRITTEN (not merged).
        The origin_turn is preserved from the first insertion.

        This is the core invariant: one active value per key.
        """
        with self._conn:
            existing = self.get_by_key(slot.key)
            if existing:
                # Overwrite value but preserve original origin_turn
                self._conn.execute(
                    """
                    UPDATE memories
                    SET value = ?, type = ?, last_updated_turn = ?, confidence = ?
                    WHERE key = ?
                    """,
                    (slot.value, slot.type.value, slot.last_updated_turn,
                     slot.confidence, slot.key),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO memories (key, type, value, origin_turn, last_updated_turn, confidence)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (slot.key, slot.type.value, slot.value,
                     slot.origin_turn, slot.last_updated_turn, slot.confidence),
                )

    def get_by_key(self, key: str) -> Optional[MemorySlot]:
        """
        Retrieve a single memory by its canonical key.
        Returns None if the key doesn't exist.

        Time complexity: O(1) via PRIMARY KEY index.
        """
        row = self._conn.execute(
            "SELECT * FROM memories WHERE key = ?", (key,)
        ).fetchone()
        if row:
            return self._row_to_slot(row)
        return None

    def get_by_type(self, memory_type: MemoryType) -> list[MemorySlot]:
        """Retrieve all memories of a specific type."""
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE type = ?", (memory_type.value,)
        ).fetchall()
        return [self._row_to_slot(row) for row in rows]

    def get_all(self) -> list[MemorySlot]:
        """Retrieve ALL active memories. Used for debugging and full dumps."""
        rows = self._conn.execute(
            "SELECT * FROM memories ORDER BY last_updated_turn DESC"
        ).fetchall()
        return [self._row_to_slot(row) for row in rows]

    def delete(self, key: str) -> bool:
        """
        Delete a memory by key. Returns True if something was deleted.
        """
        with self._conn:
            cursor = self._conn.execute(
                "DELETE FROM memories WHERE key = ?", (key,)
            )
            return cursor.rowcount > 0

    def clear_all(self) -> int:
        """Delete ALL memories. Returns the number of deleted rows."""
        with self._conn:
            cursor = self._conn.execute("DELETE FROM memories")
            return cursor.rowcount

    def search(self, keywords: str) -> list[MemorySlot]:
        """
        Full-text search across memory keys and values.
        Uses SQLite FTS5 for fast matching.

        Args:
            keywords: Space-separated search terms.

        Returns:
            List of matching MemorySlots, ranked by relevance.
        """
        if not keywords.strip():
            return []

        # Build FTS query — match any keyword (OR logic)
        terms = keywords.strip().split()
        fts_query = " OR ".join(f'"{t}"' for t in terms if len(t) > 1)
        if not fts_query:
            return []

        try:
            rows = self._conn.execute(
                """
                SELECT m.* FROM memories m
                JOIN memories_fts fts ON m.rowid = fts.rowid
                WHERE memories_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, Config.MAX_RETRIEVAL_RESULTS * 2),
            ).fetchall()
            return [self._row_to_slot(row) for row in rows]
        except sqlite3.OperationalError:
            # FTS query syntax error — fall back to LIKE search
            return self._fallback_search(terms)

    def count(self) -> int:
        """Return the total number of stored memories."""
        row = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        return row[0] if row else 0

    # ─────────────────────────────────────────────────────────
    # PRIVATE HELPERS
    # ─────────────────────────────────────────────────────────

    def _fallback_search(self, terms: list[str]) -> list[MemorySlot]:
        """LIKE-based search fallback when FTS fails."""
        conditions = []
        params = []
        for term in terms:
            conditions.append("(key LIKE ? OR value LIKE ?)")
            params.extend([f"%{term}%", f"%{term}%"])

        if not conditions:
            return []

        query = f"SELECT * FROM memories WHERE {' OR '.join(conditions)} LIMIT ?"
        params.append(Config.MAX_RETRIEVAL_RESULTS * 2)

        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_slot(row) for row in rows]

    @staticmethod
    def _row_to_slot(row: sqlite3.Row) -> MemorySlot:
        """Convert a database row to a MemorySlot object."""
        return MemorySlot(
            type=MemoryType(row["type"]),
            key=row["key"],
            value=row["value"],
            origin_turn=row["origin_turn"],
            last_updated_turn=row["last_updated_turn"],
            confidence=row["confidence"],
        )

    def close(self) -> None:
        """Close the database connection."""
        if hasattr(self._local, "conn") and self._local.conn:
            self._local.conn.close()
            self._local.conn = None

    def __del__(self):
        self.close()
