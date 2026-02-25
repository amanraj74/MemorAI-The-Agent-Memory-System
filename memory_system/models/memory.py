"""
Memory Models
=============
Core data structures for the memory system.

Design decisions:
- Using dataclass (not Pydantic) for zero-overhead serialization in hot paths.
- MemoryType enum enforces the strict type taxonomy from requirements.
- Each MemorySlot has exactly ONE active value per key — enforced at storage layer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional


class MemoryType(str, Enum):
    """
    Strict taxonomy of storable memory types.

    PREFERENCE — User's preferred way of doing things (language, format, contact time).
    CONSTRAINT — Hard limits on what's possible (availability, schedule restrictions).
    FACT       — Long-term truths about the user (work schedule, name, recurring habits).
    """
    PREFERENCE = "preference"
    CONSTRAINT = "constraint"
    FACT = "fact"


@dataclass
class MemorySlot:
    """
    A single unit of user memory.

    Invariants:
    - One active MemorySlot per `key` at any time.
    - `value` is always a normalized string (never raw user text).
    - `origin_turn` is set once at creation and never changes.
    - `last_updated_turn` is bumped on every overwrite.
    - `confidence` is the extraction confidence score (0.0–1.0).
    """
    type: MemoryType
    key: str
    value: str
    origin_turn: int
    last_updated_turn: int
    confidence: float = 0.9

    # ───────────────────────────────────────────
    # Serialization helpers (for SQLite storage)
    # ───────────────────────────────────────────

    def to_dict(self) -> dict:
        """Convert to a plain dictionary for storage / API responses."""
        data = asdict(self)
        data["type"] = self.type.value  # Store enum as string
        return data

    def to_json(self) -> str:
        """Serialize to compact JSON string."""
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict) -> MemorySlot:
        """Reconstruct from a dictionary (e.g., from SQLite row)."""
        return cls(
            type=MemoryType(data["type"]),
            key=data["key"],
            value=data["value"],
            origin_turn=data["origin_turn"],
            last_updated_turn=data["last_updated_turn"],
            confidence=data.get("confidence", 0.9),
        )

    @classmethod
    def from_json(cls, raw: str) -> MemorySlot:
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(raw))

    def __repr__(self) -> str:
        return (
            f"MemorySlot(type={self.type.value}, key='{self.key}', "
            f"value='{self.value}', turns={self.origin_turn}→{self.last_updated_turn})"
        )
