"""
Memory Retriever
================
Intent-based relevance retrieval. Returns the top 1–3 most relevant memories
for the current user message at inference time.

Design decisions:
- Two-stage retrieval: keyword match (fast) → relevance scoring (precise).
- Keyword extraction is rule-based (no LLM calls in the hot path).
- Scoring combines keyword overlap + recency + type priority.
- Constant-time via SQLite indexed lookups + FTS5.
- Hard cap at MAX_RETRIEVAL_RESULTS to prevent prompt bloat.
"""

from __future__ import annotations

import re
from typing import Optional

from memory_system.models.memory import MemorySlot, MemoryType
from memory_system.core.storage import MemoryStorage
from memory_system.config import Config


# ─────────────────────────────────────────────────────────────
# INTENT KEYWORD MAPS
# ─────────────────────────────────────────────────────────────
# Maps user intent keywords → memory keys they're likely to need.
# This is the "routing table" that connects user queries to stored memories.

_INTENT_TO_KEYS: dict[str, list[str]] = {
    # Language-related intents
    "language": ["language_preference"],
    "lang": ["language_preference"],
    "translate": ["language_preference"],
    "speak": ["language_preference"],
    "english": ["language_preference"],
    "hindi": ["language_preference"],

    # Scheduling intents
    "schedule": ["availability", "work_schedule", "contact_time", "timezone"],
    "available": ["availability"],
    "availability": ["availability"],
    "free": ["availability"],
    "meet": ["availability", "timezone"],
    "meeting": ["availability", "timezone", "contact_time"],
    "call": ["contact_time", "availability", "timezone"],
    "contact": ["contact_time", "email"],

    # Work intents
    "work": ["work_schedule", "occupation"],
    "shift": ["work_schedule"],
    "job": ["work_schedule", "occupation"],
    "office": ["work_schedule"],
    "career": ["occupation"],

    # Personal info intents
    "name": ["user_name"],
    "email": ["email"],
    "birthday": ["birthday"],
    "age": ["birthday"],
    "location": ["location"],
    "city": ["location"],
    "live": ["location"],
    "from": ["location"],
    "timezone": ["timezone"],
    "time": ["timezone", "availability", "contact_time"],

    # Format intents
    "format": ["response_format"],
    "style": ["response_format"],
    "tone": ["response_format"],
    "brief": ["response_format"],
    "detailed": ["response_format"],
}


def _extract_intent_keywords(message: str) -> list[str]:
    """
    Extract intent-signaling keywords from the user message.
    Simple but effective: split, lowercase, filter stop words, match known intents.

    Returns:
        List of lowercase keywords that map to potential memory keys.
    """
    stop_words = {
        "i", "me", "my", "you", "your", "we", "the", "a", "an", "is", "are",
        "was", "were", "do", "does", "did", "will", "would", "could", "should",
        "can", "may", "might", "have", "has", "had", "be", "been", "being",
        "it", "its", "this", "that", "these", "those", "of", "in", "on", "at",
        "to", "for", "with", "about", "as", "by", "or", "and", "but", "not",
        "if", "then", "so", "very", "just", "also", "too", "much", "many",
        "some", "any", "no", "yes", "what", "when", "where", "how", "who",
        "which", "than", "up", "out", "please", "okay", "ok", "hey", "hi",
        "hello", "thanks", "thank",
    }

    words = re.findall(r"[a-z]+", message.lower())
    return [w for w in words if w not in stop_words and len(w) > 1]


def _score_relevance(
    slot: MemorySlot,
    intent_keywords: list[str],
    current_turn: int,
) -> float:
    """
    Score a memory slot's relevance to the current message.

    Scoring formula (0.0 – 1.0):
    - Keyword match:  0.0 – 0.5  (key or value contains an intent keyword)
    - Type priority:  0.0 – 0.2  (preferences > constraints > facts for ambiguous queries)
    - Recency bonus:  0.0 – 0.2  (recently updated memories get a small boost)
    - Confidence:     0.0 – 0.1  (extraction confidence from the extractor)
    """
    score = 0.0

    # --- Keyword match (heaviest signal) ---
    slot_text = f"{slot.key} {slot.value}".lower()
    matched_keywords = sum(1 for kw in intent_keywords if kw in slot_text)
    if matched_keywords > 0:
        score += min(0.5, matched_keywords * 0.2)

    # --- Direct key match via intent routing table ---
    for kw in intent_keywords:
        if kw in _INTENT_TO_KEYS:
            target_keys = _INTENT_TO_KEYS[kw]
            if slot.key in target_keys:
                score += 0.3  # Strong signal
                break

    # --- Type priority ---
    type_scores = {
        MemoryType.PREFERENCE: 0.15,
        MemoryType.CONSTRAINT: 0.12,
        MemoryType.FACT: 0.10,
    }
    score += type_scores.get(slot.type, 0.0)

    # --- Recency bonus (decays over turns) ---
    turns_ago = max(1, current_turn - slot.last_updated_turn)
    recency = 0.2 / (1 + turns_ago * 0.01)  # Slow decay
    score += recency

    # --- Extraction confidence ---
    score += slot.confidence * 0.1

    return min(1.0, score)


def retrieve_relevant_memories(
    user_message: str,
    storage: MemoryStorage,
    current_turn: int,
    max_results: Optional[int] = None,
) -> list[MemorySlot]:
    """
    Retrieve the most relevant memories for the current user message.

    Pipeline:
    1. Extract intent keywords from the message.
    2. Build candidate set via keyword→key routing + FTS search.
    3. Score each candidate for relevance.
    4. Return top-k sorted by score.

    Args:
        user_message:  Current user input text.
        storage:       MemoryStorage instance.
        current_turn:  Current conversation turn number.
        max_results:   Override for Config.MAX_RETRIEVAL_RESULTS.

    Returns:
        Sorted list of the most relevant MemorySlots (most relevant first).
    """
    max_k = max_results or Config.MAX_RETRIEVAL_RESULTS

    # Step 1: Extract intent keywords
    keywords = _extract_intent_keywords(user_message)
    if not keywords:
        return []

    # Step 2: Build candidate set
    candidates: dict[str, MemorySlot] = {}

    # 2a: Direct key routing — O(k) where k = number of matched keywords
    for kw in keywords:
        if kw in _INTENT_TO_KEYS:
            for target_key in _INTENT_TO_KEYS[kw]:
                if target_key not in candidates:
                    slot = storage.get_by_key(target_key)
                    if slot:
                        candidates[target_key] = slot

    # 2b: FTS search — broadens recall for dynamic keys (like user instructions)
    search_query = " ".join(keywords[:5])  # Limit search terms
    fts_results = storage.search(search_query)
    for slot in fts_results:
        if slot.key not in candidates:
            candidates[slot.key] = slot

    if not candidates:
        return []

    # Step 3: Score each candidate
    scored = [
        (slot, _score_relevance(slot, keywords, current_turn))
        for slot in candidates.values()
    ]

    # Step 4: Sort by score descending, return top-k
    scored.sort(key=lambda x: x[1], reverse=True)
    return [slot for slot, score in scored[:max_k] if score > 0.1]
