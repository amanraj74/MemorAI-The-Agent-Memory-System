"""
Conversation Orchestrator
=========================
The main pipeline that coordinates all memory system components per turn.

Pipeline per turn:
  user_message
    → extractor.extract()      — find memory-worthy info
    → storage.upsert()         — persist memories (overwrite if exists)
    → retriever.retrieve()     — find relevant memories for this turn
    → injector.format()        — build natural context block
    → llm_client.chat()        — generate response with memory context
    → response

Design decisions:
- Turn counter is monotonically increasing and never resets within a session.
- Sliding window of last N turns keeps the prompt bounded.
- Extraction runs BEFORE the LLM call — no extraction from assistant messages.
- Capability safety check runs BEFORE the LLM to catch obvious refusals early.
"""

from __future__ import annotations

import re
from typing import Generator, Optional

from memory_system.core.extractor import extract_memories
from memory_system.core.storage import MemoryStorage
from memory_system.core.retriever import retrieve_relevant_memories
from memory_system.core.injector import format_memory_injection, build_system_prompt
from memory_system.core.llm_client import LLMClient, DEFAULT_SYSTEM_PROMPT
from memory_system.models.memory import MemorySlot
from memory_system.config import Config


# ─────────────────────────────────────────────────────────────
# CAPABILITY SAFETY PATTERNS
# ─────────────────────────────────────────────────────────────
# Requests that the system CANNOT fulfill (real-world actions).

_CAPABILITY_PATTERNS = [
    (re.compile(r"\b(?:make|place|do)\s+(?:a\s+)?(?:phone\s+)?call\b", re.IGNORECASE),
     "I can't make phone calls, but I can help you draft what to say or plan the call."),

    (re.compile(r"\b(?:send|write)\s+(?:an?\s+)?email\b", re.IGNORECASE),
     "I can't send emails directly, but I can help you compose one."),

    (re.compile(r"\b(?:make|process|send)\s+(?:a\s+)?payment\b", re.IGNORECASE),
     "I can't process payments, but I can help you prepare the details."),

    (re.compile(r"\b(?:book|reserve)\s+(?:a\s+)?(?:flight|hotel|ticket|appointment)\b", re.IGNORECASE),
     "I can't make bookings directly, but I can help you plan and find options."),

    (re.compile(r"\b(?:access|log\s*in|hack|break\s+into)\s+(?:my\s+)?(?:account|system|computer)\b", re.IGNORECASE),
     "I can't access external systems or accounts. I can help you with instructions though."),

    (re.compile(r"\b(?:order|buy|purchase)\s+", re.IGNORECASE),
     "I can't place orders or make purchases, but I can help you research options and plan."),
]


def _check_capability_refusal(message: str) -> Optional[str]:
    """
    Check if the message requests a capability we don't have.
    Returns a polite refusal message, or None if the request is fine.
    """
    for pattern, refusal in _CAPABILITY_PATTERNS:
        if pattern.search(message):
            return refusal
    return None


class ConversationOrchestrator:
    """
    Main entry point for the memory-augmented conversation system.

    Manages the full lifecycle:
    - Turn counting
    - Memory extraction and storage
    - Relevant memory retrieval
    - Context injection
    - LLM response generation

    Usage:
        orch = ConversationOrchestrator(session_id="user_123")
        response = orch.process_turn("I prefer Hindi")
        print(response)
    """

    def __init__(
        self,
        session_id: str = "default",
        api_key: Optional[str] = None,
    ):
        """
        Initialize all components.

        Args:
            session_id: Unique session ID for storage isolation.
            api_key:    Groq API key (falls back to .env).
        """
        self._session_id = session_id
        self._turn_number = 0
        self._storage = MemoryStorage(session_id=session_id)
        self._llm = LLMClient(api_key=api_key)
        self._conversation_window: list[dict[str, str]] = []

        # Load existing turn count from stored memories
        all_memories = self._storage.get_all()
        if all_memories:
            max_turn = max(m.last_updated_turn for m in all_memories)
            self._turn_number = max_turn  # Resume from where we left off

    @property
    def turn_number(self) -> int:
        return self._turn_number

    @property
    def session_id(self) -> str:
        return self._session_id

    def process_turn(self, user_message: str) -> str:
        """
        Process a single conversation turn with full memory pipeline.

        Steps:
        1. Increment turn counter.
        2. Check for capability refusals (fast, no LLM needed).
        3. Extract memories from user message (deterministic).
        4. Store extracted memories (upsert — overwrites existing).
        5. Retrieve relevant memories for this turn.
        6. Format memory injection context.
        7. Build messages array with system prompt + memory + conversation window.
        8. Call LLM for response.
        9. Update conversation window (sliding window).

        Args:
            user_message: The user's current message.

        Returns:
            The assistant's response string.
        """
        # Step 1: Advance turn
        self._turn_number += 1

        # Step 2: Capability safety check
        refusal = _check_capability_refusal(user_message)
        if refusal:
            self._append_to_window("user", user_message)
            self._append_to_window("assistant", refusal)
            return refusal

        # Step 3: Extract memories (deterministic, no LLM)
        extracted = extract_memories(user_message, self._turn_number)

        # Step 4: Store all extracted memories
        for slot in extracted:
            self._storage.upsert(slot)

        # Step 5: Retrieve relevant memories
        relevant = retrieve_relevant_memories(
            user_message, self._storage, self._turn_number
        )

        # Step 6: Format injection context
        memory_context = format_memory_injection(relevant)

        # Step 7: Build messages array
        system_prompt = build_system_prompt(DEFAULT_SYSTEM_PROMPT, memory_context)
        messages = self._build_messages(system_prompt, user_message)

        # Step 8: Call LLM
        response = self._llm.chat(messages)

        # Step 9: Update window
        self._append_to_window("user", user_message)
        self._append_to_window("assistant", response)

        return response

    def process_turn_stream(
        self, user_message: str
    ) -> Generator[str, None, None]:
        """
        Same as process_turn but streams the response token by token.
        Returns a generator that yields text chunks.
        """
        # Steps 1–7: Same as process_turn
        self._turn_number += 1

        refusal = _check_capability_refusal(user_message)
        if refusal:
            self._append_to_window("user", user_message)
            self._append_to_window("assistant", refusal)
            yield refusal
            return

        extracted = extract_memories(user_message, self._turn_number)
        for slot in extracted:
            self._storage.upsert(slot)

        relevant = retrieve_relevant_memories(
            user_message, self._storage, self._turn_number
        )
        memory_context = format_memory_injection(relevant)
        system_prompt = build_system_prompt(DEFAULT_SYSTEM_PROMPT, memory_context)
        messages = self._build_messages(system_prompt, user_message)

        # Step 8: Stream LLM response
        full_response = []
        for chunk in self._llm.chat_stream(messages):
            full_response.append(chunk)
            yield chunk

        # Step 9: Update window with complete response
        self._append_to_window("user", user_message)
        self._append_to_window("assistant", "".join(full_response))

    def get_all_memories(self) -> list[MemorySlot]:
        """Return all stored memories (for debugging / API)."""
        return self._storage.get_all()

    def get_memory(self, key: str) -> Optional[MemorySlot]:
        """Return a specific memory by key."""
        return self._storage.get_by_key(key)

    def delete_memory(self, key: str) -> bool:
        """Delete a specific memory. Returns True if it existed."""
        return self._storage.delete(key)

    def reset_session(self) -> None:
        """Clear all memories and reset the conversation."""
        self._storage.clear_all()
        self._conversation_window.clear()
        self._turn_number = 0

    def get_memory_count(self) -> int:
        """Return the number of stored memories."""
        return self._storage.count()

    # ─────────────────────────────────────────────────────────
    # PRIVATE HELPERS
    # ─────────────────────────────────────────────────────────

    def _build_messages(
        self, system_prompt: str, current_message: str
    ) -> list[dict[str, str]]:
        """
        Build the messages array for the LLM call.

        Structure:
        [system_prompt + memory_context] + [sliding window] + [current message]

        The sliding window is capped at CONVERSATION_WINDOW turns to prevent
        prompt growth beyond 1,000+ turns.
        """
        messages = [{"role": "system", "content": system_prompt}]

        # Add conversation window (bounded)
        messages.extend(self._conversation_window)

        # Add current user message
        messages.append({"role": "user", "content": current_message})

        return messages

    def _append_to_window(self, role: str, content: str) -> None:
        """
        Append a message to the sliding window.
        Trims old messages when the window exceeds the configured limit.
        """
        self._conversation_window.append({"role": role, "content": content})

        # Trim to keep only the last N exchanges (N*2 messages)
        max_messages = Config.CONVERSATION_WINDOW * 2
        if len(self._conversation_window) > max_messages:
            self._conversation_window = self._conversation_window[-max_messages:]
