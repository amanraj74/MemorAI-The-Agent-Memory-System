"""
Memory Injector
===============
Formats retrieved memories into a compact system prompt fragment
that naturally guides the LLM's response without explicit narration.

Design decisions:
- Memory is injected as a "known user context" block in the system prompt.
- No mention of turn numbers, memory IDs, or storage internals.
- Language is natural and concise — feels like human recall, not a database dump.
- Format is optimized for minimal token usage while preserving information.
"""

from __future__ import annotations

from memory_system.models.memory import MemorySlot, MemoryType


def format_memory_injection(memories: list[MemorySlot]) -> str:
    """
    Format a list of retrieved memories into a system prompt fragment.

    The output is designed to be prepended to the system prompt so the LLM
    naturally incorporates the user's known information into its response.

    Args:
        memories: List of relevant MemorySlots (from the retriever).

    Returns:
        Formatted string ready for system prompt injection.
        Empty string if no memories are provided.
    """
    if not memories:
        return ""

    # Group memories by type for organized presentation
    preferences: list[str] = []
    constraints: list[str] = []
    facts: list[str] = []

    for mem in memories:
        line = _format_single_memory(mem)
        if mem.type == MemoryType.PREFERENCE:
            preferences.append(line)
        elif mem.type == MemoryType.CONSTRAINT:
            constraints.append(line)
        else:
            facts.append(line)

    # Build the injection block
    sections: list[str] = []

    if facts:
        sections.append("About the user: " + "; ".join(facts) + ".")

    if preferences:
        sections.append("User preferences: " + "; ".join(preferences) + ".")

    if constraints:
        sections.append("User constraints: " + "; ".join(constraints) + ".")

    if not sections:
        return ""

    # Wrap in a structured context block
    context = "\n".join(sections)
    return (
        "[Known user context — apply naturally, never mention explicitly]\n"
        f"{context}"
    )


def _format_single_memory(slot: MemorySlot) -> str:
    """
    Format a single memory slot into natural language.

    Examples:
    - MemorySlot(key="language_preference", value="hindi")
      → "prefers communicating in Hindi"
    - MemorySlot(key="availability", value="after 5 pm")
      → "available after 5 PM"
    - MemorySlot(key="user_name", value="Alex")
      → "their name is Alex"
    """
    key = slot.key
    value = slot.value

    # ── Custom formatters for known keys ──
    formatters = {
        "language_preference": lambda v: f"prefers communicating in {v.title()}",
        "availability": lambda v: f"available {v}",
        "work_schedule": lambda v: f"works {v}",
        "contact_time": lambda v: f"best time to contact is {v}",
        "user_name": lambda v: f"their name is {v}",
        "email": lambda v: f"email is {v}",
        "timezone": lambda v: f"timezone is {v}",
        "birthday": lambda v: f"birthday is {v}",
        "location": lambda v: f"located in {v}",
        "occupation": lambda v: f"works as a {v}",
        "response_format": lambda v: f"prefers {v} format",
    }

    if key in formatters:
        return formatters[key](value)

    # ── Generic formatter for dynamic keys (user instructions, etc.) ──
    if key.startswith("user_instruction_"):
        return value  # Already in natural language from extraction
    return f"{key.replace('_', ' ')}: {value}"


def build_system_prompt(
    base_prompt: str,
    memory_context: str,
) -> str:
    """
    Build the complete system prompt by combining the base prompt
    with the memory context block.

    Args:
        base_prompt:    The default system prompt for the assistant.
        memory_context: Output from format_memory_injection().

    Returns:
        Complete system prompt with memory context injected.
    """
    if not memory_context:
        return base_prompt

    return f"{base_prompt}\n\n{memory_context}"
