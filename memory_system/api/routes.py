"""
API Routes
==========
REST endpoints for the Long-Form Memory System.

Endpoints:
  POST /chat              — Send a message, get a memory-augmented response
  POST /session           — Create a new conversation session
  GET  /memories          — List all stored memories
  GET  /memories/{key}    — Get a specific memory by key
  DELETE /memories/{key}  — Delete a specific memory
  POST /reset             — Reset the current session
  GET  /health            — Health check
  GET  /stats             — Session statistics
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException

from memory_system.core.orchestrator import ConversationOrchestrator


# ─────────────────────────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# ─────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Incoming chat message."""
    message: str = Field(..., min_length=1, max_length=4096, description="User message text")
    session_id: str = Field(default="default", description="Session identifier")


class ChatResponse(BaseModel):
    """Chat response with metadata."""
    response: str
    turn_number: int
    memories_used: int
    memories_stored: int


class SessionRequest(BaseModel):
    """New session request."""
    session_id: str = Field(default="default", description="Session identifier")


class MemoryResponse(BaseModel):
    """Single memory slot response."""
    type: str
    key: str
    value: str
    origin_turn: int
    last_updated_turn: int
    confidence: float


class StatsResponse(BaseModel):
    """Session statistics."""
    session_id: str
    turn_number: int
    total_memories: int


# ─────────────────────────────────────────────────────────────
# ROUTER
# ─────────────────────────────────────────────────────────────

router = APIRouter()

# Session pool — maps session_id → orchestrator
_sessions: dict[str, ConversationOrchestrator] = {}


def _get_or_create_session(session_id: str) -> ConversationOrchestrator:
    """Get an existing session or create a new one."""
    if session_id not in _sessions:
        _sessions[session_id] = ConversationOrchestrator(session_id=session_id)
    return _sessions[session_id]


# ─────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message and receive a memory-augmented response.
    Memories are automatically extracted, stored, and retrieved.
    """
    orch = _get_or_create_session(request.session_id)

    # Count memories before and after to report what changed
    memories_before = orch.get_memory_count()
    response_text = orch.process_turn(request.message)
    memories_after = orch.get_memory_count()

    return ChatResponse(
        response=response_text,
        turn_number=orch.turn_number,
        memories_used=len(orch.get_all_memories()),  # Total memories in session
        memories_stored=memories_after - memories_before,  # New memories this turn
    )


@router.post("/session")
async def create_session(request: SessionRequest):
    """Create or reset a conversation session."""
    if request.session_id in _sessions:
        _sessions[request.session_id].reset_session()
    _sessions[request.session_id] = ConversationOrchestrator(
        session_id=request.session_id
    )
    return {"status": "created", "session_id": request.session_id}


@router.get("/memories", response_model=list[MemoryResponse])
async def list_memories(session_id: str = "default"):
    """List all stored memories for a session."""
    orch = _get_or_create_session(session_id)
    memories = orch.get_all_memories()
    return [
        MemoryResponse(
            type=m.type.value,
            key=m.key,
            value=m.value,
            origin_turn=m.origin_turn,
            last_updated_turn=m.last_updated_turn,
            confidence=m.confidence,
        )
        for m in memories
    ]


@router.get("/memories/{key}", response_model=MemoryResponse)
async def get_memory(key: str, session_id: str = "default"):
    """Get a specific memory by its key."""
    orch = _get_or_create_session(session_id)
    memory = orch.get_memory(key)
    if not memory:
        raise HTTPException(status_code=404, detail=f"Memory '{key}' not found")
    return MemoryResponse(
        type=memory.type.value,
        key=memory.key,
        value=memory.value,
        origin_turn=memory.origin_turn,
        last_updated_turn=memory.last_updated_turn,
        confidence=memory.confidence,
    )


@router.delete("/memories/{key}")
async def delete_memory(key: str, session_id: str = "default"):
    """Delete a specific memory."""
    orch = _get_or_create_session(session_id)
    deleted = orch.delete_memory(key)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Memory '{key}' not found")
    return {"status": "deleted", "key": key}


@router.post("/reset")
async def reset_session(session_id: str = "default"):
    """Reset a session — clears all memories and conversation history."""
    orch = _get_or_create_session(session_id)
    orch.reset_session()
    return {"status": "reset", "session_id": session_id}


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "active_sessions": len(_sessions),
    }


@router.get("/stats", response_model=StatsResponse)
async def session_stats(session_id: str = "default"):
    """Get statistics for a session."""
    orch = _get_or_create_session(session_id)
    return StatsResponse(
        session_id=session_id,
        turn_number=orch.turn_number,
        total_memories=orch.get_memory_count(),
    )
