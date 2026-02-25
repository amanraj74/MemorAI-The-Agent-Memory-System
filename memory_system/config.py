"""
Configuration Module
====================
Loads environment variables and provides typed config access.
All settings have sensible defaults so the system works out of the box.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
_PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


class Config:
    """Centralized configuration — single source of truth."""

    # --- Groq API ---
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

    # --- Storage ---
    DATA_DIR: Path = _PROJECT_ROOT / os.getenv("DATA_DIR", "data")

    # --- Server ---
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))

    # --- Memory limits ---
    MAX_RETRIEVAL_RESULTS: int = 3          # Top-k memories per turn
    CONVERSATION_WINDOW: int = 10           # Sliding window of recent turns
    MIN_CONFIDENCE: float = 0.5             # Minimum extraction confidence

    @classmethod
    def ensure_data_dir(cls) -> Path:
        """Create data directory if it doesn't exist."""
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        return cls.DATA_DIR
