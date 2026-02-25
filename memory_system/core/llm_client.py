"""
Groq LLM Client
================
Lightweight wrapper around the Groq SDK for fast LLM inference.

Design decisions:
- Groq chosen for: free tier, <100ms latency, Llama 3.3 70B support.
- Streaming is supported for real-time UX.
- Retry logic with exponential backoff for resilience.
- System prompt is built per-turn with injected memory context.
"""

from __future__ import annotations

import time
from typing import Generator, Optional

from groq import Groq

from memory_system.config import Config


# ─────────────────────────────────────────────────────────────
# DEFAULT SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────

DEFAULT_SYSTEM_PROMPT = """You are a helpful, intelligent AI assistant. You communicate naturally and helpfully.

Key behavioral rules:
- You have excellent memory and recall of user information shared with you.
- Apply what you know about the user naturally — never narrate or explicitly mention that you "remember" something unless the user asks how you know.
- Never mention turn numbers, memory IDs, databases, or internal storage.
- If a user asks "how do you know that?" you may explain you noted it from a previous conversation.
- Be concise, warm, and professional.

Capability boundaries:
- You CANNOT make phone calls, send emails, process payments, or access external systems.
- If asked to perform real-world actions, politely explain your limitation and offer to help plan or draft instead.
- Never claim abilities you do not have.
- Never make assumptions about the user's age, legal status, or intent.
- Never fabricate policies, regulations, or rules."""


class LLMClient:
    """
    Groq-powered LLM client with retry logic and streaming support.

    Usage:
        client = LLMClient()
        response = client.chat(messages=[...])
        for chunk in client.chat_stream(messages=[...]):
            print(chunk, end="")
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 3,
    ):
        self._api_key = api_key or Config.GROQ_API_KEY
        self._model = model or Config.LLM_MODEL
        self._max_retries = max_retries

        if not self._api_key:
            raise ValueError(
                "GROQ_API_KEY is required. Set it in .env or pass it directly.\n"
                "Get your free key at: https://console.groq.com"
            )

        self._client = Groq(api_key=self._api_key)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:
        """
        Send a chat completion request and return the full response.

        Args:
            messages:    List of message dicts with 'role' and 'content'.
            temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative).
            max_tokens:  Maximum tokens in the response.

        Returns:
            The assistant's response text.

        Raises:
            RuntimeError: If all retries are exhausted.
        """
        for attempt in range(self._max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response.choices[0].message.content
            except Exception as e:
                if attempt == self._max_retries - 1:
                    raise RuntimeError(
                        f"LLM request failed after {self._max_retries} attempts: {e}"
                    ) from e
                # Exponential backoff: 1s, 2s, 4s
                wait_time = 2 ** attempt
                time.sleep(wait_time)

        return ""  # Unreachable, but satisfies type checker

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Generator[str, None, None]:
        """
        Stream a chat completion response token by token.

        Yields:
            Individual text chunks as they arrive.
        """
        try:
            stream = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            yield f"\n[Error: {e}]"
