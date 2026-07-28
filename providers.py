"""AI provider adapters — one pluggable chat-completions backend per vendor.

Groq's Python SDK is a fork of openai-python and mirrors its shape exactly:
same with_raw_response/.parse() call pattern, same x-ratelimit-*-requests
response headers. So vendors don't need parallel implementations — the call
and response-normalization logic lives once in _OpenAICompatibleProvider,
and each concrete provider only supplies its own SDK import and client.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ChatResult:
    """Normalized result of one chat-completion call, independent of vendor."""
    text: str | None
    quota: dict | None   # {"req_limit", "req_remaining", "req_reset_s"} or None
    used_tokens: int


class AIProvider(ABC):
    """One chat-completions backend. Concrete providers only need to supply
    a client; call shape and response normalization are shared."""

    name: str

    @abstractmethod
    def chat(self, model: str, messages: list[dict], *, json_mode: bool = False,
             max_tokens: int = 2000, temperature: float = 0.3) -> ChatResult:
        """Run one completion. Raises on any failure — callers decide
        retry/fallback policy, not the provider."""


_RESET_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?"
    r"(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?"
)


def _parse_reset(value: str | None) -> float | None:
    """Reset headers look like '2m59.56s', '7.66s', '1h3m', '500ms'.
    Return seconds, or None if unparseable."""
    if not value:
        return None
    m = _RESET_RE.fullmatch(value.strip())
    if not m or not any(m.groups()):
        return None
    h, mi, s, ms = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mi * 60 + s + ms / 1000


def _to_int(value: str | None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_quota_headers(headers) -> dict | None:
    """Shared because Groq and OpenAI both expose the same x-ratelimit-*-
    requests convention (Groq's SDK/API mirrors OpenAI's)."""
    limit = _to_int(headers.get("x-ratelimit-limit-requests"))
    remaining = _to_int(headers.get("x-ratelimit-remaining-requests"))
    if limit is None and remaining is None:
        return None
    return {
        "req_limit": limit,
        "req_remaining": remaining,
        "req_reset_s": _parse_reset(headers.get("x-ratelimit-reset-requests")),
    }


class _OpenAICompatibleProvider(AIProvider):
    """Shared call/response plumbing for any SDK shaped like openai-python.

    _max_tokens_param and _send_temperature exist because OpenAI's newer
    "reasoning" models (e.g. its gpt-5 family) diverge from the classic
    chat-completions contract: they reject the legacy max_tokens outright
    (max_completion_tokens instead) and only accept the default temperature
    (no custom value at all). Groq's endpoint still expects the classic
    contract. Overriding these two class attributes per-vendor keeps the call
    shape shared without forcing every vendor onto the same wire format.
    """

    _max_tokens_param = "max_tokens"
    _send_temperature = True

    def __init__(self, client):
        self._client = client

    def chat(self, model, messages, *, json_mode=False, max_tokens=2000,
             temperature=0.3) -> ChatResult:
        kwargs = {
            "model": model,
            self._max_tokens_param: max_tokens,
            "messages": messages,
        }
        if self._send_temperature:
            kwargs["temperature"] = temperature
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        raw = self._client.chat.completions.with_raw_response.create(**kwargs)
        completion = raw.parse()
        usage = getattr(completion, "usage", None)
        return ChatResult(
            text=completion.choices[0].message.content,
            quota=_parse_quota_headers(raw.headers),
            used_tokens=getattr(usage, "total_tokens", None) or 0,
        )


class GroqProvider(_OpenAICompatibleProvider):
    name = "groq"

    def __init__(self, api_key: str, timeout: float):
        from groq import Groq  # lazy import: app still runs if SDK is absent

        super().__init__(Groq(api_key=api_key, timeout=timeout))


class OpenAIProvider(_OpenAICompatibleProvider):
    name = "openai"
    _max_tokens_param = "max_completion_tokens"
    _send_temperature = False  # reasoning-tier models (e.g. gpt-5 family) only accept the default (1)

    def __init__(self, api_key: str, timeout: float):
        from openai import OpenAI  # lazy import: app still runs if SDK is absent

        super().__init__(OpenAI(api_key=api_key, timeout=timeout))


_REGISTRY: dict[str, type[AIProvider]] = {
    GroqProvider.name: GroqProvider,
    OpenAIProvider.name: OpenAIProvider,
}


def build_provider(name: str, api_key: str, timeout: float) -> AIProvider:
    """Factory: construct the named provider. Raises KeyError for an unknown
    name — the caller's existing exception handling turns that into the same
    'AI call failed' fallback as any other provider error."""
    return _REGISTRY[name](api_key, timeout)


def available_providers() -> tuple[str, ...]:
    return tuple(_REGISTRY)
