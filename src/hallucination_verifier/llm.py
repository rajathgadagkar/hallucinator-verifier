"""Minimal client for OpenAI-compatible chat completion APIs.

Works with OpenAI, Azure OpenAI (via base URL), Ollama, vLLM, LM Studio,
Together, Groq, OpenRouter and any other server exposing ``/chat/completions``.
Uses only the standard library.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Callable
from typing import Any

Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def _urllib_transport(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - user-configured endpoint
        data: dict[str, Any] = json.loads(resp.read().decode())
    return data


class ChatClient:
    """Tiny chat-completions client with JSON-mode helpers."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
        temperature: float = 0.0,
        transport: Transport | None = None,
    ) -> None:
        self.model = model or os.environ.get("HALLUCINATION_VERIFIER_LLM_MODEL", "gpt-4o-mini")
        self.base_url = (
            base_url or os.environ.get("HALLUCINATION_VERIFIER_LLM_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = (
            api_key or os.environ.get("HALLUCINATION_VERIFIER_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        )
        self.timeout = timeout
        self.temperature = temperature
        self.transport = transport or _urllib_transport

    def complete(self, messages: list[dict[str, str]], **extra: Any) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        payload.update(extra)
        data = self.transport(f"{self.base_url}/chat/completions", headers, payload, self.timeout)
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LLM response: {data!r}") from exc

    def complete_json(self, system: str, user: str) -> Any:
        text = self.complete([{"role": "system", "content": system}, {"role": "user", "content": user}])
        return parse_json(text)


def parse_json(text: str) -> Any:
    """Parse JSON from an LLM reply, tolerating code fences and surrounding prose."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = text.find(open_c), text.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not parse JSON from LLM output: {text[:200]!r}")
