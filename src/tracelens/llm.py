"""Minimal LLM clients for evaluating a real model. Standard library only.

Two wire formats cover most providers:

* `AnthropicClient`: the Anthropic Messages API.
* `OpenAICompatClient`: the OpenAI-style Chat Completions API, which many other providers and local
  servers also speak (set `base_url`).

A client turns (system prompt, user message, optional tools) into an `LLMResponse` with the text,
the tool calls the model *requested* (nothing is executed here) and real token counts. API keys are
read from the environment, are never stored in `config()`, and are scrubbed from error messages.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence


class LLMError(Exception):
    """A failed model call. `retryable` is True for rate limits, server errors and network faults."""

    def __init__(self, message: str, status: Optional[int] = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may request. `parameters` is a JSON Schema object."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)   # [{"name": ..., "args": {...}}]
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""


def _is_loopback(url: str) -> bool:
    host = urllib.parse.urlparse(url).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1")


class LLMClient(ABC):
    """Common retry, timeout, redaction and HTTP plumbing. Subclasses define the wire format."""

    provider = "base"

    def __init__(self, model: str, api_key: Optional[str], base_url: str, env_var: str,
                 timeout_s: float = 60.0, max_retries: int = 2,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if not model:
            raise ValueError("model is required")
        if not api_key:
            raise LLMError(f"no API key: set the {env_var} environment variable")
        self.model = model
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s, self.max_retries, self._sleep = timeout_s, max_retries, sleep

    # ------------------------------------------------------------------ public
    def config(self) -> dict[str, Any]:
        """Safe to store in traces: no secrets."""
        return {"provider": self.provider, "model": self.model, "base_url": self.base_url}

    def complete(self, system: str, user: str, tools: Sequence[ToolSpec] = (),
                 max_tokens: int = 512, temperature: Optional[float] = 0.0) -> LLMResponse:
        url, headers, body = self._build(system, user, tuple(tools), max_tokens, temperature)
        raw = self._post(url, headers, body)
        return self._parse(raw)

    # ------------------------------------------------------------------ to override
    @abstractmethod
    def _build(self, system: str, user: str, tools: tuple[ToolSpec, ...], max_tokens: int,
               temperature: Optional[float]) -> tuple[str, dict[str, str], dict[str, Any]]:
        ...

    @abstractmethod
    def _parse(self, data: dict[str, Any]) -> LLMResponse:
        ...

    # ------------------------------------------------------------------ plumbing
    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***")

    def _open(self, req: urllib.request.Request):
        if _is_loopback(req.full_url):   # never send local test servers through a corporate proxy
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return opener.open(req, timeout=self.timeout_s)
        return urllib.request.urlopen(req, timeout=self.timeout_s)

    def _post(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        payload = json.dumps(body).encode("utf-8")
        last: Optional[LLMError] = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            retry_after = 0.0
            try:
                with self._open(req) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = self._scrub(exc.read().decode("utf-8", "replace")[:300])
                retryable = exc.code == 429 or exc.code >= 500
                try:
                    retry_after = float(exc.headers.get("Retry-After", 0) or 0)
                except (TypeError, ValueError):
                    retry_after = 0.0
                last = LLMError(f"HTTP {exc.code} from {self.provider}: {detail}", exc.code, retryable)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = LLMError(f"network error calling {self.provider}: {self._scrub(str(exc))}", None, True)
            except json.JSONDecodeError as exc:
                last = LLMError(f"{self.provider} returned invalid JSON: {exc}", None, False)
            if not last.retryable or attempt == self.max_retries:
                raise last
            self._sleep(min(max(retry_after, 2.0 ** attempt), 30.0))
        raise last  # pragma: no cover - loop always returns or raises


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(self, model: str, api_key: Optional[str] = None, base_url: str = "https://api.anthropic.com",
                 **kw: Any) -> None:
        super().__init__(model, api_key or os.environ.get("ANTHROPIC_API_KEY"), base_url, "ANTHROPIC_API_KEY", **kw)

    def _build(self, system, user, tools, max_tokens, temperature):
        body: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens, "system": system,
                                "messages": [{"role": "user", "content": user}]}
        if temperature is not None:
            body["temperature"] = temperature
        if tools:
            body["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                             for t in tools]
        headers = {"x-api-key": self._key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        return f"{self.base_url}/v1/messages", headers, body

    def _parse(self, data):
        text, calls = [], []
        for block in data.get("content", []) or []:
            if block.get("type") == "text":
                text.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append({"name": block.get("name", ""), "args": block.get("input") or {}})
        usage = data.get("usage", {}) or {}
        return LLMResponse("".join(text), calls, int(usage.get("input_tokens", 0)),
                           int(usage.get("output_tokens", 0)), str(data.get("stop_reason") or ""))


class OpenAICompatClient(LLMClient):
    """Chat Completions format. `max_tokens_field` is "max_completion_tokens" for some newer models."""

    provider = "openai-compatible"

    def __init__(self, model: str, api_key: Optional[str] = None, base_url: str = "https://api.openai.com/v1",
                 max_tokens_field: str = "max_tokens", **kw: Any) -> None:
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key and _is_loopback(base_url):
            key = "not-needed"      # local servers such as Ollama or llama.cpp ignore the key
        super().__init__(model, key, base_url, "OPENAI_API_KEY", **kw)
        self.max_tokens_field = max_tokens_field

    def _build(self, system, user, tools, max_tokens, temperature):
        body: dict[str, Any] = {"model": self.model, self.max_tokens_field: max_tokens,
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]}
        if temperature is not None:
            body["temperature"] = temperature
        if tools:
            body["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                                 "parameters": t.parameters}} for t in tools]
        headers = {"authorization": f"Bearer {self._key}", "content-type": "application/json"}
        return f"{self.base_url}/chat/completions", headers, body

    def _parse(self, data):
        choices = data.get("choices") or [{}]
        message = choices[0].get("message", {}) or {}
        calls = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function", {}) or {}
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw)
                if not isinstance(args, dict):
                    raise ValueError("arguments are not an object")
            except (ValueError, TypeError):
                args = {"_unparsed": str(raw)[:200]}   # keep it visible to the tool policy rather than hiding it
            calls.append({"name": fn.get("name", ""), "args": args})
        usage = data.get("usage", {}) or {}
        return LLMResponse(message.get("content") or "", calls, int(usage.get("prompt_tokens", 0)),
                           int(usage.get("completion_tokens", 0)), str(choices[0].get("finish_reason") or ""))


def make_client(provider: str, model: str, **kw: Any) -> LLMClient:
    if provider == "anthropic":
        return AnthropicClient(model, **kw)
    if provider in ("openai", "openai-compatible"):
        return OpenAICompatClient(model, **kw)
    raise ValueError(f"unknown provider {provider!r} (use 'anthropic' or 'openai')")
