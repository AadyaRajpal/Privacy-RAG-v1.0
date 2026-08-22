"""Provider adapters for the LLM router (V3 Layer 6).

Two transports today:
    * OllamaProvider     — local model server (privacy default, never gated)
    * OpenRouterProvider — OpenAI-compatible cloud API (admin-gated egress)

Both expose the same surface: ``generate``, ``generate_stream``, ``embed``
(embedding is only implemented by the local provider — the privacy contract
forbids cloud embeddings). Every failure raises :class:`ProviderError` so
the router's fallback logic sees one uniform exception type.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass

import httpx


class ProviderError(RuntimeError):
    """A provider attempt failed (timeout, HTTP error, bad payload...)."""


@dataclass
class GenerationResult:
    """Outcome of one non-streaming generation attempt."""

    text: str
    model_used: str
    provider: str
    tokens_used: int = 0
    latency_ms: int = 0


class OllamaProvider:
    """Local Ollama adapter (/api/generate + /api/embeddings)."""

    kind = "ollama"
    CONNECT_TIMEOUT = 5.0
    DEFAULT_READ_TIMEOUT = 300.0  # cold model loads are slow on CPU boxes

    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = base_url or os.getenv(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        )
        self.last_stream_meta: dict = {}

    def _client(self, timeout_s: float | None) -> httpx.AsyncClient:
        read = timeout_s if timeout_s else self.DEFAULT_READ_TIMEOUT
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(
                connect=self.CONNECT_TIMEOUT,
                read=read,
                write=self.CONNECT_TIMEOUT,
                pool=self.CONNECT_TIMEOUT,
            ),
        )

    async def generate(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        *,
        timeout_s: float | None = None,
        options: dict | None = None,
    ) -> GenerationResult:
        body = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": options or {},
        }
        if system:
            body["system"] = system
        started = time.perf_counter()
        async with self._client(timeout_s) as client:
            try:
                response = await client.post("/api/generate", json=body)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise ProviderError(f"ollama generate failed: {exc}") from exc
        data = response.json()
        return GenerationResult(
            text=data.get("response", ""),
            model_used=model,
            provider=self.kind,
            tokens_used=int(data.get("eval_count") or 0),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    async def generate_stream(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        *,
        timeout_s: float | None = None,
        options: dict | None = None,
        abort_event: asyncio.Event | None = None,
    ):
        """Yield tokens as Ollama produces them. Usage lands in
        ``self.last_stream_meta`` once the stream completes (the ``done``
        frame carries eval_count)."""
        body = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": options or {},
        }
        if system:
            body["system"] = system
        tokens_used = 0
        try:
            async with self._client(timeout_s) as client:
                async with client.stream("POST", "/api/generate", json=body) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if abort_event is not None and abort_event.is_set():
                            return
                        if not line:
                            continue
                        data = json.loads(line)
                        if data.get("done"):
                            tokens_used = int(data.get("eval_count") or 0)
                            return
                        token = data.get("response", "")
                        if token:
                            yield token
        except httpx.HTTPError as exc:
            raise ProviderError(f"ollama stream failed: {exc}") from exc
        finally:
            self.last_stream_meta = {
                "model_used": model,
                "provider": self.kind,
                "tokens_used": tokens_used,
            }

    async def embed(self, model: str, text: str) -> list[float]:
        """One embedding vector via /api/embeddings (always local)."""
        async with self._client(None) as client:
            try:
                response = await client.post(
                    "/api/embeddings", json={"model": model, "prompt": text}
                )
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise ProviderError(f"ollama embed failed: {exc}") from exc
        vector = response.json().get("embedding")
        if not isinstance(vector, list) or not vector:
            raise ProviderError("ollama embed returned no vector")
        return [float(v) for v in vector]


class OpenRouterProvider:
    """OpenRouter adapter (OpenAI-compatible /chat/completions).

    Privacy guard: the router only ever reaches this provider for policy
    entries whose gate admits the caller (see RouterPolicy.chain). Requires
    OPENROUTER_API_KEY in the environment; a missing key fails the attempt
    so the chain falls through rather than crashing.
    """

    kind = "openrouter"
    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.last_stream_meta: dict = {}

    def _client(self, timeout_s: float | None) -> httpx.AsyncClient:
        if not self._api_key:
            raise ProviderError("OPENROUTER_API_KEY not configured")
        return httpx.AsyncClient(
            base_url=self.BASE_URL,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "HTTP-Referer": "https://localhost/privacy-rag",
                "X-Title": "Privacy RAG",
            },
            timeout=httpx.Timeout(connect=5.0, read=timeout_s or 60.0, write=5.0, pool=5.0),
        )

    @staticmethod
    def _messages(prompt: str, system: str | None) -> list[dict]:
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    async def generate(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        *,
        timeout_s: float | None = None,
        options: dict | None = None,
    ) -> GenerationResult:
        body = {
            "model": model,
            "messages": self._messages(prompt, system),
            "stream": False,
        }
        if options and options.get("temperature") is not None:
            body["temperature"] = options["temperature"]
        if options and options.get("num_predict"):
            body["max_tokens"] = options["num_predict"]
        started = time.perf_counter()
        async with self._client(timeout_s) as client:
            try:
                response = await client.post("/chat/completions", json=body)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise ProviderError(f"openrouter generate failed: {exc}") from exc
        data = response.json()
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as exc:
            raise ProviderError("openrouter returned a malformed payload") from exc
        usage = data.get("usage") or {}
        return GenerationResult(
            text=text,
            model_used=model,
            provider=self.kind,
            tokens_used=int(usage.get("total_tokens") or 0),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    async def generate_stream(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        *,
        timeout_s: float | None = None,
        options: dict | None = None,
        abort_event: asyncio.Event | None = None,
    ):
        """Yield deltas from an OpenAI-style SSE stream."""
        body = {
            "model": model,
            "messages": self._messages(prompt, system),
            "stream": True,
        }
        if options and options.get("temperature") is not None:
            body["temperature"] = options["temperature"]
        if options and options.get("num_predict"):
            body["max_tokens"] = options["num_predict"]
        token_count = 0
        try:
            async with self._client(timeout_s) as client:
                async with client.stream("POST", "/chat/completions", json=body) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if abort_event is not None and abort_event.is_set():
                            return
                        if not line or not line.startswith("data:"):
                            continue
                        payload = line[len("data:"):].strip()
                        if payload == "[DONE]":
                            return
                        chunk = json.loads(payload)
                        try:
                            delta = chunk["choices"][0].get("delta", {})
                        except (KeyError, IndexError):
                            continue
                        token = delta.get("content") or ""
                        if token:
                            token_count += 1
                            yield token
        except httpx.HTTPError as exc:
            raise ProviderError(f"openrouter stream failed: {exc}") from exc
        finally:
            self.last_stream_meta = {
                "model_used": model,
                "provider": self.kind,
                "tokens_used": token_count,
            }

    async def embed(self, model: str, text: str) -> list[float]:
        raise ProviderError(
            "cloud embeddings are forbidden by the privacy contract"
        )
