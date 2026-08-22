"""LLMRouter — policy-driven model selection with fallback (V3 Layer 6).

Walks the YAML-declared priority chain for every generation call: try the
primary model, fall back to the next on timeout/error, and only touch a
cloud provider when the caller's gate admits it. Embeddings never leave the
machine — they always go to the local Ollama provider declared in the
policy, with no fallback chain.

Usage metadata for each completed generation (model used, tokens, latency)
is exposed on :attr:`LLMRouter.last_meta` so activity tracking (L13) can
record what actually served the request without re-plumbing every caller.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator

from .policy import PolicyLoader, RouterPolicy
from .providers import GenerationResult, OllamaProvider, OpenRouterProvider, ProviderError

logger = logging.getLogger(__name__)


class RouterExhaustedError(RuntimeError):
    """Every model in the chain failed (or the chain was empty)."""


class LLMRouter:
    """Routes generation through the policy fallback chain."""

    def __init__(
        self,
        policy_loader: PolicyLoader,
        providers: dict | None = None,
    ) -> None:
        self.policy_loader = policy_loader
        self.providers = providers or {
            "ollama": OllamaProvider(),
            "openrouter": OpenRouterProvider(),
        }
        #: Metadata of the most recent completed generation/embedding —
        #: consumed by the activity-tracking middleware (L13).
        self.last_meta: dict = {}

    @property
    def policy(self) -> RouterPolicy:
        """Current policy snapshot (hot-reload aware)."""
        return self.policy_loader.get()

    def _provider(self, kind: str):
        provider = self.providers.get(kind)
        if provider is None:
            raise ProviderError(f"no provider adapter registered for {kind!r}")
        return provider

    # ── Non-streaming generation ─────────────────────────────────────────────

    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        *,
        is_admin: bool = False,
        options: dict | None = None,
    ) -> GenerationResult:
        """Try each chain entry in priority order; first success wins."""
        chain = self.policy.chain(is_admin=is_admin)
        errors: list[str] = []
        for entry in chain:
            provider = self._provider(entry.provider)
            try:
                attempt = provider.generate(
                    entry.model, prompt, system,
                    timeout_s=entry.timeout_s, options=options,
                )
                result = await self._with_budget(entry.timeout_s, attempt)
            except Exception as exc:  # noqa: BLE001 — fallback on any failure
                errors.append(f"{entry.id}: {exc}")
                logger.warning(
                    "llm_router_fallback model=%s error=%s",
                    entry.id, str(exc)[:200],
                )
                continue
            self.last_meta = {
                "model_used": result.model_used,
                "provider": result.provider,
                "model_id": entry.id,
                "tokens_used": result.tokens_used,
                "latency_ms": result.latency_ms,
            }
            return result
        raise RouterExhaustedError(
            "all models in the router chain failed: " + "; ".join(errors)
        )

    # ── Streaming generation ─────────────────────────────────────────────────

    async def generate_stream(
        self,
        prompt: str,
        system: str | None = None,
        *,
        is_admin: bool = False,
        options: dict | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> AsyncIterator[str]:
        """Stream tokens with fallback between attempts.

        Fallback only happens while NO token has been produced yet — once
        the client sees output, a mid-stream failure propagates instead of
        silently restarting under another model.
        """
        chain = self.policy.chain(is_admin=is_admin)
        errors: list[str] = []
        for entry in chain:
            provider = self._provider(entry.provider)
            produced = False
            try:
                async for token in provider.generate_stream(
                    entry.model, prompt, system,
                    timeout_s=entry.timeout_s, options=options,
                    abort_event=abort_event,
                ):
                    produced = True
                    yield token
            except Exception as exc:  # noqa: BLE001 — fallback on any failure
                if produced:
                    raise
                errors.append(f"{entry.id}: {exc}")
                logger.warning(
                    "llm_router_stream_fallback model=%s error=%s",
                    entry.id, str(exc)[:200],
                )
                continue
            else:
                meta = dict(getattr(provider, "last_stream_meta", {}) or {})
                meta["model_id"] = entry.id
                self.last_meta = meta
                return
        raise RouterExhaustedError(
            "all models in the router chain failed: " + "; ".join(errors)
        )

    # ── Embeddings (always local — privacy contract) ─────────────────────────

    async def embed(self, text: str) -> list[float]:
        """Embed via the policy's local provider. No fallback chain, no
        cloud: a failed embedding is a hard failure by design."""
        config = self.policy.embedding
        if config.provider != "ollama":
            raise ProviderError(
                "embedding provider must be ollama (privacy contract)"
            )
        provider = self._provider(config.provider)
        started = time.perf_counter()
        vector = await provider.embed(config.model, text)
        self.last_meta = {
            "model_used": config.model,
            "provider": config.provider,
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }
        return vector

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Sequential embeddings — Ollama serialises them anyway."""
        return [await self.embed(text) for text in texts]

    # ── Internals ────────────────────────────────────────────────────────────

    @staticmethod
    async def _with_budget(timeout_s: float | None, coro) -> GenerationResult:
        """Enforce the per-attempt timeout from the policy manifest."""
        if timeout_s is None:
            return await coro
        try:
            return await asyncio.wait_for(coro, timeout=timeout_s)
        except TimeoutError as exc:
            raise ProviderError(f"attempt exceeded {timeout_s}s budget") from exc
