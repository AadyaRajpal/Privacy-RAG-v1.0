"""Unit tests for the LLM router (V3 L6) — policy parsing, gating, fallback.

Covers:
    * policy manifest parsing + validation errors
    * hot-reload on mtime change
    * admin_only gate filtering (privacy guard)
    * fallback chain walk on provider failure
    * streaming fallback only before the first token
    * embeddings always local (cloud forbidden)
"""

from __future__ import annotations

import asyncio
import os
import time

import pytest

from app.llm_router.policy import PolicyLoader, PolicyLoadError, RouterPolicy
from app.llm_router.providers import GenerationResult, ProviderError
from app.llm_router.router import LLMRouter, RouterExhaustedError

POLICY_YAML = """
models:
  - id: llama-primary
    provider: ollama
    model: llama3.2:3b
    priority: 1
  - id: mistral-fallback
    provider: ollama
    model: mistral:7b
    priority: 2
    timeout_s: 5
  - id: cloud-fallback
    provider: openrouter
    model: google/gemini-2.5-flash
    priority: 3
    timeout_s: 15
    gate: admin_only
embedding:
  provider: ollama
  model: nomic-embed-text
"""


# ── Policy parsing ───────────────────────────────────────────────────────────

def write_policy(tmp_path, content: str = POLICY_YAML):
    path = tmp_path / "policy.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_policy_parses_full_manifest(tmp_path):
    policy = PolicyLoader(write_policy(tmp_path)).get()
    assert len(policy.models) == 3
    assert [m.id for m in policy.chain()] == ["llama-primary", "mistral-fallback"]
    assert policy.embedding.model == "nomic-embed-text"


def test_chain_admin_gate_includes_cloud(tmp_path):
    policy = PolicyLoader(write_policy(tmp_path)).get()
    admin_chain = policy.chain(is_admin=True)
    assert [m.id for m in admin_chain] == [
        "llama-primary", "mistral-fallback", "cloud-fallback",
    ]
    assert admin_chain[-1].is_cloud


def test_policy_rejects_missing_models(tmp_path):
    with pytest.raises(PolicyLoadError):
        PolicyLoader(write_policy(tmp_path, "models: []")).get()


def test_policy_rejects_unknown_provider(tmp_path):
    bad = "models:\n  - id: x\n    provider: azure\n    model: m\n"
    with pytest.raises(PolicyLoadError):
        PolicyLoader(write_policy(tmp_path, bad)).get()


def test_policy_rejects_cloud_embedding(tmp_path):
    bad = POLICY_YAML.replace("embedding:\n  provider: ollama", "embedding:\n  provider: openrouter")
    with pytest.raises(PolicyLoadError):
        PolicyLoader(write_policy(tmp_path, bad)).get()


def test_policy_missing_file_raises(tmp_path):
    with pytest.raises(PolicyLoadError):
        PolicyLoader(tmp_path / "nope.yaml").get()


def test_policy_hot_reload_on_mtime_change(tmp_path):
    path = write_policy(tmp_path)
    loader = PolicyLoader(path)
    assert len(loader.get().models) == 3
    # Rewrite with one model; bump mtime explicitly (filesystem granularity).
    path.write_text(
        "models:\n  - id: only\n    provider: ollama\n    model: m\n",
        encoding="utf-8",
    )
    os.utime(path, (time.time() + 5, time.time() + 5))
    assert [m.id for m in loader.get().models] == ["only"]


# ── Router fallback behaviour ────────────────────────────────────────────────

class FakeProvider:
    """Scripted provider: fails until its attempt budget is exhausted."""

    def __init__(self, fail_times: int = 0, tokens=None) -> None:
        self.fail_times = fail_times
        self.tokens = tokens if tokens is not None else ["ok "]
        self.calls = 0
        self.last_stream_meta: dict = {}

    async def generate(self, model, prompt, system=None, *, timeout_s=None, options=None):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ProviderError("boom")
        return GenerationResult(
            text="answer", model_used=model, provider="fake",
            tokens_used=7, latency_ms=12,
        )

    async def generate_stream(self, model, prompt, system=None, *, timeout_s=None,
                              options=None, abort_event=None):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ProviderError("boom")
        for token in self.tokens:
            yield token
        self.last_stream_meta = {
            "model_used": model, "provider": "fake", "tokens_used": len(self.tokens),
        }

    async def embed(self, model, text):
        return [0.1] * 8


def make_router(tmp_path, providers) -> LLMRouter:
    return LLMRouter(PolicyLoader(write_policy(tmp_path)), providers=providers)


def test_generate_falls_back_to_second_model(tmp_path):
    primary = FakeProvider(fail_times=99)  # always fails
    fallback = FakeProvider()
    router = make_router(
        tmp_path,
        {"ollama": primary, "openrouter": fallback, "_fallback": fallback},
    )
    # Point the mistral entry at the failing provider by replacing providers:
    router.providers = {"ollama": _PerModel(primary, fallback)}
    result = asyncio.run(router.generate("prompt"))
    assert result.model_used == "mistral:7b"
    assert router.last_meta["model_id"] == "mistral-fallback"


class _PerModel:
    """Routes by model name so one provider key can emulate two models."""

    def __init__(self, primary, fallback) -> None:
        self.primary = primary
        self.fallback = fallback
        self.last_stream_meta: dict = {}

    def _pick(self, model):
        return self.primary if model == "llama3.2:3b" else self.fallback

    async def generate(self, model, *args, **kwargs):
        result = await self._pick(model).generate(model, *args, **kwargs)
        self.last_stream_meta = self._pick(model).last_stream_meta
        return result

    async def generate_stream(self, model, *args, **kwargs):
        async for token in self._pick(model).generate_stream(model, *args, **kwargs):
            yield token
        self.last_stream_meta = self._pick(model).last_stream_meta

    async def embed(self, model, text):
        return await self.primary.embed(model, text)


def test_generate_exhausted_raises(tmp_path):
    failing = FakeProvider(fail_times=99)
    router = make_router(tmp_path, {"ollama": failing, "openrouter": FakeProvider(fail_times=99)})
    # Non-admin chain: only the two ollama entries — both hit the same
    # failing adapter and the router must surface exhaustion.
    router.providers = {"ollama": failing}
    with pytest.raises(RouterExhaustedError):
        asyncio.run(router.generate("prompt"))


def test_stream_fallback_before_first_token(tmp_path):
    primary = FakeProvider(fail_times=99)
    fallback = FakeProvider(tokens=["hello "])
    router = make_router(tmp_path, {})
    router.providers = {"ollama": _PerModel(primary, fallback)}

    async def collect():
        return [t async for t in router.generate_stream("prompt")]

    tokens = asyncio.run(collect())
    assert tokens == ["hello "]
    assert router.last_meta["model_id"] == "mistral-fallback"


def test_cloud_model_never_reached_for_non_admin(tmp_path):
    cloud = FakeProvider()
    router = make_router(tmp_path, {"ollama": FakeProvider(fail_times=99), "openrouter": cloud})
    # Chain for non-admin excludes the gated cloud entry -> exhaustion.
    with pytest.raises(RouterExhaustedError):
        asyncio.run(router.generate("prompt"))
    assert cloud.calls == 0


def test_embed_uses_local_policy_model(tmp_path):
    local = FakeProvider()
    router = make_router(tmp_path, {"ollama": local})
    vector = asyncio.run(router.embed("text"))
    assert vector == [0.1] * 8
    assert router.last_meta["model_used"] == "nomic-embed-text"
