"""YAML policy loader for the LLM router (V3 Layer 6).

The policy manifest (``llm_router_policy.yaml`` at the repo root) declares
the model fallback chain. This module parses it into immutable dataclasses
and hot-reloads whenever the file's mtime changes — no daemon, no restart,
just a stat() per ``get()`` call.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import yaml


class PolicyLoadError(RuntimeError):
    """The manifest is missing, unreadable, or structurally invalid."""


@dataclass(frozen=True)
class ModelEntry:
    """One routable model in the fallback chain."""

    id: str
    provider: str  # 'ollama' (local) | 'openrouter' (cloud, gated)
    model: str
    priority: int
    timeout_s: float | None = None
    gate: str | None = None  # None = always allowed; 'admin_only' = gated

    @property
    def is_cloud(self) -> bool:
        """Cloud providers mean data leaves the machine — privacy-critical."""
        return self.provider != "ollama"


@dataclass(frozen=True)
class EmbeddingConfig:
    """Embedding model config — always local per the privacy contract."""

    provider: str = "ollama"
    model: str = "nomic-embed-text"


@dataclass(frozen=True)
class RouterPolicy:
    """Parsed, immutable snapshot of the policy manifest."""

    models: tuple[ModelEntry, ...]
    embedding: EmbeddingConfig

    def chain(self, is_admin: bool = False) -> list[ModelEntry]:
        """Fallback chain in priority order, filtered by the caller's gates.

        ``admin_only`` entries are skipped for non-admin callers — the
        privacy guard that keeps cloud egress opt-in per caller.
        """
        allowed = [
            m
            for m in self.models
            if m.gate is None or (m.gate == "admin_only" and is_admin)
        ]
        return sorted(allowed, key=lambda m: m.priority)


_KNOWN_PROVIDERS = frozenset({"ollama", "openrouter"})
_KNOWN_GATES = frozenset({"admin_only"})


class PolicyLoader:
    """Loads and caches the YAML manifest; reloads on mtime change.

    Thread-safe: the reload check and swap happen under a lock, so worker
    threads never observe a half-parsed policy.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._mtime: float = -1.0
        self._policy: RouterPolicy | None = None
        self._lock = threading.Lock()

    def get(self) -> RouterPolicy:
        """Current policy; re-parses only when the file changed on disk."""
        try:
            mtime = self.path.stat().st_mtime
        except OSError as exc:
            raise PolicyLoadError(
                f"LLM router policy manifest not found at {self.path}"
            ) from exc
        with self._lock:
            if self._policy is None or mtime != self._mtime:
                raw = self.path.read_text(encoding="utf-8")
                self._policy = self._parse(raw)
                self._mtime = mtime
            return self._policy

    @staticmethod
    def _parse(raw: str) -> RouterPolicy:
        """Validate and convert the YAML document into a RouterPolicy."""
        try:
            data = yaml.safe_load(raw) or {}
        except yaml.YAMLError as exc:
            raise PolicyLoadError(f"Policy manifest is not valid YAML: {exc}") from exc
        if not isinstance(data, dict):
            raise PolicyLoadError("Policy manifest must be a YAML mapping")

        raw_models = data.get("models") or []
        if not isinstance(raw_models, list) or not raw_models:
            raise PolicyLoadError("Policy manifest must declare a non-empty 'models' list")

        models: list[ModelEntry] = []
        for index, raw_entry in enumerate(raw_models):
            if not isinstance(raw_entry, dict):
                raise PolicyLoadError(f"models[{index}] must be a mapping")
            missing = {"id", "provider", "model"} - set(raw_entry)
            if missing:
                raise PolicyLoadError(
                    f"models[{index}] missing required fields: {sorted(missing)}"
                )
            provider = str(raw_entry["provider"]).lower()
            if provider not in _KNOWN_PROVIDERS:
                raise PolicyLoadError(
                    f"models[{index}] declares unknown provider {provider!r}"
                )
            gate = raw_entry.get("gate")
            if gate is not None and gate not in _KNOWN_GATES:
                raise PolicyLoadError(
                    f"models[{index}] declares unknown gate {gate!r}"
                )
            timeout_s = raw_entry.get("timeout_s")
            models.append(
                ModelEntry(
                    id=str(raw_entry["id"]),
                    provider=provider,
                    model=str(raw_entry["model"]),
                    priority=int(raw_entry.get("priority", index + 1)),
                    timeout_s=float(timeout_s) if timeout_s is not None else None,
                    gate=gate,
                )
            )

        seen_ids = {m.id for m in models}
        if len(seen_ids) != len(models):
            raise PolicyLoadError("Policy manifest contains duplicate model ids")

        raw_embed = data.get("embedding") or {}
        embed_provider = str(raw_embed.get("provider", "ollama")).lower()
        if embed_provider != "ollama":
            raise PolicyLoadError(
                "Embeddings must stay local (privacy contract): "
                f"embedding.provider must be 'ollama', got {embed_provider!r}"
            )
        embedding = EmbeddingConfig(
            provider=embed_provider,
            model=str(raw_embed.get("model", "nomic-embed-text")),
        )
        return RouterPolicy(models=tuple(models), embedding=embedding)
