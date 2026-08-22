"""LLM Router package (V3 Layer 6) — policy-based model selection.

Exports the router classes plus :func:`get_llm_router`, the process-wide
lazy singleton used by the API layer. When no policy manifest exists the
singleton stays ``None`` and callers fall back to their legacy direct
Ollama behaviour — the router is strictly additive.
"""

from __future__ import annotations

import os
from pathlib import Path

from .policy import (
    EmbeddingConfig,
    ModelEntry,
    PolicyLoader,
    PolicyLoadError,
    RouterPolicy,
)
from .providers import (
    GenerationResult,
    OllamaProvider,
    OpenRouterProvider,
    ProviderError,
)
from .router import LLMRouter, RouterExhaustedError

__all__ = [
    "EmbeddingConfig",
    "GenerationResult",
    "LLMRouter",
    "ModelEntry",
    "OllamaProvider",
    "OpenRouterProvider",
    "PolicyLoader",
    "PolicyLoadError",
    "ProviderError",
    "RouterExhaustedError",
    "RouterPolicy",
    "get_llm_router",
]

#: Repo root (back/app/llm_router -> back -> repo root).
_REPO_ROOT = Path(__file__).resolve().parents[3]

_router: LLMRouter | None = None
_initialised = False


def _default_policy_path() -> Path:
    """LLM_ROUTER_POLICY_PATH env override, else the repo-root manifest."""
    override = os.getenv("LLM_ROUTER_POLICY_PATH", "")
    return Path(override) if override else _REPO_ROOT / "llm_router_policy.yaml"


def get_llm_router() -> LLMRouter | None:
    """Process-wide router, built on first call.

    Returns ``None`` when the policy manifest is absent — callers then use
    their legacy direct Ollama path. A malformed manifest is loud: the
    PolicyLoadError propagates so misconfiguration never silently degrades
    the fallback chain.
    """
    global _router, _initialised
    if _initialised:
        return _router
    path = _default_policy_path()
    if path.exists():
        _router = LLMRouter(PolicyLoader(path))
    _initialised = True
    return _router
