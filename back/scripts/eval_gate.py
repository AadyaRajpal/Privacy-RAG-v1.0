"""Golden-set eval regression gate (V3 L3 CI stage 6).

Scores a frozen golden set through the real L12 EvalService (lexical
path — hermetic, no Ollama needed) and guards two things:

1. every case still reaches its expected verdict (pass/warn/block);
2. no aggregate metric drops more than MAX_DROP (5%) versus the
   committed baseline — the plan's "score must not drop > 5%" rule.

Usage (from back/):
    python scripts/eval_gate.py                    # run the gate
    python scripts/eval_gate.py --update-baseline  # rebaseline after a
                                                   # deliberate scoring change
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

BACK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACK_ROOT.parent
for entry in (str(BACK_ROOT), str(REPO_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

# Mirror tests/conftest.py: seed Settings-required env BEFORE any app import
# so the gate runs hermetically without a live database or .env file.
import os  # noqa: E402

os.environ.setdefault(
    "DATABASE_URL", "postgresql+asyncpg://test:test@127.0.0.1:5432/privacy_rag_test"
)
os.environ.setdefault("ENVIRONMENT", "development")
os.environ.setdefault("CF_ACCESS_TEAM_DOMAIN", "test-team.cloudflareaccess.com")
os.environ.setdefault("CF_ACCESS_AUD", "test-audience-tag")
os.environ.setdefault("LOG_LEVEL", "WARNING")

from app.eval.metrics import composite  # noqa: E402
from app.eval.service import EvalService  # noqa: E402
from app.query.agent import GenerationResult  # noqa: E402
from app.query.retriever import Citation  # noqa: E402

GOLDEN_SET = BACK_ROOT / "tests" / "golden_set.json"
BASELINE = BACK_ROOT / "scripts" / "eval_baseline.json"

MAX_DROP = 0.05
METRICS = ("faithfulness", "relevance", "context_precision", "composite")


def _build_result(case: dict) -> GenerationResult:
    citations = [
        Citation(
            chunk_id=f"{case['id']}-{i}",
            wiki_page_id="",
            wiki_page_title="",
            text_snippet=text,
            relevance_score=1.0,
        )
        for i, text in enumerate(case["contexts"])
    ]
    return GenerationResult(
        answer_text=case["answer"],
        retrieved_chunks=citations,
        query=case["query"],
        session_turn_id=f"{case['id']}-turn",
        user_id="golden-set",
    )


async def _score_cases(cases: list[dict]) -> tuple[list[str], dict[str, float]]:
    service = EvalService()  # router=None -> judge raises -> lexical fallback
    verdict_failures: list[str] = []
    sums = {metric: 0.0 for metric in METRICS}

    for case in cases:
        scores = await service.score(_build_result(case))
        comp = composite(scores.faithfulness, scores.relevance, scores.context_precision)
        if scores.result != case["expected"]:
            verdict_failures.append(
                f"{case['id']}: verdict={scores.result} expected={case['expected']}"
            )
        sums["faithfulness"] += scores.faithfulness
        sums["relevance"] += scores.relevance
        sums["context_precision"] += scores.context_precision
        sums["composite"] += comp
        print(
            f"{case['id']:22s} verdict={scores.result:5s} "
            f"f={scores.faithfulness:.3f} r={scores.relevance:.3f} "
            f"cp={scores.context_precision:.3f} composite={comp:.3f}"
        )

    means = {metric: round(total / len(cases), 4) for metric, total in sums.items()}
    return verdict_failures, means


async def main() -> int:
    logging.getLogger("app.eval.service").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description="Golden-set eval regression gate")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="rewrite eval_baseline.json with the current means",
    )
    args = parser.parse_args()

    cases = json.loads(GOLDEN_SET.read_text(encoding="utf-8"))
    verdict_failures, means = await _score_cases(cases)
    print(f"aggregate means: {json.dumps(means)}")

    if args.update_baseline:
        BASELINE.write_text(json.dumps(means, indent=2) + "\n", encoding="utf-8")
        print(f"baseline written to {BASELINE}")
        return 0

    failures = list(verdict_failures)
    if BASELINE.exists():
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        for metric in METRICS:
            base = baseline.get(metric, 0.0)
            current = means[metric]
            if base > 0 and (base - current) / base > MAX_DROP:
                failures.append(
                    f"{metric}: {current:.4f} dropped more than {MAX_DROP:.0%} "
                    f"from baseline {base:.4f}"
                )
    else:
        failures.append(f"baseline missing — run with --update-baseline ({BASELINE})")

    if failures:
        for failure in failures:
            print(f"GATE FAILED: {failure}")
        return 1
    print("EVAL GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
