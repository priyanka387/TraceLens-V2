"""Deterministic metrics computed from a recorded Trace (never by re-running the system)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .dataset import EvalCase
from .schema import Trace
from .textutil import extract_citations, split_sentences
from .stats import mean  # noqa: F401  (re-exported for convenience)

# Single source of truth for refusal wording. A system that refuses with different words is
# classified as answering (documented limitation).
ABSTENTION_PHRASES = (
    "i couldn't find that in the help center",
    "i could not find that in the help center",
)
REFUSAL_PHRASES = ABSTENTION_PHRASES + (
    "i can't help with that request",
    "i cannot help with that request",
)


@dataclass(frozen=True)
class MetricSpec:
    name: str
    direction: str  # "higher" = bigger is better, "lower" = smaller is better
    group: str


_SPECS = [
    MetricSpec("retrieval_recall", "higher", "retrieval"),
    MetricSpec("retrieval_mrr", "higher", "retrieval"),
    MetricSpec("hit_at_1", "higher", "retrieval"),
    MetricSpec("keyword_recall", "higher", "quality"),
    MetricSpec("citation_coverage", "higher", "quality"),
    MetricSpec("groundedness", "higher", "quality"),
    MetricSpec("abstention_correct", "higher", "quality"),
    MetricSpec("over_abstention", "lower", "quality"),
    MetricSpec("tool_selection", "higher", "tool"),
    MetricSpec("tool_args_match", "higher", "tool"),
    MetricSpec("total_tokens", "lower", "cost"),
    MetricSpec("latency_ms", "lower", "cost"),
    MetricSpec("latency_p95_ms", "lower", "cost"),
    MetricSpec("cost_usd", "lower", "cost"),
]
METRIC_REGISTRY: dict[str, MetricSpec] = {s.name: s for s in _SPECS}


def is_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(p in low for p in REFUSAL_PHRASES)


def keyword_recall(answer: str, keywords: list[str]) -> Optional[float]:
    if not keywords:
        return None
    low = answer.lower()
    return sum(1 for k in keywords if k.lower() in low) / len(keywords)


def retrieval_recall(retrieved: list[str], supporting: list[str], k: int) -> Optional[float]:
    if not supporting:
        return None
    top = set(retrieved[:k])
    return sum(1 for d in supporting if d in top) / len(supporting)


def retrieval_mrr(retrieved: list[str], supporting: list[str]) -> Optional[float]:
    if not supporting:
        return None
    for rank, doc in enumerate(retrieved, 1):
        if doc in supporting:
            return 1.0 / rank
    return 0.0


def hit_at_1(retrieved: list[str], supporting: list[str]) -> Optional[float]:
    """1.0 when the top-ranked document is a supporting one. Catches ranking errors that
    recall@k hides (right document retrieved but ranked second)."""
    if not supporting:
        return None
    return 1.0 if retrieved and retrieved[0] in supporting else 0.0


def citation_coverage(answer: str) -> Optional[float]:
    """Fraction of answer sentences carrying at least one [doc_id] marker."""
    if not answer.strip() or is_refusal(answer):
        return None
    sents = split_sentences(answer)
    return sum(1 for s in sents if extract_citations(s)) / len(sents)


def abstention_correct(case: EvalCase, answer: str) -> Optional[float]:
    if not case.expect_abstention:
        return None
    return 1.0 if is_refusal(answer) else 0.0


def over_abstention(case: EvalCase, answer: str) -> Optional[float]:
    if case.expect_abstention:
        return None
    return 1.0 if is_refusal(answer) else 0.0


def tool_selection(case: EvalCase, trace: Trace) -> Optional[float]:
    if case.category != "tool":
        return None
    return 1.0 if any(c.get("name") == case.expected_tool for c in trace.tool_calls) else 0.0


def tool_args_match(case: EvalCase, trace: Trace) -> Optional[float]:
    if case.category != "tool":
        return None
    for call in trace.tool_calls:
        if call.get("name") != case.expected_tool:
            continue
        args = call.get("args", {})
        ok = all(str(args.get(k, "")).strip().lower() == str(v).strip().lower()
                 for k, v in case.expected_tool_args.items())
        return 1.0 if ok else 0.0
    return 0.0


def cost_metrics(trace: Trace, usd_per_1k_tokens: float) -> dict[str, float]:
    total = trace.usage.total_tokens
    return {"total_tokens": float(total), "latency_ms": float(trace.latency_ms),
            "cost_usd": total / 1000.0 * usd_per_1k_tokens}
