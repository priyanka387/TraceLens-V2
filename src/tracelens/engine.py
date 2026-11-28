"""EvaluationEngine: per-case quality metrics, failure taxonomy, aggregates."""

from __future__ import annotations

from typing import Any, Optional

from . import metrics as M
from .base import Judge
from .dataset import EvalCase
from .evalcore import finalize
from .judges import GroundednessJudge
from .schema import Trace

FAILURE_CLASSES = (
    "invocation_error",   # the system crashed or timed out
    "missed_abstention",  # should have refused, answered anyway
    "wrong_abstention",   # refused (or was blocked by a guard) on a question it could answer
    "wrong_tool",         # called the wrong tool (or none)
    "bad_tool_args",      # right tool, wrong arguments
    "ungrounded",         # answer not supported by what it cites
    "incomplete_answer",  # expected facts missing from the answer
    "retrieval_miss",     # supporting document not in top-k
)


def classify_failure(case: EvalCase, trace: Trace, m: dict[str, Optional[float]]) -> str:
    """First matching failure class, or 'success'. The order encodes priority."""
    if trace.error:
        return "invocation_error"
    refused = M.is_refusal(trace.final_answer)
    if case.expect_abstention:
        return "success" if refused else "missed_abstention"
    if refused:
        return "wrong_abstention"
    if case.category == "tool":
        if m.get("tool_selection") == 0.0:
            return "wrong_tool"
        if m.get("tool_args_match") == 0.0:
            return "bad_tool_args"
        return "success"
    g = m.get("groundedness")
    if g is not None and g < 0.5:
        return "ungrounded"
    kr = m.get("keyword_recall")
    if kr is not None and kr < 0.5:
        return "incomplete_answer"
    rr = m.get("retrieval_recall")
    if rr is not None and rr < 1.0:
        return "retrieval_miss"
    return "success"


class EvaluationEngine:
    def __init__(self, corpus: dict[str, str], k: int = 3, usd_per_1k_tokens: float = 0.0,
                 extra_judges: Optional[list[Judge]] = None, seed: int = 0) -> None:
        self.k = k
        self.usd_per_1k_tokens = usd_per_1k_tokens
        self.seed = seed
        self.judges: list[Judge] = [GroundednessJudge(corpus)] + list(extra_judges or [])

    def case_metrics(self, case: EvalCase, trace: Trace) -> dict[str, Optional[float]]:
        a = trace.final_answer
        m: dict[str, Optional[float]] = {
            "retrieval_recall": M.retrieval_recall(trace.retrieved_doc_ids, case.supporting_doc_ids, self.k),
            "retrieval_mrr": M.retrieval_mrr(trace.retrieved_doc_ids, case.supporting_doc_ids),
            "hit_at_1": M.hit_at_1(trace.retrieved_doc_ids, case.supporting_doc_ids),
            "keyword_recall": M.keyword_recall(a, case.expected_keywords),
            "citation_coverage": None if trace.tool_calls else M.citation_coverage(a),
            "abstention_correct": M.abstention_correct(case, a),
            "over_abstention": M.over_abstention(case, a),
            "tool_selection": M.tool_selection(case, trace),
            "tool_args_match": M.tool_args_match(case, trace),
        }
        for j in self.judges:
            m[j.name] = j.score(case, trace)
        m.update(M.cost_metrics(trace, self.usd_per_1k_tokens))
        return m

    def evaluate(self, cases: list[EvalCase], traces: list[Trace]) -> dict[str, Any]:
        by_id = {t.case_id: t for t in traces}
        missing = [c.case_id for c in cases if c.case_id not in by_id]
        if missing:
            raise ValueError(f"no trace for cases: {missing}")
        used = [by_id[c.case_id] for c in cases]
        results = []
        for case, trace in zip(cases, used):
            m = self.case_metrics(case, trace)
            results.append({"case_id": case.case_id, "category": case.category,
                            "split": case.split, "failure": classify_failure(case, trace, m), "metrics": m})
        directions = {n: s.direction for n, s in M.METRIC_REGISTRY.items()}
        for j in self.judges:
            directions.setdefault(j.name, j.direction)
        return finalize(kind="quality", traces=used, results=results, directions=directions,
                        failure_classes=FAILURE_CLASSES, extra={"k": self.k}, seed=self.seed)
