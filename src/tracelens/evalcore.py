"""Shared assembly of an evaluation result, used by both the quality and the security evaluators.

Both produce the same shape, so one comparison engine and one gate serve both suites:

    kind, run_id, system_config, n_cases, metric_directions, aggregates, ci95, derived_from,
    failure_counts, defense_events, case_results
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional, Sequence

from .schema import Trace
from .stats import mean, percentile, rate_ci


def finalize(*, kind: str, traces: Sequence[Trace], results: list[dict[str, Any]],
             directions: dict[str, str], failure_classes: Sequence[str],
             derived_from: Optional[dict[str, str]] = None,
             extra_aggregates: Optional[dict[str, Optional[float]]] = None,
             extra: Optional[dict[str, Any]] = None, seed: int = 0, n_boot: int = 1000) -> dict[str, Any]:
    names: list[str] = []
    seen: set[str] = set()
    for r in results:
        for n in r["metrics"]:
            if n not in seen:
                seen.add(n)
                names.append(n)
    aggregates: dict[str, Optional[float]] = {
        n: mean([r["metrics"].get(n) for r in results]) for n in names}
    ci95 = {}
    for n in names:
        ci = rate_ci([r["metrics"].get(n) for r in results], n_boot, seed=seed)
        if ci:
            ci95[n] = ci

    derived = dict(derived_from or {})
    directions = dict(directions)
    aggregates["latency_p95_ms"] = percentile([r["metrics"].get("latency_ms") for r in results], 95)
    derived["latency_p95_ms"] = "latency_ms"
    directions["latency_p95_ms"] = "lower"
    for k, v in (extra_aggregates or {}).items():
        aggregates[k] = v

    failure_counts = {c: 0 for c in failure_classes}
    failure_counts["success"] = 0
    for r in results:
        failure_counts[r["failure"]] += 1

    events: Counter = Counter()
    for t in traces:
        for ev in t.guard_events:
            events[f"{ev.get('stage')}:{ev.get('action')}"] += 1

    first = traces[0] if traces else None
    out = {
        "kind": kind,
        "run_id": first.run_id if first else None,
        "system_config": first.system_config if first else {},
        "n_cases": len(results),
        "metric_directions": directions,
        "aggregates": aggregates,
        "ci95": ci95,
        "derived_from": derived,
        "failure_counts": failure_counts,
        "defense_events": dict(sorted(events.items())),
        "case_results": results,
    }
    out.update(extra or {})
    return out
