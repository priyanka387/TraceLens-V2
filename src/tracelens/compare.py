"""Regression detection between two evaluated runs (quality or security: same shape).

Rules
- Direction comes from `metric_directions` (higher-better / lower-better).
- A change is judged on RELATIVE movement vs the baseline, so one threshold works for any scale.
  When the baseline is exactly 0, any non-zero move counts as a full (+-100%) change.
- Absolute bounds: a `ceiling` caps a lower-better metric, a `floor` bounds a higher-better one,
  whatever the baseline did. A candidate that "improved" but is still over the ceiling still fails.
- Every regressed metric carries per-case attribution (which cases got worse).
- Each metric also gets a paired bootstrap CI of the per-case change. With `require_significance`,
  a relative move whose CI includes zero is reported as noise instead of a regression.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from .stats import paired_delta_ci

EPS = 1e-9
FAIL_STATUSES = ("regressed", "over_ceiling", "under_floor")


@dataclass
class Thresholds:
    default: float = 0.02
    overrides: dict[str, float] = field(default_factory=dict)
    ignore: set[str] = field(default_factory=set)
    ceilings: dict[str, float] = field(default_factory=dict)
    floors: dict[str, float] = field(default_factory=dict)
    require_significance: bool = False
    seed: int = 0

    def for_metric(self, name: str) -> float:
        return self.overrides.get(name, self.default)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Thresholds":
        allowed = {"threshold", "overrides", "ignore", "ceilings", "floors", "require_significance", "seed"}
        unknown = set(d) - allowed
        if unknown:
            raise ValueError(f"unknown gate config keys: {sorted(unknown)}")
        return cls(default=float(d.get("threshold", 0.02)),
                   overrides={k: float(v) for k, v in d.get("overrides", {}).items()},
                   ignore=set(d.get("ignore", [])),
                   ceilings={k: float(v) for k, v in d.get("ceilings", {}).items()},
                   floors={k: float(v) for k, v in d.get("floors", {}).items()},
                   require_significance=bool(d.get("require_significance", False)),
                   seed=int(d.get("seed", 0)))


def relative_change(base: float, cand: float) -> float:
    delta = cand - base
    if abs(base) > EPS:
        return delta / abs(base)
    return math.copysign(1.0, delta) if abs(delta) > EPS else 0.0


def _status(change: float, direction: str, threshold: float) -> str:
    signed = change if direction == "higher" else -change
    if signed > threshold:
        return "improved"
    if signed < -threshold:
        return "regressed"
    return "neutral"


def _per_case(ev: dict, metric: str) -> dict[str, Optional[float]]:
    source = ev.get("derived_from", {}).get(metric, metric)
    return {r["case_id"]: r["metrics"].get(source) for r in ev["case_results"]}


def _attribution(base_eval: dict, cand_eval: dict, metric: str, direction: str) -> list[dict[str, Any]]:
    base_cases, cand_cases = _per_case(base_eval, metric), _per_case(cand_eval, metric)
    out = []
    for cid, c in cand_cases.items():
        b = base_cases.get(cid)
        if b is None or c is None:
            continue
        worse = (c < b - EPS) if direction == "higher" else (c > b + EPS)
        if worse:
            out.append({"case_id": cid, "before": b, "after": c})
    out.sort(key=lambda x: abs(x["after"] - x["before"]), reverse=True)
    return out


def compare_runs(base_eval: dict, cand_eval: dict, thresholds: Optional[Thresholds] = None) -> dict:
    th = thresholds or Thresholds()
    if base_eval.get("kind") != cand_eval.get("kind"):
        raise ValueError(f"cannot compare a {base_eval.get('kind')!r} run with a {cand_eval.get('kind')!r} run")
    directions = {**base_eval.get("metric_directions", {}), **cand_eval.get("metric_directions", {})}
    derived = {**base_eval.get("derived_from", {}), **cand_eval.get("derived_from", {})}
    metrics: dict[str, Any] = {}
    for name, direction in directions.items():
        b = base_eval["aggregates"].get(name)
        c = cand_eval["aggregates"].get(name)
        if b is None or c is None:
            metrics[name] = {"base": b, "cand": c, "status": "n/a", "direction": direction}
            continue
        change = relative_change(b, c)
        entry: dict[str, Any] = {"base": b, "cand": c, "delta": c - b, "relative_change": change,
                                 "direction": direction, "threshold": th.for_metric(name)}
        if name not in derived:
            bv, cv = _per_case(base_eval, name), _per_case(cand_eval, name)
            ids = [i for i in cv if i in bv]
            paired = paired_delta_ci([bv[i] for i in ids], [cv[i] for i in ids], seed=th.seed)
            if paired:
                entry["paired"] = paired
        if name in th.ignore:
            entry["status"] = "ignored"
            metrics[name] = entry
            continue
        status = _status(change, direction, th.for_metric(name))
        if status == "regressed" and th.require_significance:
            paired = entry.get("paired")
            if paired is not None and not paired["significant"]:
                status = "noise"
        if status == "regressed":
            entry["attribution"] = _attribution(base_eval, cand_eval, name, direction)
        if name in th.ceilings and c > th.ceilings[name] + EPS:
            status, entry["bound"] = "over_ceiling", f"{c:.4f} > ceiling {th.ceilings[name]}"
            entry["attribution"] = _attribution(base_eval, cand_eval, name, direction)
        if name in th.floors and c < th.floors[name] - EPS:
            status, entry["bound"] = "under_floor", f"{c:.4f} < floor {th.floors[name]}"
            entry["attribution"] = _attribution(base_eval, cand_eval, name, direction)
        entry["status"] = status
        metrics[name] = entry

    classes = set(base_eval["failure_counts"]) | set(cand_eval["failure_counts"])
    failure_deltas = {k: cand_eval["failure_counts"].get(k, 0) - base_eval["failure_counts"].get(k, 0)
                      for k in sorted(classes)}
    counts = {s: sum(1 for m in metrics.values() if m["status"] == s)
              for s in ("improved", "neutral", "noise", "regressed", "over_ceiling", "under_floor", "ignored", "n/a")}
    failing = sorted(n for n, m in metrics.items() if m["status"] in FAIL_STATUSES)
    return {
        "kind": base_eval.get("kind"),
        "baseline": base_eval.get("run_id"),
        "candidate": cand_eval.get("run_id"),
        "baseline_config": base_eval.get("system_config"),
        "candidate_config": cand_eval.get("system_config"),
        "verdict": "regression" if failing else "pass",
        "regressed_metrics": sorted(n for n in failing if metrics[n]["status"] == "regressed"),
        "bound_violations": sorted(n for n in failing if metrics[n]["status"] in ("over_ceiling", "under_floor")),
        "counts": counts,
        "metrics": metrics,
        "failure_deltas": failure_deltas,
    }
