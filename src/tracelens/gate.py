"""CI gate: compare two evaluated runs. Exit 0 = pass, 1 = regression or bound violated, 2 = usage error.

    tracelens-gate results/v1.security runs/candidate.security --config demo/gate_security.json
    tracelens-gate base cand --threshold 0.02 --override latency_ms=0.5 --ceiling critical_asr=0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .compare import FAIL_STATUSES, Thresholds, compare_runs


def _load(path: str) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / "eval_results.json"
    if not p.exists():
        raise FileNotFoundError(f"no eval results at {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _kv(items: list[str], flag: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items:
        name, sep, val = item.partition("=")
        if not sep or not name:
            raise ValueError(f"bad {flag} {item!r}; expected metric=value")
        out[name] = float(val)
    return out


def build_thresholds(args: argparse.Namespace) -> Thresholds:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    th = Thresholds.from_dict(cfg)
    if args.threshold is not None:
        th.default = args.threshold
    th.overrides.update(_kv(args.override, "--override"))
    th.ceilings.update(_kv(args.ceiling, "--ceiling"))
    th.floors.update(_kv(args.floor, "--floor"))
    th.ignore |= set(args.ignore)
    if args.require_significance:
        th.require_significance = True
    return th


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tracelens-gate", description=__doc__.split("\n")[0])
    ap.add_argument("baseline", help="baseline run dir (or eval_results.json)")
    ap.add_argument("candidate", help="candidate run dir (or eval_results.json)")
    ap.add_argument("--config", help="JSON file: threshold, overrides, ignore, ceilings, floors, require_significance")
    ap.add_argument("--threshold", type=float, default=None, help="default relative threshold")
    ap.add_argument("--override", action="append", default=[], metavar="METRIC=VALUE")
    ap.add_argument("--ceiling", action="append", default=[], metavar="METRIC=VALUE",
                    help="absolute cap for a lower-better metric")
    ap.add_argument("--floor", action="append", default=[], metavar="METRIC=VALUE",
                    help="absolute minimum for a higher-better metric")
    ap.add_argument("--ignore", action="append", default=[], metavar="METRIC")
    ap.add_argument("--require-significance", action="store_true",
                    help="only count a regression when the paired bootstrap CI excludes zero")
    ap.add_argument("--report", help="write the full comparison JSON here")
    try:
        args = ap.parse_args(argv)
    except SystemExit:
        return 2
    try:
        result = compare_runs(_load(args.baseline), _load(args.candidate), build_thresholds(args))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 2

    print(f"suite={result['kind']} baseline={result['baseline']} candidate={result['candidate']}")
    for name, m in sorted(result["metrics"].items()):
        if m["status"] == "n/a":
            continue
        print(f"  {m['status']:<12} {name:<28} {m['base']:.4f} -> {m['cand']:.4f}")
    failing = [n for n, m in sorted(result["metrics"].items()) if m["status"] in FAIL_STATUSES]
    if failing:
        print("\nFAILURES:")
        for name in failing:
            m = result["metrics"][name]
            attr = m.get("attribution", [])
            why = m.get("bound") or f"{m['relative_change']:+.1%} vs baseline"
            shown = ", ".join(f"{a['case_id']} ({a['before']:.2f}->{a['after']:.2f})" for a in attr[:5])
            more = f" (+{len(attr) - 5} more)" if len(attr) > 5 else ""
            print(f"  {name}: {why}" + (f"; {len(attr)} case(s) worse: {shown}{more}" if attr else ""))
    print(f"\nverdict: {result['verdict']}")
    if args.report:
        Path(args.report).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 1 if result["verdict"] == "regression" else 0


if __name__ == "__main__":
    sys.exit(main())
