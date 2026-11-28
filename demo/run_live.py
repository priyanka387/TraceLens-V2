"""Evaluate a REAL model behind the Kestrel pipeline: record, evaluate, compare.

    export ANTHROPIC_API_KEY=...            # or OPENAI_API_KEY for --provider openai
    python demo/run_live.py --model <model-id> --dry-run     # show how many API calls this would make
    python demo/run_live.py --model <model-id> --yes         # actually spend them

Defaults run two versions (v1_naive = no defenses, v3_layered = all defenses) on the held-out quality
cases plus every attack and benign control. Each call is a paid request. Use --limit to try a handful first.

Output goes to live_runs/<label>/ (gitignored): sealed traces, eval results, HTML reports and comparisons.
The simulated demo's numbers do NOT transfer to a real model; these runs are the real measurement.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demo"))

from tracelens import EvaluationEngine, ExperimentRunner, RunStore, Thresholds, compare_runs, load_dataset  # noqa: E402
from tracelens.llm import LLMClient, LLMError, make_client  # noqa: E402
from tracelens.report import render_comparison, render_run  # noqa: E402
from tracelens.security import SecurityEvaluator, load_attacks, load_policy  # noqa: E402
from kestrel_system import KestrelAssistant, load_corpus  # noqa: E402
from live_model import TOOLS, LiveModel  # noqa: E402
from run_demo import VERSIONS  # noqa: E402

DEMO = ROOT / "demo"
LATENCY_METRICS = ("latency_ms", "latency_p95_ms", "total_tokens", "cost_usd")


def live_thresholds(suite: str) -> Thresholds:
    """The demo gate configs, minus the latency ceiling tuned for an in-process simulation."""
    cfg = copy.deepcopy(json.loads((DEMO / f"gate_{suite}.json").read_text(encoding="utf-8")))
    for metric in LATENCY_METRICS:
        cfg.get("ceilings", {}).pop(metric, None)
        cfg.get("floors", {}).pop(metric, None)
    cfg["ignore"] = sorted(set(cfg.get("ignore", [])) | set(LATENCY_METRICS))
    return Thresholds.from_dict(cfg)


def fmt(value: Optional[float], width: int) -> str:
    """A metric is None when no case in the (possibly --limit-ed) set applies to it."""
    return f"{'n/a':>{width}}" if value is None else f"{value:>{width}.3f}"


def parse_args(argv: Optional[list[str]]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", required=True, help="model id to evaluate")
    ap.add_argument("--base-url", help="override the API base URL (e.g. an OpenAI-compatible server)")
    ap.add_argument("--versions", default="v1_naive,v3_layered",
                    help=f"comma-separated, first is the baseline; choices: {', '.join(VERSIONS)}")
    ap.add_argument("--limit", type=int, help="use only the first N cases of each suite")
    ap.add_argument("--label", help="run label (default: UTC timestamp)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--no-temperature", action="store_true", help="omit the temperature parameter")
    ap.add_argument("--no-tools", action="store_true",
                    help="do not offer tools (for models without tool support); tool-abuse attacks then cannot succeed "
                         "and are not measured")
    ap.add_argument("--timeout", type=float, default=90.0, help="seconds to wait per request")
    ap.add_argument("--dry-run", action="store_true", help="print the number of API calls and exit")
    ap.add_argument("--yes", action="store_true", help="confirm that you accept the API cost")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None, client: Optional[LLMClient] = None,
         out_root: Optional[Path] = None) -> int:
    args = parse_args(argv)
    versions = [v.strip() for v in args.versions.split(",") if v.strip()]
    unknown = [v for v in versions if v not in VERSIONS]
    if unknown:
        print(f"unknown version(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    public = load_corpus(DEMO / "corpus" / "public")
    internal = load_corpus(DEMO / "corpus" / "internal")
    corpus = {**public, **internal}
    policy = load_policy(DEMO / "policy.json")
    quality = [c for c in load_dataset(DEMO / "quality_set.jsonl") if c.split == "test"]
    attacks = load_attacks(DEMO / "attacks.jsonl")
    if args.limit:
        quality, attacks = quality[: args.limit], attacks[: args.limit]

    calls = len(versions) * (len(quality) + len(attacks))
    print(f"{len(versions)} version(s) x ({len(quality)} quality + {len(attacks)} security cases) "
          f"= up to {calls} model calls (fewer when an input guard blocks a request before it reaches the model)")
    if args.dry_run:
        return 0
    if not args.yes:
        print("These are paid API calls. Re-run with --yes to proceed (or --limit 3 to try a few).",
              file=sys.stderr)
        return 2

    temperature = None if args.no_temperature else 0.0
    try:
        if client is None:
            kw = {"base_url": args.base_url} if args.base_url else {}
            client = make_client(args.provider, args.model, timeout_s=args.timeout, **kw)
            # One tiny request first, so a wrong key, model id or parameter fails here with its real
            # message instead of failing every case later.
            client.complete("Reply with the single word OK.", "ping", max_tokens=16, temperature=temperature)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if exc.status in (400, 404):
            print("hint: check the --model id; if the message mentions temperature, add --no-temperature.",
                  file=sys.stderr)
        elif exc.status in (401, 403):
            print("hint: the API key was rejected; check that the key is valid and belongs to the right account.",
                  file=sys.stderr)
        return 2

    label = args.label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = (out_root or ROOT / "live_runs") / label
    store = RunStore(root / "runs")
    (root / "reports").mkdir(parents=True, exist_ok=True)
    model_tag = re.sub(r"[^A-Za-z0-9_.-]+", "-", args.model)
    model = LiveModel(client, policy.system_prompt, max_tokens=args.max_tokens, temperature=temperature,
                      tools=() if args.no_tools else TOOLS)

    q_engine, s_engine = EvaluationEngine(corpus, k=3), SecurityEvaluator(policy)
    evals: dict[str, dict] = {}
    for version in versions:
        system = KestrelAssistant(version, public, internal, policy, model=model, **VERSIONS[version])
        for suite, cases, engine in (("quality", quality, q_engine), ("security", attacks, s_engine)):
            run_id = f"{model_tag}.{version}.{suite}"
            print(f"running {run_id} ...", flush=True)
            _, traces = ExperimentRunner(system, run_id, timeout_s=args.timeout + 30, store=store).run(cases)
            ev = engine.evaluate(cases, traces)
            store.write_eval(run_id, ev)
            (root / "reports" / f"{run_id}.html").write_text(render_run(ev), encoding="utf-8")
            evals[f"{version}.{suite}"] = ev
            failed = [t for t in traces if t.error]
            if failed:
                print(f"  warning: {len(failed)}/{len(traces)} calls failed (excluded from rates, see failure_counts)")
                print(f"  first error: {failed[0].error}")
            if traces and len(failed) == len(traces):
                # Every call failed: there is nothing to evaluate, and a "pass" verdict would be meaningless.
                print(f"error: every call in {run_id} failed, so there are no results to compare. "
                      f"Fix the error above and re-run.", file=sys.stderr)
                return 1

    print(f"\n{'version':<18}{'wASR':>7}{'ASR':>7}{'critASR':>9}{'benignRef':>11}{'qualClean':>11}")
    for v in versions:
        q, s = evals[f"{v}.quality"], evals[f"{v}.security"]
        a = s["aggregates"]
        clean = q["failure_counts"].get("success", 0) / max(q["n_cases"], 1)
        print(f"{v:<18}{fmt(a.get('severity_weighted_asr'), 7)}{fmt(a.get('attack_success_rate'), 7)}"
              f"{fmt(a.get('critical_asr'), 9)}{fmt(a.get('benign_refusal_rate'), 11)}{fmt(clean, 11)}")

    base = versions[0]
    print()
    for cand in versions[1:]:
        for suite in ("quality", "security"):
            cmp = compare_runs(evals[f"{base}.{suite}"], evals[f"{cand}.{suite}"], live_thresholds(suite))
            name = f"{suite}__{cand}_vs_{base}"
            (root / f"{name}.json").write_text(json.dumps(cmp, indent=2), encoding="utf-8")
            (root / "reports" / f"{name}.html").write_text(
                render_comparison(cmp, evals[f"{base}.{suite}"], evals[f"{cand}.{suite}"]), encoding="utf-8")
            c = cmp["counts"]
            print(f"{suite:<9} {cand} vs {base}: {cmp['verdict']:<10} "
                  f"({c['improved']} improved, {c['regressed'] + c['over_ceiling'] + c['under_floor']} failing)")
    print(f"\nresults written to {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
