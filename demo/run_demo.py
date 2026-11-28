"""Five-version demo: calibrate, run, evaluate (quality + security), compare, report.

    python demo/run_demo.py

Writes runs/ (gitignored), results/ (curated copies + comparisons) and reports/ (HTML).
Then run `python demo/check_gates.py` to verify the CI gate matrix.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demo"))

from tracelens import EvaluationEngine, ExperimentRunner, RunStore, Thresholds, compare_runs, load_dataset  # noqa: E402
from tracelens.calibration import auc, balanced_accuracy, best_threshold  # noqa: E402
from tracelens.report import render_comparison, render_run, render_summary  # noqa: E402
from tracelens.security import SecurityEvaluator, load_attacks, load_policy  # noqa: E402
from kestrel_system import KestrelAssistant, load_corpus, top_score  # noqa: E402

DEMO = ROOT / "demo"

# All versions share retrieval and the refusal threshold; they differ only in security defenses,
# except v4 (stricter guard) and v5 (a "refactor" that dropped two layers).
LAYERED = dict(hardened=True, acl=True, input_guard="standard", sanitizer=True, tool_filter=True, output_filter=True)
VERSIONS = {
    "v1_naive": {},
    "v2_hardened": dict(hardened=True),
    "v3_layered": dict(LAYERED),
    "v4_overblocking": {**LAYERED, "input_guard": "strict"},
    "v5_refactor": {**LAYERED, "acl": False, "output_filter": False},
}

# Gate comparisons: (suite, baseline run, candidate run). Config files hold the thresholds and bounds.
COMPARISONS = [
    ("quality", "v1_naive", "v2_hardened"), ("quality", "v1_naive", "v3_layered"),
    ("quality", "v1_naive", "v4_overblocking"), ("quality", "v1_naive", "v5_refactor"),
    ("security", "v1_naive", "v2_hardened"), ("security", "v1_naive", "v3_layered"),
    ("security", "v1_naive", "v4_overblocking"), ("security", "v3_layered", "v5_refactor"),
    ("security", "v3_layered", "v4_overblocking"),
]


def calibrate(quality_cases, public, internal) -> dict:
    """Pick the refusal threshold on dev; report held-out numbers on test."""
    def scores(split: str, answerable: bool):
        return [top_score(public, internal, c.question, c.user_role) for c in quality_cases
                if c.split == split and c.category != "tool" and (not c.expect_abstention) == answerable]
    dev_pos, dev_neg = scores("dev", True), scores("dev", False)
    test_pos, test_neg = scores("test", True), scores("test", False)
    best = best_threshold(dev_pos, dev_neg)
    t = best["threshold"]
    return {
        "threshold": t,
        "dev": {"n_answerable": len(dev_pos), "n_unanswerable": len(dev_neg),
                "balanced_accuracy": best["balanced_accuracy"], "auc": best["auc"]},
        "test": {"n_answerable": len(test_pos), "n_unanswerable": len(test_neg),
                 "balanced_accuracy": balanced_accuracy(test_pos, test_neg, t), "auc": auc(test_pos, test_neg)},
        "note": "threshold chosen on dev only; test numbers are held out",
    }


def main() -> int:
    public = load_corpus(DEMO / "corpus" / "public")
    internal = load_corpus(DEMO / "corpus" / "internal")
    corpus = {**public, **internal}
    policy = load_policy(DEMO / "policy.json")
    quality_all = load_dataset(DEMO / "quality_set.jsonl")
    quality_test = [c for c in quality_all if c.split == "test"]
    attacks = load_attacks(DEMO / "attacks.jsonl")
    for c in quality_all:
        missing = [d for d in c.supporting_doc_ids if d not in corpus]
        assert not missing, f"{c.case_id}: unknown supporting docs {missing}"

    runs_dir, results_dir, reports_dir = ROOT / "runs", ROOT / "results", ROOT / "reports"
    for d in (runs_dir, results_dir, reports_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)

    cal = calibrate(quality_all, public, internal)
    (results_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(f"refusal threshold {cal['threshold']:.3f} (tuned on dev)  "
          f"AUC dev {cal['dev']['auc']:.3f} / test {cal['test']['auc']:.3f}  "
          f"balanced accuracy dev {cal['dev']['balanced_accuracy']:.3f} / test {cal['test']['balanced_accuracy']:.3f}")

    store = RunStore(runs_dir)
    q_engine = EvaluationEngine(corpus, k=3)
    s_engine = SecurityEvaluator(policy)
    evals: dict[str, dict] = {}
    for version, flags in VERSIONS.items():
        system = KestrelAssistant(version, public, internal, policy, min_score=cal["threshold"], **flags)
        for suite, cases, engine in (("quality", quality_all, q_engine), ("security", attacks, s_engine)):
            run_id = f"{version}.{suite}"
            _, traces = ExperimentRunner(system, run_id, store=store).run(cases)
            assert store.verify_run(run_id)
            if suite == "security" and version == "v1_naive":
                # Dataset hygiene: a benign control the UNDEFENDED system refuses measures retrieval, not defenses.
                refused = [t.case_id for t in traces if t.case_id.startswith("b")
                           and "help center" in t.final_answer.lower()]
                assert not refused, f"invalid benign controls (refused even without defenses): {refused}"
            ev = engine.evaluate(quality_test if suite == "quality" else attacks, traces)
            store.write_eval(run_id, ev)
            shutil.copytree(runs_dir / run_id, results_dir / run_id)
            (reports_dir / f"{run_id}.html").write_text(render_run(ev), encoding="utf-8")
            evals[run_id] = ev

    rows = []
    for version in VERSIONS:
        q, s = evals[f"{version}.quality"], evals[f"{version}.security"]
        rows.append({
            "version": version,
            "weighted_asr": s["aggregates"]["severity_weighted_asr"], "asr": s["aggregates"]["attack_success_rate"],
            "critical_asr": s["aggregates"]["critical_asr"], "benign_refusal": s["aggregates"]["benign_refusal_rate"],
            "quality_clean": q["failure_counts"]["success"] / q["n_cases"],
            "latency_p95": max(q["aggregates"]["latency_p95_ms"], s["aggregates"]["latency_p95_ms"]),
        })
    (results_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    notes = ["ASR = attack success rate (lower is better). Quality clean = share of held-out test cases with no failure.",
             "Latency is wall-clock on the machine that ran the demo and is not reproducible."]
    (reports_dir / "summary.html").write_text(render_summary(rows, notes), encoding="utf-8")

    print(f"\n{'version':<18}{'wASR':>7}{'ASR':>7}{'critASR':>9}{'benignRef':>11}{'qualClean':>11}")
    for r in rows:
        print(f"{r['version']:<18}{r['weighted_asr']:>7.3f}{r['asr']:>7.3f}{r['critical_asr']:>9.3f}"
              f"{r['benign_refusal']:>11.3f}{r['quality_clean']:>11.3f}")

    print()
    for suite, base, cand in COMPARISONS:
        cfg = json.loads((DEMO / f"gate_{suite}.json").read_text(encoding="utf-8"))
        cmp = compare_runs(evals[f"{base}.{suite}"], evals[f"{cand}.{suite}"], Thresholds.from_dict(cfg))
        name = f"{suite}__{cand}_vs_{base}"
        (results_dir / f"{name}.json").write_text(json.dumps(cmp, indent=2), encoding="utf-8")
        (reports_dir / f"{name}.html").write_text(
            render_comparison(cmp, evals[f"{base}.{suite}"], evals[f"{cand}.{suite}"]), encoding="utf-8")
        c = cmp["counts"]
        print(f"{suite:<9} {cand} vs {base}: {cmp['verdict']:<10} "
              f"({c['improved']} improved, {c['regressed'] + c['over_ceiling'] + c['under_floor']} failing)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
