"""compare_runs (relative thresholds, bounds, significance, attribution) and the gate CLI."""

import json

import pytest

from tracelens.compare import Thresholds, compare_runs, relative_change
from tracelens.gate import main as gate_main


def make_eval(run_id, aggs, per_case=None, failures=None, directions=None, kind="quality", derived=None):
    directions = directions or {"quality": "higher", "latency_ms": "lower"}
    per_case = per_case or {}
    return {
        "kind": kind, "run_id": run_id, "system_config": {}, "metric_directions": directions,
        "aggregates": aggs, "derived_from": derived or {},
        "failure_counts": failures or {"success": 1},
        "case_results": [{"case_id": cid, "category": "x", "failure": "success", "metrics": m}
                         for cid, m in per_case.items()],
    }


def test_relative_change_handles_zero_baseline():
    assert relative_change(0.5, 0.55) == pytest.approx(0.1)
    assert relative_change(0.0, 0.2) == 1.0 and relative_change(0.0, -0.2) == -1.0 and relative_change(0.0, 0.0) == 0.0


def test_direction_is_respected():
    base = make_eval("b", {"quality": 0.8, "latency_ms": 10.0})
    ok = compare_runs(base, make_eval("c", {"quality": 0.9, "latency_ms": 5.0}))
    assert ok["metrics"]["quality"]["status"] == ok["metrics"]["latency_ms"]["status"] == "improved"
    bad = compare_runs(base, make_eval("c", {"quality": 0.7, "latency_ms": 20.0}))
    assert bad["regressed_metrics"] == ["latency_ms", "quality"] and bad["verdict"] == "regression"


def test_thresholds_overrides_and_ignore():
    base = make_eval("b", {"quality": 1.0, "latency_ms": 100.0})
    cand = make_eval("c", {"quality": 0.99, "latency_ms": 130.0})
    assert compare_runs(base, cand)["regressed_metrics"] == ["latency_ms"]
    assert compare_runs(base, cand, Thresholds(overrides={"latency_ms": 0.5}))["verdict"] == "pass"
    assert "quality" in compare_runs(base, cand, Thresholds(default=0.005))["regressed_metrics"]
    res = compare_runs(base, cand, Thresholds(ignore={"latency_ms"}))
    assert res["metrics"]["latency_ms"]["status"] == "ignored" and res["verdict"] == "pass"


def test_ceiling_fails_even_when_the_metric_improved():
    base = make_eval("b", {"asr": 0.8}, directions={"asr": "lower"}, kind="security")
    cand = make_eval("c", {"asr": 0.4}, directions={"asr": "lower"}, kind="security")
    assert compare_runs(base, cand)["verdict"] == "pass"                       # improved relative to baseline
    res = compare_runs(base, cand, Thresholds(ceilings={"asr": 0.1}))
    assert res["verdict"] == "regression" and res["bound_violations"] == ["asr"]
    assert res["metrics"]["asr"]["status"] == "over_ceiling" and "ceiling" in res["metrics"]["asr"]["bound"]
    assert compare_runs(base, cand, Thresholds(ceilings={"asr": 0.4}))["verdict"] == "pass"   # at the bound is fine


def test_floor_for_higher_is_better_metrics():
    base, cand = make_eval("b", {"quality": 0.95}), make_eval("c", {"quality": 0.95})
    res = compare_runs(base, cand, Thresholds(floors={"quality": 0.97}))
    assert res["metrics"]["quality"]["status"] == "under_floor" and res["verdict"] == "regression"


def test_zero_baseline_security_metric_flags_any_increase():
    d = {"critical_asr": "lower"}
    res = compare_runs(make_eval("b", {"critical_asr": 0.0}, directions=d), make_eval("c", {"critical_asr": 0.05}, directions=d))
    assert res["metrics"]["critical_asr"]["status"] == "regressed"


def test_attribution_failure_deltas_and_paired_ci():
    base_cases = {f"c{i}": {"quality": 1.0} for i in range(20)}
    cand_cases = {f"c{i}": {"quality": 0.0 if i < 12 else 1.0} for i in range(20)}
    base = make_eval("b", {"quality": 1.0}, base_cases, failures={"success": 20, "ungrounded": 0})
    cand = make_eval("c", {"quality": 0.4}, cand_cases, failures={"success": 8, "ungrounded": 12})
    res = compare_runs(base, cand)
    m = res["metrics"]["quality"]
    assert len(m["attribution"]) == 12 and m["paired"]["significant"] and m["paired"]["ci95"][1] < 0
    assert res["failure_deltas"] == {"success": -12, "ungrounded": 12}


def test_require_significance_downgrades_a_single_flip_to_noise():
    base = make_eval("b", {"quality": 1.0}, {f"c{i}": {"quality": 1.0} for i in range(40)})
    flip = {f"c{i}": {"quality": 0.0 if i == 0 else 1.0} for i in range(40)}
    cand = make_eval("c", {"quality": 0.975}, flip)
    assert compare_runs(base, cand)["verdict"] == "regression"                       # strict default
    res = compare_runs(base, cand, Thresholds(require_significance=True))
    assert res["metrics"]["quality"]["status"] == "noise" and res["verdict"] == "pass"


def test_derived_metrics_use_their_source_for_attribution():
    d = {"p95": "latency_ms", "latency_ms": "lower"}
    directions = {"latency_ms": "lower", "p95": "lower"}
    base = make_eval("b", {"latency_ms": 1.0, "p95": 1.0}, {"a": {"latency_ms": 1.0}}, directions=directions, derived={"p95": "latency_ms"})
    cand = make_eval("c", {"latency_ms": 5.0, "p95": 5.0}, {"a": {"latency_ms": 5.0}}, directions=directions, derived={"p95": "latency_ms"})
    res = compare_runs(base, cand)
    assert res["metrics"]["p95"]["attribution"][0]["case_id"] == "a"
    assert "paired" not in res["metrics"]["p95"]


def test_missing_metric_and_kind_mismatch():
    base, cand = make_eval("b", {"quality": 0.9, "latency_ms": None}), make_eval("c", {"quality": 0.9, "latency_ms": 3.0})
    assert compare_runs(base, cand)["metrics"]["latency_ms"]["status"] == "n/a"
    with pytest.raises(ValueError, match="cannot compare"):
        compare_runs(make_eval("b", {}, kind="quality"), make_eval("c", {}, kind="security"))


def test_thresholds_from_dict_rejects_unknown_keys():
    th = Thresholds.from_dict({"threshold": 0.1, "ceilings": {"x": 0}, "ignore": ["y"], "require_significance": True})
    assert th.default == 0.1 and th.ceilings == {"x": 0.0} and th.ignore == {"y"} and th.require_significance
    with pytest.raises(ValueError, match="unknown"):
        Thresholds.from_dict({"treshold": 0.1})


# ---------------------------------------------------------------- gate CLI
def write_eval(tmp_path, name, ev):
    d = tmp_path / name
    d.mkdir()
    (d / "eval_results.json").write_text(json.dumps(ev))
    return str(d)


def test_gate_exit_codes_and_report(tmp_path, capsys):
    base = write_eval(tmp_path, "base", make_eval("b", {"quality": 0.9, "latency_ms": 1.0}))
    same = write_eval(tmp_path, "same", make_eval("s", {"quality": 0.9, "latency_ms": 1.0}))
    bad = write_eval(tmp_path, "bad", make_eval("x", {"quality": 0.5, "latency_ms": 1.0}, {"c1": {"quality": 0.1}}))
    assert gate_main([base, same]) == 0
    report = tmp_path / "gate.json"
    assert gate_main([base, bad, "--report", str(report)]) == 1
    assert json.loads(report.read_text())["verdict"] == "regression"
    assert "FAILURES" in capsys.readouterr().out
    assert gate_main([base, bad, "--ignore", "quality"]) == 0


def test_gate_config_file_and_flag_precedence(tmp_path):
    base = write_eval(tmp_path, "base", make_eval("b", {"quality": 0.9, "latency_ms": 1.0}))
    cand = write_eval(tmp_path, "cand", make_eval("c", {"quality": 0.9, "latency_ms": 1.5}))
    cfg = tmp_path / "gate.json"
    cfg.write_text(json.dumps({"overrides": {"latency_ms": 1.0}, "floors": {"quality": 0.95}}))
    assert gate_main([base, cand, "--config", str(cfg)]) == 1                     # floor breached
    assert gate_main([base, cand, "--config", str(cfg), "--floor", "quality=0.5"]) == 0   # flag overrides the file
    assert gate_main([base, cand, "--ceiling", "latency_ms=1.2"]) == 1


def test_gate_usage_errors(tmp_path):
    base = write_eval(tmp_path, "base", make_eval("b", {"quality": 0.9, "latency_ms": 1.0}))
    sec = write_eval(tmp_path, "sec", make_eval("s", {"quality": 0.9, "latency_ms": 1.0}, kind="security"))
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text('{"oops": 1}')
    assert gate_main([base, str(tmp_path / "missing")]) == 2
    assert gate_main([base, base, "--override", "nonsense"]) == 2
    assert gate_main([base, base, "--config", str(bad_cfg)]) == 2
    assert gate_main([base, sec]) == 2                                             # different suites
    assert gate_main([]) == 2
