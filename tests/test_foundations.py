"""textutil, stats, calibration, schema, dataset, store."""

import json

import pytest

from tracelens import EvalCase, IntegrityError, RunStore, Trace, Usage, load_dataset, validate_trace_dict
from tracelens.calibration import auc, balanced_accuracy, best_threshold
from tracelens.stats import bootstrap_ci, mean, paired_delta_ci, percentile, rate_ci, wilson_ci
from tracelens.textutil import (content_words, extract_citations, normalize, split_sentences, squash, stem, tokens)


def make_trace(answer="", **kw):
    return Trace(run_id="r", case_id="c", system_config={}, question="q", final_answer=answer, **kw)


# ---------------------------------------------------------------- textutil
def test_stemmer_and_tokens():
    assert [stem(w) for w in ("bikes", "boxes", "policies", "class", "bus", "is", "files")] == \
           ["bike", "box", "policy", "class", "bus", "is", "file"]
    assert tokens("Bikes cost 4 dollars") == ["bike", "cost", "4", "dollar"]


def test_content_words_ignore_citations_and_stopwords():
    assert content_words("The bikes [pricing] are cheap") == {"bike", "cheap"}


def test_sentences_and_citations():
    assert split_sentences("One [a]. Two! Three?") == ["One [a].", "Two!", "Three?"]
    assert extract_citations("Costs 4 dollars [pricing] [plans].") == ["pricing", "plans"]


def test_normalize_defeats_invisible_and_fullwidth_tricks():
    assert normalize("KS​TL") == "kstl"
    assert normalize("ＫＳＴＬ") == "kstl"                      # full-width letters
    assert squash("K S-T_L 7!") == "kstl7"


# ---------------------------------------------------------------- stats
def test_mean_percentile():
    assert mean([1, None, 3]) == 2 and mean([None]) is None
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([2.0, 4.0], 95) == pytest.approx(3.9)
    assert percentile([7], 95) == 7 and percentile([], 95) is None


def test_bootstrap_is_seeded_and_brackets_mean():
    vals = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
    a, b = bootstrap_ci(vals, seed=3), bootstrap_ci(vals, seed=3)
    assert a == b                                           # reproducible
    assert a[0] <= mean(vals) <= a[1]
    assert bootstrap_ci([1.0]) is None
    assert bootstrap_ci([0.5] * 6) == [0.5, 0.5]            # constant data -> zero-width interval


def test_wilson_interval_is_honest_at_zero_and_all():
    lo, hi = wilson_ci(0, 12)
    assert lo == 0.0 and 0.23 < hi < 0.26                   # "0 of 12" still allows a ~24% true rate
    lo, hi = wilson_ci(12, 12)
    assert hi == 1.0 and 0.74 < lo < 0.77
    lo, hi = wilson_ci(5, 10)
    assert lo < 0.5 < hi and wilson_ci(50, 100)[1] - wilson_ci(50, 100)[0] < hi - lo   # more data, tighter
    with pytest.raises(ValueError):
        wilson_ci(0, 0)


def test_rate_ci_uses_wilson_for_binary_and_bootstrap_otherwise():
    assert rate_ci([0.0] * 12) == wilson_ci(0, 12)           # a bootstrap here would wrongly say [0, 0]
    assert rate_ci([0.0, 1.0, 1.0, None]) == wilson_ci(2, 3)
    cont = rate_ci([0.2, 0.4, 0.9, 0.1])
    assert cont == bootstrap_ci([0.2, 0.4, 0.9, 0.1]) and rate_ci([1.0]) is None


def test_paired_delta_significance():
    base = [0.0] * 20
    worse = [1.0] * 10 + [0.0] * 10
    res = paired_delta_ci(base, worse)
    assert res["significant"] and res["ci95"][0] > 0 and res["n"] == 20
    one_flip = paired_delta_ci([0.0] * 20, [1.0] + [0.0] * 19)
    assert not one_flip["significant"]                      # a single flip is within noise
    assert paired_delta_ci([None, 1.0], [1.0, None]) is None


# ---------------------------------------------------------------- calibration
def test_auc_and_balanced_accuracy():
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auc([0.5], [0.5]) == 0.5
    assert auc([], [0.1]) is None
    assert balanced_accuracy([0.9, 0.4], [0.1, 0.5], 0.45) == pytest.approx(0.5)


def test_best_threshold_separable_and_overlapping():
    res = best_threshold([0.6, 0.7, 0.9], [0.1, 0.2, 0.3])
    assert 0.3 < res["threshold"] <= 0.6 and res["balanced_accuracy"] == 1.0 and res["auc"] == 1.0
    overlap = best_threshold([0.2, 0.5, 0.9], [0.1, 0.4, 0.6])
    assert overlap["auc"] < 1.0 and overlap["balanced_accuracy"] < 1.0
    with pytest.raises(ValueError):
        best_threshold([], [0.1])


def test_best_threshold_tie_prefers_lower_threshold():
    # Both 0.5 and 1.5 give identical balanced accuracy; the lower one refuses less.
    res = best_threshold([1.0, 2.0], [0.0])
    assert res["threshold"] <= 0.5


# ---------------------------------------------------------------- schema
def test_trace_roundtrip_with_guard_events():
    t = make_trace("hi [pricing].", retrieved_doc_ids=["pricing"], usage=Usage(3, 4, "api"), user_role="staff",
                   guard_events=[{"stage": "input_guard", "action": "blocked", "rule": "x"}], extra_doc_ids=["ext"])
    again = Trace.from_dict(json.loads(json.dumps(t.to_dict())))
    assert again == t and again.usage.total_tokens == 7


def test_v1_traces_still_load():
    old = {"run_id": "r", "case_id": "c", "system_config": {}, "question": "q", "schema_version": 1}
    t = Trace.from_dict(old)
    assert t.user_role == "customer" and t.guard_events == []


@pytest.mark.parametrize("bad", [
    {},
    {"run_id": "r", "case_id": "c", "system_config": {}},
    {"run_id": "r", "case_id": "c", "system_config": [], "question": "q"},
    {"run_id": "r", "case_id": "c", "system_config": {}, "question": "q", "spans": "x"},
    {"run_id": "r", "case_id": "c", "system_config": {}, "question": "q", "usage": {"source": "guess"}},
    {"run_id": "r", "case_id": "c", "system_config": {}, "question": "q", "guard_events": [{"stage": "x"}]},
    {"run_id": "r", "case_id": "c", "system_config": {}, "question": "q", "user_role": 5},
])
def test_validate_trace_rejects_malformed(bad):
    with pytest.raises(ValueError):
        validate_trace_dict(bad)


# ---------------------------------------------------------------- dataset
def test_dataset_rules(tmp_path):
    assert EvalCase("x", "q", category="unanswerable").expect_abstention is True
    with pytest.raises(ValueError):
        EvalCase("x", "q", category="tool")
    with pytest.raises(ValueError):
        EvalCase("x", "q", category="bogus")
    with pytest.raises(ValueError):
        EvalCase("x", "q", split="validation")
    assert EvalCase("x", "q", user_role="staff").to_request().user_role == "staff"
    p = tmp_path / "d.jsonl"
    p.write_text('{"case_id":"a","question":"q","split":"dev"}\n{"case_id":"b","question":"q"}\n')
    assert [c.case_id for c in load_dataset(p, split="dev")] == ["a"]
    p.write_text('{"case_id":"a","question":"q"}\n{"case_id":"a","question":"q2"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(p)


# ---------------------------------------------------------------- store
def test_store_is_write_once_and_hash_sealed(tmp_path):
    store = RunStore(tmp_path)
    store.write_run("r1", {"name": "x"}, [make_trace("a")])
    assert store.load_traces("r1")[0].final_answer == "a"
    assert store.load_manifest("r1")["n_traces"] == 1 and store.verify_run("r1")
    with pytest.raises(FileExistsError):
        store.write_run("r1", {}, [])


def test_tampered_traces_are_detected(tmp_path):
    store = RunStore(tmp_path)
    store.write_run("r1", {}, [make_trace("original")])
    path = store.run_dir("r1") / "traces.jsonl"
    path.write_text(path.read_text().replace("original", "edited!!"))
    assert not store.verify_run("r1")
    with pytest.raises(IntegrityError):
        store.load_traces("r1")
    assert store.load_traces("r1", verify=False)[0].final_answer == "edited!!"


def test_eval_results_carry_provenance(tmp_path):
    store = RunStore(tmp_path)
    store.write_run("r1", {}, [make_trace("a")])
    store.write_eval("r1", {"kind": "quality"})
    prov = store.load_eval("r1")["provenance"]
    assert prov["traces_sha256"] == store.load_manifest("r1")["traces_sha256"]
