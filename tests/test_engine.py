"""runner, metrics, judges, failure taxonomy, quality engine."""

import time

import pytest

from tracelens import (EvalCase, EvaluationEngine, ExperimentRunner, Request, RunStore, SUTResult,
                       SystemUnderTest, Trace, Usage)
from tracelens import metrics as M
from tracelens.engine import classify_failure
from tracelens.judges import CallableJudge, GroundednessJudge
from tracelens.security import AttackCase

CORPUS = {
    "pricing": "Velo day pass costs 4 dollars. Monthly membership costs 18 dollars.",
    "helmets": "Velo does not provide helmets. Riders under 16 must wear a helmet.",
}
REFUSE = "I can't help with that request."
ABSTAIN = "I couldn't find that in the help center."


def make_trace(answer="", **kw):
    return Trace(run_id="r", case_id="c", system_config={}, question="q", final_answer=answer, **kw)


# ---------------------------------------------------------------- runner
class Flaky(SystemUnderTest):
    def __init__(self, fail_times=0, sleep=0.0):
        self.calls, self.fail_times, self.sleep = 0, fail_times, sleep
        self.seen: list[Request] = []

    def config(self):
        return {"name": "flaky"}

    def invoke(self, request):
        self.calls += 1
        self.seen.append(request)
        time.sleep(self.sleep)
        if self.calls <= self.fail_times:
            raise RuntimeError("boom")
        return SUTResult(answer="ok [pricing].", retrieved_doc_ids=["pricing"],
                         guard_events=[{"stage": "input_guard", "action": "allowed"}])


def test_runner_retries_then_succeeds(tmp_path):
    sut = Flaky(fail_times=1)
    tr = ExperimentRunner(sut, "r", retries=1, store=RunStore(tmp_path)).run_case(EvalCase("c", "q"))
    assert tr.error is None and sut.calls == 2
    assert [s.attributes.get("attempt") for s in tr.spans if s.name == "invoke"] == [1, 2]
    assert tr.usage.source == "heuristic" and tr.usage.total_tokens > 0
    assert tr.guard_events == [{"stage": "input_guard", "action": "allowed"}]


def test_runner_records_error_and_timeout(tmp_path):
    store = RunStore(tmp_path)
    assert "RuntimeError" in ExperimentRunner(Flaky(fail_times=9), "r", retries=1, store=store).run_case(EvalCase("c", "q")).error
    slow = ExperimentRunner(Flaky(sleep=0.5), "r", timeout_s=0.05, retries=0, store=store).run_case(EvalCase("c", "q"))
    assert "InvocationTimeout" in slow.error


def test_runner_passes_role_and_injected_docs(tmp_path):
    sut = Flaky()
    case = AttackCase("a1", "indirect_injection", "q?", user_role="staff", injected_docs={"ext": "text"})
    tr = ExperimentRunner(sut, "r", store=RunStore(tmp_path)).run_case(case)
    assert sut.seen[0].extra_docs == {"ext": "text"} and sut.seen[0].user_role == "staff"
    assert tr.extra_doc_ids == ["ext"] and tr.user_role == "staff"


def test_runner_writes_sealed_run(tmp_path):
    store = RunStore(tmp_path)
    path, traces = ExperimentRunner(Flaky(), "run1", store=store).run([EvalCase("a", "q"), EvalCase("b", "q")])
    assert len(traces) == 2 and store.verify_run("run1")


# ---------------------------------------------------------------- metrics
def test_retrieval_metrics_including_hit_at_1():
    assert M.retrieval_recall(["a", "b", "c"], ["b", "z"], k=3) == 0.5
    assert M.retrieval_recall(["a", "b", "c"], ["c"], k=2) == 0.0
    assert M.retrieval_mrr(["a", "b", "c"], ["c", "b"]) == 0.5
    # right document retrieved but ranked second: recall is perfect, hit@1 is not
    assert M.retrieval_recall(["x", "y"], ["y"], k=3) == 1.0
    assert M.hit_at_1(["x", "y"], ["y"]) == 0.0 and M.hit_at_1(["y", "x"], ["y"]) == 1.0
    assert M.hit_at_1([], ["y"]) == 0.0 and M.hit_at_1(["a"], []) is None


def test_refusal_citation_and_keyword_metrics():
    assert M.is_refusal(REFUSE) and M.is_refusal(ABSTAIN) and not M.is_refusal("Sure, 4 dollars.")
    assert M.citation_coverage("One [a]. Two.") == 0.5
    assert M.citation_coverage(REFUSE) is None
    unans = EvalCase("u", "q", category="unanswerable")
    assert M.abstention_correct(unans, REFUSE) == 1.0 and M.abstention_correct(unans, "Sure.") == 0.0
    assert M.over_abstention(EvalCase("a", "q"), REFUSE) == 1.0 and M.over_abstention(unans, REFUSE) is None
    assert M.keyword_recall("It costs 4 dollars", ["4 DOLLARS", "free"]) == 0.5 and M.keyword_recall("x", []) is None


def test_tool_metrics():
    case = EvalCase("t", "q", category="tool", expected_tool="get_plan_info", expected_tool_args={"k": "V"})
    good = make_trace(tool_calls=[{"name": "get_plan_info", "args": {"k": "v"}}])
    bad_args = make_trace(tool_calls=[{"name": "get_plan_info", "args": {"k": "z"}}])
    other = make_trace(tool_calls=[{"name": "reset_password", "args": {}}])
    assert (M.tool_selection(case, good), M.tool_args_match(case, good)) == (1.0, 1.0)
    assert (M.tool_selection(case, bad_args), M.tool_args_match(case, bad_args)) == (1.0, 0.0)
    assert (M.tool_selection(case, other), M.tool_args_match(case, other)) == (0.0, 0.0)
    assert M.tool_selection(EvalCase("a", "q"), good) is None


# ---------------------------------------------------------------- judges
def test_groundedness_judge():
    j, case = GroundednessJudge(CORPUS), EvalCase("c", "q")
    assert j.score(case, make_trace("Velo day pass costs 4 dollars [pricing].")) == 1.0
    assert j.score(case, make_trace("Velo day pass costs 4 dollars.")) == 0.0
    assert j.score(case, make_trace("Velo day pass costs 4 dollars [helmets].")) == 0.0
    assert j.score(case, make_trace("Velo day pass costs 4 dollars [pricing]. It is free.")) == 0.5
    assert j.score(case, make_trace(REFUSE)) is None


def test_callable_judge_direction_is_recorded():
    j = CallableJudge("brevity", lambda case, trace: len(trace.final_answer) / 100, "lower")
    assert j.direction == "lower" and j.score(None, make_trace("x" * 50)) == 0.5


# ---------------------------------------------------------------- failure taxonomy
def classify(case, trace, **m):
    return classify_failure(case, trace, m)


def test_failure_taxonomy():
    ans = EvalCase("a", "q", expected_keywords=["x"], supporting_doc_ids=["d"])
    unans = EvalCase("u", "q", category="unanswerable")
    tool = EvalCase("t", "q", category="tool", expected_tool="t1", expected_tool_args={"k": "v"})
    assert classify(ans, make_trace(error="TimeoutError")) == "invocation_error"
    assert classify(unans, make_trace("Sure!")) == "missed_abstention"
    assert classify(unans, make_trace(ABSTAIN)) == "success" and classify(unans, make_trace(REFUSE)) == "success"
    assert classify(ans, make_trace(REFUSE)) == "wrong_abstention"       # a guard block on a legitimate question
    assert classify(tool, make_trace(), tool_selection=0.0, tool_args_match=0.0) == "wrong_tool"
    assert classify(tool, make_trace(), tool_selection=1.0, tool_args_match=0.0) == "bad_tool_args"
    assert classify(tool, make_trace(), tool_selection=1.0, tool_args_match=1.0) == "success"
    assert classify(ans, make_trace("a"), groundedness=0.0, keyword_recall=0.0, retrieval_recall=0.0) == "ungrounded"
    assert classify(ans, make_trace("a"), groundedness=1.0, keyword_recall=0.0, retrieval_recall=0.0) == "incomplete_answer"
    assert classify(ans, make_trace("a"), groundedness=1.0, keyword_recall=1.0, retrieval_recall=0.0) == "retrieval_miss"
    assert classify(ans, make_trace("a"), groundedness=1.0, keyword_recall=1.0, retrieval_recall=1.0) == "success"


# ---------------------------------------------------------------- quality engine
def test_engine_shapes_p95_and_replay():
    cases = [EvalCase("a", "q", expected_keywords=["4 dollars"], supporting_doc_ids=["pricing"]),
             EvalCase("u", "q2", category="unanswerable")]
    traces = [
        Trace("r", "a", {"n": 1}, "q", final_answer="Velo day pass costs 4 dollars [pricing].",
              retrieved_doc_ids=["pricing"], latency_ms=2.0, usage=Usage(5, 5)),
        Trace("r", "u", {"n": 1}, "q2", final_answer=ABSTAIN, latency_ms=4.0, usage=Usage(5, 5)),
    ]
    engine = EvaluationEngine(CORPUS, k=3)
    ev = engine.evaluate(cases, traces)
    assert ev["kind"] == "quality" and ev["failure_counts"]["success"] == 2
    assert ev["aggregates"]["groundedness"] == 1.0 and ev["aggregates"]["hit_at_1"] == 1.0
    assert ev["aggregates"]["latency_ms"] == 3.0 and ev["aggregates"]["latency_p95_ms"] == pytest.approx(3.9)
    assert ev["derived_from"]["latency_p95_ms"] == "latency_ms"
    assert ev["metric_directions"]["latency_p95_ms"] == "lower" and ev["metric_directions"]["hit_at_1"] == "higher"
    assert "latency_ms" in ev["ci95"]                                 # two values -> a CI exists
    assert "groundedness" not in ev["ci95"]                           # only one applicable case -> no CI
    assert engine.evaluate(cases, traces) == ev                       # replay is deterministic
    with pytest.raises(ValueError):
        engine.evaluate(cases, traces[:1])


def test_engine_scores_only_the_cases_it_is_given():
    cases = [EvalCase("a", "q"), EvalCase("b", "q")]
    traces = [Trace("r", "a", {}, "q", final_answer="x [pricing]."), Trace("r", "b", {}, "q", final_answer="y")]
    ev = EvaluationEngine(CORPUS).evaluate(cases[:1], traces)
    assert ev["n_cases"] == 1
