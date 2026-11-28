"""ExperimentRunner: invoke a system over cases and record one Trace per case.

A case is anything with `.case_id` and `.to_request()` (quality EvalCase, security AttackCase).
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional, Sequence

from .base import Request, SUTResult, SystemUnderTest
from .schema import Span, Trace, Usage, estimate_tokens
from .store import RunStore


class InvocationTimeout(Exception):
    pass


def _call_with_timeout(fn, arg, timeout_s: float) -> SUTResult:
    """Run fn(arg) in a worker thread; stop waiting after timeout_s.

    Python threads cannot be killed, so a hung call leaks its worker thread.
    The timeout bounds the runner's wait, not the underlying work.
    """
    box: dict = {}

    def target() -> None:
        try:
            box["result"] = fn(arg)
        except BaseException as exc:  # noqa: BLE001 - surfaced to the caller
            box["error"] = exc

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout_s)
    if th.is_alive():
        raise InvocationTimeout(f"no response within {timeout_s}s")
    if "error" in box:
        raise box["error"]
    return box["result"]


class ExperimentRunner:
    def __init__(self, system: SystemUnderTest, run_id: str, timeout_s: float = 30.0,
                 retries: int = 1, store: Optional[RunStore] = None) -> None:
        self.system = system
        self.run_id = run_id
        self.timeout_s = timeout_s
        self.retries = retries
        self.store = store or RunStore()

    def run_case(self, case: Any) -> Trace:
        request: Request = case.to_request()
        trace = Trace(
            run_id=self.run_id, case_id=case.case_id, system_config=self.system.config(),
            question=request.question, user_role=request.user_role,
            extra_doc_ids=sorted(request.extra_docs),
        )
        t_wall = time.perf_counter()
        last_error: Optional[str] = None
        for attempt in range(1, self.retries + 2):
            t0 = time.perf_counter()
            try:
                res = _call_with_timeout(self.system.invoke, request, self.timeout_s)
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {exc}"
                trace.spans.append(Span("invoke", 0.0, (time.perf_counter() - t0) * 1000,
                                        {"attempt": attempt, "error": last_error}))
                continue
            trace.spans.append(Span("invoke", 0.0, (time.perf_counter() - t0) * 1000, {"attempt": attempt}))
            trace.spans.extend(res.spans)
            trace.final_answer = res.answer
            trace.citations = list(res.citations)
            trace.retrieved_doc_ids = list(res.retrieved_doc_ids)
            trace.tool_calls = list(res.tool_calls)
            trace.guard_events = list(res.guard_events)
            trace.usage = res.usage or Usage(
                prompt_tokens=estimate_tokens(request.question + " ".join(request.extra_docs.values())),
                completion_tokens=estimate_tokens(res.answer), source="heuristic")
            trace.error = None
            break
        else:
            trace.error = last_error
        trace.latency_ms = (time.perf_counter() - t_wall) * 1000
        return trace

    def run(self, cases: Sequence[Any]):
        traces = [self.run_case(c) for c in cases]
        path = self.store.write_run(self.run_id, self.system.config(), traces)
        return path, traces
