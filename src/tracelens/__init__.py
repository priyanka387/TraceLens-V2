"""TraceLens: replayable quality and LLM-security evaluation with regression gating."""

__version__ = "0.2.0"

from .schema import Span, Trace, Usage, estimate_tokens, validate_trace_dict
from .base import Judge, Request, SUTResult, SystemUnderTest
from .dataset import EvalCase, load_dataset
from .runner import ExperimentRunner
from .store import IntegrityError, RunStore
from .engine import EvaluationEngine, FAILURE_CLASSES
from .compare import Thresholds, compare_runs

__all__ = [
    "Span", "Trace", "Usage", "estimate_tokens", "validate_trace_dict",
    "Judge", "Request", "SUTResult", "SystemUnderTest",
    "EvalCase", "load_dataset",
    "ExperimentRunner", "IntegrityError", "RunStore",
    "EvaluationEngine", "FAILURE_CLASSES",
    "Thresholds", "compare_runs",
]
