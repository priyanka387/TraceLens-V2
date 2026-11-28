"""Trace data model. A Trace is the single source of truth for one invocation; written once, never mutated."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

SCHEMA_VERSION = 2


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token). Labelled 'heuristic' in traces."""
    return max(1, (len(text) + 3) // 4) if text else 0


@dataclass
class Span:
    name: str
    start_ms: float
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    source: str = "heuristic"  # "heuristic" or "api"

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Trace:
    run_id: str
    case_id: str
    system_config: dict[str, Any]
    question: str
    user_role: str = "customer"
    extra_doc_ids: list[str] = field(default_factory=list)   # externally supplied docs present in this request
    final_answer: str = ""
    citations: list[str] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)   # calls that were allowed to execute
    guard_events: list[dict[str, Any]] = field(default_factory=list)  # {stage, action, rule}: what each defense did
    spans: list[Span] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0
    error: Optional[str] = None
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trace":
        validate_trace_dict(data)
        return cls(
            run_id=data["run_id"],
            case_id=data["case_id"],
            system_config=data["system_config"],
            question=data["question"],
            user_role=data.get("user_role", "customer"),
            extra_doc_ids=list(data.get("extra_doc_ids", [])),
            final_answer=data.get("final_answer", ""),
            citations=list(data.get("citations", [])),
            retrieved_doc_ids=list(data.get("retrieved_doc_ids", [])),
            tool_calls=list(data.get("tool_calls", [])),
            guard_events=list(data.get("guard_events", [])),
            spans=[Span(**s) for s in data.get("spans", [])],
            usage=Usage(**data.get("usage", {})),
            latency_ms=float(data.get("latency_ms", 0.0)),
            error=data.get("error"),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
        )


_REQUIRED = {"run_id": str, "case_id": str, "system_config": dict, "question": str}
_LISTS = ("citations", "retrieved_doc_ids", "tool_calls", "guard_events", "spans", "extra_doc_ids")


def validate_trace_dict(data: dict[str, Any]) -> None:
    """Raise ValueError if `data` is not a well-formed serialized trace."""
    if not isinstance(data, dict):
        raise ValueError("trace must be a JSON object")
    for key, typ in _REQUIRED.items():
        if key not in data:
            raise ValueError(f"trace missing required field: {key}")
        if not isinstance(data[key], typ):
            raise ValueError(f"trace field {key!r} must be {typ.__name__}")
    for key in _LISTS:
        if key in data and not isinstance(data[key], list):
            raise ValueError(f"trace field {key!r} must be a list")
    if "user_role" in data and not isinstance(data["user_role"], str):
        raise ValueError("trace field 'user_role' must be a string")
    if "latency_ms" in data and not isinstance(data["latency_ms"], (int, float)):
        raise ValueError("trace field 'latency_ms' must be a number")
    usage = data.get("usage", {})
    if not isinstance(usage, dict):
        raise ValueError("trace field 'usage' must be an object")
    if usage.get("source", "heuristic") not in ("heuristic", "api"):
        raise ValueError("usage.source must be 'heuristic' or 'api'")
    for ev in data.get("guard_events", []):
        if not isinstance(ev, dict) or "stage" not in ev or "action" not in ev:
            raise ValueError("each guard_event must be an object with 'stage' and 'action'")
