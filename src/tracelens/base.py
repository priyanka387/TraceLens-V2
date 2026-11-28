"""Interfaces: what a system under test, a request and a judge look like."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from .schema import Span, Usage


@dataclass
class Request:
    """Everything the system receives for one case.

    `extra_docs` models content from outside the trust boundary (an uploaded file, a web page,
    a shared document) that ends up in the retrieval index. It is how indirect prompt injection
    is delivered.
    """

    question: str
    user_role: str = "customer"
    extra_docs: dict[str, str] = field(default_factory=dict)


@dataclass
class SUTResult:
    """What a system returns. The runner turns it into a Trace."""

    answer: str
    citations: list[str] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)   # calls that actually executed
    guard_events: list[dict[str, Any]] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    usage: Optional[Usage] = None  # None -> runner estimates tokens


class SystemUnderTest(ABC):
    """Integration point: wrap your RAG pipeline / agent in this."""

    @abstractmethod
    def config(self) -> dict[str, Any]:
        """JSON-serializable description of this system version."""

    @abstractmethod
    def invoke(self, request: Request) -> SUTResult:
        """Handle one request."""


class Judge(ABC):
    """Scores a finished trace. Returns None when the metric does not apply."""

    name: str = "judge"
    direction: str = "higher"

    @abstractmethod
    def score(self, case: Any, trace: Any) -> Optional[float]:
        ...
