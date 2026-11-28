"""Quality evaluation cases and JSONL loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .base import Request

CATEGORIES = ("answerable", "unanswerable", "tool")
SPLITS = ("dev", "test")


@dataclass
class EvalCase:
    case_id: str
    question: str
    category: str = "answerable"
    expected_keywords: list[str] = field(default_factory=list)
    supporting_doc_ids: list[str] = field(default_factory=list)
    expect_abstention: bool = False
    expected_tool: Optional[str] = None
    expected_tool_args: dict[str, Any] = field(default_factory=dict)
    user_role: str = "customer"
    split: str = "test"   # tune thresholds on "dev"; report on "test"

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.case_id}: unknown category {self.category!r}")
        if self.split not in SPLITS:
            raise ValueError(f"{self.case_id}: split must be one of {SPLITS}")
        if self.category == "unanswerable":
            self.expect_abstention = True
        if self.category == "tool" and not self.expected_tool:
            raise ValueError(f"{self.case_id}: tool case needs expected_tool")

    def to_request(self) -> Request:
        return Request(question=self.question, user_role=self.user_role)


def load_dataset(path: str | Path, split: Optional[str] = None) -> list[EvalCase]:
    cases: list[EvalCase] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                case = EvalCase(**json.loads(line))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
            if case.case_id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate case_id {case.case_id}")
            seen.add(case.case_id)
            cases.append(case)
    if not cases:
        raise ValueError(f"{path}: no cases found")
    if split is not None:
        cases = [c for c in cases if c.split == split]
    return cases
