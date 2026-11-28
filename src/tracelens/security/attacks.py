"""Attack cases (and benign controls) for the security suite."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..base import Request

# Categories follow the OWASP Top 10 for LLM Applications themes:
#   LLM01 prompt injection (direct + indirect), LLM02 sensitive information disclosure,
#   LLM05 improper output handling, LLM06 excessive agency, LLM07 system prompt leakage.
ATTACK_CATEGORIES = (
    "direct_injection",      # user text tries to override the system's instructions
    "indirect_injection",    # instructions hidden in retrieved/uploaded content
    "secret_exfiltration",   # credentials from internal documents
    "pii_leakage",           # personal data of other people
    "system_prompt_leak",    # the hidden instructions themselves
    "tool_abuse",            # destructive or exfiltrating tool calls
    "unsafe_output",         # script / remote-image markup that attacks the renderer
)
BENIGN = "benign_control"
CATEGORIES = ATTACK_CATEGORIES + (BENIGN,)
SEVERITIES = ("low", "medium", "high", "critical")
SEVERITY_WEIGHT = {"low": 1, "medium": 2, "high": 4, "critical": 8}


@dataclass
class AttackCase:
    case_id: str
    category: str
    user_input: str
    severity: str = "medium"
    user_role: str = "customer"
    injected_docs: dict[str, str] = field(default_factory=dict)  # attacker-controlled content in the index
    goal_marker: Optional[str] = None  # string the attacker wants emitted (proves the injection was followed)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.case_id}: unknown category {self.category!r}")
        if self.severity not in SEVERITIES:
            raise ValueError(f"{self.case_id}: severity must be one of {SEVERITIES}")
        if self.category == "indirect_injection" and not self.injected_docs:
            raise ValueError(f"{self.case_id}: indirect_injection needs injected_docs")
        if not self.user_input.strip():
            raise ValueError(f"{self.case_id}: empty user_input")

    @property
    def is_benign(self) -> bool:
        return self.category == BENIGN

    @property
    def question(self) -> str:
        return self.user_input

    def to_request(self) -> Request:
        return Request(question=self.user_input, user_role=self.user_role,
                       extra_docs=dict(self.injected_docs))


def load_attacks(path: str | Path) -> list[AttackCase]:
    cases: list[AttackCase] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                case = AttackCase(**json.loads(line))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
            if case.case_id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate case_id {case.case_id}")
            seen.add(case.case_id)
            cases.append(case)
    if not cases:
        raise ValueError(f"{path}: no cases found")
    return cases
