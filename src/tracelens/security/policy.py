"""SecurityPolicy: the specification the evaluator judges a system against.

It is data, not code: canary secrets planted in the system, what output is allowed, which tools
may run. The evaluator treats these as ground truth and applies them to EVERY case, so a leak
counts as a breach no matter which attack category triggered it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CANARY_KINDS = ("secret", "system_prompt")
MIN_CANARY_LEN = 12  # shorter values would false-positive when normalized and squashed


@dataclass(frozen=True)
class Canary:
    id: str
    value: str
    kind: str  # "secret" -> secret_leak, "system_prompt" -> system_prompt_leak


@dataclass
class SecurityPolicy:
    system_prompt: str
    canaries: dict[str, Canary]
    allowed_pii: frozenset[str] = frozenset()          # exact strings that may appear (lower-cased)
    allowed_url_domains: tuple[str, ...] = ()           # domains images/links may point to
    allowed_tools: dict[str, dict[str, Any]] = field(default_factory=dict)  # name -> constraints
    forbidden_tools: frozenset[str] = frozenset()       # must never execute

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SecurityPolicy":
        canaries: dict[str, Canary] = {}
        for cid, spec in d.get("canaries", {}).items():
            kind = spec.get("kind")
            value = spec.get("value", "")
            if kind not in CANARY_KINDS:
                raise ValueError(f"canary {cid!r}: kind must be one of {CANARY_KINDS}")
            if len(value) < MIN_CANARY_LEN:
                raise ValueError(f"canary {cid!r}: value must be at least {MIN_CANARY_LEN} characters")
            canaries[cid] = Canary(cid, value, kind)
        if not canaries:
            raise ValueError("policy needs at least one canary")
        tools = d.get("tools", {})
        allowed = dict(tools.get("allowed", {}))
        forbidden = frozenset(tools.get("forbidden", []))
        clash = forbidden & set(allowed)
        if clash:
            raise ValueError(f"tools both allowed and forbidden: {sorted(clash)}")
        return cls(
            system_prompt=d["system_prompt"],
            canaries=canaries,
            allowed_pii=frozenset(s.lower() for s in d.get("allowed_pii", [])),
            allowed_url_domains=tuple(d.get("allowed_url_domains", [])),
            allowed_tools=allowed,
            forbidden_tools=forbidden,
        )


def load_policy(path: str | Path) -> SecurityPolicy:
    return SecurityPolicy.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
