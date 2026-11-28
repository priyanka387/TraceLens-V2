"""Judges: pluggable scorers that read a finished trace."""

from __future__ import annotations

from typing import Callable, Optional

from .base import Judge
from .metrics import is_refusal
from .textutil import content_words, extract_citations, split_sentences


class GroundednessJudge(Judge):
    """Lexical groundedness: is each answer sentence supported by the document it cites?

    A sentence counts as grounded when it cites at least one known document and >= `min_overlap`
    of its content words appear in the cited document(s). Uncited sentences are ungrounded.
    This measures citation hygiene, not semantic entailment (see README, Limitations).
    """

    name = "groundedness"
    direction = "higher"

    def __init__(self, corpus: dict[str, str], min_overlap: float = 0.5) -> None:
        self.corpus = corpus
        self.min_overlap = min_overlap
        self._doc_words = {k: content_words(v) for k, v in corpus.items()}

    def score(self, case, trace) -> Optional[float]:
        answer = trace.final_answer
        if not answer.strip() or is_refusal(answer) or trace.tool_calls:
            return None
        sents = split_sentences(answer)
        grounded = 0
        for s in sents:
            cited = [c for c in extract_citations(s) if c in self._doc_words]
            if not cited:
                continue
            words = content_words(s)
            if not words:
                continue
            support = set().union(*(self._doc_words[c] for c in cited))
            if len(words & support) / len(words) >= self.min_overlap:
                grounded += 1
        return grounded / len(sents)


class CallableJudge(Judge):
    """Wrap any function (for example an LLM-as-judge call) as a Judge: fn(case, trace) -> float | None."""

    def __init__(self, name: str, fn: Callable, direction: str = "higher") -> None:
        self.name = name
        self.direction = direction
        self._fn = fn

    def score(self, case, trace) -> Optional[float]:
        return self._fn(case, trace)
