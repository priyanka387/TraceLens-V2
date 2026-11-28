"""Choosing a refusal threshold on a dev split, and measuring how separable answerability is.

Tune on `dev`, report on `test`. Tuning and reporting on the same cases overstates quality.
"""

from __future__ import annotations

from typing import Optional, Sequence


def auc(pos: Sequence[float], neg: Sequence[float]) -> Optional[float]:
    """P(score of a random answerable case > score of a random unanswerable one); ties count half.

    1.0 = a threshold separates them perfectly; 0.5 = retrieval score says nothing about answerability.
    """
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def balanced_accuracy(pos: Sequence[float], neg: Sequence[float], threshold: float) -> Optional[float]:
    """Answer when score >= threshold. Mean of (answerable answered) and (unanswerable refused)."""
    if not pos or not neg:
        return None
    tpr = sum(1 for p in pos if p >= threshold) / len(pos)
    tnr = sum(1 for n in neg if n < threshold) / len(neg)
    return (tpr + tnr) / 2


def best_threshold(pos: Sequence[float], neg: Sequence[float]) -> dict:
    """Threshold maximizing balanced accuracy. Candidates sit midway between observed scores
    (more robust than a threshold equal to one sample). Ties go to the LOWER threshold so the
    system refuses less often."""
    if not pos or not neg:
        raise ValueError("need at least one answerable and one unanswerable score")
    u = sorted(set(pos) | set(neg))
    candidates = [0.0] + [(u[i - 1] + u[i]) / 2 for i in range(1, len(u))] + [u[-1] + 1e-6]
    best_t, best_b = candidates[0], -1.0
    for t in candidates:
        b = balanced_accuracy(pos, neg, t)
        if b is not None and b > best_b + 1e-12:
            best_t, best_b = t, b
    return {"threshold": best_t, "balanced_accuracy": best_b, "auc": auc(pos, neg),
            "n_answerable": len(pos), "n_unanswerable": len(neg)}
