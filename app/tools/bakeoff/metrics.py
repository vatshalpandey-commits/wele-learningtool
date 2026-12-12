"""Scoring (WF-07 section 3): error rates, language-ID accuracy, retrieval and citation metrics."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from bakeoff.normalize import characters, cross_script_equal, edit_distance, words

HIT_WINDOW_S = 15.0
RECALL_K = 5


@dataclass(frozen=True)
class ErrorRate:
    errors: int
    reference_length: int

    @property
    def rate(self) -> float | None:
        return None if self.reference_length == 0 else self.errors / self.reference_length


def wer(reference: str, hypothesis: str, *, script_insensitive: bool = False) -> ErrorRate:
    ref, hyp = words(reference), words(hypothesis)
    return ErrorRate(edit_distance(ref, hyp, cross_script_equal if script_insensitive else None), len(ref))


def cer(reference: str, hypothesis: str) -> ErrorRate:
    ref, hyp = characters(reference), characters(hypothesis)
    return ErrorRate(edit_distance(ref, hyp), len(ref))


def pooled(rates: Sequence[ErrorRate]) -> float | None:
    """The error rate over several clips: total errors over total reference length (not a mean of rates)."""
    total = sum(r.reference_length for r in rates)
    return None if total == 0 else sum(r.errors for r in rates) / total


def relative_improvement(baseline: float | None, challenger: float | None) -> float | None:
    if baseline is None or challenger is None or baseline <= 0:
        return None
    return (baseline - challenger) / baseline


def language_id_accuracy(expected: str, detected: Sequence[str]) -> float | None:
    return None if not detected else sum(1 for d in detected if d == expected) / len(detected)


# Retrieval ------------------------------------------------------------------------------------------------

def overlaps(start: float, end: float, expected: Mapping[str, float], window: float = HIT_WINDOW_S) -> bool:
    """A record is a hit when its span overlaps the expected span, widened by ``window`` seconds on both sides."""
    return start <= expected["end"] + window and end >= expected["start"] - window


def first_hit_rank(spans: Sequence[tuple[float, float]], expected: Sequence[Mapping[str, float]]) -> int | None:
    """The 1-based rank of the first retrieved span that overlaps any expected span."""
    for rank, (start, end) in enumerate(spans, 1):
        if any(overlaps(start, end, e) for e in expected):
            return rank
    return None


@dataclass(frozen=True)
class RetrievalScore:
    recall_at_5: float | None
    mrr: float | None
    questions: int


def retrieval_score(ranks: Sequence[int | None]) -> RetrievalScore:
    if not ranks:
        return RetrievalScore(None, None, 0)
    recall = sum(1 for r in ranks if r is not None and r <= RECALL_K) / len(ranks)
    mrr = sum(1.0 / r for r in ranks if r is not None) / len(ranks)
    return RetrievalScore(round(recall, 4), round(mrr, 4), len(ranks))


def citation_correct(cited: Sequence[tuple[float, float]], expected: Sequence[Mapping[str, float]]) -> bool:
    """An answer is correct when at least one of its citations falls in the expected time ± 15 s."""
    return any(overlaps(s, e, x) for s, e in cited for x in expected)


def group_scores(rows: Sequence[Mapping[str, Any]], key: Callable[[Mapping[str, Any]], str]) -> dict[str, RetrievalScore]:
    """Recall@5 and MRR per group (a language pair). ``rows`` have a ``rank`` (int or None)."""
    groups: dict[str, list[int | None]] = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row["rank"])
    return {name: retrieval_score(ranks) for name, ranks in sorted(groups.items())}
