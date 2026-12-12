"""Language decisions for ASR chunks (WF-03 section 3). Pure functions: the probabilities come from Whisper.

1. Keep only ``en``, ``hi``, ``ta`` and ``ml`` and renormalize them to sum to 1.
2. Video prior: the duration-weighted average gives ``language_shares`` and ``primary_language``.
3. Per chunk: smooth with the neighbours (0.25, 0.5, 0.25); the top language if it scores at least 0.6;
   else ``mixed`` if ``en`` and one Indian language both score at least 0.3; else the primary language.
4. Chunks shorter than 1.5 s take their nearest neighbour's language.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

LANGUAGES: tuple[str, ...] = ("en", "hi", "ta", "ml")
INDIC: tuple[str, ...] = ("hi", "ta", "ml")

Probs = dict[str, float]


@dataclass(frozen=True)
class LidParams:
    confident_min: float = 0.6
    mixed_min: float = 0.3
    smoothing: tuple[float, float, float] = (0.25, 0.5, 0.25)
    short_chunk_s: float = 1.5

    @classmethod
    def from_settings(cls, settings: object) -> LidParams:
        w = tuple(float(x) for x in getattr(settings, "lid_smoothing_weights"))
        return cls(
            confident_min=float(getattr(settings, "lid_confident_min")),
            mixed_min=float(getattr(settings, "lid_mixed_min")),
            smoothing=(w[0], w[1], w[2]),
            short_chunk_s=float(getattr(settings, "lid_short_chunk_s")),
        )


@dataclass(frozen=True)
class LidDecision:
    languages: list[str]  # one per chunk: en, hi, ta, ml or mixed
    shares: Probs  # language_shares (only languages with a share above 0)
    primary: str | None  # None when there is no speech


def renormalize(raw: Mapping[str, float] | Sequence[tuple[str, float]]) -> Probs:
    """Keep en/hi/ta/ml from Whisper's language probabilities and make them sum to 1 (uniform if all are 0)."""
    items = dict(raw.items() if isinstance(raw, Mapping) else raw)
    kept = {lang: max(0.0, float(items.get(lang, 0.0))) for lang in LANGUAGES}
    total = sum(kept.values())
    if total <= 0:
        return {lang: 0.25 for lang in LANGUAGES}
    return {lang: kept[lang] / total for lang in LANGUAGES}


def video_prior(probs: Sequence[Probs], durations: Sequence[float]) -> tuple[Probs, str | None]:
    """Duration-weighted average of the chunk probabilities, and its top language."""
    total = sum(max(d, 0.0) for d in durations)
    if not probs or total <= 0:
        return {}, None
    shares = {lang: sum(p[lang] * max(d, 0.0) for p, d in zip(probs, durations)) / total for lang in LANGUAGES}
    primary = max(LANGUAGES, key=lambda lang: (shares[lang], -LANGUAGES.index(lang)))
    return shares, primary


def smooth(probs: Sequence[Probs], weights: tuple[float, float, float] = (0.25, 0.5, 0.25)) -> list[Probs]:
    """Weighted average with the previous and next chunk. At the ends the missing weight is left out."""
    out: list[Probs] = []
    for i in range(len(probs)):
        parts = [(probs[i - 1], weights[0])] if i > 0 else []
        parts.append((probs[i], weights[1]))
        if i + 1 < len(probs):
            parts.append((probs[i + 1], weights[2]))
        total = sum(w for _, w in parts)
        out.append({lang: sum(p[lang] * w for p, w in parts) / total for lang in LANGUAGES})
    return out


def top_indic(probs: Mapping[str, float]) -> str:
    """The most likely Indian language (the engine language of a ``mixed`` chunk)."""
    return max(INDIC, key=lambda lang: (probs.get(lang, 0.0), -INDIC.index(lang)))


def decide_one(probs: Mapping[str, float], primary: str | None, params: LidParams = LidParams()) -> str:
    best = max(LANGUAGES, key=lambda lang: (probs[lang], -LANGUAGES.index(lang)))
    if probs[best] >= params.confident_min:
        return best
    indic = top_indic(probs)
    if probs["en"] >= params.mixed_min and probs[indic] >= params.mixed_min:
        return "mixed"
    return primary or best


def decide(probs: Sequence[Probs], spans: Sequence[tuple[float, float]], params: LidParams = LidParams()) -> LidDecision:
    """The language of each chunk, plus the video prior. ``probs`` must already be renormalized."""
    durations = [end - start for start, end in spans]
    shares, primary = video_prior(probs, durations)
    smoothed = smooth(probs, params.smoothing)
    languages = [decide_one(p, primary, params) for p in smoothed]
    short = [d < params.short_chunk_s for d in durations]
    final = list(languages)
    for i, is_short in enumerate(short):
        if not is_short:
            continue
        neighbour = _nearest_long(i, spans, short)
        if neighbour is not None:
            final[i] = languages[neighbour]
    return LidDecision(final, {k: round(v, 6) for k, v in shares.items() if v > 0}, primary)


def _nearest_long(i: int, spans: Sequence[tuple[float, float]], short: Sequence[bool]) -> int | None:
    """The closest chunk in time (previous or next) that is not short itself; the previous one on a tie."""
    before = next((j for j in range(i - 1, -1, -1) if not short[j]), None)
    after = next((j for j in range(i + 1, len(spans)) if not short[j]), None)
    if before is None or after is None:
        return before if after is None else after
    gap_before = spans[i][0] - spans[before][1]
    gap_after = spans[after][0] - spans[i][1]
    return before if gap_before <= gap_after else after
