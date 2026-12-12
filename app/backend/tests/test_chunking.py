"""Chunking golden tests (WF-01 section 6) on synthetic transcripts with slide changes and language switches, the
language rules, and BGE-M3 on real weights (skipped when the model is not downloaded)."""

from __future__ import annotations

from typing import Any

import pytest
from indexing_fixtures import SEGMENTS

from wele.embedding.chunking import ChunkPolicy, cap_text, chunk_language_shares, chunk_segments, language_of

POLICY = ChunkPolicy()


def segs(rows: list[tuple[float, float, str, str, str]]) -> list[dict[str, Any]]:
    return [{"segment_id": f"s_{i:05d}", "start": s, "end": e, "language": lang, "text": text, "engine": engine}
            for i, (s, e, lang, text, engine) in enumerate(rows)]


def spans(chunks: list[list[int]], rows: list[dict[str, Any]]) -> list[tuple[float, float]]:
    return [(rows[c[0]]["start"], rows[c[-1]]["end"]) for c in chunks]


def even(n: int, *, lang: str = "en", text: str = "and so on", engine: str = "whisper", step: float = 5.0,
         length: float = 4.5, start: float = 0.0) -> list[tuple[float, float, str, str, str]]:
    return [(start + i * step, start + i * step + length, lang, text, engine) for i in range(n)]


def test_the_lecture_breaks_at_both_slide_changes() -> None:
    rows = segs(SEGMENTS)
    chunks = chunk_segments(rows, [0.0, 25.0, 60.0], POLICY)
    assert chunks == [[0, 1, 2, 3, 4], list(range(5, 12)), [12, 13, 14]]
    assert spans(chunks, rows) == [(0.0, 24.5), (25.5, 59.5), (61.0, 73.0)]


def test_without_slides_sentence_ends_are_preferred_near_the_target() -> None:
    rows = segs([(s, e, "en", "a full sentence." if i % 3 == 2 else "a phrase", "whisper") for i, (s, e, *_) in enumerate(even(24))])
    chunks = chunk_segments(rows, [], POLICY)
    assert spans(chunks, rows) == [(0.0, 29.5), (30.0, 59.5), (60.0, 89.5), (90.0, 119.5)]
    assert all(rows[c[-1]]["text"].endswith(".") for c in chunks)


def test_a_language_switch_breaks_when_nothing_better_is_there() -> None:
    rows = segs(even(6, text="no stop") + even(6, lang="ta", text="நிறுத்தம் இல்லை", engine="indicconformer", step=5.0, start=30.0,
                                               length=5.0))
    # IndicConformer output with no pause is not a sentence end: the en -> ta switch at 30 s is the best break.
    chunks = chunk_segments(rows, [], POLICY)
    assert spans(chunks, rows) == [(0.0, 29.5), (30.0, 60.0)]


def test_unpunctuated_indic_output_breaks_at_a_pause() -> None:
    rows = segs([(0.0, 9.0, "hi", "पहला", "indicconformer"), (9.1, 18.0, "hi", "दूसरा", "indicconformer"),
                 (18.8, 27.0, "hi", "तीसरा", "indicconformer"), (27.1, 36.0, "hi", "चौथा", "indicconformer"),
                 (36.1, 45.0, "hi", "पाँचवाँ", "indicconformer")])
    assert spans(chunk_segments(rows, [], POLICY), rows) == [(0.0, 18.0), (18.8, 45.0)]


def test_limits_long_silence_and_the_short_tail() -> None:
    # The 60 s limit: 15 segments of 5 s without a good break.
    rows = segs(even(15, text="no stop"))
    chunks = chunk_segments(rows, [], POLICY)
    assert all(rows[c[-1]]["end"] - rows[c[0]]["start"] <= 60 for c in chunks)
    # The 1,200-character limit.
    rows = segs(even(6, text="x" * 500))
    assert all(sum(len(rows[i]["text"]) for i in c) + len(c) - 1 <= 1200 for c in chunk_segments(rows, [], POLICY))
    # More than 20 s of silence always breaks, even for short chunks.
    rows = segs([(0.0, 4.0, "en", "Hi.", "whisper"), (30.0, 34.0, "en", "Again.", "whisper")])
    assert chunk_segments(rows, [], POLICY) == [[0], [1]]
    # A last chunk under 8 s merges into the one before.
    rows = segs(even(6, text="Sentence.") + [(31.0, 33.0, "en", "Bye.", "whisper")])
    assert chunk_segments(rows, [], POLICY)[-1][-1] == 6 and len(chunk_segments(rows, [], POLICY)) == 1
    # A segment longer than every limit is a chunk on its own; segments are never split.
    rows = segs([(0.0, 90.0, "en", "A very long monologue.", "whisper"), (91.0, 110.0, "en", "End.", "whisper")])
    assert chunk_segments(rows, [], POLICY) == [[0], [1]]


def test_the_same_input_always_gives_the_same_chunks() -> None:
    rows = segs(SEGMENTS)
    assert chunk_segments(rows, [25.0, 60.0], POLICY) == chunk_segments(list(rows), [60.0, 25.0], POLICY)


def test_chunk_languages_by_duration_share() -> None:
    rows = segs([(0.0, 25.0, "hi", "हिंदी", "indicconformer"), (25.0, 30.0, "en", "English", "whisper")])
    assert language_of(chunk_language_shares(rows), "hi", 0.8) == ("hi", ["hi"])  # 83 % Hindi
    rows = segs([(0.0, 20.0, "hi", "हिंदी", "indicconformer"), (20.0, 30.0, "en", "English", "whisper")])
    assert language_of(chunk_language_shares(rows), "hi", 0.8) == ("mixed", ["hi", "en"])
    rows = segs([(0.0, 10.0, "mixed", "यह gradient descent है", "indicconformer")])  # split by the scripts of its text
    shares = chunk_language_shares(rows)
    assert set(shares) == {"hi", "en"} and language_of(shares, "hi", 0.8)[0] == "mixed"


def test_cap_text_cuts_at_a_word() -> None:
    assert cap_text("alpha beta gamma", 100) == "alpha beta gamma"
    assert cap_text("alpha beta gamma delta", 18) == "alpha beta gamma"
    assert len(cap_text("x" * 50, 20)) == 20


# BGE-M3 on real weights ---------------------------------------------------------------------------------------

def test_real_bge_m3_dense_and_sparse() -> None:
    import numpy as np

    from wele.asr.engines import ModelMissing, resolve_local
    from wele.embedding.bge_m3 import EMBED_KEY, BgeM3

    try:
        model = resolve_local(EMBED_KEY)
    except ModelMissing:
        pytest.skip("BGE-M3 is not downloaded")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("No CUDA GPU")
    embedder = BgeM3(model.path, model.ref, device="cuda")
    try:
        out = embedder.embed(["How does gradient descent work?", "Now let's see how gradient descent works",
                              "இப்போது கிரேடியன்ட் டிசென்ட் எப்படி வேலை செய்கிறது", "The recipe needs two cups of flour."])
        tokens = embedder.tokenizer.convert_ids_to_tokens(out[0].sparse_indices)
    finally:
        embedder.close()
    dense = np.array([o.dense for o in out])
    assert dense.shape == (4, 1024) and np.allclose(np.linalg.norm(dense, axis=1), 1.0, atol=1e-3)
    sims = dense[0] @ dense[1:].T
    assert sims[0] > sims[1] > sims[2] and sims[0] > 0.8 and sims[2] < 0.5  # paraphrase > Tamil translation > unrelated
    assert "▁gradi" in tokens and "<s>" not in tokens and all(v > 0 for v in out[0].sparse_values)
    assert out[0].sparse_indices == sorted(set(out[0].sparse_indices))
