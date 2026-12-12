"""normalization, error rates, retrieval metrics and the swap rules (app/tools/bakeoff)."""

from __future__ import annotations

from bakeoff import candidates as cand
from bakeoff import metrics
from bakeoff.normalize import cross_script_equal, normalize, skeleton


def test_normalize_nfc_case_punctuation_digits() -> None:
    assert normalize("  Hello,   WORLD! ") == "hello world"
    assert normalize("é") == normalize("é")  # NFC
    assert normalize("१२३ and ௪௫ and ൬") == "123 and 45 and 6"
    assert normalize("कृपया, यह? सुनिए।") == "कृपया यह सुनिए"


def test_normalize_keeps_malayalam_joiners() -> None:
    text = "ന്‍"  # a chillu written with ZWJ
    assert "‍" in normalize(text)


def test_wer_and_cer() -> None:
    assert metrics.wer("the cat sat", "the cat sat").rate == 0
    w = metrics.wer("the cat sat down", "the bat sat")
    assert (w.errors, w.reference_length) == (2, 4)
    assert metrics.cer("abc def", "abcdef").rate == 0  # spaces are ignored for CER
    assert metrics.cer("abcd", "abxd").rate == 0.25
    assert metrics.wer("", "x").rate is None


def test_pooled_rate_is_errors_over_length_not_mean_of_rates() -> None:
    a, b = metrics.ErrorRate(1, 10), metrics.ErrorRate(5, 10)
    assert metrics.pooled([a, b]) == 0.3
    assert metrics.pooled([metrics.ErrorRate(1, 1), metrics.ErrorRate(0, 99)]) == 0.01


def test_script_insensitive_wer_accepts_english_words_in_devanagari() -> None:
    reference = "हम program बनाएंगे"
    hypothesis = "हम प्रोग्राम बनाएंगे"
    assert metrics.wer(reference, hypothesis).errors == 1
    assert metrics.wer(reference, hypothesis, script_insensitive=True).errors == 0
    assert metrics.wer("हम computer बनाएंगे", "हम कंप्यूटर बनाएंगे", script_insensitive=True).errors == 0
    assert metrics.wer("हम program बनाएंगे", "हम कमरा बनाएंगे", script_insensitive=True).errors == 1  # a different word still counts


def test_cross_script_needs_different_scripts() -> None:
    assert cross_script_equal("data", "data")
    assert not cross_script_equal("data", "date")  # same script, different words
    assert not cross_script_equal("a", "आ")  # skeletons too short to trust
    assert skeleton("program") == skeleton("प्रोग्राम")


def test_language_id_accuracy() -> None:
    assert metrics.language_id_accuracy("ta", ["ta", "ta", "hi", "ta"]) == 0.75
    assert metrics.language_id_accuracy("ta", []) is None


def test_hit_window_is_expected_time_plus_minus_15_seconds() -> None:
    expected = [{"start": 100.0, "end": 100.0}]
    assert metrics.first_hit_rank([(10, 20), (70, 84)], expected) is None
    assert metrics.first_hit_rank([(10, 20), (80, 90)], expected) == 2  # ends 10 s before: inside the window
    assert metrics.first_hit_rank([(116.0, 120)], expected) is None
    assert metrics.first_hit_rank([(115.0, 120)], expected) == 1


def test_recall_at_5_and_mrr() -> None:
    score = metrics.retrieval_score([1, 2, 5, 6, None])
    assert score.recall_at_5 == 0.6
    assert score.mrr == round((1 + 0.5 + 0.2 + 1 / 6) / 5, 4)
    assert metrics.retrieval_score([]).recall_at_5 is None


def test_group_scores_per_pair() -> None:
    rows = [{"pair": "en→ta", "rank": 1}, {"pair": "en→ta", "rank": None}, {"pair": "hi→en", "rank": 3}]
    scores = metrics.group_scores(rows, lambda r: r["pair"])
    assert scores["en→ta"].recall_at_5 == 0.5 and scores["hi→en"].questions == 1


def test_citation_accuracy_rule() -> None:
    expected = [{"start": 600.0, "end": 600.0}]
    assert metrics.citation_correct([(590.0, 598.0)], expected)
    assert not metrics.citation_correct([(100.0, 110.0)], expected)
    assert not metrics.citation_correct([], expected)


def test_swap_rules() -> None:
    assert cand.swap_for_error(0.20, 0.17)[0]  # 15 % better
    assert not cand.swap_for_error(0.20, 0.19)[0]  # 5 % better
    assert not cand.swap_for_error(None, 0.1)[0]
    ok, _ = cand.swap_for_embedding(0.80, 0.86, {"en→ta": 0.8, "hi→en": 0.8}, {"en→ta": 0.9, "hi→en": 0.78})
    assert ok
    bad, _ = cand.swap_for_embedding(0.80, 0.90, {"en→ta": 0.8, "hi→en": 0.8}, {"en→ta": 1.0, "hi→en": 0.7})
    assert not bad  # one pair lost more than 0.03
    small, _ = cand.swap_for_embedding(0.80, 0.83, {}, {})
    assert not small
    assert cand.rerank_default(0.60, 0.64, {"a": 0.6}, {"a": 0.6})[0]
    assert not cand.rerank_default(0.60, 0.62, {"a": 0.6}, {"a": 0.6})[0]


def test_catalogue_matches_wf07_candidates() -> None:
    by_decision: dict[str, list[str]] = {}
    for c in cand.catalogue():
        by_decision.setdefault(c.decision, []).append(c.id)
    assert by_decision["asr:hi"] == ["indic-rnnt", "whisper-large-v3", "indic-ctc"]
    assert by_decision["asr:ta"] == ["indic-rnnt", "indic-ctc"] and by_decision["asr:ml"] == ["indic-rnnt", "indic-ctc"]
    assert by_decision["ocr:malayalam"] == ["surya", "tesseract-mal"]
    assert by_decision["embed"] == ["bge-m3-hybrid", "bge-m3-dense", "e5-large-instruct", "qwen3-embedding-0.6b"]
    assert by_decision["rerank"] == ["rerank-off", "rerank-on"]
    assert by_decision["qa"] == ["qwen3.5-9b", "gemma4-12b"]
    for decision, _ids in by_decision.items():  # exactly one baseline per decision
        assert sum(1 for c in cand.catalogue() if c.decision == decision and c.baseline) == 1, decision
