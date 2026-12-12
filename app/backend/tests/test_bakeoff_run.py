"""gold-set layout, the runner (with fake backends), and the scorecard. Nothing here loads a model."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
from bakeoff import goldset, runner, scorecard
from bakeoff.candidates import Candidate


def wav(path: Path, seconds: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), np.zeros(int(16000 * seconds), dtype="float32"), 16000)


def make_gold(root: Path, *, hi_seconds: float = 700.0) -> None:
    wav(root / "gold/hi/clip1.wav", hi_seconds)
    (root / "gold/hi/clip1.txt").write_text("यह एक परीक्षण है", encoding="utf-8")
    wav(root / "gold/ta/clip2.wav", 30)
    (root / "gold/ta/clip2.txt").write_text("இது ஒரு சோதனை", encoding="utf-8")
    (root / "frames/malayalam").mkdir(parents=True)
    (root / "frames/malayalam/f1.png").write_bytes(b"png")
    (root / "frames/malayalam/f1.txt").write_text("മലയാളം", encoding="utf-8")
    (root / "queries").mkdir()
    (root / "queries/q.json").write_text(json.dumps({"queries": [
        {"id": "q1", "question": "what", "question_language": "en", "video": "clip2", "video_language": "ta",
         "expected": [{"start": 10, "end": 20}]},
        {"id": "q2", "question": "क्या", "question_language": "hi", "video": "clip1", "video_language": "hi", "expected": [5]},
    ]}), encoding="utf-8")


class FakeAsr:
    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts

    def transcribe(self, clip: goldset.SpeechClip, language: str) -> str:
        return self.texts[clip.name]


class FakeOcr:
    def read(self, item: goldset.FrameItem) -> str:
        return "മലയാളം"


class FakeLid:
    def chunk_languages(self, clip: goldset.SpeechClip) -> list[str]:
        return [clip.language, clip.language, "en"]


class FakeBackends:
    def __init__(self, hi_text: str = "यह एक परीक्षण है", missing: set[str] | None = None) -> None:
        self.hi_text = hi_text
        self.missing = missing or set()
        self.retrieval_calls: list[str] = []

    @contextmanager
    def asr(self, candidate: Candidate):  # type: ignore[no-untyped-def]
        if candidate.id in self.missing:
            raise runner.Skip(f"{candidate.id} is not downloaded. Run `wele setup models`.")
        yield FakeAsr({"clip1": self.hi_text, "clip2": "இது ஒரு சோதனை"})

    @contextmanager
    def lid(self):  # type: ignore[no-untyped-def]
        yield FakeLid()

    @contextmanager
    def ocr(self, candidate: Candidate):  # type: ignore[no-untyped-def]
        yield FakeOcr()

    @contextmanager
    def telemetry(self, purpose: str):  # type: ignore[no-untyped-def]
        yield {"peak_vram_mb": 4321}

    def retrieval(self, candidate: Candidate, queries: list[Any], run_dir: Path) -> list[dict[str, Any]]:
        self.retrieval_calls.append(candidate.id)
        return [{"id": q.id, "pair": q.pair, "question_language": q.question_language, "video_language": q.video_language,
                 "rank": 1 if q.id == "q1" else None} for q in queries]

    def qa(self, candidate: Candidate, queries: list[Any], run_dir: Path) -> list[dict[str, Any]]:
        raise AssertionError("not asked for")

    def machine(self) -> dict[str, Any]:
        return {"gpu": "Fake GPU", "platform": "test"}


def test_scan_reads_layout_and_reports_problems(tmp_path: Path) -> None:
    make_gold(tmp_path)
    wav(tmp_path / "gold/en/orphan.wav", 5)  # no reference transcript
    (tmp_path / "queries/bad.json").write_text(json.dumps([{"id": "x", "question": "q"}]), encoding="utf-8")
    gold = goldset.scan(tmp_path)
    assert {c.name for c in gold.speech} == {"clip1", "clip2"}
    assert [f.script for f in gold.frames] == ["malayalam"]
    assert [q.id for q in gold.queries] == ["q1", "q2"]
    assert gold.queries[1].expected == [{"start": 5.0, "end": 5.0}] and gold.queries[0].pair == "en→ta"
    assert any("orphan.wav" in p and "no reference" in p for p in gold.problems)
    assert any("bad.json" in p and "missing" in p for p in gold.problems)
    assert any("Speech `en`: 0.0 min" in n for n in gold.notes)  # a short gold set is called short
    assert any("Cross-lingual questions: 1 of 40" in n for n in gold.notes)


def test_scan_of_a_missing_gold_set_is_empty_not_an_error(tmp_path: Path) -> None:
    assert goldset.scan(tmp_path / "nothing").empty


def test_import_copies_hashes_and_freezes(tmp_path: Path) -> None:
    source, root = tmp_path / "source", tmp_path / "bakeoff"
    make_gold(source)
    gold, manifest = goldset.import_gold(root, source)
    assert not gold.problems and manifest["file_count"] == 7
    assert (root / "gold/hi/clip1.wav").is_file()
    stored = json.loads((root / goldset.MANIFEST).read_text(encoding="utf-8"))
    assert stored["set_sha256"] == manifest["set_sha256"]
    assert goldset.import_gold(root, source)[1]["set_sha256"] == manifest["set_sha256"]  # importing twice changes nothing
    (source / "gold/hi/clip1.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(FileExistsError, match="frozen"):
        goldset.import_gold(root, source)


def test_export_reference_from_corrected_transcript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import wele.asr.transcript as transcript

    segments = [{"segment_id": "s1", "start": 0.0, "end": 2.0, "text": "fixed text", "corrected": True},
                {"segment_id": "s2", "start": 2.0, "end": 4.0, "text": "plain", "corrected": False},
                {"segment_id": "s3", "start": 4.0, "end": 5.0, "text": "  ", "corrected": False}]
    monkeypatch.setattr(transcript, "effective_transcript", lambda store, vid: SimpleNamespace(segments=segments))
    audio = tmp_path / "speech.wav"
    wav(audio, 1)
    info = goldset.export_reference(tmp_path / "b", object(), "vid1", "en", audio_path=audio)
    assert info["segments"] == 2 and info["corrected_segments"] == 1 and info["warning"] is None
    assert (tmp_path / "b/gold/en/vid1.txt").read_text(encoding="utf-8") == "fixed text\nplain\n"
    assert (tmp_path / "b/gold/en/vid1.wav").is_file()
    with pytest.raises(FileExistsError):
        goldset.export_reference(tmp_path / "b", object(), "vid1", "en")
    monkeypatch.setattr(transcript, "effective_transcript",
                        lambda store, vid: SimpleNamespace(segments=[dict(segments[1])]))
    assert "favours the engine" in goldset.export_reference(tmp_path / "b", object(), "vid2", "en")["warning"]


def test_run_scores_real_outputs_and_skips_what_is_missing(tmp_path: Path) -> None:
    make_gold(tmp_path)
    gold = goldset.scan(tmp_path)
    backends = FakeBackends(hi_text="यह एक परीक्षण", missing={"indic-ctc", "whisper-large-v3"})
    summary = runner.run_bakeoff(tmp_path, gold, backends, run_id="run-test")
    by = {(r["candidate"], r["decision"]): r for r in summary.results}
    hi = by[("indic-rnnt", "asr:hi")]
    assert hi["status"] == "ok" and hi["metrics"]["wer"] == pytest.approx(1 / 4) and hi["cost"]["peak_vram_mb"] == 4321
    assert hi["cost"]["audio_seconds"] == 700.0
    assert by[("indic-ctc", "asr:hi")]["status"] == "skipped" and "wele setup models" in by[("indic-ctc", "asr:hi")]["reason"]
    assert by[("whisper-large-v3", "asr:en")]["status"] == "skipped"
    assert "No gold speech clips for `en`" in by[("whisper-large-v3", "asr:en")]["reason"]
    assert by[("surya", "ocr:malayalam")]["metrics"]["cer"] == 0
    assert by[("surya", "ocr:latin")]["status"] == "skipped"
    assert by[("whisper-lid", "lid")]["metrics"]["accuracy"] == {"hi": pytest.approx(2 / 3), "ta": pytest.approx(2 / 3)}
    base = by[("bge-m3-hybrid", "embed")]
    assert base["metrics"]["recall_at_5"] == 0.5 and base["metrics"]["cross_questions"] == 1
    assert by[("qwen3.5-9b", "qa")]["status"] == "skipped" and "--live-qa" in by[("qwen3.5-9b", "qa")]["reason"]
    run = json.loads((summary.run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "complete" and run["gold"]["set_sha256"] and run["machine"]["gpu"] == "Fake GPU"
    assert (summary.run_dir / "outputs/indic-rnnt__asr_hi/clip1.txt").read_text(encoding="utf-8") == "यह एक परीक्षण"
    assert runner.latest_run(tmp_path) == summary.run_dir


def test_one_failing_candidate_does_not_lose_the_run(tmp_path: Path) -> None:
    make_gold(tmp_path)

    class Boom(FakeBackends):
        @contextmanager
        def asr(self, candidate: Candidate):  # type: ignore[no-untyped-def]
            raise RuntimeError("CUDA exploded")
            yield

    summary = runner.run_bakeoff(tmp_path, goldset.scan(tmp_path), Boom(), kinds={"asr", "ocr"}, run_id="run-boom")
    failed = [r for r in summary.results if r["status"] == "failed"]
    assert failed and "CUDA exploded" in failed[0]["reason"]
    assert any(r["kind"] == "ocr" and r["status"] == "ok" for r in summary.results)


def test_empty_gold_set_measures_nothing(tmp_path: Path) -> None:
    summary = runner.run_bakeoff(tmp_path, goldset.scan(tmp_path), FakeBackends(), run_id="run-empty")
    assert summary.count("ok") == 0
    assert json.loads((summary.run_dir / "run.json").read_text(encoding="utf-8"))["status"] == "nothing_measured"
    assert runner.latest_run(tmp_path) is None


def test_scorecard_is_pending_without_a_measured_run(tmp_path: Path) -> None:
    out, measured = scorecard.write_scorecard(tmp_path, tmp_path / "SC.md")
    text = out.read_text(encoding="utf-8")
    assert not measured and "Pending" in text and "reports no scores" in text
    assert "%" not in text.split("## Targets")[0]  # no score appears before the target table
    runner.run_bakeoff(tmp_path, goldset.scan(tmp_path), FakeBackends(), run_id="run-empty")
    assert not scorecard.write_scorecard(tmp_path, tmp_path / "SC.md")[1]  # an empty run does not count


def test_scorecard_from_a_run(tmp_path: Path) -> None:
    make_gold(tmp_path)
    gold = goldset.scan(tmp_path)
    runner.run_bakeoff(tmp_path, gold, FakeBackends(hi_text="यह एक परीक्षण"), run_id="run-score")
    out, measured = scorecard.write_scorecard(tmp_path, tmp_path / "SC.md")
    text = out.read_text(encoding="utf-8")
    assert measured and "run-score" in text
    assert "AC-4 `hi` WER | 25.0% | ≤ 20.0% | **fail**" in text  # 700 s of audio is long enough to judge
    assert "AC-4 `ta` CER | 0.0% | ≤ 12.0% | **not conclusive**" in text and "only 0.5 min" in text
    assert "AC-4 `en` WER | – | ≤ 10.0% | **pending**" in text
    assert "AC-5" in text and "**not conclusive**" in text and "only 1 cross-language" in text
    assert "## Not measured" in text and "No gold speech clips for `en`" in text


def test_ac4_rows_only_pass_on_enough_audio() -> None:
    def asr(language: str, value: float, audio: float) -> dict[str, Any]:
        return {"kind": "asr", "decision": f"asr:{language}", "status": "ok", "baseline": True, "label": "x",
                "metrics": {"wer": value, "cer": value, "audio_seconds": audio}}

    rows = {r["language"]: r for r in scorecard.ac4_rows([asr("en", 0.08, 700), asr("hi", 0.1, 100), asr("ta", 0.2, 700)])}
    assert rows["en"]["verdict"] == "pass" and rows["hi"]["verdict"] == "not conclusive"
    assert rows["ta"]["verdict"] == "fail" and rows["ml"]["verdict"] == "pending"


def test_swap_recommendations_use_the_thresholds() -> None:
    def asr(cid: str, base: bool, wer: float) -> dict[str, Any]:
        return {"kind": "asr", "decision": "asr:hi", "candidate": cid, "label": cid, "status": "ok", "baseline": base,
                "metrics": {"wer": wer, "cer": wer}}

    lines = scorecard.recommendations([asr("indic-rnnt", True, 0.20), asr("whisper-large-v3", False, 0.15), asr("indic-ctc", False, 0.19)])
    assert "**Swap**" in lines[0] and "whisper-large-v3" in lines[0]
    assert "Keep the baseline" in lines[1]
