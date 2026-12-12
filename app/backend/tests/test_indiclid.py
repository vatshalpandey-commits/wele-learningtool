"""IndicLID (I14): label mapping, the FTR/BERT hand-over, the lazy lifecycle in ``DefaultQaBackends`` and the
download hook (against a local HTTP server: the tests never leave 127.0.0.1). A live test on the real model skips while
IndicLID is not downloaded."""

from __future__ import annotations

import http.server
import io
import threading
import zipfile
from pathlib import Path
from typing import Any

import pytest

from wele.cpu_models import CpuModelRegistry
from wele.qa import indiclid, setup_hook
from wele.qa.backends import DefaultQaBackends
from wele.qa.language import EnglishOnlyLid, detect
from wele.registry import get_download_hook, load_download_hooks


class FakeFtr:
    def __init__(self, table: dict[str, tuple[str, float]]) -> None:
        self.table, self.seen = table, []

    def predict(self, text: str, k: int = 1) -> tuple[list[str], list[float]]:
        self.seen.append(text)
        label, score = self.table.get(text, ("__label__eng_Latn", 0.99))
        return [label], [score]


def make_lid(table: dict[str, tuple[str, float]], bert: Any = None) -> indiclid.IndicLid:
    return indiclid.IndicLid(Path("."), ftr=FakeFtr(table), bert=bert, tokenizer=object())


def test_labels_map_to_the_four_languages() -> None:
    assert [indiclid.language_of(x) for x in ("hin_Latn", "__label__tam_Latn", "mal_Latn", "eng_Latn")] == ["hi", "ta", "ml", "en"]
    assert indiclid.language_of("tel_Latn") == "en" and indiclid.language_of("other") == "en"  # other languages: as typed


def test_ftr_decides_without_bert() -> None:
    lid = make_lid({"indha video la enna": ("__label__tam_Latn", 0.93), "what is this": ("__label__eng_Latn", 0.97)})
    assert lid.detect("indha video la enna") == "ta" and lid.detect("what is this") == "en"
    assert not lid.has_bert


def test_bert_decides_when_it_is_loaded_and_ftr_when_it_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    lid = make_lid({"ee video": ("__label__hin_Latn", 0.99)}, bert=object())
    monkeypatch.setattr(lid, "_bert_label", lambda text: "mal_Latn")
    assert lid.detect("ee video") == "ml"  # even a confident FTR answer gives way to BERT
    monkeypatch.setattr(lid, "_bert_label", lambda text: "urd_Latn")
    assert lid.detect("ee video") == "hi"  # romanized Urdu is read as Hindi
    monkeypatch.setattr(lid, "_bert_label", lambda text: (_ for _ in ()).throw(RuntimeError("broken")))
    assert lid.detect("ee video") == "hi"  # a failing BERT falls back to FTR's label


def test_text_is_cleaned_for_fasttext() -> None:
    ftr = FakeFtr({})
    lid = indiclid.IndicLid(Path("."), ftr=ftr)
    lid.detect("  two\nlines   here \n")
    assert ftr.seen == ["two lines here"]


def test_question_detection_uses_the_identifier() -> None:
    lid = make_lid({"indha slide enna": ("__label__tam_Latn", 0.9)})
    assert detect("indha slide enna", lid=lid).romanized
    assert not detect("இந்த ஸ்லைடு", lid=lid).romanized  # native script never asks the identifier


def test_the_default_backends_load_it_lazily_and_fall_back_without_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(indiclid, "indiclid_dir", lambda: tmp_path / "none")
    registry = CpuModelRegistry()
    backends = DefaultQaBackends(object(), None, registry)
    assert isinstance(backends.lid(), EnglishOnlyLid)  # not downloaded: Latin is English
    assert registry.loaded() == []
    made: list[int] = []
    ready = make_lid({})
    monkeypatch.setattr(indiclid, "IndicLid", lambda: made.append(1) or ready)
    (tmp_path / "none" / "ftr").mkdir(parents=True)
    (tmp_path / "none" / "ftr" / "model_baseline_roman.bin").write_bytes(b"x")
    assert backends.lid().detect("hello") == "en" and backends.lid().detect("hello") == "en"
    assert made == [1] and registry.loaded() == ["query_lid.indiclid"]  # loaded once, listed by /health
    backends.close()
    assert registry.loaded() == []


# The download hook ------------------------------------------------------------------------------------------------

def zip_of(member: str, content: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(f"models/{member}", content)
    return buffer.getvalue()


@pytest.fixture
def release_server() -> Any:
    files = {"indiclid-ftr.zip": zip_of("indiclid-ftr/model_baseline_roman.bin", b"ftr-bytes"),
             "indiclid-bert.zip": zip_of("indiclid-bert/basline_nn_simple.pt", b"bert-bytes")}
    hits: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            hits.append(self.path)
            data = files.get(self.path.removeprefix("/release/"))
            self.send_response(200 if data else 404)
            self.send_header("Content-Length", str(len(data or b"")))
            self.end_headers()
            self.wfile.write(data or b"")

        def log_message(self, *args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/release", hits
    server.shutdown()


class Ctx:
    def __init__(self) -> None:
        from wele.registry import get_spec

        self.spec, self.token, self.events = get_spec("query_lid.indiclid"), None, []

    def progress(self, event: Any) -> None:
        self.events.append(event)


def test_the_hook_is_registered_and_downloads_once(release_server: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    url, hits = release_server
    load_download_hooks()
    assert get_download_hook("query_lid.indiclid") is not None
    monkeypatch.setattr(setup_hook, "RELEASE", url)
    fetched: list[str] = []
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: fetched.append(repo) or str(tmp_path))
    converted: list[bytes] = []

    def fake_convert(root: Path) -> bool:  # ADR-0022: the real conversion is tested below with a small model
        if not indiclid.bert_path(root).is_file():
            return False
        converted.append(indiclid.bert_path(root).read_bytes())
        indiclid.bert_safe_path(root).write_bytes(b"tensors")
        indiclid.bert_config_path(root).write_text("{}", encoding="utf-8")
        indiclid.bert_path(root).unlink()
        return True

    monkeypatch.setattr(setup_hook, "convert_bert", fake_convert)
    root = tmp_path / "indiclid"
    ctx = Ctx()
    outcome = setup_hook.indiclid_hook(ctx, root=root)
    assert outcome.status == "downloaded", outcome.message
    assert indiclid.ftr_path(root).read_bytes() == b"ftr-bytes" and converted == [b"bert-bytes"]
    assert indiclid.has_safe_bert(root) and not indiclid.bert_path(root).exists()  # no pickle is kept
    assert len(outcome.revision or "") == 12 and outcome.size_bytes == len(b"ftr-bytes") + len(b"tensors") + len(b"{}")
    assert fetched == [indiclid.TOKENIZER_ID] and [h.rsplit("/", 1)[-1] for h in hits] == ["indiclid-ftr.zip", "indiclid-bert.zip"]
    again = setup_hook.indiclid_hook(Ctx(), root=root)
    assert again.status == "present" and again.revision == outcome.revision and len(hits) == 2  # nothing fetched twice


def test_a_failed_download_reports_a_fix(release_server: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    url, _ = release_server
    monkeypatch.setattr(setup_hook, "RELEASE", url + "/missing")
    outcome = setup_hook.indiclid_hook(Ctx(), root=tmp_path / "x")
    assert outcome.status == "failed" and "wele setup models" in (outcome.fix or "")
    assert not indiclid.ftr_path(tmp_path / "x").exists()


# Real model -------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not indiclid.indiclid_complete(), reason="IndicLID is not downloaded (wele setup models --only query_lid.indiclid)")
@pytest.mark.parametrize("text,expected", [
    ("what is explained about the learning rate in this lecture", "en"),
    ("is video mein gradient descent kaise samjhaya gaya hai", "hi"),
    ("15 minute par slide mein kya dikhaya gaya hai", "hi"),
    ("0:25 se 1:00 tak kya samjhaya gaya", "hi"),
    ("indha slide enna kaattugiradhu", "ta"),
    ("indha video la learning rate pathi enna sollirukkanga", "ta"),
    ("ee slide il enthanu kaanikkunnathu", "ml"),
    ("ee videoyil learning rate ne kurichu entha paranjathu", "ml"),
    ("summarize the first five minutes", "en"),
])
def test_the_real_model_tells_english_from_romanized_indian_languages(text: str, expected: str) -> None:
    lid = indiclid.IndicLid()
    assert lid.detect(text) == expected, (text, lid.scores(text), lid.has_bert)


# ADR-0022: no pickled model at run time ----------------------------------------------------------------------------

class TinyTokenizer:
    def __call__(self, texts: list[str], **_: Any) -> dict[str, Any]:
        import torch

        ids = [[(ord(c) % 90) + 5 for c in t[:16]] + [0] * (16 - len(t[:16])) for t in texts]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor([[1 if i else 0 for i in row] for row in ids])}


def tiny_pickle(path: Path) -> Any:
    import torch
    from transformers import BertConfig, BertForSequenceClassification

    torch.manual_seed(0)
    model = BertForSequenceClassification(BertConfig(vocab_size=100, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                                                     intermediate_size=16, max_position_embeddings=32,
                                                     num_labels=len(indiclid.BERT_LABELS))).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, path)
    return model


def test_the_pickle_is_converted_once_with_identical_logits_and_deleted(tmp_path: Path) -> None:
    import torch

    root = tmp_path / "indiclid"
    original = tiny_pickle(indiclid.bert_path(root))
    pinned = setup_hook.sha256_of(indiclid.bert_path(root))
    assert setup_hook.convert_bert(root, expected_sha256=pinned, rebuild=lambda p: torch.load(p, weights_only=False), tokenizer=TinyTokenizer())
    assert indiclid.has_safe_bert(root) and not indiclid.bert_path(root).exists()
    converted = indiclid.load_bert(root)
    batch = TinyTokenizer()(["is video mein kya hai", "what is a parser", "indha slide", "ee slide il", "0:25 se 1:00"])
    with torch.no_grad():
        assert torch.allclose(original(**batch).logits, converted(**batch).logits, atol=1e-6)
    assert not setup_hook.convert_bert(root, expected_sha256=pinned)  # nothing to do the second time


def test_a_pickle_with_another_hash_is_deleted_without_being_loaded(tmp_path: Path) -> None:
    root = tmp_path / "indiclid"
    tiny_pickle(indiclid.bert_path(root))
    loaded: list[Path] = []
    with pytest.raises(ValueError, match="not the pinned"):
        setup_hook.convert_bert(root, expected_sha256="0" * 64, rebuild=lambda p: loaded.append(p))
    assert loaded == [] and not indiclid.bert_path(root).exists() and not indiclid.has_safe_bert(root)


def test_the_runtime_module_never_unpickles() -> None:
    source = Path(indiclid.__file__).read_text(encoding="utf-8")
    assert "torch.load" not in source and "weights_only" not in source and "pickle.load" not in source


def test_an_install_with_only_the_pickle_uses_ftr_alone(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    root = tmp_path / "indiclid"
    tiny_pickle(indiclid.bert_path(root))
    with caplog.at_level("WARNING", logger="wele.qa"):
        lid = indiclid.IndicLid(root, ftr=object())
    assert not lid.has_bert and "no longer loads" in caplog.text and not indiclid.indiclid_complete(root)
