"""``wele setup models`` hook for ``query_lid.indiclid``.

IndicLID is not on Hugging Face. AI4Bharat publishes its models as zip files in the GitHub release ``v1.0``
(MIT licence). The hook downloads the two that WeLe uses (IndicLID-FTR and IndicLID-BERT; the native-script FTN model
is not needed), extracts the model files into :func:`wele.qa.indiclid.indiclid_dir`, and fetches the tokenizer of
IndicLID-BERT (``ai4bharat/IndicBERTv2-MLM-only``) into the Hugging Face cache. It is safe to run again: complete
files are not downloaded twice. The revision is a SHA-256 prefix of the two model files.

ADR-0022: IndicLID-BERT arrives as a pickled model. :func:`convert_bert` checks its full SHA-256 against the pinned
:data:`wele.qa.indiclid.BERT_SHA256`, unpickles it once (the only place WeLe does), writes ``model.safetensors`` and
``config.json``, checks that the converted model gives the same logits, and deletes the pickle. An install from before
ADR-0022 is converted the next time this hook runs.
"""

from __future__ import annotations

import io
import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from wele.registry import register_download_hook

log = logging.getLogger("wele.qa")

RELEASE = "https://github.com/AI4Bharat/IndicLID/releases/download/v1.0"
ARCHIVES = {"ftr": ("indiclid-ftr.zip", "model_baseline_roman.bin"), "bert": ("indiclid-bert.zip", "basline_nn_simple.pt")}
FIX = "Check the internet connection and run `wele setup models --only query_lid.indiclid` again."
CHUNK = 1 << 20


def _download(url: str, label: str, ctx: Any) -> bytes:
    from wele.setup_models import ProgressEvent

    request = urllib.request.Request(url, headers={"User-Agent": "wele-setup-models"})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 (a fixed https URL)
        total = int(response.headers.get("Content-Length") or 0)
        buffer = io.BytesIO()
        while block := response.read(CHUNK):
            buffer.write(block)
            ctx.progress(ProgressEvent(ctx.spec.model_key, "downloading", message=label,
                                       done_bytes=buffer.tell(), total_bytes=total or None))
    return buffer.getvalue()


def extract_member(archive: bytes, basename: str, target: Path) -> None:
    """Write the member called ``basename`` (at any depth in the zip) to ``target``, through a temporary name."""
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        names = [n for n in zf.namelist() if n.rsplit("/", 1)[-1] == basename]
        if not names:
            raise FileNotFoundError(f"{basename} is not in the archive (it holds: {', '.join(zf.namelist()[:6])})")
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        with zf.open(names[0]) as src, part.open("wb") as dst:
            while block := src.read(CHUNK):
                dst.write(block)
    part.replace(target)


BERT_CONFIG_KEYS = ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "hidden_act",
                    "hidden_dropout_prob", "attention_probs_dropout_prob", "max_position_embeddings", "type_vocab_size",
                    "initializer_range", "layer_norm_eps", "pad_token_id", "position_embedding_type", "classifier_dropout")
ROUND_TRIP = ["what is explained about the learning rate", "is video mein gradient descent kaise samjhaya gaya hai",
              "indha video la learning rate pathi enna sollirukkanga", "ee videoyil learning rate ne kurichu entha paranjathu",
              "0:25 se 1:00 tak kya samjhaya gaya"]


def sha256_of(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def rebuild_bert(path: Path) -> Any:
    """Setup only (ADR-0022), after the SHA-256 matched: the pickled transformers-4 ``BertForSequenceClassification``
    has its weights moved into a fresh model of the installed transformers, built from the same configuration."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification

    old = torch.load(path, map_location="cpu", weights_only=False)  # noqa: S614  (the hash was checked first)
    old_config = old.config
    config = BertConfig(**{k: getattr(old_config, k) for k in BERT_CONFIG_KEYS if hasattr(old_config, k)},  # type: ignore[call-arg]  # num_labels: a PretrainedConfig keyword
                        num_labels=len(old_config.id2label))
    state = old.state_dict()
    del old
    model = BertForSequenceClassification(config)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or [k for k in result.unexpected_keys if not k.endswith("position_ids")]:
        raise ValueError(f"the weights do not fit the model (missing {result.missing_keys[:3]}, unexpected {result.unexpected_keys[:3]})")
    return model.eval()


def convert_bert(root: Path | None = None, *, expected_sha256: str | None = None, rebuild: Any = None, tokenizer: Any = None) -> bool:
    """Turn the downloaded pickle into safetensors (see the module docstring). True when it converted, False when there
    was nothing to do. Raises ``ValueError`` for a pickle with another SHA-256 (it is deleted, never loaded)."""
    import json
    import os

    import torch
    from safetensors.torch import save_model

    from wele.qa import indiclid as lid

    pickle, safe, config_path = lid.bert_path(root), lid.bert_safe_path(root), lid.bert_config_path(root)
    if lid.has_safe_bert(root):
        pickle.unlink(missing_ok=True)
        return False
    if not pickle.is_file():
        return False
    expected = expected_sha256 or lid.BERT_SHA256
    found = sha256_of(pickle)
    if found != expected:
        pickle.unlink()
        raise ValueError(f"IndicLID-BERT's SHA-256 is {found}, not the pinned {expected}; it was deleted without being loaded")
    model = (rebuild or rebuild_bert)(pickle)
    tmp_safe, tmp_config = safe.with_name(safe.name + ".part"), config_path.with_name(config_path.name + ".part")
    save_model(model, str(tmp_safe))
    tmp_config.write_text(json.dumps(model.config.to_dict(), indent=1), encoding="utf-8")
    os.replace(tmp_safe, safe)
    os.replace(tmp_config, config_path)
    try:
        converted = lid.load_bert(root)
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(lid.TOKENIZER_ID, local_files_only=True)
        batch = tokenizer([lid.clean(t) for t in ROUND_TRIP], return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            before = model(batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            after = converted(batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        if not torch.allclose(before, after, atol=1e-5):
            raise ValueError("the converted IndicLID-BERT does not give the same logits")
    except Exception:
        safe.unlink(missing_ok=True)
        config_path.unlink(missing_ok=True)
        raise
    pickle.unlink()
    log.info("IndicLID-BERT converted to safetensors; the pickle is deleted (ADR-0022)")
    return True


def indiclid_hook(ctx: Any, *, root: Path | None = None) -> Any:
    from wele.qa import indiclid as lid
    from wele.setup_models import DownloadOutcome, ProgressEvent

    root = root or lid.indiclid_dir()
    size = lambda: sum(p.stat().st_size for p in (lid.ftr_path(root), lid.bert_path(root), lid.bert_safe_path(root),  # noqa: E731
                                                  lid.bert_config_path(root)) if p.is_file())
    try:
        missing = {"ftr": not lid.ftr_path(root).is_file(), "bert": not (lid.bert_path(root).is_file() or lid.has_safe_bert(root))}
        downloaded = False
        for key, (archive, member) in ARCHIVES.items():
            if not missing[key]:
                continue
            data = _download(f"{RELEASE}/{archive}", f"IndicLID-{key.upper()}", ctx)
            extract_member(data, member, root / key / member)
            downloaded = True
        ctx.progress(ProgressEvent(ctx.spec.model_key, "downloading", message="the IndicLID-BERT tokenizer"))
        from huggingface_hub import snapshot_download

        snapshot_download(lid.TOKENIZER_ID, token=ctx.token,
                          allow_patterns=["*.json", "*.model", "*.txt", "tokenizer*", "spiece*"])
        if convert_bert(root):  # ADR-0022
            downloaded = True
    except Exception as error:
        return DownloadOutcome("failed", message=f"Downloading IndicLID failed: {type(error).__name__}: {error}"[:300], fix=FIX)
    return DownloadOutcome("downloaded" if downloaded else "present", revision=lid.indiclid_revision(root), size_bytes=size(),
                           message="IndicLID-FTR, IndicLID-BERT and the BERT tokenizer are ready")


def register_hooks() -> None:
    register_download_hook("query_lid.indiclid", indiclid_hook)
