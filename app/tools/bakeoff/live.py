"""The real backends of the bake-off: they reuse the pipeline's own engines, rules and models (WF-07 section 4, step 2).

* Speech: Silero VAD and the chunking rules, then Whisper large-v3 or IndicConformer (RNNT or CTC) on each chunk, then the
  ASR guards, exactly as the ``asr`` stage does. Language ID is the ``vad_lid`` rule (Whisper probabilities, smoothing).
* OCR: Surya (GPU) or Tesseract (CPU) on a gold frame, then the pipeline's text rules.
* Retrieval: the library's ``records`` artifacts are re-embedded with each candidate into a scratch Qdrant collection,
  searched with the product's query shape (filtered legs fused by RRF), then deleted. The real index is never touched.
* Answers: questions go through the running API; citations come from the stored turn.

Every GPU section holds the GPU lease (AD-02) and is sampled for peak VRAM (I8). A missing model or service raises
``Skip`` with the fix. Models are never downloaded here.
"""

from __future__ import annotations

import logging
import platform
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from bakeoff import metrics
from bakeoff.apiclient import ApiClient, ApiDown
from bakeoff.candidates import Candidate
from bakeoff.goldset import FrameItem, Query, SpeechClip
from bakeoff.runner import Skip

log = logging.getLogger("bakeoff")

LEASE_TIMEOUT_S = 6 * 3600.0  # a bake-off may wait behind a long ingestion job
RETRIEVAL_LIMIT = 40
RANK_DEPTH = 10


class LiveBackends:
    def __init__(self, settings: Any, resolver: Any, run_dir: Path, api: ApiClient | None = None) -> None:
        self.settings, self.resolver, self.run_dir = settings, resolver, run_dir
        self.api = api
        self._audio_dir = run_dir / "audio"
        self._index: dict[str, Any] | None = None  # the scratch collection of the model that is loaded now
        self._qa_backends: Any = None

    # Cost --------------------------------------------------------------------------------------------------
    @contextmanager
    def telemetry(self, purpose: str) -> Iterator[dict[str, Any]]:
        """The GPU lease for the section, and peak VRAM sampled while it runs."""
        from wele.worker.gpu_lease import GpuLease
        from wele.worker.telemetry import NvmlSampler, StageTelemetry

        result: dict[str, Any] = {}
        lease = GpuLease(self.resolver.db_path, kind="worker", holder_id=f"bakeoff-{int(time.time())}")
        with lease.hold(purpose, timeout_s=LEASE_TIMEOUT_S):
            with StageTelemetry(NvmlSampler()) as telemetry:
                try:
                    yield result
                finally:
                    result["peak_vram_mb"] = telemetry.summary.peak_vram_mb
                    result["temp_max_c"] = telemetry.summary.temp_max_c

    def machine(self) -> dict[str, Any]:
        info: dict[str, Any] = {"platform": f"{platform.system()} {platform.release()}, Python {platform.python_version()}"}
        try:
            import torch

            if torch.cuda.is_available():
                info["gpu"] = f"{torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory // 2**20} MB"
        except Exception:  # noqa: BLE001
            pass
        return info

    # Audio -------------------------------------------------------------------------------------------------
    def _ffmpeg(self) -> str:
        path = self.settings.ffmpeg_path or shutil.which("ffmpeg")
        if not path:
            raise Skip("FFmpeg was not found. Install it (runbook section 2) or set WELE_FFMPEG_PATH.")
        return str(path)

    def audio_16k(self, clip: SpeechClip) -> Path:
        """The clip as 16 kHz mono PCM WAV, the format the pipeline's ASR audio has."""
        import soundfile

        try:
            info = soundfile.info(str(clip.audio))
            if clip.audio.suffix.lower() == ".wav" and info.samplerate == 16000 and info.channels == 1:
                return clip.audio
        except Exception:  # noqa: BLE001  (not a WAV, or a format libsndfile cannot read: convert it)
            pass
        self._audio_dir.mkdir(parents=True, exist_ok=True)
        target = self._audio_dir / f"{clip.language}__{clip.name}.wav"
        if not target.exists():
            done = subprocess.run([self._ffmpeg(), "-y", "-v", "error", "-i", str(clip.audio), "-vn", "-ac", "1", "-ar", "16000",
                                   "-c:a", "pcm_s16le", str(target)], capture_output=True, text=True)
            if done.returncode != 0:
                raise RuntimeError(f"FFmpeg could not read {clip.audio.name}: {done.stderr.strip()[:200]}")
        return target

    def _chunks(self, clip: SpeechClip, backends: Any) -> tuple[Any, list[Any], Any]:
        """Speech chunks as the ``vad_lid`` stage makes them (same VAD, same rules, same parameters)."""
        import numpy as np

        from wele.asr.chunking import FRAME_S, ChunkParams, VadParams, make_chunks, speech_regions
        from wele.asr.stages import VAD_BLOCK_S, AudioFile

        audio = AudioFile(self.audio_16k(clip))
        vad = backends.vad()
        vad.reset()
        probs: list[float] = []
        for _, block in audio.blocks(VAD_BLOCK_S):
            probs.extend(vad.frame_probs(block))
        regions = speech_regions(probs, VadParams.from_settings(self.settings), total_s=audio.duration)
        chunks = make_chunks(regions, ChunkParams.from_settings(self.settings), probs, frame_s=FRAME_S)
        del np
        return audio, chunks, probs

    # Speech ------------------------------------------------------------------------------------------------
    @contextmanager
    def asr(self, candidate: Candidate) -> Iterator[Any]:
        from wele.asr.engines import INDIC_KEY, WHISPER_KEY, DefaultBackends, ModelMissing, gpu_device

        backends = DefaultBackends(self.settings)
        key = WHISPER_KEY if candidate.params["engine"] == "whisper" else INDIC_KEY
        try:
            model = backends.resolve(key)
            import torch  # noqa: F401  (the CUDA libraries before any model)

            engine = (backends.whisper(model, device=gpu_device(), compute_type="float16") if key == WHISPER_KEY
                      else backends.indic(model, device=gpu_device()))
        except ModelMissing as error:
            raise Skip(str(error)) from None
        try:
            yield _AsrSession(self, backends, engine, candidate)
        finally:
            engine.close()

    @contextmanager
    def lid(self) -> Iterator[Any]:
        from wele.asr.engines import LID_KEY, DefaultBackends, ModelMissing, gpu_device

        backends = DefaultBackends(self.settings)
        try:
            model = backends.resolve(LID_KEY)
            import torch  # noqa: F401

            engine = backends.whisper(model, device=gpu_device(), compute_type="float16")
        except ModelMissing as error:
            raise Skip(str(error)) from None
        try:
            yield _LidSession(self, backends, engine)
        finally:
            engine.close()

    # OCR ---------------------------------------------------------------------------------------------------
    @contextmanager
    def ocr(self, candidate: Candidate) -> Iterator[Any]:
        from wele.vision import ocr as rules

        params = rules.OcrParams.from_settings(self.settings)
        if candidate.params["engine"] == "tesseract":
            try:
                engine = rules.PyTesseract(Path(self.settings.tesseract_path) if self.settings.tesseract_path else None)
                engine.version()
            except Exception as error:  # noqa: BLE001
                raise Skip(f"Tesseract is not available ({type(error).__name__}). Install it with the hin/tam/mal packs (runbook section 2).") from None
            yield _TesseractSession(engine, params)
            return
        try:
            surya = rules.SuryaOcr("cuda")
        except rules.SuryaMissing as error:
            raise Skip(str(error)) from None
        try:
            yield _SuryaSession(surya, params)
        finally:
            surya.close()

    # Retrieval ---------------------------------------------------------------------------------------------
    def retrieval(self, candidate: Candidate, queries: list[Query], run_dir: Path) -> list[dict[str, Any]]:
        from wele.vectordb import qdrant as q

        qa = self._qa()
        client = qa.qdrant()
        try:
            try:
                client.version()
            except q.QdrantUnavailable as error:
                raise Skip(f"Qdrant is not reachable ({error}). Start qdrant.exe (runbook section 7).") from None
            resolved, unresolved = self._resolve_videos(queries)
            if not resolved:
                raise Skip("None of the gold questions names a video that is Ready in the library. Ingest the gold clips first "
                           "(a clip's file name or the video id goes in the question's `video`).")
            index = self._index_for(candidate, client, resolved)
            rows = self._search(candidate, client, index, resolved, qa)
            rows += [{"id": query.id, "pair": query.pair, "question_language": query.question_language,
                      "video_language": query.video_language, "rank": None, "unresolved": True, "video": query.video}
                     for query in unresolved]
            return rows
        finally:
            client.close()

    def _qa(self) -> Any:
        from wele.offline_guard import current_guard
        from wele.qa.backends import DefaultQaBackends

        if self._qa_backends is None:
            try:
                guard = current_guard()
            except RuntimeError:  # not started by a CLI command (the tests): loopback calls need no guard
                guard = None
            self._qa_backends = DefaultQaBackends(self.settings, guard)
        return self._qa_backends

    def _resolve_videos(self, queries: list[Query]) -> tuple[list[tuple[Query, str]], list[Query]]:
        from contextlib import closing

        from wele.storage.db import connect

        found: list[tuple[Query, str]] = []
        missing: list[Query] = []
        with closing(connect(self.resolver.db_path)) as conn:
            for query in queries:
                name = query.video
                row = conn.execute(
                    "SELECT video_id FROM videos WHERE status = 'ready' AND (video_id = ? OR lower(title) = lower(?) OR "
                    "lower(original_filename) = lower(?) OR lower(original_filename) LIKE lower(?)) LIMIT 1",
                    (name, name, name, name + ".%")).fetchone()
                (found if row else missing).append((query, row["video_id"]) if row else query)  # type: ignore[arg-type]
        return found, missing

    def _index_for(self, candidate: Candidate, client: Any, resolved: list[tuple[Query, str]]) -> dict[str, Any]:
        """The scratch collection for this candidate's embedding model, built once and reused by the candidates that share it."""
        from wele.storage.artifacts import ArtifactStore

        model_key = candidate.params.get("model") or candidate.params.get("model_id") or "embed.bge-m3"
        if self._index is not None and self._index["model_key"] == model_key:
            return self._index
        self.close_index(client)  # never two heavy models at once
        embedder, dim, sparse = self._embedder(candidate)
        name = f"bakeoff_{self.run_dir.name}_{abs(hash(model_key)) % 10**6}".lower().replace("-", "_").replace(".", "_")
        vectors = {n: {"size": dim, "distance": "Cosine"} for n in ("dense_orig", "dense_en")}
        body: dict[str, Any] = {"vectors": vectors}
        if sparse:
            body["sparse_vectors"] = {n: {} for n in ("sparse_orig", "sparse_en")}
        client.request("PUT", f"/collections/{name}", body)
        client.request("PUT", f"/collections/{name}/index", {"field_name": "video_id", "field_schema": "keyword"}, wait="true")
        store = ArtifactStore(self.resolver)
        records: list[dict[str, Any]] = []
        for video_id in sorted({vid for _, vid in resolved}):
            data = store.read_data(video_id, "records")
            records += list((data or {"records": []})["records"])
        orig = [str(r["content_text"]) for r in records]
        en = [str(r.get("content_text_en") or "").strip() or str(r["content_text"]) for r in records]
        e_orig, e_en = embedder.embed(orig), embedder.embed(en)
        points = []
        for record, a, b in zip(records, e_orig, e_en):
            vector: dict[str, Any] = {"dense_orig": a.dense, "dense_en": b.dense}
            if sparse:
                vector.update({"sparse_orig": a.sparse(), "sparse_en": b.sparse()})
            payload = {k: record.get(k) for k in ("video_id", "start_timestamp", "end_timestamp", "content_type", "content_text",
                                                  "content_text_en", "language")}
            points.append({"id": record["record_id"], "vector": vector, "payload": payload})
        for i in range(0, len(points), 128):
            client.upsert(name, points[i:i + 128])
        self._index = {"model_key": model_key, "collection": name, "embedder": embedder, "records": len(points)}
        return self._index

    def _embedder(self, candidate: Candidate) -> tuple[Any, int, bool]:
        from wele.asr.engines import ModelMissing, gpu_device, resolve_local
        from wele.embedding.bge_m3 import EMBED_KEY, BgeM3

        import torch  # noqa: F401

        if candidate.params.get("model") == EMBED_KEY:
            try:
                model = resolve_local(EMBED_KEY, self.settings)
            except ModelMissing as error:
                raise Skip(str(error)) from None
            return BgeM3(model.path, model.ref, device=gpu_device()), 1024, True
        from bakeoff.embedders import CandidateMissing, DenseEmbedder

        try:
            embedder = DenseEmbedder(candidate.params["model_id"], pooling=candidate.params["pooling"], device=gpu_device())
        except CandidateMissing as error:
            raise Skip(str(error)) from None
        return embedder, int(embedder.model.config.hidden_size), False

    def close_index(self, client: Any = None) -> None:
        if self._index is None:
            return
        try:
            self._index["embedder"].close()
        except Exception:  # noqa: BLE001
            log.exception("Closing the embedder failed")
        if client is not None:
            client.delete_collection(self._index["collection"])
        self._index = None

    def _search(self, candidate: Candidate, client: Any, index: dict[str, Any], resolved: list[tuple[Query, str]], qa: Any) -> list[dict[str, Any]]:
        from wele.retrieval.rerank import rerank_scores

        legs = [leg for leg in candidate.params.get("legs", ["dense_orig", "sparse_orig", "dense_en", "sparse_en"])]
        rerank = bool(candidate.params.get("rerank"))
        embedder = index["embedder"]
        reranker = qa.reranker() if rerank else None
        rows: list[dict[str, Any]] = []
        for query, video_id in resolved:
            question_en = query.question
            if query.question_language != "en":
                translated = qa.translate([query.question], query.question_language, "en")[0]
                question_en = translated or query.question
            encode = getattr(embedder, "embed_queries", embedder.embed)
            e_orig, e_en = encode([query.question, question_en])
            flt = {"must": [{"key": "video_id", "match": {"value": video_id}}]}
            prefetch = []
            for leg in legs:
                emb = e_orig if leg.endswith("orig") else e_en
                prefetch.append({"query": emb.dense if leg.startswith("dense") else emb.sparse(), "using": leg,
                                 "limit": RETRIEVAL_LIMIT, "filter": flt})
            points = client.query(index["collection"], {"prefetch": prefetch, "query": {"fusion": "rrf"},
                                                        "limit": RETRIEVAL_LIMIT, "with_payload": True})
            payloads = [p.get("payload") or {} for p in points]
            if reranker is not None and payloads:
                scores = rerank_scores(reranker, query.question, question_en if question_en != query.question else None,
                                       [str(p.get("content_text") or "") for p in payloads],
                                       [str(p.get("content_text_en") or "") or None for p in payloads])
                payloads = [p for _, p in sorted(zip(scores, payloads), key=lambda t: -t[0])]
            spans = [(float(p["start_timestamp"]), float(p["end_timestamp"])) for p in payloads[:RANK_DEPTH]]
            rows.append({"id": query.id, "pair": query.pair, "question_language": query.question_language,
                         "video_language": query.video_language, "video_id": video_id,
                         "rank": metrics.first_hit_rank(spans, query.expected), "retrieved": spans[:5]})
        return rows

    # Answers -----------------------------------------------------------------------------------------------
    def qa(self, candidate: Candidate, queries: list[Query], run_dir: Path) -> list[dict[str, Any]]:
        import httpx

        if self.api is None or not self.api.reachable():
            raise Skip("The WeLe API is not running. Start `wele-api` and `wele-worker`, with Ollama, then pass --live-qa.")
        wanted = candidate.params["ollama_model"]
        try:
            tags = httpx.get(f"{self.settings.ollama_url}/api/tags", timeout=3.0, trust_env=False).json()
        except (httpx.HTTPError, ValueError):
            raise Skip("Ollama is not running.") from None
        if not any(m.get("name", "").startswith(wanted) for m in tags.get("models", [])):
            raise Skip(f"{wanted} is not pulled in Ollama. Ask before pulling it (`ollama pull {wanted}`).")
        in_use = self.settings.model_vlm_qwen3_5_9b
        if not wanted.startswith(in_use.split(":")[0]) or wanted != in_use:
            raise Skip(f"The API answers with {in_use}. Restart `wele-api` with WELE_MODEL_VLM_QWEN3_5_9B={wanted} to measure {wanted}.")
        rows = []
        for query in queries:
            video = self.api.find_video(query.video)
            if video is None or video["status"] != "ready":
                rows.append({"id": query.id, "pair": query.pair, "citation_correct": False, "unresolved": True})
                continue
            turn = self.api.ask(video["video_id"], query.question)
            answer = turn.get("answer") or {}
            cited = [(c["start"], c["end"]) for s in answer.get("sentences", []) for c in s["citations"]]
            rows.append({"id": query.id, "pair": query.pair, "turn_id": turn["turn_id"], "status": turn["status"],
                         "citation_correct": turn["status"] == "completed" and metrics.citation_correct(cited, query.expected),
                         "answer_language_correct": (answer.get("language") == query.question_language) if answer else None,
                         "cited": cited[:6]})
        return [r for r in rows if not r.get("unresolved")] or rows

    def close(self) -> None:
        """Free the models and delete the scratch collection."""
        client = None
        if self._index is not None:
            try:
                client = self._qa().qdrant()
            except Exception:  # noqa: BLE001
                log.exception("Could not reach Qdrant to delete the scratch collection %s", self._index["collection"])
        try:
            self.close_index(client)
        finally:
            if client is not None:
                client.close()
            if self._qa_backends is not None:
                self._qa_backends.close()


class _AsrSession:
    def __init__(self, live: LiveBackends, backends: Any, engine: Any, candidate: Candidate) -> None:
        self.live, self.backends, self.engine, self.candidate = live, backends, engine, candidate

    def transcribe(self, clip: SpeechClip, language: str) -> str:
        from wele.asr.guards import GuardParams, RawSegment, apply_guards
        from wele.asr.stages import Chunk, _offset

        audio, chunks, _ = self.live._chunks(clip, self.backends)
        whisper = self.candidate.params["engine"] == "whisper"
        raw: list[RawSegment] = []
        for i, span in enumerate(chunks):
            samples = audio.read(span.start, span.end)
            if whisper:
                chunk = Chunk(f"c_{i + 1:05d}", span.start, span.end, language, {language: 1.0})
                for seg in self.engine.transcribe(samples, language=language, beam_size=5, word_timestamps=True):
                    raw.append(_offset(seg, chunk))
                    raw[-1].language = language
            else:
                text = self.engine.transcribe(samples, language=language, decoder=self.candidate.params["decoder"])
                raw.append(RawSegment(span.start, span.end, text, language, "indicconformer", chunk_id=f"c_{i + 1:05d}"))
        segments, _report = apply_guards(raw, GuardParams.from_settings(self.live.settings))
        return " ".join(str(s["text"]).strip() for s in segments)


class _LidSession:
    def __init__(self, live: LiveBackends, backends: Any, engine: Any) -> None:
        self.live, self.backends, self.engine = live, backends, engine

    def chunk_languages(self, clip: SpeechClip) -> list[str]:
        from wele.asr import lid

        audio, chunks, _ = self.live._chunks(clip, self.backends)
        probs = [lid.renormalize(self.engine.detect(audio.read(c.start, c.end))) for c in chunks]
        if not probs:
            return []
        return list(lid.decide(probs, [(c.start, c.end) for c in chunks], lid.LidParams.from_settings(self.live.settings)).languages)


class _SuryaSession:
    def __init__(self, engine: Any, params: Any) -> None:
        self.engine, self.params = engine, params

    def read(self, item: FrameItem) -> str:
        from PIL import Image

        from wele.vision import ocr as rules

        with Image.open(item.image) as image:
            lines = self.engine.recognize([image.convert("RGB")])[0]
        return rules.build_frame(lines, "surya", self.params).full_text


class _TesseractSession:
    def __init__(self, engine: Any, params: Any) -> None:
        self.engine, self.params = engine, params

    def read(self, item: FrameItem) -> str:
        from PIL import Image

        from wele.vision import ocr as rules

        with Image.open(item.image) as image:
            lines = self.engine.read(image.convert("RGB"), rules.TESSERACT_LANGS)
        return rules.build_frame(lines, "tesseract", self.params).full_text


__all__ = ["LiveBackends", "ApiDown"]
