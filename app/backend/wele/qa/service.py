"""Answering one question (WF-04), asynchronously in the API process.

``POST /qa/turns`` stores a ``queued`` turn and puts its ID in a bounded in-process queue; one thread answers one
question at a time. Each status change is stored in ``qa_turns`` and sent as ``qa_progress`` (``retrieving``,
``waiting_gpu``, ``answering``, ``translating``); validated sentences go out as ``qa_partial`` while the answer
streams (I19); the turn ends with ``qa_completed`` (the full ``QaTurn``) or ``qa_failed`` (``code``, ``message``).

Storage: ``answer_text`` holds the ``Answer`` as JSON and ``citations`` the list of distinct citations it uses
(record or chapter, video, start, end, frame). A failed turn keeps ``error_code``; its message is the one in the
turn's ``qa_failed`` event.
"""

from __future__ import annotations

import json
import logging
import queue
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

import httpx

from wele.config import Settings
from wele.qa import citations as cite
from wele.qa import evidence as ev
from wele.qa import intent as intents
from wele.qa import language as lang
from wele.qa import llm, romanized
from wele.qa.backends import ModelUnavailable, QaBackends
from wele.qa.render import build_answer, translate_texts
from wele.registry import effective_model_id, get_spec, model_ref
from wele.retrieval.search import Hit, Plan, QueryVectors, Searcher, run_plan
from wele.storage import app_settings
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver
from wele.vectordb import qdrant as q
from wele.vision.describe import OllamaUnavailable
from wele.worker.events import emit_event
from wele.worker.gpu_lease import API_PRIORITY, GpuLease, LeaseError, LeaseTimeout

log = logging.getLogger("wele.qa")

QUEUE_MAX = 16
CANCELLED_MESSAGE = "You stopped this answer"  # ADR-0020
STOPPED_MESSAGE = "The API stopped before this question was answered. Ask again."
QUIZ_PREFIX = "quiz:"  # quiz jobs share the question queue (ADR-0019)
MAP_MAX_SENTENCES = 4
IMAGE_FORMAT = "PNG"


class TurnFailed(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.details = code, message, details or {}


class QueueFull(Exception):
    pass


# Turns in SQLite -------------------------------------------------------------------------------------------

def _loads(text: str | None) -> Any:
    return json.loads(text) if text else None


def turn_dict(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    """The ``QaTurn`` of api.schema.json."""
    error = None
    if row["status"] == "failed":
        event = conn.execute("SELECT message, data FROM job_events WHERE turn_id = ? AND event_type = 'qa_failed'"
                             " ORDER BY event_id DESC LIMIT 1", (row["turn_id"],)).fetchone()
        data = _loads(event["data"]) if event else {}
        error = {"code": row["error_code"] or "E_INTERNAL", "message": event["message"] if event else "The question failed"}
        if data and data.get("details"):
            error["details"] = data["details"]
    answer = _loads(row["answer_text"]) if row["status"] == "completed" else None
    return {
        "turn_id": row["turn_id"], "scope": row["scope"], "video_id": row["video_id"], "status": row["status"],
        "question_text": row["question_text"], "question_mode": row["question_mode"],
        "question_language": row["question_language"], "question_script": row["question_script"],
        "question_normalized": row["question_normalized"], "intent": _loads(row["intent"]), "deep_mode": bool(row["deep_mode"]),
        "answer": answer, "error": error, "model_ref": row["model_ref"], "latency_ms": row["latency_ms"],
        "lease_wait_ms": row["lease_wait_ms"], "created_at": row["created_at"],
    }


def create_turn(conn: sqlite3.Connection, body: dict[str, Any]) -> str:
    turn_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO qa_turns (turn_id, status, deep_mode, scope, video_id, question_text, question_mode, intent)"
        " VALUES (?, 'queued', ?, ?, ?, ?, ?, ?)",
        (turn_id, int(bool(body.get("deep_mode"))), body["scope"], body.get("video_id") if body["scope"] == "video" else None,
         body["question_text"], body["question_mode"],
         json.dumps({"request": {k: body.get(k) for k in ("playback_time_s", "language_pin", "look_closer_frame_id")}})))
    return turn_id


@dataclass
class TurnRequest:
    turn_id: str
    scope: str
    video_id: str | None
    question: str
    playback_time_s: float | None
    language_pin: str | None
    deep: bool
    look_closer_frame_id: str | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> TurnRequest:
        request = (_loads(row["intent"]) or {}).get("request", {})
        return cls(row["turn_id"], row["scope"], row["video_id"], row["question_text"], request.get("playback_time_s"),
                   request.get("language_pin"), bool(row["deep_mode"]), request.get("look_closer_frame_id"))


# The service ---------------------------------------------------------------------------------------------

@dataclass
class _Run:
    """Everything one turn collects on its way."""

    request: TurnRequest
    started: float = field(default_factory=time.monotonic)
    lease_wait_ms: int = 0
    model_ref: str | None = None
    video: dict[str, Any] | None = None
    partial_index: int = 0


class QaService:
    def __init__(self, settings: Settings, resolver: PathResolver, backends: Callable[[], QaBackends], *,
                 lease: GpuLease | None = None, queue_max: int = QUEUE_MAX) -> None:
        self.settings, self.resolver = settings, resolver
        self._backends_factory = backends
        self._backends: QaBackends | None = None
        self.lease = lease or GpuLease(resolver.db_path, kind="api", holder_id=f"api-qa-{uuid.uuid4().hex[:8]}",
                                       ttl_s=settings.gpu_lease_ttl_s)
        self.queue: queue.Queue[str | None] = queue.Queue(maxsize=queue_max)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.store = ArtifactStore(resolver)
        self._cancelled: set[str] = set()  # turns the student stopped (ADR-0020)
        self._stopping = False  # the API is stopping: the turn being answered ends at its next step
        self._warm_thread: threading.Thread | None = None  # loading the question models ahead (ADR-0034)

    @property
    def backends(self) -> QaBackends:
        with self._lock:
            if self._backends is None:
                self._backends = self._backends_factory()
            return self._backends

    # Queue ------------------------------------------------------------------------------------------------
    def submit(self, turn_id: str) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="qa-answers", daemon=True)
                self._thread.start()
        try:
            self.queue.put_nowait(turn_id)
        except queue.Full:
            raise QueueFull("Too many questions are waiting; ask again in a moment") from None

    def submit_quiz(self, quiz_id: str) -> None:
        """Queues writing a quiz (ADR-0019) behind the questions already waiting."""
        self.submit(QUIZ_PREFIX + quiz_id)

    def _loop(self) -> None:
        while True:
            turn_id = self.queue.get()
            try:
                if turn_id is None:
                    return
                if turn_id.startswith(QUIZ_PREFIX):
                    self.run_quiz(turn_id[len(QUIZ_PREFIX):])
                else:
                    self.run_turn(turn_id)
            except Exception:
                log.exception("Answering turn %s failed", turn_id)
            finally:
                self.queue.task_done()

    # Stopping an answer (ADR-0020) ------------------------------------------------------------------------
    def cancel(self, turn_id: str) -> str:
        """``cancelled``, ``finished`` (nothing to stop) or ``missing``. A queued turn fails at once; a running one stops
        at its next step or streamed chunk. Sentences already sent stay as the turn's draft."""
        with self._db() as conn:
            row = conn.execute("SELECT status FROM qa_turns WHERE turn_id = ?", (turn_id,)).fetchone()
        if row is None:
            return "missing"
        if row["status"] in ("completed", "failed"):
            return "finished"
        with self._lock:
            self._cancelled.add(turn_id)
        if row["status"] == "queued":
            self._fail(turn_id, "E_CANCELLED", CANCELLED_MESSAGE, {})
        return "cancelled"

    def _check_cancelled(self, turn_id: str) -> None:
        with self._lock:
            stopped, stopping = turn_id in self._cancelled, self._stopping
        if stopped:
            raise TurnFailed("E_CANCELLED", CANCELLED_MESSAGE)
        if stopping:  # the same end as recover() would give it on the next start, without running on after stop()
            raise TurnFailed("E_INTERNAL", STOPPED_MESSAGE)

    @property
    def stopping(self) -> bool:
        with self._lock:
            return self._stopping

    # Loading ahead (ADR-0034) ----------------------------------------------------------------------------
    def warm(self) -> bool:
        """Load IndicLID (the question's language) and BGE-M3 (its embedding) in a background thread, so the next question
        does not wait about 13 s for them. Through their usual ``IdleModel``: a question asked meanwhile waits for the same
        load, models already loaded only restart their idle time, and they still unload after ten idle minutes. Returns
        False if a warm-up is already running or the service is stopping."""
        with self._lock:
            if self._stopping or (self._warm_thread is not None and self._warm_thread.is_alive()):
                return False
            thread = threading.Thread(target=self._warm, name="qa-warm", daemon=True)
            self._warm_thread = thread
        thread.start()
        return True

    def _warm(self) -> None:
        started = time.monotonic()
        try:
            backends = self.backends
            for load in (backends.lid, backends.embedder):
                if self.stopping:
                    return
                load()
        except ModelUnavailable as error:
            log.warning("Could not load the question models ahead: %s", error)
            return
        except Exception:  # noqa: BLE001  (loading ahead is best effort; the question itself reports its own error)
            log.exception("Loading the question models ahead failed")
            return
        log.info("Question models ready (loaded ahead in %.1f s)", time.monotonic() - started)

    def join_warm(self, timeout: float | None = None) -> None:
        thread = self._warm_thread
        if thread is not None:
            thread.join(timeout)

    def recover(self) -> int:
        """Turns left unfinished by an API that stopped are failed (their client is gone)."""
        with closing(connect(self.resolver.db_path)) as conn, transaction(conn):
            rows = conn.execute("SELECT turn_id FROM qa_turns WHERE status NOT IN ('completed', 'failed')").fetchall()
        for row in rows:
            self._fail(row["turn_id"], "E_INTERNAL", STOPPED_MESSAGE, {})
        return len(rows)

    def stop(self) -> None:
        """Ends the turn being answered at its next step (and fails the queued ones), then closes the models. A model
        still in use is unloaded when its use ends (``IdleModel.use``)."""
        with self._lock:
            self._stopping = True
        thread = self._thread
        if thread is not None and thread.is_alive():
            try:
                self.queue.put_nowait(None)
            except queue.Full:
                pass
            thread.join(timeout=5)
        if self._backends is not None:
            self._backends.close()

    # DB helpers -------------------------------------------------------------------------------------------
    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        with closing(connect(self.resolver.db_path)) as conn:
            yield conn

    def _status(self, run: _Run, status: str, detail: str = "") -> None:
        self._check_cancelled(run.request.turn_id)
        with self._db() as conn, transaction(conn):
            conn.execute("UPDATE qa_turns SET status = ? WHERE turn_id = ?", (status, run.request.turn_id))
            emit_event(conn, "qa_progress", detail or status, turn_id=run.request.turn_id, video_id=run.request.video_id,
                       data={"status": status, "detail": detail})

    def _partial(self, run: _Run, sentence: dict[str, Any]) -> None:
        with self._db() as conn, transaction(conn):
            emit_event(conn, "qa_partial", "Answer sentence", turn_id=run.request.turn_id, video_id=run.request.video_id,
                       data={"index": run.partial_index, "sentence": sentence})
        run.partial_index += 1

    def _fail(self, turn_id: str, code: str, message: str, details: dict[str, Any], run: _Run | None = None) -> None:
        with self._db() as conn, transaction(conn):
            row = conn.execute("SELECT video_id, status FROM qa_turns WHERE turn_id = ?", (turn_id,)).fetchone()
            if row is None or row["status"] in ("failed", "completed"):
                return  # already ended (a stopped turn the thread reached later)
            latency = int((time.monotonic() - run.started) * 1000) if run else None
            conn.execute("UPDATE qa_turns SET status = 'failed', error_code = ?, latency_ms = ?, lease_wait_ms = ?,"
                         " model_ref = COALESCE(?, model_ref) WHERE turn_id = ?",
                         (code, latency, run.lease_wait_ms if run else None, run.model_ref if run else None, turn_id))
            emit_event(conn, "qa_failed", message, level="warning", turn_id=turn_id, video_id=row["video_id"],
                       data={"code": code, "message": message, **({"details": details} if details else {})})

    def _complete(self, run: _Run, answer: dict[str, Any], answer_language: str) -> None:
        self._check_cancelled(run.request.turn_id)
        cited: dict[str, dict[str, Any]] = {}
        for sentence in answer["sentences"]:
            for c in sentence["citations"]:
                cited.setdefault(c["key"], {k: c[k] for k in ("key", "kind", "record_id", "chapter_id", "video_id", "start", "end",
                                                               "frame_id")})
        with self._db() as conn, transaction(conn):
            conn.execute(
                "UPDATE qa_turns SET status = 'completed', answer_language = ?, answer_text = ?, citations = ?, model_ref = ?,"
                " latency_ms = ?, lease_wait_ms = ?, error_code = NULL WHERE turn_id = ?",
                (answer_language, json.dumps(answer, ensure_ascii=False), json.dumps(list(cited.values()), ensure_ascii=False),
                 run.model_ref, int((time.monotonic() - run.started) * 1000), run.lease_wait_ms, run.request.turn_id))
            row = conn.execute("SELECT * FROM qa_turns WHERE turn_id = ?", (run.request.turn_id,)).fetchone()
            if row is None:  # deleted while it was being answered
                return
            emit_event(conn, "qa_completed", "Answer ready", turn_id=run.request.turn_id, video_id=run.request.video_id,
                       data={"turn": turn_dict(conn, row)})

    # One turn ---------------------------------------------------------------------------------------------
    def run_turn(self, turn_id: str) -> None:
        with self._db() as conn:
            row = conn.execute("SELECT * FROM qa_turns WHERE turn_id = ?", (turn_id,)).fetchone()
        if row is None or row["status"] != "queued":
            with self._lock:
                self._cancelled.discard(turn_id)
            return
        run = _Run(TurnRequest.from_row(row))
        try:
            self._check_cancelled(turn_id)
            self._answer(run)
        except TurnFailed as failure:
            self._fail(turn_id, failure.code, failure.message, failure.details, run)
        except LeaseTimeout:
            title = self._gpu_holder_title()
            message = f"The GPU is busy processing {title}" if title else "The GPU is busy"
            self._fail(turn_id, "E_LEASE_TIMEOUT", message, {"holder_title": title} if title else {}, run)
        except LeaseError as error:
            self._fail(turn_id, "E_LEASE_TIMEOUT", f"Lost the GPU while answering: {error}", {}, run)
        except OllamaUnavailable as error:
            self._fail(turn_id, "E_OLLAMA_UNAVAILABLE", str(error)[:300], {}, run)
        except q.QdrantUnavailable as error:
            self._fail(turn_id, "E_QDRANT_UNAVAILABLE", str(error)[:300], {}, run)
        except ModelUnavailable as error:
            self._fail(turn_id, "E_MODEL_LOAD", str(error)[:300], {}, run)
        except Exception as error:
            log.exception("Answering %s failed", turn_id)
            self._fail(turn_id, "E_INTERNAL", f"{type(error).__name__}: {error}"[:300], {}, run)
        finally:
            with self._lock:
                self._cancelled.discard(turn_id)

    def _video(self, video_id: str) -> dict[str, Any]:
        with self._db() as conn:
            row = conn.execute("SELECT video_id, title, status, duration_s FROM videos WHERE video_id = ?", (video_id,)).fetchone()
        if row is None:
            raise TurnFailed("E_NOT_FOUND", f"No video {video_id}")
        if row["status"] != "ready":
            raise TurnFailed("E_NOT_READY", f"The video is {row['status']}; ask once it is ready", {"status": row["status"]})
        return dict(row)

    def _gpu_holder_title(self) -> str | None:
        with self._db() as conn:
            row = conn.execute("SELECT v.title FROM jobs j JOIN videos v ON v.video_id = j.video_id WHERE j.status = 'running'"
                               " ORDER BY j.started_at DESC LIMIT 1").fetchone()
        return str(row["title"]) if row else None

    def _answer(self, run: _Run) -> None:
        req = run.request
        if req.scope == "video":
            run.video = self._video(req.video_id or "")
        duration = float(run.video["duration_s"]) if run.video and run.video.get("duration_s") else None
        backends = self.backends
        self._status(run, "retrieving")

        # 1. Question language and the English pivot (WF-04 section 2) ---------------------------------
        question = lang.detect(req.question, pin=req.language_pin, lid=backends.lid())
        question_en: str | None = None
        native: str | None = None  # I14: the native-script rewrite of a question typed in Latin letters
        if question.romanized:
            normalized = self._normalize(run, question)
            if normalized is not None:
                native, question_en = normalized
        elif question.needs_pivot:
            translated = backends.translate([question.parse_text], question.detected, "en")
            question_en = translated[0] if translated and translated[0] else None
            if question_en is None:
                log.warning("The question could not be translated to English; searching with the original only")
        with self._db() as conn, transaction(conn):
            conn.execute("UPDATE qa_turns SET question_language = ?, question_script = ?, question_normalized = ?,"
                         " answer_language = ? WHERE turn_id = ?",
                         (question.language, question.script if question.script else None, native, question.answer_language,
                          req.turn_id))
        asked = native or question.text  # what the original-language search legs and the answer prompt see

        # 2. Intent (WF-04 section 3) ---------------------------------------------------------------------
        # A question typed in Latin letters is read from its native-script and English rewrites first: its own words
        # ("tak", "mein") are not in the rules, so the typed text would only find a lone time and call it a point question.
        candidates = [native, question_en, question.parse_text] if native else [question.parse_text, question_en]
        parsed = [intents.parse(lang.ascii_digits(c), scope=req.scope, duration_s=duration, playback_time_s=req.playback_time_s)
                  for c in candidates if c]
        intent = parsed[0]
        if not intent.needs_llm:
            for other in parsed[1:]:
                if intent.kind in ("general", "library") and (other.kind not in ("general", "library") or other.clarification):
                    intent = other
        if intent.needs_llm:
            intent = intents.apply_llm_times(intent, self._llm_times(run, question.parse_text), duration_s=duration)
        self._store_intent(run, intent, question)
        if intent.clarification:
            message = intent.clarification
            local = translate_texts(backends.translate, [message], question.answer_language)
            raise TurnFailed("E_VALIDATION", local[0] if local else message, {**intent.details, "message_en": message})

        # 3. Retrieval (WF-04 section 4) ------------------------------------------------------------------
        plan, items, chapters = self._retrieve(run, intent, asked, question_en)
        validator = cite.Validator.of(items, intent, self.settings.qa_point_window_s)
        images = self._images(run, intent, items)

        # 4. Generation (WF-04 section 6) and validation (section 7) ----------------------------------------
        library = intent.kind == "library"
        streamed: list[str] = []
        with self._db() as conn:
            latin = bool(question.romanized and question.answer_language != "en"
                         and app_settings.get_value(conn, "romanized_answers") == "latin")

        def on_sentence(checked: cite.CheckedSentence) -> None:
            if latin:
                return  # the answer is transliterated as a whole at the end; no native-script drafts
            text = checked.text
            if question.answer_language != "en":
                done = translate_texts(backends.translate, [text], question.answer_language)
                if done is None:
                    return  # the final answer falls back to English; no draft for this sentence
                text = done[0]
            streamed.append(text)
            from wele.qa.render import answer_sentence

            self._partial(run, answer_sentence(text, checked.text, checked.keys, validator.evidence, library=library, form=checked.form))

        result = self._generate(run, intent, asked, question_en, items, images, validator, plan, on_sentence)

        # 5. Rendering (WF-04 section 8) ----------------------------------------------------------------------
        cite.shape_by_question([question_en, question.parse_text], result.sentences)
        if question.answer_language != "en" and result.sentences:
            self._status(run, "translating")
        reuse = streamed if not latin and result.streamed_final and len(streamed) == len(result.sentences) else None
        answer = build_answer(result.sentences, validator.evidence, question.answer_language, translate=backends.translate,
                              library=library, insufficient=result.insufficient, low_confidence=result.low_confidence,
                              suggestions=result.suggestions, translated_texts=reuse)
        if latin and answer["translated"] and answer["sentences"]:
            self._transliterate(run, answer, answer["language"])
        self._complete(run, answer, answer["language"])

    def _normalize(self, run: _Run, question: lang.QuestionLanguage) -> tuple[str, str] | None:
        """I14: one short structured call under the GPU lease. None: the question is used as typed."""
        client = self.backends.llm()
        try:
            name, _ = self._model(client, False)
            with self._gpu(run, "qa question normalization"):
                content = client.chat(romanized.normalize_body(name, question.text, question.detected, llm.KEEP_ALIVE))
        except (LeaseTimeout, LeaseError):
            raise
        except (TurnFailed, OllamaUnavailable, httpx.HTTPError) as error:
            log.warning("The question typed in Latin letters could not be rewritten: %s", error)
            return None
        result = romanized.parse_normalized(content, question.detected, question.text)
        if result is None:
            log.warning("The native-script rewrite of the question was not usable; using the question as typed")
        return result

    def _transliterate(self, run: _Run, answer: dict[str, Any], language: str) -> None:
        """``romanized_answers = latin``: the translated answer, sentence by sentence, in Latin letters. A sentence the
        model gets wrong is asked for once more; one that still fails keeps its native script (and the answer's script
        is then ``mixed``)."""
        if language not in romanized.LANGUAGE_NAME:
            return
        texts = [s["text"] for s in answer["sentences"]]
        client = self.backends.llm()
        result: list[str | None] = [None] * len(texts)
        for attempt in range(2):
            pending = [i for i, r in enumerate(result) if r is None]
            if not pending:
                break
            try:
                name, _ = self._model(client, False)
                with self._gpu(run, "qa answer transliteration"):
                    content = client.chat(romanized.transliterate_body(name, [texts[i] for i in pending], language, llm.KEEP_ALIVE))
            except (LeaseTimeout, LeaseError):
                raise
            except (TurnFailed, OllamaUnavailable, httpx.HTTPError) as error:
                log.warning("The answer could not be written in Latin letters: %s", error)
                break
            parsed = romanized.parse_transliterated(content, [texts[i] for i in pending])
            if parsed is None:
                log.warning("The Latin-letter version of the answer was not usable (attempt %d)", attempt + 1)
                continue
            for i, text in zip(pending, parsed):
                result[i] = text
        done = [r for r in result if r is not None]
        if not done:
            return
        for sentence, text in zip(answer["sentences"], result):
            if text is not None:
                sentence["text"] = text
        answer["script"] = "Latn" if len(done) == len(result) else "mixed"
        if len(done) != len(result):
            log.warning("%d of %d answer sentences stayed in their own script", len(result) - len(done), len(result))

    def _store_intent(self, run: _Run, intent: intents.Intent, question: lang.QuestionLanguage) -> None:
        with self._db() as conn, transaction(conn):
            row = conn.execute("SELECT intent FROM qa_turns WHERE turn_id = ?", (run.request.turn_id,)).fetchone()
            stored = _loads(row["intent"]) or {}
            stored.update(intent.to_json())
            conn.execute("UPDATE qa_turns SET intent = ? WHERE turn_id = ?", (json.dumps(stored), run.request.turn_id))

    # LLM plumbing ---------------------------------------------------------------------------------------
    def _model(self, client: llm.LlmClient, deep: bool) -> tuple[str, str]:
        key = llm.DEEP_MODEL_KEY if deep else llm.ANSWER_MODEL_KEY
        name = effective_model_id(get_spec(key), self.settings)
        found = client.find(name)
        if found is None:
            raise TurnFailed("E_MODEL_LOAD", f"{name} is not in Ollama. Run `wele setup models`.")
        return found.name, model_ref(key, found.digest or "unknown0")

    @contextmanager
    def _gpu(self, run: _Run, purpose: str) -> Iterator[None]:
        started = time.monotonic()
        waiting = False

        def on_waiting() -> None:
            nonlocal waiting
            waiting = True
            title = self._gpu_holder_title()
            self._status(run, "waiting_gpu", f"processing {title}" if title else "waiting for the GPU")

        with self.lease.hold(purpose, timeout_s=self.settings.gpu_lease_timeout_api_s, priority=API_PRIORITY,
                             on_waiting=on_waiting) as held:
            if waiting:
                run.lease_wait_ms += int((time.monotonic() - started) * 1000)
            held.check()
            yield

    def _llm_times(self, run: _Run, text: str) -> dict[str, Any] | None:
        client = self.backends.llm()
        name, ref = self._model(client, False)
        body = {"model": name, "think": False, "keep_alive": llm.KEEP_ALIVE, "format": intents.TIME_SCHEMA,
                "options": {"temperature": 0.0, "num_ctx": 2048},
                "messages": [{"role": "system", "content": intents.TIME_INSTRUCTIONS}, {"role": "user", "content": text}]}
        with self._gpu(run, "qa time parsing"):
            try:
                content = client.chat(body)
            except httpx.HTTPError as error:
                log.warning("The time-parsing call failed: %s", error)
                return None
        try:
            value = json.loads(content)
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    # Retrieval ----------------------------------------------------------------------------------------------
    def _retrieve(self, run: _Run, intent: intents.Intent, question: str, question_en: str | None
                  ) -> tuple[Plan, list[ev.Evidence], dict[str, Any] | None]:
        req, backends = run.request, self.backends
        chapters_data = self.store.read_data(req.video_id, "chapters") if req.video_id else None
        duration = float(run.video["duration_s"] or 0.0) if run.video else 0.0
        if intent.kind == "summary" and chapters_data and req.video_id:  # I15: chapters instead of map-reduce
            return Plan("summary_chapters"), ev.chapter_evidence(req.video_id, chapters_data, duration), chapters_data

        with self._db() as conn:
            rerank = bool(app_settings.get_value(conn, "rerank_enabled"))
        vectors = QueryVectors.embed(backends.embedder(), question, question_en)
        client = backends.qdrant()
        try:
            if q.ALIAS not in client.aliases():
                return Plan("empty"), [], chapters_data
            searcher = Searcher(client, vectors, question, question_en, reranker=backends.reranker() if rerank else None,
                                rerank_candidates=self.settings.qa_rerank_candidates, point_window_s=self.settings.qa_point_window_s,
                                top_k_point=self.settings.qa_top_k_point, top_k_general=self.settings.qa_top_k_general,
                                top_k_library=self.settings.qa_top_k_library,
                                library_max_per_video=self.settings.qa_library_max_per_video)
            plan = run_plan(searcher, intent, req.video_id if req.scope == "video" else None)
            if req.look_closer_frame_id and req.video_id:
                plan.hits = self._frame_hits(client, req.video_id, req.look_closer_frame_id) + \
                    [h for h in plan.hits if h.payload.get("frame_id") != req.look_closer_frame_id]
        finally:
            client.close()
        titles = self._titles({h.video_id for h in plan.hits}) if intent.kind == "library" else {}
        items = ev.from_hits(plan.hits, titles)
        if chapters_data and req.video_id and intent.kind != "library":
            names = ev.matching_chapters(question_en or "", question, chapters_data)
            if names:
                items += ev.chapter_evidence(req.video_id, chapters_data, duration, start_key=len(items) + 1, only=names)
        return plan, items, chapters_data

    def _frame_hits(self, client: q.QdrantClient, video_id: str, frame_id: str) -> list[Hit]:
        flt = {"must": [{"key": "video_id", "match": {"value": video_id}}, {"key": "frame_id", "match": {"value": frame_id}}]}
        return [Hit(str(p["id"]), p.get("payload") or {}, 1.0, True, "primary") for p in client.scroll(q.ALIAS, flt)]

    def _titles(self, video_ids: set[str]) -> dict[str, str]:
        if not video_ids:
            return {}
        with self._db() as conn:
            marks = ",".join("?" * len(video_ids))
            return {r["video_id"]: r["title"] for r in conn.execute(
                f"SELECT video_id, title FROM videos WHERE video_id IN ({marks})", tuple(video_ids))}

    # Deep inspection (WF-04 section 5) -------------------------------------------------------------------
    def _images(self, run: _Run, intent: intents.Intent, items: Sequence[ev.Evidence]) -> list[str]:
        req = run.request
        refs: list[str] = []
        if req.look_closer_frame_id and req.video_id:
            ref = self._frame_image(req.video_id, req.look_closer_frame_id)
            if ref:
                refs.append(ref)
        if intent.kind == "visual" or req.look_closer_frame_id:
            for item in items:
                if item.is_visual and item.primary and item.frame_ref and item.frame_ref not in refs:
                    refs.append(item.frame_ref)
        out = []
        for ref in refs[:self.settings.qa_max_images]:
            try:
                out.append(image_b64(self.resolver.physical(ref), self.settings.qa_image_max_side_px))
            except Exception:
                log.warning("The keyframe %s could not be read; answering from its text", ref)
        return out

    def _frame_image(self, video_id: str, frame_id: str) -> str | None:
        data = self.store.read_data(video_id, "frames")
        for frame in (data or {}).get("frames", []):
            if frame["frame_id"] == frame_id:
                return str(frame["image_ref"])
        return None

    # Generation ------------------------------------------------------------------------------------------
    def _generate(self, run: _Run, intent: intents.Intent, question: str, question_en: str | None, items: list[ev.Evidence],
                  images: list[str], validator: cite.Validator, plan: Plan,
                  on_sentence: Callable[[cite.CheckedSentence], None]) -> _Result:
        if not items:
            return _Result([], True, False, [], False)
        settings = self.settings
        budget = settings.qa_evidence_token_budget
        with_title = intent.kind == "library"
        map_reduce = ev.total_tokens(items, with_title=with_title) > budget and plan.name in ("range", "summary")
        if not map_reduce and ev.total_tokens(items, with_title=with_title) > budget:
            kept = ev.fit_budget(items, budget, with_title=with_title)
            validator.evidence = {e.key: e for e in kept}
            items = kept
        client = self.backends.llm()
        name, ref = self._model(client, run.request.deep)
        run.model_ref = ref

        def body(reminder: str | None = None, listing: str | None = None, evidence: Sequence[ev.Evidence] = items,
                 instructions: str = llm.INSTRUCTIONS) -> dict[str, Any]:
            return llm.answer_body(name, question, question_en, intent, evidence, deep=run.request.deep,
                                   temperature=settings.qa_temperature, num_ctx=settings.qa_num_ctx, images=images,
                                   reminder=reminder, listing=listing, instructions=instructions)

        with self._gpu(run, "qa answer"):
            self._status(run, "answering")
            listing = self._map(client, body, items, validator, settings.qa_map_reduce_window_s) if map_reduce else None
            draft, raw = self._stream(client, body(listing=listing), validator, on_sentence, run.request.turn_id)
            failures = validator.failures(draft)
            low_confidence = False
            streamed_final = True
            if failures or raw is None or (not draft and not raw.get("insufficient_evidence")):
                kind = failures[0] if failures else "general"
                reminder = llm.REMINDERS[kind].format(t=intents.hms(intent.t or 0.0))
                second, raw2 = self._once(client, body(reminder=reminder, listing=listing), validator)
                streamed_final = False
                if raw2 is not None:
                    draft, raw = second, raw2
                failures = validator.failures(draft)
                if "point" in failures:
                    low_confidence = True
                if "visual" in failures:
                    draft = self._frame_unavailable(intent, validator)
        insufficient = not draft
        suggestions = validator.suggestions((raw or {}).get("suggested_evidence")) if insufficient else []
        return _Result(draft, insufficient, low_confidence, suggestions, streamed_final)

    def _stream(self, client: llm.LlmClient, body: dict[str, Any], validator: cite.Validator,
                on_sentence: Callable[[cite.CheckedSentence], None], turn_id: str | None = None
                ) -> tuple[list[cite.CheckedSentence], dict[str, Any] | None]:
        parser = llm.SentenceStream()
        checked: list[cite.CheckedSentence] = []
        try:
            for chunk in client.stream(body):
                if turn_id is not None:
                    self._check_cancelled(turn_id)  # Stop (ADR-0020): leave the stream at the next chunk
                for raw in parser.feed(chunk):
                    sentence = validator.sentence(raw)
                    if sentence is not None:
                        checked.append(sentence)
                        on_sentence(sentence)
        except OllamaUnavailable:
            raise
        except httpx.HTTPError as error:
            log.warning("The streamed answer failed: %s", error)
            return [], None
        parsed = llm.parse_answer(parser.buffer)
        if parsed is None:
            return checked, None
        return checked, parsed

    def _once(self, client: llm.LlmClient, body: dict[str, Any], validator: cite.Validator
              ) -> tuple[list[cite.CheckedSentence], dict[str, Any] | None]:
        try:
            parsed = llm.parse_answer(client.chat(body))
        except OllamaUnavailable:
            raise
        except httpx.HTTPError as error:
            log.warning("The regenerated answer failed: %s", error)
            return [], None
        if parsed is None:
            return [], None
        return [s for s in (validator.sentence(r) for r in parsed["sentences"]) if s is not None], parsed

    def _map(self, client: llm.LlmClient, body: Callable[..., dict[str, Any]], items: list[ev.Evidence],
             validator: cite.Validator, window_s: float) -> str:
        """Map-reduce: each 5-minute window is summarized with citations; the listing of those summaries replaces
        the evidence in the final request, so its citations carry through."""
        parts = []
        for start, end, group in ev.windows(items, window_s):
            sentences, _ = self._once(client, body(evidence=group, instructions=llm.MAP_INSTRUCTIONS), validator)
            lines = [f"- {s.text} [{', '.join(s.keys)}]" for s in sentences[:MAP_MAX_SENTENCES]]
            if lines:
                parts.append(f"Window {ev.to_hms(start)}–{ev.to_hms(end)}:\n" + "\n".join(lines))
        if not parts:
            return "(no evidence was found)"
        return ("Summaries of the video in 5-minute windows. Cite the evidence keys shown in brackets.\n\n" + "\n\n".join(parts))

    # Quiz cards (ADR-0019) -------------------------------------------------------------------------------------
    def run_quiz(self, quiz_id: str) -> None:
        with self._db() as conn, transaction(conn):
            row = conn.execute("SELECT * FROM quizzes WHERE quiz_id = ?", (quiz_id,)).fetchone()
            if row is None or row["status"] != "queued":
                return
            conn.execute("UPDATE quizzes SET status = 'running' WHERE quiz_id = ?", (quiz_id,))
        code, message = "E_INTERNAL", "The quiz could not be written"
        try:
            self._write_quiz(quiz_id, row["video_id"], int(row["count"]), row["around_s"])
            return
        except TurnFailed as failure:
            code, message = failure.code, failure.message
        except LeaseTimeout:
            title = self._gpu_holder_title()
            code, message = "E_LEASE_TIMEOUT", (f"The graphics card is busy with {title}" if title else "The graphics card is busy")
        except LeaseError as error:
            code, message = "E_LEASE_TIMEOUT", f"Lost the graphics card while writing the quiz: {error}"
        except OllamaUnavailable as error:
            code, message = "E_OLLAMA_UNAVAILABLE", str(error)[:300]
        except q.QdrantUnavailable as error:
            code, message = "E_QDRANT_UNAVAILABLE", str(error)[:300]
        except ModelUnavailable as error:
            code, message = "E_MODEL_LOAD", str(error)[:300]
        except Exception as error:
            log.exception("Writing quiz %s failed", quiz_id)
            message = f"{type(error).__name__}: {error}"[:300]
        with self._db() as conn, transaction(conn):
            conn.execute("UPDATE quizzes SET status = 'failed', error_code = ?, error_message = ?,"
                         " finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE quiz_id = ?", (code, message, quiz_id))

    def _quiz_evidence(self, video_id: str, around_s: float | None) -> list[ev.Evidence]:
        """The lecture's transcript and slide records over its whole length, or within 90 s of ``around_s``. When they do
        not fit the evidence budget, every other record is kept until they do, so the whole lecture stays covered."""
        from wele.qa.quiz import AROUND_WINDOW_S

        backends = self.backends
        question = "the key ideas of this lecture"
        client = backends.qdrant()
        try:
            if q.ALIAS not in client.aliases():
                return []
            searcher = Searcher(client, QueryVectors.embed(backends.embedder(), question, None), question, None,
                                point_window_s=self.settings.qa_point_window_s)
            if around_s is not None:
                plan = searcher.range(video_id, max(0.0, around_s - AROUND_WINDOW_S), around_s + AROUND_WINDOW_S)
            else:
                plan = searcher.summary(video_id)
        finally:
            client.close()
        items = ev.from_hits(plan.hits)
        budget = self.settings.qa_evidence_token_budget
        while len(items) > 4 and ev.total_tokens(items) > budget:
            items = items[::2]
        if ev.total_tokens(items) > budget:
            items = ev.fit_budget(items, budget)
        return ev.from_hits([h for h in plan.hits if any(h.record_id == e.record_id for e in items)])

    def _write_quiz(self, quiz_id: str, video_id: str, count: int, around_s: float | None) -> None:
        from wele.qa import quiz as quizzes
        from wele.qa.render import citation as citation_of

        self._video(video_id)
        items = self._quiz_evidence(video_id, around_s)
        if not items:
            raise TurnFailed("E_INSUFFICIENT_EVIDENCE", "This lecture has nothing to quiz you on yet")
        evidence = {e.key: e for e in items}
        client = self.backends.llm()
        name, ref = self._model(client, False)
        listing = "\n\n".join(e.render(with_title=False) for e in items)
        body = quizzes.quiz_body(name, count, listing, temperature=self.settings.qa_temperature,
                                 num_ctx=self.settings.qa_num_ctx, keep_alive=llm.KEEP_ALIVE)
        with self.lease.hold("qa quiz", timeout_s=self.settings.gpu_lease_timeout_api_s, priority=API_PRIORITY) as held:
            held.check()
            try:
                content = client.chat(body)
            except httpx.HTTPError as error:
                raise TurnFailed("E_OLLAMA_UNAVAILABLE", f"The model did not answer: {error}"[:300]) from None
        cards: list[tuple[str, str, ev.Evidence]] = []
        seen: set[str] = set()
        for raw in quizzes.parse_items(content):
            asked, answer = str(raw.get("question") or "").strip(), str(raw.get("answer") or "").strip()
            keys = [str(k).strip() for k in raw.get("citations") or [] if str(k).strip() in evidence]
            if not asked or not answer or not keys or asked.lower() in seen:
                continue  # no valid citation: dropped, exactly as an answer sentence is
            seen.add(asked.lower())
            cards.append((asked, answer, evidence[keys[0]]))
            if len(cards) >= count:
                break
        if not cards:
            raise TurnFailed("E_INSUFFICIENT_EVIDENCE", "The lecture did not give enough to write questions from")
        # Cards are written in the lecture's language when it is hi, ta or ml (English if the translation fails).
        language, texts = "en", [t for asked, answer, _ in cards for t in (asked, answer)]
        with self._db() as conn:
            primary = conn.execute("SELECT primary_language FROM videos WHERE video_id = ?", (video_id,)).fetchone()
        wanted = primary["primary_language"] if primary and primary["primary_language"] in ("hi", "ta", "ml") else "en"
        if wanted != "en":
            local = translate_texts(self.backends.translate, texts, wanted)
            if local is not None:
                language, texts = wanted, local
        with self._db() as conn, transaction(conn):
            for i, (_, _, item) in enumerate(cards):
                quizzes.add_card(conn, quiz_id, video_id, language, texts[2 * i], texts[2 * i + 1], citation_of(item, library=False))
            conn.execute("UPDATE quizzes SET status = 'completed', model_ref = ?,"
                         " finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE quiz_id = ?", (ref, quiz_id))

    def _frame_unavailable(self, intent: intents.Intent, validator: cite.Validator) -> list[cite.CheckedSentence]:
        """A visual question that still cites no frame: "The frame at ... isn't available", offering the nearest frame."""
        nearest = validator.nearest_frame()
        if nearest is None:
            return []
        at = intents.hms(intent.t or 0.0)
        text = f"The frame at {at} isn't available; the nearest frame is at {intents.hms(nearest.start)}."
        return [cite.CheckedSentence(text, [nearest.key])]


@dataclass
class _Result:
    sentences: list[cite.CheckedSentence]
    insufficient: bool
    low_confidence: bool
    suggestions: list[str]
    streamed_final: bool


def image_b64(path: Any, max_side: int) -> str:
    """The keyframe PNG with its longest side at most ``max_side`` px, as base64."""
    import base64
    import io

    from PIL import Image

    with Image.open(path) as opened:
        image = opened.convert("RGB")
        if max(image.size) > max_side:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format=IMAGE_FORMAT)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
