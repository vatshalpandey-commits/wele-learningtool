"""``WELE_DEV_ALLOW_MISSING_STAGES`` is off by default and ``wele-worker`` registers every stage of an
ingest job and of a transcript-translation job, so nothing needs to be skipped."""

from __future__ import annotations

from wele.config import load_settings
from wele.worker.stages import INGEST_STAGES, StageRegistry


def test_the_dev_flag_is_off_by_default() -> None:
    assert load_settings(env_file=None).dev_allow_missing_stages is False


def test_the_worker_registers_every_ingest_stage() -> None:
    from wele.asr.stages import register_speech
    from wele.multilingual.transcript_translation import register_translation
    from wele.qa.chapters import register_chaptering
    from wele.vectordb.register import register_indexing
    from wele.vision.stages import register_visual
    from wele.worker.builtin import register_builtin

    registry = StageRegistry()
    for register in (register_builtin, register_speech, register_visual, register_indexing, register_chaptering, register_translation):
        register(registry)
    assert [s for s in INGEST_STAGES if s not in registry] == []
    assert "translate_transcript" in registry
    # and wele-worker really calls them all
    import inspect

    from wele.worker import main

    source = inspect.getsource(main._run)
    for name in ("register_builtin", "register_speech", "register_visual", "register_indexing", "register_chaptering", "register_translation"):
        assert name in source
