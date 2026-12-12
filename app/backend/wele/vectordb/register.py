"""Registers the Indexing stages (WF-01 section 5) in a stage registry, like ``register_speech``/``register_visual``."""

from __future__ import annotations

from wele.worker.stages import StageRegistry


def register_indexing(registry: StageRegistry) -> None:
    from wele.embedding.records import chunking_reuse, chunking_stage
    from wele.embedding.stages import embedding_reuse, embedding_stage
    from wele.multilingual.pivot import pivot_reuse, pivot_translation_stage
    from wele.vectordb.upsert import vector_upsert_stage

    registry.register("pivot_translation", pivot_translation_stage, gpu=True, reuse=pivot_reuse)
    registry.register("chunking", chunking_stage, gpu=False, reuse=chunking_reuse)
    registry.register("embedding", embedding_stage, gpu=True, reuse=embedding_reuse)
    registry.register("vector_upsert", vector_upsert_stage, gpu=False)
