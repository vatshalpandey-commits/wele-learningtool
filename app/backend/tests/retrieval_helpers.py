"""A deterministic retrieval query for the tests: the product's four-leg hybrid body with the fake embedder."""

from __future__ import annotations

from indexing_fixtures import fake_embedding

from wele.retrieval.search import QueryVectors, hybrid_body, video_only
from wele.vectordb.qdrant import ALIAS, QdrantClient


def hybrid_ids(client: QdrantClient, video_id: str, question: str, limit: int = 8) -> list[str]:
    embedding = fake_embedding(question)
    body = hybrid_body(QueryVectors(embedding, embedding), video_only(video_id), limit)
    return [str(point["id"]) for point in client.query(ALIAS, body)]
