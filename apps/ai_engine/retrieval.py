"""
RAG retrieval: top-k resume chunks per requirement by vector similarity.

On PostgreSQL the ranking is done by the database with pgvector:

    SELECT ... ORDER BY embedding <=> :query LIMIT k      (CosineDistance in the ORM)

On SQLite (unit tests / quick UI work) there is no pgvector, so the same ranking is
computed in Python. Both paths return identical structures and apply the same
minimum-similarity cut-off, so "no evidence found" is reported honestly instead of
returning weakly related chunks.
"""
from django.db import connection
from pgvector.django import CosineDistance

from apps.resumes.models import ResumeChunk

from .embeddings import cosine_similarity


def _chunk_dict(chunk: ResumeChunk, similarity: float) -> dict:
    return {
        "chunk_id": chunk.pk,
        "section": chunk.section,
        "chunk_index": chunk.chunk_index,
        "text": chunk.text,
        "similarity": round(float(similarity), 4),
    }


def uses_pgvector() -> bool:
    return connection.vendor == "postgresql"


def retrieve_top_chunks(analysis_id: int, query_vector: list[float], top_k: int, min_similarity: float) -> list[dict]:
    if top_k <= 0:
        return []
    if uses_pgvector():
        rows = (
            ResumeChunk.objects.filter(analysis_id=analysis_id)
            .annotate(distance=CosineDistance("embedding", query_vector))
            .order_by("distance")[:top_k]
        )
        results = [_chunk_dict(row, 1.0 - row.distance) for row in rows]
    else:
        chunks = list(ResumeChunk.objects.filter(analysis_id=analysis_id))
        scored = sorted(
            ((chunk, cosine_similarity(query_vector, list(chunk.embedding))) for chunk in chunks),
            key=lambda pair: pair[1],
            reverse=True,
        )[:top_k]
        results = [_chunk_dict(chunk, score) for chunk, score in scored]
    return [r for r in results if r["similarity"] >= min_similarity]


def retrieve_evidence(
    analysis_id: int, query_vectors: dict[str, list[float]], top_k: int, min_similarity: float
) -> dict[str, list[dict]]:
    """Map each requirement (original text) to its retrieved chunks (possibly an empty list)."""
    return {
        requirement: retrieve_top_chunks(analysis_id, vector, top_k, min_similarity)
        for requirement, vector in query_vectors.items()
    }
