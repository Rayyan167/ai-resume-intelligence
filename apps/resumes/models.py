from django.db import models
from pgvector.django import HnswIndex, VectorField

from apps.ai_engine.embeddings import EMBEDDING_DIMENSIONS


class ResumeChunk(models.Model):
    """A section-aware piece of resume text + its embedding, used for RAG retrieval."""

    analysis = models.ForeignKey("analyses.ResumeAnalysis", on_delete=models.CASCADE, related_name="chunks")
    section = models.CharField(max_length=50)
    chunk_index = models.PositiveIntegerField()
    text = models.TextField()
    embedding = VectorField(dimensions=EMBEDDING_DIMENSIONS)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["analysis_id", "chunk_index"]
        constraints = [
            models.UniqueConstraint(fields=["analysis", "chunk_index"], name="unique_chunk_per_analysis")
        ]
        indexes = [
            # Approximate nearest-neighbour index for cosine distance (pgvector HNSW).
            # Created only on PostgreSQL - see migration 0001.
            HnswIndex(
                name="chunk_embedding_hnsw",
                fields=["embedding"],
                m=16,
                ef_construction=64,
                opclasses=["vector_cosine_ops"],
            ),
        ]

    def __str__(self) -> str:
        return f"Chunk {self.chunk_index} ({self.section}) of analysis {self.analysis_id}"


class CandidateSkillEmbedding(models.Model):
    """One skill extracted from the resume, with its embedding (for semantic matching)."""

    analysis = models.ForeignKey(
        "analyses.ResumeAnalysis", on_delete=models.CASCADE, related_name="candidate_skill_embeddings"
    )
    name = models.CharField(max_length=200)  # original wording from the resume
    normalized_name = models.CharField(max_length=200)
    category = models.CharField(max_length=30)  # languages / frameworks / ... / soft_skills
    embedding = VectorField(dimensions=EMBEDDING_DIMENSIONS)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=["analysis", "normalized_name"], name="cand_skill_lookup_idx")]

    def __str__(self) -> str:
        return self.name
