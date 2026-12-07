"""
Integration tests that need a REAL PostgreSQL database with the pgvector extension.

They are skipped unless RUN_PGVECTOR_TESTS=1 is set (config/settings_test.py then keeps the
PostgreSQL DATABASES setting from .env instead of switching to SQLite). Run them with:

    $env:RUN_PGVECTOR_TESTS = "1"; pytest -m pgvector        (PowerShell)
"""
import pytest
from django.conf import settings
from django.db import connection

from apps.ai_engine.retrieval import retrieve_top_chunks, uses_pgvector
from apps.analyses.models import ResumeAnalysis
from apps.resumes.models import ResumeChunk
from tests.fakes import unit

pytestmark = [
    pytest.mark.pgvector,
    pytest.mark.skipif(
        not getattr(settings, "RUN_PGVECTOR_TESTS", False),
        reason="needs PostgreSQL + pgvector; set RUN_PGVECTOR_TESTS=1 to run",
    ),
    pytest.mark.django_db,
]


def test_vector_extension_and_hnsw_index_exist():
    with connection.cursor() as cursor:
        cursor.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        assert cursor.fetchone() is not None
        cursor.execute("SELECT indexdef FROM pg_indexes WHERE indexname = 'chunk_embedding_hnsw'")
        row = cursor.fetchone()
    assert row is not None and "hnsw" in row[0] and "vector_cosine_ops" in row[0]


def test_database_cosine_ranking_matches_python():
    assert uses_pgvector()
    analysis = ResumeAnalysis.objects.create(original_filename="r.pdf", file_type="pdf", job_description="jd")
    a = ResumeChunk.objects.create(analysis=analysis, section="experience", chunk_index=0, text="a", embedding=unit(0))
    b = ResumeChunk.objects.create(analysis=analysis, section="skills", chunk_index=1, text="b", embedding=unit(0, 1))
    ResumeChunk.objects.create(analysis=analysis, section="education", chunk_index=2, text="c", embedding=unit(7))
    results = retrieve_top_chunks(analysis.pk, unit(0), top_k=2, min_similarity=0.0)
    assert [r["chunk_id"] for r in results] == [a.pk, b.pk]
    assert results[1]["similarity"] == pytest.approx(0.7071, abs=1e-3)


def test_delete_cascades_in_postgres():
    analysis = ResumeAnalysis.objects.create(original_filename="r.pdf", file_type="pdf", job_description="jd")
    ResumeChunk.objects.create(analysis=analysis, section="experience", chunk_index=0, text="a", embedding=unit(0))
    analysis.delete()
    assert ResumeChunk.objects.count() == 0
