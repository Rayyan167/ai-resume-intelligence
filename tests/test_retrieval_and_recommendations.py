import pytest

from apps.ai_engine.recommendations import (
    NO_EVIDENCE_TEXT, generate_recommendations, validate_evidence_analysis, validate_improvement_plan,
)
from apps.ai_engine.retrieval import retrieve_evidence, retrieve_top_chunks
from apps.ai_engine.schemas import EvidenceAnalysis, ImprovementPlan
from apps.analyses.models import ResumeAnalysis
from apps.resumes.models import ResumeChunk
from tests.fakes import FakeAI, unit


@pytest.fixture
def analysis_with_chunks(db):
    analysis = ResumeAnalysis.objects.create(original_filename="r.pdf", file_type="pdf", job_description="jd")
    chunks = [
        ResumeChunk.objects.create(analysis=analysis, section="experience", chunk_index=0, text="Django APIs", embedding=unit(0)),
        ResumeChunk.objects.create(analysis=analysis, section="projects", chunk_index=1, text="Docker project", embedding=unit(0, 1)),
        ResumeChunk.objects.create(analysis=analysis, section="education", chunk_index=2, text="BSc", embedding=unit(5)),
    ]
    return analysis, chunks


# ------------------------------------------------------------------ retrieval
def test_top_k_is_ranked_by_similarity(analysis_with_chunks):
    analysis, chunks = analysis_with_chunks
    results = retrieve_top_chunks(analysis.pk, unit(0), top_k=2, min_similarity=0.0)
    assert [r["chunk_id"] for r in results] == [chunks[0].pk, chunks[1].pk]
    assert results[0]["similarity"] == pytest.approx(1.0)
    assert results[1]["similarity"] == pytest.approx(0.7071, abs=1e-3)
    assert results[0]["section"] == "experience"


def test_min_similarity_filters_weak_chunks(analysis_with_chunks):
    analysis, chunks = analysis_with_chunks
    results = retrieve_top_chunks(analysis.pk, unit(0), top_k=3, min_similarity=0.9)
    assert [r["chunk_id"] for r in results] == [chunks[0].pk]


def test_empty_retrieval_when_nothing_is_similar(analysis_with_chunks):
    analysis, _ = analysis_with_chunks
    assert retrieve_top_chunks(analysis.pk, unit(300), top_k=3, min_similarity=0.5) == []


def test_retrieval_is_scoped_to_one_analysis(analysis_with_chunks):
    analysis, _ = analysis_with_chunks
    other = ResumeAnalysis.objects.create(original_filename="o.pdf", file_type="pdf", job_description="jd")
    ResumeChunk.objects.create(analysis=other, section="experience", chunk_index=0, text="other", embedding=unit(0))
    results = retrieve_top_chunks(analysis.pk, unit(0), top_k=10, min_similarity=0.0)
    assert all(r["chunk_id"] in set(analysis.chunks.values_list("pk", flat=True)) for r in results)


def test_retrieve_evidence_maps_each_requirement(analysis_with_chunks):
    analysis, _ = analysis_with_chunks
    evidence = retrieve_evidence(analysis.pk, {"Django": unit(0), "Kubernetes": unit(400)}, top_k=1, min_similarity=0.5)
    assert len(evidence["Django"]) == 1
    assert evidence["Kubernetes"] == []
    assert retrieve_top_chunks(analysis.pk, unit(0), top_k=0, min_similarity=0) == []


# ------------------------------------------------------------------ post-validation
EVIDENCE = {
    "Python": [{"chunk_id": 1, "section": "experience", "text": "Python APIs", "similarity": 0.9}],
    "Kubernetes": [],
    "Docker": [{"chunk_id": 2, "section": "projects", "text": "Docker", "similarity": 0.7}],
}


def test_invalid_chunk_ids_are_removed_and_unsupported_claims_downgraded():
    raw = EvidenceAnalysis.model_validate({"overall_summary": "ok", "requirement_assessments": [
        {"requirement": "Python", "status": "demonstrated", "evidence_chunk_ids": [1, 2, 77], "explanation": "x"},
        {"requirement": "Kubernetes", "status": "demonstrated", "evidence_chunk_ids": [1], "explanation": "made up"},
        {"requirement": "Invented", "status": "demonstrated", "evidence_chunk_ids": [1], "explanation": "x"},
    ]})
    result, report = validate_evidence_analysis(raw, EVIDENCE)
    by_req = {a["requirement"]: a for a in result["requirement_assessments"]}
    assert list(by_req) == ["Python", "Kubernetes", "Docker"]  # invented requirement dropped, order kept
    assert by_req["Python"]["evidence_chunk_ids"] == [1]  # chunk 2 belongs to Docker, 77 does not exist
    assert by_req["Kubernetes"]["status"] == "not_found"
    assert by_req["Kubernetes"]["explanation"].startswith(NO_EVIDENCE_TEXT)
    assert by_req["Docker"]["status"] == "not_found"  # not assessed by the AI -> filled in
    assert report["downgraded_requirements"] == ["Kubernetes"]
    assert report["added_missing_requirements"] == ["Docker"]
    assert set(report["removed_chunk_ids"]) == {1, 2, 77}


def test_recommendation_citations_are_validated():
    plan = ImprovementPlan.model_validate({"recommendations": [
        {"title": "t", "detail": "d", "kind": "present_better", "supporting_chunk_ids": [1, 5]}
    ]})
    report = {"removed_chunk_ids": []}
    output = validate_improvement_plan(plan, EVIDENCE, report)
    assert output[0]["supporting_chunk_ids"] == [1]
    assert report["removed_chunk_ids"] == [5]


def test_generate_recommendations_end_to_end_with_fake_ai():
    result = generate_recommendations(FakeAI(), EVIDENCE, {"missing": ["Kubernetes"]}, ["Kubernetes"])
    assessments = {a["requirement"]: a for a in result["evidence_analysis"]["requirement_assessments"]}
    assert assessments["Python"]["evidence_chunk_ids"] == [1]  # fake id 999999 removed
    assert assessments["Kubernetes"]["status"] == "not_found"  # "trust me" claim downgraded
    assert result["improvements"][0]["supporting_chunk_ids"] == []
    assert 999999 in result["validation"]["removed_chunk_ids"]
