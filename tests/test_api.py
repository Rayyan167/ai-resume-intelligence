"""API tests with DRF's APIClient. Gemini is replaced by FakeAI via get_ai_client."""
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from rest_framework.test import APIClient

from apps.ai_engine import gemini_client
from apps.ai_engine.exceptions import AIRateLimitError, AIUnavailableError
from apps.analyses.models import ResumeAnalysis
from apps.jobs.models import JobRequirementEmbedding
from apps.resumes.models import CandidateSkillEmbedding, ResumeChunk
from tests.conftest import make_scanned_pdf
from tests.fakes import FakeAI, unit

pytestmark = pytest.mark.django_db


@pytest.fixture
def api():
    return APIClient()


@pytest.fixture
def fake_ai(monkeypatch):
    holder = {"client": FakeAI()}
    monkeypatch.setattr(gemini_client, "get_ai_client", lambda: holder["client"])
    return holder


def post_analysis(api, data, job_description, filename="resume.pdf", content_type="application/pdf"):
    upload = SimpleUploadedFile(filename, data, content_type=content_type)
    return api.post("/api/analyze/", {"file": upload, "job_description": job_description}, format="multipart")


def assert_error(response, status_code, code):
    assert response.status_code == status_code, response.content
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert body["error"]["message"]


# ------------------------------------------------------------------ POST /api/analyze/
def test_analyze_pdf_full_pipeline(api, fake_ai, pdf_bytes, job_description):
    response = post_analysis(api, pdf_bytes, job_description)
    assert response.status_code == 201, response.content
    data = response.json()

    assert data["candidate"]["name"] == "Test Candidate"
    assert data["job_title"] == "Backend Engineer"
    req = {m["requirement"]: m for m in data["match_results"]["required_technical"]}
    assert req["Python"]["match_type"] == "exact"
    assert req["PostgreSQL"]["match_type"] == "exact" and req["PostgreSQL"]["matched_skill"] == "Postgres"
    assert req["Kubernetes"]["match_type"] == "missing"
    preferred = [m["requirement"] for m in data["match_results"]["preferred"]]
    assert "Python" not in preferred  # de-duplicated: not counted twice
    assert data["score_breakdown"]["label"] == "Estimated alignment score"
    assert 0 <= data["score"] <= 100
    assert data["chunk_count"] > 0

    # Retrieved evidence and AI text are separate fields; AI citations were post-validated.
    assert set(data["retrieved_evidence"]) >= {"Python", "Kubernetes"}
    assessments = data["recommendations"]["evidence_analysis"]["requirement_assessments"]
    valid_ids = set(ResumeChunk.objects.filter(analysis_id=data["id"]).values_list("pk", flat=True))
    for a in assessments:
        assert set(a["evidence_chunk_ids"]) <= valid_ids
        if not a["evidence_chunk_ids"]:
            assert a["status"] == "not_found"
    assert 999999 in data["recommendations"]["validation"]["removed_chunk_ids"]
    assert "personal data" in data["notices"]["personal_data"]

    analysis = ResumeAnalysis.objects.get(pk=data["id"])
    assert CandidateSkillEmbedding.objects.filter(analysis=analysis).exists()
    assert JobRequirementEmbedding.objects.filter(analysis=analysis, match_type="missing", text="Kubernetes").exists()


def test_analyze_docx(api, fake_ai, docx_bytes, job_description):
    response = post_analysis(
        api, docx_bytes, job_description, "cv.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert response.status_code == 201
    assert response.json()["file_type"] == "docx"


def test_semantic_match_reaches_api_response(api, fake_ai, pdf_bytes, job_description):
    fake_ai["client"] = FakeAI(vectors={"Celery": unit(0, 1), "Django": unit(0, 1, 2)})
    data = post_analysis(api, pdf_bytes, job_description).json()
    celery = next(m for m in data["match_results"]["preferred"] if m["requirement"] == "Celery")
    assert celery["match_type"] == "semantic"
    assert celery["matched_skill"] == "Django"
    assert celery["similarity"] == pytest.approx(0.8165, abs=1e-3)


def test_jd_without_requirements_gives_null_score(api, fake_ai, pdf_bytes, job_description):
    fake_ai["client"] = FakeAI(responses={"JobRequirements": {"title": "Vague role"}})
    response = post_analysis(api, pdf_bytes, job_description)
    assert response.status_code == 201
    assert response.json()["score"] is None


def test_recommendation_failure_still_saves_analysis(api, fake_ai, pdf_bytes, job_description):
    fake_ai["client"] = FakeAI(fail_on={"EvidenceAnalysis": AIUnavailableError()})
    response = post_analysis(api, pdf_bytes, job_description)
    assert response.status_code == 201
    data = response.json()
    assert data["recommendations"] is None
    assert "temporarily unavailable" in data["recommendations_error"]
    assert data["score"] is not None


def test_extraction_failure_returns_error_and_saves_nothing(api, fake_ai, pdf_bytes, job_description):
    fake_ai["client"] = FakeAI(fail_on={"CandidateProfile": AIRateLimitError()})
    assert_error(post_analysis(api, pdf_bytes, job_description), 429, "ai_rate_limited")
    assert ResumeAnalysis.objects.count() == 0


def test_embedding_failure_saves_nothing(api, fake_ai, pdf_bytes, job_description):
    fake_ai["client"] = FakeAI(fail_on={"embed": AIUnavailableError()})
    assert_error(post_analysis(api, pdf_bytes, job_description), 503, "ai_unavailable")
    assert ResumeAnalysis.objects.count() == 0


def test_missing_api_key_returns_503(api, pdf_bytes, job_description, settings):
    settings.GEMINI_API_KEY = ""
    assert_error(post_analysis(api, pdf_bytes, job_description), 503, "ai_not_configured")


def test_document_errors_are_reported_even_without_api_key(api, job_description, settings):
    settings.GEMINI_API_KEY = ""
    assert_error(post_analysis(api, b"%PDF-1.4 broken", job_description), 422, "corrupted_document")


def test_wrong_file_type_rejected_before_any_ai_call(api, fake_ai, job_description):
    response = post_analysis(api, b"hello", job_description, "notes.txt", "text/plain")
    assert_error(response, 415, "unsupported_file_type")
    assert fake_ai["client"].calls == []


def test_scanned_pdf_rejected(api, fake_ai, job_description):
    assert_error(post_analysis(api, make_scanned_pdf(), job_description, "scan.pdf"), 422, "scanned_pdf_not_supported")


def test_oversized_upload_rejected(api, fake_ai, job_description, settings):
    settings.MAX_UPLOAD_SIZE_BYTES = 100
    assert_error(post_analysis(api, b"%PDF-" + b"0" * 500, job_description), 413, "file_too_large")


def test_short_job_description_rejected(api, fake_ai, pdf_bytes):
    assert_error(post_analysis(api, pdf_bytes, "Too short"), 400, "invalid_job_description")
    assert fake_ai["client"].calls == []


def test_missing_fields_return_validation_error(api, fake_ai):
    response = api.post("/api/analyze/", {}, format="multipart")
    assert_error(response, 400, "validation_error")
    assert "file" in response.json()["error"]["details"]["fields"]


def test_json_body_is_rejected(api, fake_ai):
    response = api.post("/api/analyze/", {"job_description": "x"}, format="json")
    assert_error(response, 415, "unsupported_media_type")


def test_unexpected_exception_is_hidden(api, fake_ai, pdf_bytes, job_description, monkeypatch):
    import apps.analyses.views as views

    def boom(**kwargs):
        raise RuntimeError("database password is hunter2")

    monkeypatch.setattr(views, "run_analysis", boom)
    response = post_analysis(api, pdf_bytes, job_description)
    assert_error(response, 500, "internal_error")
    assert "hunter2" not in response.content.decode()


# ------------------------------------------------------------------ list / detail / delete
def test_list_detail_and_delete_cascade(api, fake_ai, pdf_bytes, job_description):
    analysis_id = post_analysis(api, pdf_bytes, job_description).json()["id"]
    post_analysis(api, pdf_bytes, job_description)

    listing = api.get("/api/analyses/").json()
    assert listing["count"] == 2
    assert listing["results"][0]["id"] > listing["results"][1]["id"]  # newest first
    assert set(listing["results"][0]) == {"id", "original_filename", "job_title", "candidate_name", "score", "created_at"}

    detail = api.get(f"/api/analyses/{analysis_id}/")
    assert detail.status_code == 200 and detail.json()["id"] == analysis_id

    assert ResumeChunk.objects.filter(analysis_id=analysis_id).exists()
    assert api.delete(f"/api/analyses/{analysis_id}/").status_code == 204
    assert not ResumeChunk.objects.filter(analysis_id=analysis_id).exists()
    assert not CandidateSkillEmbedding.objects.filter(analysis_id=analysis_id).exists()
    assert not JobRequirementEmbedding.objects.filter(analysis_id=analysis_id).exists()
    assert_error(api.get(f"/api/analyses/{analysis_id}/"), 404, "not_found")
    assert_error(api.delete(f"/api/analyses/{analysis_id}/"), 404, "not_found")


def test_method_not_allowed_uses_error_shape(api):
    assert_error(api.put("/api/analyses/1/", {}), 405, "method_not_allowed")


# ------------------------------------------------------------------ dashboard / health
def test_dashboard_empty(api):
    data = api.get("/api/dashboard/").json()
    assert data["total_analyses"] == 0
    assert data["average_score"] is None
    assert data["latest_analysis"] is None
    assert data["common_missing_skills"] == []


def test_dashboard_aggregates(api):
    def make(score, missing):
        return ResumeAnalysis.objects.create(
            original_filename="r.pdf", file_type="pdf", job_description="jd", job_title="Dev", score=score,
            match_results={"required_technical": [{"requirement": r, "match_type": "missing"} for r in missing],
                           "preferred": [{"requirement": "Python", "match_type": "exact"}]},
        )

    make(60, ["Kubernetes", "AWS"])
    make(80, ["k8s"])
    latest = make(None, ["Kubernetes"])
    data = api.get("/api/dashboard/").json()
    assert data["total_analyses"] == 3
    assert data["average_score"] == 70.0  # null scores are excluded from the average
    assert data["latest_analysis"]["id"] == latest.id
    assert data["common_missing_skills"][0] == {"skill": "Kubernetes", "count": 3}  # k8s counted as Kubernetes
    assert {"skill": "AWS", "count": 1} in data["common_missing_skills"]


def test_health_never_exposes_the_key(api, settings):
    settings.GEMINI_API_KEY = "super-secret-key"
    response = api.get("/api/health/")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["gemini_configured"] is True
    assert "super-secret-key" not in response.content.decode()


def test_openapi_schema_is_served(api):
    response = api.get("/api/schema/")
    assert response.status_code == 200
    assert b"/api/analyze/" in response.content
