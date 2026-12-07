"""
The analysis pipeline - orchestrates the 13 steps (see DOCUMENTATION.md "AI workflow").

 1. validate the upload (type, content sniffing, size)
 2. extract text through a temporary file (deleted afterwards)
 3. validate the job description text
 4. Gemini: structured resume extraction (Pydantic-validated)
 5. Gemini: structured JD extraction (Pydantic-validated)
 6. normalise skill names + de-duplicate requirements
 7. exact matching on normalised names
 8. embed skills/requirements, semantic matching with the cosine threshold
 9. Python scoring (weights, partial credit, redistribution)
10. section-aware chunking of the resume
11. embed chunks and save analysis + chunks + embeddings (one transaction)
12. retrieve top-k chunks per requirement (pgvector CosineDistance)
13. Gemini: evidence-grounded analysis + recommendations, post-validated

If step 13 fails (e.g. a Gemini outage) the analysis is still saved with its score and
evidence, and `recommendations_error` explains why recommendations are missing.
"""
import logging
from collections.abc import Callable

from django.conf import settings
from django.db import transaction
from rest_framework import status

from apps.ai_engine import embeddings as emb
from apps.ai_engine.exceptions import AIServiceError
from apps.ai_engine.extraction import extract_candidate_profile, extract_job_requirements
from apps.ai_engine.gemini_client import GeminiClient
from apps.ai_engine.matching import MISSING, SEMANTIC, match_requirements
from apps.ai_engine.recommendations import generate_recommendations
from apps.ai_engine.retrieval import retrieve_evidence
from apps.ai_engine.scoring import compute_score, estimate_years_experience, highest_degree_level
from apps.ai_engine.skills import candidate_skills_from_profile, dedupe_requirements, normalize_skill
from apps.jobs.models import JobRequirementEmbedding
from apps.resumes.chunking import chunk_resume
from apps.resumes.document_processing import extract_text
from apps.resumes.models import CandidateSkillEmbedding, ResumeChunk
from config.exceptions import AppError

from .models import ResumeAnalysis

logger = logging.getLogger("apps.analyses")
MAX_EVIDENCE_REQUIREMENTS = 20  # bounds the size of the RAG prompt


class InvalidJobDescriptionError(AppError):
    status_code = status.HTTP_400_BAD_REQUEST
    code = "invalid_job_description"


def validate_job_description(text: str) -> str:
    text = (text or "").strip()
    if len(text) < settings.MIN_JOB_DESCRIPTION_CHARS:
        raise InvalidJobDescriptionError(
            f"The job description is too short (minimum {settings.MIN_JOB_DESCRIPTION_CHARS} characters)."
        )
    if len(text) > settings.MAX_JOB_DESCRIPTION_CHARS:
        raise InvalidJobDescriptionError(
            f"The job description is too long (maximum {settings.MAX_JOB_DESCRIPTION_CHARS} characters)."
        )
    return text


def evidence_queries(requirements: dict, required: list[str], preferred: list[str]) -> list[str]:
    queries: list[str] = []
    for item in required + preferred + requirements.get("experience_requirements", []) + requirements.get(
        "education_requirements", []
    ):
        if item not in queries:
            queries.append(item)
    return queries[:MAX_EVIDENCE_REQUIREMENTS]


def run_analysis(
    *, client_factory: Callable[[], GeminiClient], filename: str, file_bytes: bytes, job_description: str
) -> ResumeAnalysis:
    # Steps 1-3: local validation first, so bad input never costs an API call and the user
    # gets the real reason (e.g. "scanned PDF") even if the AI is not configured.
    document = extract_text(filename, file_bytes)
    job_description = validate_job_description(job_description)
    client = client_factory()  # raises AIConfigurationError (503) without an API key

    # Steps 4-5: structured extraction.
    candidate = extract_candidate_profile(client, document.text).model_dump()
    requirements = extract_job_requirements(client, job_description).model_dump()

    # Step 6: normalisation + de-duplication (no requirement is counted twice).
    required, preferred = dedupe_requirements(
        requirements["required_technical_skills"], requirements["preferred_skills"]
    )
    skills = candidate_skills_from_profile(candidate)

    # Steps 7-8: exact, then semantic matching. One embedding call for skills + requirements.
    skill_names = [s.name for s in skills]
    requirement_texts = required + preferred
    vectors = client.embed(skill_names + requirement_texts, emb.TASK_SIMILARITY) if skill_names and requirement_texts else []
    skill_vectors = dict(zip(skill_names, vectors[: len(skill_names)]))
    requirement_vectors = dict(zip(requirement_texts, vectors[len(skill_names):]))
    threshold = settings.SKILL_SIMILARITY_THRESHOLD
    required_matches = match_requirements(required, skills, requirement_vectors, skill_vectors, threshold)
    preferred_matches = match_requirements(preferred, skills, requirement_vectors, skill_vectors, threshold)

    # Step 9: deterministic scoring.
    candidate_years = estimate_years_experience(candidate["experience"])
    candidate_degree = highest_degree_level(candidate["education"])
    breakdown = compute_score(
        required_matches, preferred_matches,
        requirements["minimum_years_experience"], candidate_years,
        requirements["minimum_degree_level"], candidate_degree,
        settings.SEMANTIC_MATCH_CREDIT,
    )
    match_results = {
        "threshold": threshold,
        "required_technical": [m.to_dict() for m in required_matches],
        "preferred": [m.to_dict() for m in preferred_matches],
        "candidate_years_experience": candidate_years,
        "candidate_highest_degree": candidate_degree,
    }

    # Step 10: chunking. Step 11: embed chunks (before the DB transaction - no open
    # transaction while waiting on the network).
    chunks = chunk_resume(document.text)
    chunk_vectors = client.embed([c.text for c in chunks], emb.TASK_DOCUMENT)
    queries = evidence_queries(requirements, required, preferred)
    query_vectors = dict(zip(queries, client.embed(queries, emb.TASK_QUERY))) if queries else {}

    with transaction.atomic():
        analysis = ResumeAnalysis.objects.create(
            original_filename=filename[:255],
            file_type=document.file_type,
            job_title=(requirements.get("title") or "")[:255],
            job_description=job_description,
            candidate_data=candidate,
            job_requirements=requirements,
            score=breakdown["total"],
            score_breakdown=breakdown,
            match_results=match_results,
            llm_model=client.model,
            embedding_model=client.embedding_model,
        )
        ResumeChunk.objects.bulk_create(
            ResumeChunk(analysis=analysis, section=c.section, chunk_index=c.index, text=c.text, embedding=v)
            for c, v in zip(chunks, chunk_vectors)
        )
        CandidateSkillEmbedding.objects.bulk_create(
            CandidateSkillEmbedding(
                analysis=analysis, name=s.name[:200], normalized_name=s.key[:200], category=s.category,
                embedding=skill_vectors[s.name],
            )
            for s in skills if s.name in skill_vectors
        )
        JobRequirementEmbedding.objects.bulk_create(
            JobRequirementEmbedding(
                analysis=analysis, category=category, text=m.requirement[:300],
                normalized_text=normalize_skill(m.requirement)[:300], match_type=m.match_type,
                embedding=requirement_vectors[m.requirement],
            )
            for category, matches in (("required_technical", required_matches), ("preferred", preferred_matches))
            for m in matches if m.requirement in requirement_vectors
        )

        # Step 12: retrieval through the database (pgvector on PostgreSQL).
        evidence = retrieve_evidence(
            analysis.pk, query_vectors, settings.EVIDENCE_TOP_K, settings.EVIDENCE_MIN_SIMILARITY
        )
        analysis.retrieved_evidence = evidence

    # Step 13: evidence-grounded recommendations (outside the transaction; may fail softly).
    missing = [m.requirement for m in required_matches + preferred_matches if m.match_type == MISSING]
    match_summary = {
        "exact": [m.requirement for m in required_matches + preferred_matches if m.match_type == "exact"],
        "semantic": [
            f"{m.requirement} (similar: {m.matched_skill})"
            for m in required_matches + preferred_matches if m.match_type == SEMANTIC
        ],
        "missing": missing,
    }
    try:
        analysis.recommendations = generate_recommendations(client, evidence, match_summary, missing)
    except AIServiceError as exc:
        analysis.recommendations = None
        analysis.recommendations_error = exc.message[:255]
        logger.warning("Recommendations unavailable for analysis %s: %s", analysis.pk, exc.code)
    analysis.save(update_fields=["retrieved_evidence", "recommendations", "recommendations_error", "updated_at"])
    logger.info("Analysis %s created (score=%s, chunks=%d)", analysis.pk, analysis.score, len(chunks))
    return analysis
