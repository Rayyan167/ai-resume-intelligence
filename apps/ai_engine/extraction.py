"""Structured extraction of resumes and job descriptions with Gemini (validated by Pydantic)."""
from . import prompts
from .gemini_client import GeminiClient
from .schemas import CandidateProfile, JobRequirements

MAX_PROMPT_DOCUMENT_CHARS = 30_000  # keeps prompts bounded; resumes are far shorter


def extract_candidate_profile(client: GeminiClient, resume_text: str) -> CandidateProfile:
    return client.generate_json(
        system_instruction=prompts.RESUME_EXTRACTION_SYSTEM,
        prompt=prompts.build_resume_extraction_prompt(resume_text[:MAX_PROMPT_DOCUMENT_CHARS]),
        schema=CandidateProfile,
    )


def extract_job_requirements(client: GeminiClient, job_description: str) -> JobRequirements:
    return client.generate_json(
        system_instruction=prompts.JD_EXTRACTION_SYSTEM,
        prompt=prompts.build_jd_extraction_prompt(job_description[:MAX_PROMPT_DOCUMENT_CHARS]),
        schema=JobRequirements,
    )
