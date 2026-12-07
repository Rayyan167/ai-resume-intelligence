"""
Test doubles for Gemini. No test ever talks to the real API.

FakeAI implements the same two methods the app uses on GeminiClient:
  generate_json(system_instruction=..., prompt=..., schema=..., temperature=...)
  embed(texts, task_type)
"""
import hashlib
import math
import re

from apps.ai_engine.embeddings import EMBEDDING_DIMENSIONS


def unit(*indices: int, dims: int = EMBEDDING_DIMENSIONS) -> list[float]:
    """Unit vector with equal weight on the given dimensions (handy for exact cosine values)."""
    vec = [0.0] * dims
    for i in indices:
        vec[i] = 1.0
    norm = math.sqrt(len(indices))
    return [v / norm for v in vec]


def hashed_embedding(text: str, dims: int = EMBEDDING_DIMENSIONS) -> list[float]:
    """Deterministic bag-of-words vector: texts sharing words get positive cosine similarity."""
    vec = [0.0] * dims
    for token in re.findall(r"[a-z0-9+#]+", text.lower()):
        index = int(hashlib.md5(token.encode()).hexdigest(), 16) % dims
        vec[index] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


RESUME_PROFILE = {
    "name": "Test Candidate",
    "email": "test.candidate@example.com",
    "phone": "+1 555 0100",
    "summary": "Backend developer.",
    "technical_skills": {
        "languages": ["Python", "SQL"],
        "frameworks": ["Django", "Django REST Framework"],
        "libraries": [],
        "databases": ["Postgres"],
        "tools": ["Git"],
        "cloud": [],
    },
    "soft_skills": ["Communication"],
    "experience": [
        {"title": "Backend Developer", "organization": "Acme", "duration": "Jan 2021 - Jan 2024",
         "responsibilities": ["Built REST APIs with Django"], "achievements": ["Cut response time by 40%"]}
    ],
    "education": [{"degree": "BSc Computer Science", "institution": "Test University", "year": "2020"}],
    "certifications": [],
    "projects": [{"name": "Tracker", "description": "Job tracker", "technologies": ["Docker"]}],
    "accomplishments": [],
}

JOB_REQUIREMENTS = {
    "title": "Backend Engineer",
    "required_technical_skills": ["Python", "PostgreSQL", "REST APIs", "Kubernetes"],
    "preferred_skills": ["Docker", "Python", "Celery"],  # "Python" duplicate on purpose
    "soft_skills": ["Teamwork"],
    "experience_requirements": ["3+ years of backend development"],
    "minimum_years_experience": 3,
    "education_requirements": ["Bachelor's degree in Computer Science"],
    "minimum_degree_level": "bachelor",
    "responsibilities": ["Build APIs"],
    "key_qualifications": [],
}


def evidence_analysis_from_prompt(prompt: str) -> dict:
    """Build a plausible evidence analysis that cites the first real chunk id plus one fake id."""
    ids = [int(x) for x in re.findall(r"chunk_id=(\d+)", prompt)]
    requirements = re.findall(r"REQUIREMENT: (.+)", prompt)
    assessments = []
    for i, requirement in enumerate(requirements):
        if i == 0 and ids:
            assessments.append({"requirement": requirement, "status": "demonstrated",
                                "evidence_chunk_ids": [ids[0], 999999], "explanation": "Shown in Experience."})
        else:
            # Claims "demonstrated" without evidence -> must be downgraded by post-validation.
            assessments.append({"requirement": requirement, "status": "demonstrated",
                                "evidence_chunk_ids": [], "explanation": "Trust me."})
    return {"overall_summary": "Solid backend profile.", "requirement_assessments": assessments}


IMPROVEMENT_PLAN = {
    "recommendations": [
        {"title": "Quantify API work", "detail": "Add request volumes to the Acme bullet.", "kind": "present_better",
         "related_requirements": ["REST APIs"], "supporting_chunk_ids": [999999]},
        {"title": "Learn Kubernetes", "detail": "Deploy a project to a local cluster.", "kind": "address_gap",
         "related_requirements": ["Kubernetes"], "supporting_chunk_ids": []},
    ]
}


class FakeAI:
    model = "fake-llm"
    embedding_model = "fake-embedding"

    def __init__(self, responses: dict | None = None, vectors: dict | None = None, fail_on: dict | None = None):
        self.responses = {
            "CandidateProfile": RESUME_PROFILE,
            "JobRequirements": JOB_REQUIREMENTS,
            "EvidenceAnalysis": evidence_analysis_from_prompt,
            "ImprovementPlan": IMPROVEMENT_PLAN,
            **(responses or {}),
        }
        self.vectors = vectors or {}
        self.fail_on = fail_on or {}
        self.calls: list[tuple[str, str]] = []

    def generate_json(self, *, system_instruction, prompt, schema, temperature=0.1):
        self.calls.append(("generate", schema.__name__))
        if schema.__name__ in self.fail_on:
            raise self.fail_on[schema.__name__]
        response = self.responses[schema.__name__]
        data = response(prompt) if callable(response) else response
        return schema.model_validate(data)

    def embed(self, texts, task_type):
        self.calls.append(("embed", task_type))
        if "embed" in self.fail_on:
            raise self.fail_on["embed"]
        return [self.vectors.get(t) or hashed_embedding(t) for t in texts]
