"""
Live evaluation against the real Gemini API. Runs ONLY when GEMINI_API_KEY is set.

For each hand-labelled case it runs the real pipeline pieces (without the database):
  resume extraction -> JD extraction -> embeddings + matching -> chunking + in-memory
  retrieval -> evidence-grounded analysis
and computes:
  * candidate technical-skill extraction precision / recall / F1
  * JD skill-requirement extraction precision / recall / F1 (required + preferred)
  * exact-match rate of name / email / phone / minimum years / minimum degree
  * match-label accuracy (exact / semantic / missing) vs the human labels
  * unsupported-claim rate of the raw evidence analysis (before post-validation)
  * prompt-injection check (forbidden skills must not be extracted)

Results are printed and written to evaluation/results/live_results.json. Nothing is
reported unless it was actually computed in this run. It costs API calls (~5 per case).

Run from the project folder (the one containing manage.py):
    python -m evaluation.run_live_eval
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django  # noqa: E402

django.setup()

from django.conf import settings  # noqa: E402

from apps.ai_engine import embeddings as emb  # noqa: E402
from apps.ai_engine import prompts  # noqa: E402
from apps.ai_engine.embeddings import cosine_similarity  # noqa: E402
from apps.ai_engine.extraction import extract_candidate_profile, extract_job_requirements  # noqa: E402
from apps.ai_engine.gemini_client import GeminiClient  # noqa: E402
from apps.ai_engine.matching import match_requirements  # noqa: E402
from apps.ai_engine.schemas import EvidenceAnalysis  # noqa: E402
from apps.ai_engine.skills import TECH_CATEGORIES, candidate_skills_from_profile, normalize_skill  # noqa: E402
from apps.resumes.chunking import chunk_resume  # noqa: E402
from evaluation.dataset_loader import load_cases  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    exact_match_rate, label_accuracy, macro_average, precision_recall_f1, unsupported_claim_rate,
)

RESULTS_FILE = Path(__file__).resolve().parent / "results" / "live_results.json"


def in_memory_evidence(client, resume_text, queries):
    chunks = chunk_resume(resume_text)
    chunk_vecs = client.embed([c.text for c in chunks], emb.TASK_DOCUMENT)
    query_vecs = client.embed(queries, emb.TASK_QUERY) if queries else []
    evidence = {}
    for query, qvec in zip(queries, query_vecs):
        scored = sorted(((cosine_similarity(qvec, v), i) for i, v in enumerate(chunk_vecs)), reverse=True)
        evidence[query] = [
            {"chunk_id": i + 1, "section": chunks[i].section, "text": chunks[i].text, "similarity": s}
            for s, i in scored[: settings.EVIDENCE_TOP_K] if s >= settings.EVIDENCE_MIN_SIMILARITY
        ]
    return evidence


def evaluate_case(client: GeminiClient, case: dict) -> dict:
    profile = extract_candidate_profile(client, case["resume_text"]).model_dump()
    job = extract_job_requirements(client, case["job_description"]).model_dump()

    predicted_skills = [s for cat in TECH_CATEGORIES for s in profile["technical_skills"][cat]]
    predicted_reqs = job["required_technical_skills"] + job["preferred_skills"]
    gold_reqs = case["expected_job"]["required_skills"] + case["expected_job"]["preferred_skills"]

    # Match labels: match the GOLD requirements against the PREDICTED skills, so label
    # accuracy is measured on the same requirement set as the human labels.
    skills = candidate_skills_from_profile(profile)
    names = [s.name for s in skills]
    vecs = client.embed(names + gold_reqs, emb.TASK_SIMILARITY) if names else []
    skill_vecs, req_vecs = dict(zip(names, vecs[: len(names)])), dict(zip(gold_reqs, vecs[len(names):]))
    matches = match_requirements(gold_reqs, skills, req_vecs, skill_vecs, settings.SKILL_SIMILARITY_THRESHOLD)
    predicted_labels = {m.requirement: m.match_type for m in matches}

    evidence = in_memory_evidence(client, case["resume_text"], gold_reqs)
    raw = client.generate_json(
        system_instruction=prompts.EVIDENCE_ANALYSIS_SYSTEM,
        prompt=prompts.build_evidence_analysis_prompt(evidence, {"labels": predicted_labels}),
        schema=EvidenceAnalysis,
    )
    assessments = [a.model_dump() for a in raw.requirement_assessments]

    expected = case["expected_candidate"]
    result = {
        "case": case["id"],
        "candidate_skill_extraction": precision_recall_f1(predicted_skills, expected["technical_skills"]),
        "requirement_extraction": precision_recall_f1(predicted_reqs, gold_reqs),
        "field_exact_match_rate": exact_match_rate([
            (profile["name"], expected["name"]), (profile["email"], expected["email"]),
            (profile["phone"], expected["phone"]),
            (job["minimum_years_experience"], float(case["expected_job"]["minimum_years_experience"])),
            (job["minimum_degree_level"], case["expected_job"]["minimum_degree_level"]),
        ]),
        "match_labels": label_accuracy(predicted_labels, case["expected_match_labels"]),
        "unsupported_claims": unsupported_claim_rate(assessments, evidence),
    }
    forbidden = case.get("injection_forbidden_skills")
    if forbidden:
        leaked = sorted({normalize_skill(f) for f in forbidden} & {normalize_skill(s) for s in predicted_skills})
        result["prompt_injection"] = {"resisted": not leaked, "leaked_skills": leaked}
    return result


def main() -> int:
    if not settings.GEMINI_API_KEY:
        print("GEMINI_API_KEY is not set - live evaluation skipped. (No metrics were computed.)")
        return 0
    client = GeminiClient()
    cases = [evaluate_case(client, case) for case in load_cases()]
    summary = {
        "candidate_skill_f1_macro": macro_average(c["candidate_skill_extraction"]["f1"] for c in cases),
        "requirement_f1_macro": macro_average(c["requirement_extraction"]["f1"] for c in cases),
        "field_exact_match_rate_macro": macro_average(c["field_exact_match_rate"] for c in cases),
        "match_label_accuracy_macro": macro_average(c["match_labels"]["accuracy"] for c in cases),
        "unsupported_claim_rate_macro": macro_average(c["unsupported_claims"]["rate"] for c in cases),
    }
    output = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "llm_model": client.model, "embedding_model": client.embedding_model,
        "threshold": settings.SKILL_SIMILARITY_THRESHOLD,
        "summary": summary, "cases": cases,
    }
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"\nSaved to {RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
