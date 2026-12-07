"""
Evidence-grounded analysis + improvement recommendations, with post-validation.

Gemini only sees the retrieved chunks. After it answers, every cited chunk id is checked
against the ids that were actually retrieved for that requirement / analysis:
* unknown ids are removed (and counted),
* a "demonstrated"/"partially_demonstrated" assessment left with no valid evidence is
  downgraded to "not_found" and flagged as an unsupported claim,
* a requirement with no retrieved evidence is always "not_found".
The validation report is stored with the result so the UI can show it.
"""
from . import prompts
from .gemini_client import GeminiClient
from .schemas import EvidenceAnalysis, ImprovementPlan

NO_EVIDENCE_TEXT = "No supporting evidence was found in the resume for this requirement."


def validate_evidence_analysis(analysis: EvidenceAnalysis, evidence: dict[str, list[dict]]) -> tuple[dict, dict]:
    report = {"removed_chunk_ids": [], "downgraded_requirements": [], "added_missing_requirements": []}
    assessed = {}
    for item in analysis.requirement_assessments:
        if item.requirement not in evidence:
            continue  # the model invented a requirement - ignore it
        allowed = {chunk["chunk_id"] for chunk in evidence[item.requirement]}
        valid_ids = [cid for cid in item.evidence_chunk_ids if cid in allowed]
        report["removed_chunk_ids"].extend(cid for cid in item.evidence_chunk_ids if cid not in allowed)
        data = item.model_dump()
        data["evidence_chunk_ids"] = valid_ids
        if item.status != "not_found" and not valid_ids:
            data["status"] = "not_found"
            data["explanation"] = NO_EVIDENCE_TEXT + " (The AI's claim was removed because it cited no valid evidence.)"
            report["downgraded_requirements"].append(item.requirement)
        assessed[item.requirement] = data

    # Every requirement gets an entry, in the original order.
    ordered = []
    for requirement, chunks in evidence.items():
        if requirement in assessed:
            ordered.append(assessed[requirement])
        else:
            report["added_missing_requirements"].append(requirement)
            ordered.append({
                "requirement": requirement, "status": "not_found", "evidence_chunk_ids": [],
                "explanation": NO_EVIDENCE_TEXT if not chunks else "The AI did not assess this requirement.",
            })
    return {"overall_summary": analysis.overall_summary, "requirement_assessments": ordered}, report


def validate_improvement_plan(plan: ImprovementPlan, evidence: dict[str, list[dict]], report: dict) -> list[dict]:
    all_ids = {chunk["chunk_id"] for chunks in evidence.values() for chunk in chunks}
    output = []
    for rec in plan.recommendations[:8]:
        data = rec.model_dump()
        data["supporting_chunk_ids"] = [cid for cid in rec.supporting_chunk_ids if cid in all_ids]
        report["removed_chunk_ids"].extend(cid for cid in rec.supporting_chunk_ids if cid not in all_ids)
        output.append(data)
    return output


def generate_recommendations(
    client: GeminiClient, evidence: dict[str, list[dict]], match_summary: dict, missing: list[str]
) -> dict:
    raw_analysis = client.generate_json(
        system_instruction=prompts.EVIDENCE_ANALYSIS_SYSTEM,
        prompt=prompts.build_evidence_analysis_prompt(evidence, match_summary),
        schema=EvidenceAnalysis,
    )
    evidence_analysis, report = validate_evidence_analysis(raw_analysis, evidence)

    raw_plan = client.generate_json(
        system_instruction=prompts.RECOMMENDATIONS_SYSTEM,
        prompt=prompts.build_recommendations_prompt(evidence, evidence_analysis["requirement_assessments"], missing),
        schema=ImprovementPlan,
        temperature=0.3,
    )
    improvements = validate_improvement_plan(raw_plan, evidence, report)
    report["removed_chunk_ids"] = sorted(set(report["removed_chunk_ids"]))
    return {"evidence_analysis": evidence_analysis, "improvements": improvements, "validation": report}
