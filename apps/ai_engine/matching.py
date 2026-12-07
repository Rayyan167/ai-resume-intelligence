"""
Requirement-to-skill matching: exact -> semantic -> missing.

For every job requirement:
1. EXACT: its normalised key equals the normalised key of a candidate skill.
2. SEMANTIC: otherwise, the most similar candidate skill (cosine similarity of embeddings)
   has similarity >= threshold. The result names that resume skill and the score, so the
   user sees WHY it matched. This does NOT claim the candidate has the required skill - it
   says the candidate has a *similar* one, and scoring gives only partial credit.
3. MISSING: nothing reached the threshold. The closest skill + similarity are still returned
   (labelled "closest_below_threshold") for transparency, but they earn no credit.
"""
from dataclasses import asdict, dataclass

from .embeddings import cosine_similarity
from .skills import CandidateSkill, normalize_skill

EXACT, SEMANTIC, MISSING = "exact", "semantic", "missing"


@dataclass
class RequirementMatch:
    requirement: str  # original JD wording
    match_type: str  # exact | semantic | missing
    matched_skill: str | None = None  # original resume wording
    similarity: float | None = None
    explanation: str = ""
    closest_below_threshold: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def match_requirements(
    requirements: list[str],
    candidate_skills: list[CandidateSkill],
    requirement_vectors: dict[str, list[float]],
    skill_vectors: dict[str, list[float]],
    threshold: float,
) -> list[RequirementMatch]:
    """Match each requirement. Vectors are keyed by the ORIGINAL text of requirement / skill."""
    by_key = {skill.key: skill for skill in candidate_skills}
    results: list[RequirementMatch] = []

    for requirement in requirements:
        key = normalize_skill(requirement)
        exact = by_key.get(key)
        if exact is not None:
            results.append(
                RequirementMatch(
                    requirement=requirement,
                    match_type=EXACT,
                    matched_skill=exact.name,
                    similarity=1.0,
                    explanation=f"Resume lists '{exact.name}'.",
                )
            )
            continue

        best_skill, best_score = None, None
        req_vec = requirement_vectors.get(requirement)
        if req_vec is not None:
            for skill in candidate_skills:
                skill_vec = skill_vectors.get(skill.name)
                if skill_vec is None:
                    continue
                score = cosine_similarity(req_vec, skill_vec)
                if best_score is None or score > best_score:
                    best_skill, best_score = skill, score

        if best_skill is not None and best_score >= threshold:
            results.append(
                RequirementMatch(
                    requirement=requirement,
                    match_type=SEMANTIC,
                    matched_skill=best_skill.name,
                    similarity=round(best_score, 4),
                    explanation=(
                        f"Not listed directly. The resume's '{best_skill.name}' is semantically similar "
                        f"(cosine {best_score:.2f} >= threshold {threshold:.2f}). Partial credit only."
                    ),
                )
            )
        else:
            results.append(
                RequirementMatch(
                    requirement=requirement,
                    match_type=MISSING,
                    similarity=round(best_score, 4) if best_score is not None else None,
                    closest_below_threshold=best_skill.name if best_skill else None,
                    explanation="No matching skill found in the resume.",
                )
            )
    return results
