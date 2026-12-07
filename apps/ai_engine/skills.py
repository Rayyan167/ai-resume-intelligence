"""
Skill-name normalisation.

Only OBVIOUS spelling variants are normalised here (e.g. "Node.js" == "NodeJS" == "node",
"Postgres" == "PostgreSQL", "k8s" == "Kubernetes"). Anything that is merely *related*
(e.g. MySQL vs PostgreSQL) is left to the embedding step, where it can at most become a
labelled "semantic match" with partial credit - never an exact match.

The original names are always kept for display; the normalised key is only for comparison.
"""
import re
from dataclasses import dataclass

# key (after basic cleanup) -> canonical key. Keep this list conservative.
ALIASES = {
    "js": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript",
    "node": "nodejs",
    "reactjs": "react",
    "vuejs": "vue",
    "angularjs": "angular",
    "nextjs": "next",
    "expressjs": "express",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mongo": "mongodb",
    "k8s": "kubernetes",
    "golang": "go",
    "py": "python",
    "python3": "python",
    "c#": "csharp",
    "c sharp": "csharp",
    "c++": "cpp",
    ".net": "dotnet",
    "dotnetcore": "dotnet",
    "aspnetcore": "aspnet",
    "amazonwebservices": "aws",
    "googlecloudplatform": "gcp",
    "googlecloud": "gcp",
    "microsoftazure": "azure",
    "restapi": "rest",
    "restapis": "rest",
    "restful": "rest",
    "restfulapis": "rest",
    "restfulapi": "rest",
    "djangorestframework": "drf",
    "ml": "machinelearning",
    "ai": "artificialintelligence",
    "nlp": "naturallanguageprocessing",
    "llm": "largelanguagemodels",
    "llms": "largelanguagemodels",
    "ci/cd": "cicd",
    "sklearn": "scikitlearn",
    "git/github": "git",
}

_SPECIAL = {"c#", "c++", ".net", "c sharp", "ci/cd", "git/github"}


def normalize_skill(name: str) -> str:
    """Return a comparison key: lower-case, punctuation/space-insensitive, with aliases applied."""
    raw = re.sub(r"\s+", " ", (name or "").strip().lower())
    if raw in _SPECIAL:
        return ALIASES[raw]
    key = re.sub(r"[\s.\-_/()]", "", raw)
    return ALIASES.get(key, key)


@dataclass(frozen=True)
class CandidateSkill:
    name: str  # original wording
    category: str  # languages / frameworks / libraries / databases / tools / cloud / soft_skills / project_tech

    @property
    def key(self) -> str:
        return normalize_skill(self.name)


TECH_CATEGORIES = ("languages", "frameworks", "libraries", "databases", "tools", "cloud")


def candidate_skills_from_profile(profile: dict) -> list[CandidateSkill]:
    """Flatten the extracted profile into unique skills (first occurrence of each key wins).

    Project technologies are included because a skill used in a real project is genuine
    evidence of that skill (they are labelled as such).
    """
    skills: list[CandidateSkill] = []
    seen: set[str] = set()

    def add(name: str, category: str):
        candidate = CandidateSkill(name=name, category=category)
        if candidate.key and candidate.key not in seen:
            seen.add(candidate.key)
            skills.append(candidate)

    technical = profile.get("technical_skills") or {}
    for category in TECH_CATEGORIES:
        for name in technical.get(category) or []:
            add(name, category)
    for project in profile.get("projects") or []:
        for name in project.get("technologies") or []:
            add(name, "project_tech")
    for name in profile.get("soft_skills") or []:
        add(name, "soft_skills")
    return skills


def dedupe_requirements(required: list[str], preferred: list[str]) -> tuple[list[str], list[str]]:
    """Remove duplicates inside each list and drop preferred items already required.

    Prevents double counting the same requirement in two scoring categories.
    """
    def unique(items, exclude=frozenset()):
        seen, out = set(exclude), []
        for item in items:
            key = normalize_skill(item)
            if key and key not in seen:
                seen.add(key)
                out.append(item)
        return out

    required_unique = unique(required)
    required_keys = frozenset(normalize_skill(r) for r in required_unique)
    return required_unique, unique(preferred, required_keys)
