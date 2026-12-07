"""
Pydantic models that define (a) the JSON schema sent to Gemini for structured output and
(b) the validation applied to every Gemini response before the app uses it.

Design rules:
* Missing scalars become None, missing lists become [] - the model is told to never guess.
* Lists are cleaned: None/blank items removed, whitespace trimmed, case-insensitive duplicates
  removed (first spelling kept).
* Unknown extra keys from the model are ignored.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _clean_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    seen, result = set(), []
    for item in value:
        if item is None:
            continue
        text = str(item).strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            result.append(text)
    return result


def _clean_ids(value) -> list[int]:
    ids = []
    for item in value or []:
        try:
            ids.append(int(item))
        except (TypeError, ValueError):
            continue
    return list(dict.fromkeys(ids))


def _clean_str(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


# ---------------------------------------------------------------- Resume extraction ------
class TechnicalSkills(StrictModel):
    languages: list[str] = Field(default_factory=list, description="Programming languages, e.g. Python, Java")
    frameworks: list[str] = Field(default_factory=list, description="Frameworks, e.g. Django, React")
    libraries: list[str] = Field(default_factory=list, description="Libraries, e.g. pandas, NumPy")
    databases: list[str] = Field(default_factory=list, description="Databases, e.g. PostgreSQL")
    tools: list[str] = Field(default_factory=list, description="Tools, e.g. Git, Docker")
    cloud: list[str] = Field(default_factory=list, description="Cloud platforms/services, e.g. AWS")

    _clean = field_validator("*", mode="before")(lambda cls, v: _clean_list(v))


class ExperienceItem(StrictModel):
    title: str | None = None
    organization: str | None = None
    duration: str | None = Field(default=None, description="Dates exactly as written, e.g. 'Jan 2022 - Present'")
    responsibilities: list[str] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)

    _strs = field_validator("title", "organization", "duration", mode="before")(lambda cls, v: _clean_str(v))
    _lists = field_validator("responsibilities", "achievements", mode="before")(lambda cls, v: _clean_list(v))


class EducationItem(StrictModel):
    degree: str | None = None
    institution: str | None = None
    year: str | None = Field(default=None, description="Graduation year or date range as written")

    _strs = field_validator("degree", "institution", "year", mode="before")(lambda cls, v: _clean_str(v))


class ProjectItem(StrictModel):
    name: str | None = None
    description: str | None = None
    technologies: list[str] = Field(default_factory=list)

    _strs = field_validator("name", "description", mode="before")(lambda cls, v: _clean_str(v))
    _lists = field_validator("technologies", mode="before")(lambda cls, v: _clean_list(v))


class CandidateProfile(StrictModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    summary: str | None = None
    technical_skills: TechnicalSkills = Field(default_factory=TechnicalSkills)
    soft_skills: list[str] = Field(default_factory=list)
    experience: list[ExperienceItem] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    accomplishments: list[str] = Field(default_factory=list)

    _strs = field_validator("name", "email", "phone", "summary", mode="before")(lambda cls, v: _clean_str(v))
    _lists = field_validator("soft_skills", "certifications", "accomplishments", mode="before")(
        lambda cls, v: _clean_list(v)
    )

    @field_validator("technical_skills", mode="before")
    @classmethod
    def _skills_default(cls, v):
        return v if v is not None else {}

    @field_validator("experience", "education", "projects", mode="before")
    @classmethod
    def _items_default(cls, v):
        return [item for item in (v or []) if item]


# ---------------------------------------------------------------- JD extraction ----------
DegreeLevel = Literal["high_school", "associate", "bachelor", "master", "phd"]


class JobRequirements(StrictModel):
    title: str | None = None
    required_technical_skills: list[str] = Field(
        default_factory=list, description="Short skill names that are REQUIRED, e.g. 'Python', 'REST APIs'"
    )
    preferred_skills: list[str] = Field(
        default_factory=list, description="Nice-to-have / preferred / bonus technical skills"
    )
    soft_skills: list[str] = Field(default_factory=list)
    experience_requirements: list[str] = Field(default_factory=list)
    minimum_years_experience: float | None = Field(
        default=None, description="Minimum years explicitly stated in the JD, else null"
    )
    education_requirements: list[str] = Field(default_factory=list)
    minimum_degree_level: DegreeLevel | None = Field(
        default=None, description="Lowest degree level explicitly required, else null"
    )
    responsibilities: list[str] = Field(default_factory=list)
    key_qualifications: list[str] = Field(default_factory=list)

    _title = field_validator("title", mode="before")(lambda cls, v: _clean_str(v))
    _lists = field_validator(
        "required_technical_skills", "preferred_skills", "soft_skills", "experience_requirements",
        "education_requirements", "responsibilities", "key_qualifications", mode="before",
    )(lambda cls, v: _clean_list(v))

    @field_validator("minimum_years_experience", mode="before")
    @classmethod
    def _years(cls, v):
        if v in (None, ""):
            return None
        try:
            years = float(v)
        except (TypeError, ValueError):
            return None
        return years if 0 <= years <= 50 else None

    @field_validator("minimum_degree_level", mode="before")
    @classmethod
    def _degree(cls, v):
        allowed = {"high_school", "associate", "bachelor", "master", "phd"}
        if isinstance(v, str) and v.strip().lower() in allowed:
            return v.strip().lower()
        return None


# ---------------------------------------------------------------- Evidence + recommendations
class RequirementAssessment(StrictModel):
    requirement: str
    status: Literal["demonstrated", "partially_demonstrated", "not_found"]
    evidence_chunk_ids: list[int] = Field(default_factory=list, description="ids of the evidence chunks used")
    explanation: str = ""

    _ids = field_validator("evidence_chunk_ids", mode="before")(lambda cls, v: _clean_ids(v))


class EvidenceAnalysis(StrictModel):
    overall_summary: str = ""
    requirement_assessments: list[RequirementAssessment] = Field(default_factory=list)


class Recommendation(StrictModel):
    title: str
    detail: str
    kind: Literal["present_better", "address_gap"] = Field(
        description="present_better = phrase genuine, evidenced experience better; address_gap = a real gap to work on"
    )
    related_requirements: list[str] = Field(default_factory=list)
    supporting_chunk_ids: list[int] = Field(default_factory=list)

    _reqs = field_validator("related_requirements", mode="before")(lambda cls, v: _clean_list(v))
    _ids = field_validator("supporting_chunk_ids", mode="before")(lambda cls, v: _clean_ids(v))


class ImprovementPlan(StrictModel):
    recommendations: list[Recommendation] = Field(default_factory=list)
