"""
Deterministic scoring - computed in Python, never by Gemini.

    Estimated alignment score (0-100) = sum over applicable categories of
        effective_weight(category) * category_score(category) * 100

Base weights: required technical 50%, preferred 20%, experience 20%, education 10%.
If a category is not applicable (the JD says nothing about it), its weight is
redistributed proportionally over the applicable ones, so a JD without an education
requirement is not penalising anyone. If no category is applicable the score is None.

Skill categories: exact match = 1.0 credit, semantic match = SEMANTIC_MATCH_CREDIT
(default 0.5), missing = 0. Each requirement counts once (requirements are de-duplicated
across required/preferred before matching).
"""
import re
from datetime import date

from .matching import EXACT, MISSING, SEMANTIC, RequirementMatch

BASE_WEIGHTS = {"required_technical": 0.50, "preferred": 0.20, "experience": 0.20, "education": 0.10}
SCORE_LABEL = "Estimated alignment score"
DISCLAIMER = (
    "This is an estimated alignment between the resume text and the job description, "
    "computed by a fixed formula. It is not a hiring probability or a judgement of the candidate."
)

# ------------------------------------------------------------------ experience (years)
_MONTHS = {
    m: i + 1
    for i, names in enumerate(
        [("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"), ("may",),
         ("jun", "june"), ("jul", "july"), ("aug", "august"), ("sep", "sept", "september"),
         ("oct", "october"), ("nov", "november"), ("dec", "december")]
    )
    for m in names
}
_DATE_TOKEN = re.compile(
    r"(?P<mname>[a-z]{3,9})\.?\s+(?P<y1>(19|20)\d{2})"  # Jan 2020 / January 2020
    r"|(?P<mnum>0?[1-9]|1[0-2])\s*/\s*(?P<y2>(19|20)\d{2})"  # 01/2020
    r"|(?P<y3>(19|20)\d{2})-(?P<mnum2>0[1-9]|1[0-2])\b"  # 2020-01
    r"|(?P<present>present|current|now|today|ongoing)"
    r"|(?P<y4>(19|20)\d{2})"  # 2020
)


def _tokens(text: str, today: date) -> list[tuple[int, int]]:
    found = []
    for m in _DATE_TOKEN.finditer(text.lower()):
        if m.group("present"):
            found.append((today.year, today.month))
        elif m.group("y1"):
            month = _MONTHS.get(m.group("mname"))
            found.append((int(m.group("y1")), month or 1))
        elif m.group("y2"):
            found.append((int(m.group("y2")), int(m.group("mnum"))))
        elif m.group("y3"):
            found.append((int(m.group("y3")), int(m.group("mnum2"))))
        elif m.group("y4"):
            found.append((int(m.group("y4")), 1))
    return found


def parse_duration(duration: str | None, today: date | None = None) -> tuple[int, int] | None:
    """Return (start_index, end_index) in months since year 0, or None if not parseable."""
    if not duration:
        return None
    today = today or date.today()
    tokens = _tokens(duration, today)
    if len(tokens) < 2:
        return None
    (sy, sm), (ey, em) = tokens[0], tokens[1]
    start, end = sy * 12 + sm - 1, ey * 12 + em - 1
    if end < start:
        return None
    return start, end


def estimate_years_experience(experience: list[dict], today: date | None = None) -> float | None:
    """Total years across roles, merging overlapping periods. None if no role has parseable dates."""
    intervals = sorted(
        span for span in (parse_duration((item or {}).get("duration"), today) for item in experience or []) if span
    )
    if not intervals:
        return None
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    months = sum(end - start for start, end in merged)
    return round(months / 12, 1)


# ------------------------------------------------------------------ education (degree level)
DEGREE_ORDER = ["high_school", "associate", "bachelor", "master", "phd"]
_DEGREE_PATTERNS = [
    ("phd", r"\bph\.?\s?d\b|\bdoctor(ate)?\b|\bd\.?phil\b"),
    ("master", r"\bmaster'?s?\b|\bm\.?sc\b|\bmsc\b|\bm\.s\.?|\bms\b|\bmba\b|\bm\.?eng\b|\bm\.?a\.?\b"),
    ("bachelor", r"\bbachelor'?s?\b|\bb\.?sc\b|\bbsc\b|\bb\.s\.?|\bbs\b|\bb\.?a\.?\b|\bb\.?eng\b|\bb\.?tech\b|\bbtech\b"),
    ("associate", r"\bassociate'?s?\b"),
    ("high_school", r"\bhigh school\b|\bsecondary school\b|\ba[- ]levels?\b|\bged\b"),
]


def degree_level(degree: str | None) -> str | None:
    if not degree:
        return None
    text = degree.lower()
    for level, pattern in _DEGREE_PATTERNS:
        if re.search(pattern, text):
            return level
    return None


def highest_degree_level(education: list[dict]) -> str | None:
    levels = [degree_level((item or {}).get("degree")) for item in education or []]
    levels = [lvl for lvl in levels if lvl]
    return max(levels, key=DEGREE_ORDER.index) if levels else None


# ------------------------------------------------------------------ category scores
def score_skill_category(matches: list[RequirementMatch], semantic_credit: float) -> dict:
    total = len(matches)
    exact = sum(1 for m in matches if m.match_type == EXACT)
    semantic = sum(1 for m in matches if m.match_type == SEMANTIC)
    missing = sum(1 for m in matches if m.match_type == MISSING)
    credit = exact * 1.0 + semantic * semantic_credit
    return {
        "applicable": total > 0,
        "score": round(credit / total, 4) if total else None,
        "details": {
            "requirements": total, "exact": exact, "semantic": semantic, "missing": missing,
            "credit": round(credit, 2), "semantic_credit_each": semantic_credit,
        },
    }


def score_experience(required_years: float | None, candidate_years: float | None) -> dict:
    if not required_years:
        return {"applicable": False, "score": None,
                "details": {"reason": "The job description states no minimum years of experience."}}
    if candidate_years is None:
        return {"applicable": True, "score": 0.0,
                "details": {"required_years": required_years, "candidate_years": None,
                            "reason": "Years of experience could not be determined from the resume dates."}}
    return {"applicable": True, "score": round(min(candidate_years / required_years, 1.0), 4),
            "details": {"required_years": required_years, "candidate_years": candidate_years}}


def score_education(required_level: str | None, candidate_level: str | None) -> dict:
    if not required_level:
        return {"applicable": False, "score": None,
                "details": {"reason": "The job description states no minimum degree."}}
    if candidate_level is None:
        return {"applicable": True, "score": 0.0,
                "details": {"required_level": required_level, "candidate_level": None,
                            "reason": "No recognisable degree found in the resume."}}
    gap = DEGREE_ORDER.index(required_level) - DEGREE_ORDER.index(candidate_level)
    score = 1.0 if gap <= 0 else (0.5 if gap == 1 else 0.0)
    return {"applicable": True, "score": score,
            "details": {"required_level": required_level, "candidate_level": candidate_level}}


def compute_score(
    required_matches: list[RequirementMatch],
    preferred_matches: list[RequirementMatch],
    required_years: float | None,
    candidate_years: float | None,
    required_degree: str | None,
    candidate_degree: str | None,
    semantic_credit: float,
) -> dict:
    categories = {
        "required_technical": score_skill_category(required_matches, semantic_credit),
        "preferred": score_skill_category(preferred_matches, semantic_credit),
        "experience": score_experience(required_years, candidate_years),
        "education": score_education(required_degree, candidate_degree),
    }
    applicable_weight = sum(BASE_WEIGHTS[name] for name, cat in categories.items() if cat["applicable"])
    total = 0.0
    for name, cat in categories.items():
        cat["weight"] = BASE_WEIGHTS[name]
        if cat["applicable"]:
            cat["effective_weight"] = round(BASE_WEIGHTS[name] / applicable_weight, 4)
            cat["contribution"] = round(cat["effective_weight"] * cat["score"] * 100, 2)
            total += BASE_WEIGHTS[name] / applicable_weight * cat["score"] * 100
        else:
            cat["effective_weight"] = 0.0
            cat["contribution"] = 0.0

    notes = []
    if applicable_weight == 0:
        notes.append("No scorable requirements were found in the job description, so no score was computed.")
    elif applicable_weight < 1:
        notes.append("Some categories were not applicable; their weight was redistributed proportionally.")
    return {
        "total": round(total, 1) if applicable_weight else None,
        "label": SCORE_LABEL,
        "disclaimer": DISCLAIMER,
        "categories": categories,
        "notes": notes,
    }
