from datetime import date

import pytest

from apps.ai_engine.matching import EXACT, MISSING, SEMANTIC, RequirementMatch
from apps.ai_engine.scoring import (
    BASE_WEIGHTS, compute_score, degree_level, estimate_years_experience, highest_degree_level,
    parse_duration, score_education, score_experience, score_skill_category,
)


def matches(*types):
    return [RequirementMatch(requirement=f"r{i}", match_type=t) for i, t in enumerate(types)]


# ------------------------------------------------------------------ skill categories
def test_skill_category_exact_semantic_missing_credit():
    result = score_skill_category(matches(EXACT, EXACT, SEMANTIC, MISSING), semantic_credit=0.5)
    assert result["score"] == pytest.approx((1 + 1 + 0.5 + 0) / 4)
    assert result["details"] == {"requirements": 4, "exact": 2, "semantic": 1, "missing": 1,
                                 "credit": 2.5, "semantic_credit_each": 0.5}


def test_semantic_credit_is_configurable():
    assert score_skill_category(matches(SEMANTIC), 0.0)["score"] == 0.0
    assert score_skill_category(matches(SEMANTIC), 0.75)["score"] == 0.75


def test_empty_skill_category_is_not_applicable():
    result = score_skill_category([], 0.5)
    assert result["applicable"] is False and result["score"] is None


# ------------------------------------------------------------------ experience
def test_parse_duration_formats():
    today = date(2026, 12, 1)
    assert parse_duration("Jan 2020 - Jan 2022", today) == (2020 * 12, 2022 * 12)
    assert parse_duration("03/2021 – Present", today) == (2021 * 12 + 2, 2026 * 12 + 11)
    assert parse_duration("2019-06 to 2020-06", today) == (2019 * 12 + 5, 2020 * 12 + 5)
    assert parse_duration("2018 - 2020", today) == (2018 * 12, 2020 * 12)
    assert parse_duration("Summer 2021", today) is None  # single date: unknown span
    assert parse_duration("2022 - 2020", today) is None  # reversed
    assert parse_duration(None) is None


def test_years_experience_merges_overlapping_roles():
    roles = [{"duration": "Jan 2020 - Jan 2022"}, {"duration": "Jan 2021 - Jan 2023"}, {"duration": "unknown"}]
    assert estimate_years_experience(roles) == 3.0


def test_years_experience_sums_separate_roles_and_handles_missing():
    roles = [{"duration": "Jan 2018 - Jan 2019"}, {"duration": "Jan 2020 - Jul 2021"}]
    assert estimate_years_experience(roles) == 2.5
    assert estimate_years_experience([]) is None
    assert estimate_years_experience([{"duration": None}]) is None


def test_experience_score():
    assert score_experience(4, 2)["score"] == 0.5
    assert score_experience(2, 5)["score"] == 1.0  # capped at 100%
    assert score_experience(None, 5)["applicable"] is False
    missing = score_experience(3, None)
    assert missing["applicable"] is True and missing["score"] == 0.0


# ------------------------------------------------------------------ education
@pytest.mark.parametrize("degree,level", [
    ("BSc Computer Science", "bachelor"), ("Bachelor of Arts", "bachelor"), ("B.Tech IT", "bachelor"),
    ("MSc Data Science", "master"), ("MBA", "master"), ("Ph.D. in Physics", "phd"),
    ("Associate Degree", "associate"), ("High School Diploma", "high_school"),
    ("Bootcamp certificate", None), (None, None), ("BSc in Mathematics", "bachelor"),
])
def test_degree_level_detection(degree, level):
    assert degree_level(degree) == level


def test_highest_degree_level():
    assert highest_degree_level([{"degree": "BSc CS"}, {"degree": "MSc AI"}]) == "master"
    assert highest_degree_level([]) is None


def test_education_score():
    assert score_education("bachelor", "master")["score"] == 1.0
    assert score_education("master", "bachelor")["score"] == 0.5
    assert score_education("phd", "bachelor")["score"] == 0.0
    assert score_education("bachelor", None)["score"] == 0.0
    assert score_education(None, "bachelor")["applicable"] is False


# ------------------------------------------------------------------ total score
def test_weights_sum_to_one():
    assert sum(BASE_WEIGHTS.values()) == pytest.approx(1.0)


def test_total_score_worked_example():
    """The worked example from DOCUMENTATION.md."""
    result = compute_score(
        required_matches=matches(EXACT, EXACT, EXACT, SEMANTIC, MISSING),  # (3 + 0.5) / 5 = 0.70
        preferred_matches=matches(EXACT, MISSING),  # 0.50
        required_years=3, candidate_years=2.0,  # 0.667
        required_degree="bachelor", candidate_degree="bachelor",  # 1.0
        semantic_credit=0.5,
    )
    cats = result["categories"]
    assert cats["required_technical"]["contribution"] == pytest.approx(35.0)
    assert cats["preferred"]["contribution"] == pytest.approx(10.0)
    assert cats["experience"]["contribution"] == pytest.approx(13.33, abs=0.01)
    assert cats["education"]["contribution"] == pytest.approx(10.0)
    assert result["total"] == pytest.approx(68.3)
    assert result["label"] == "Estimated alignment score"
    assert "not a hiring probability" in result["disclaimer"]


def test_perfect_and_zero_scores():
    perfect = compute_score(matches(EXACT), matches(EXACT), 1, 5, "bachelor", "master", 0.5)
    assert perfect["total"] == 100.0
    zero = compute_score(matches(MISSING), matches(MISSING), 3, None, "bachelor", None, 0.5)
    assert zero["total"] == 0.0


def test_weights_redistributed_when_categories_not_applicable():
    result = compute_score(matches(EXACT, MISSING), [], None, None, None, None, 0.5)
    assert result["categories"]["required_technical"]["effective_weight"] == 1.0
    assert result["categories"]["preferred"]["contribution"] == 0.0
    assert result["total"] == 50.0
    assert result["notes"]


def test_jd_without_any_requirements_gives_no_score():
    result = compute_score([], [], None, None, None, None, 0.5)
    assert result["total"] is None
    assert "No scorable requirements" in result["notes"][0]


def test_candidate_with_no_data_scores_zero_not_error():
    result = compute_score(matches(MISSING, MISSING), [], 2, None, "bachelor", None, 0.5)
    assert result["total"] == 0.0


def test_contributions_add_up_to_total():
    result = compute_score(matches(EXACT, SEMANTIC), matches(MISSING, EXACT, EXACT), 5, 3.2, "master", "bachelor", 0.5)
    contributions = sum(c["contribution"] for c in result["categories"].values())
    assert contributions == pytest.approx(result["total"], abs=0.1)
