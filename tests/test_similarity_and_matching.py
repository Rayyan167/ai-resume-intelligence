import math

import pytest

from apps.ai_engine.embeddings import cosine_distance, cosine_similarity
from apps.ai_engine.matching import EXACT, MISSING, SEMANTIC, match_requirements
from apps.ai_engine.skills import (
    CandidateSkill, candidate_skills_from_profile, dedupe_requirements, normalize_skill,
)
from tests.fakes import RESUME_PROFILE, unit


# ------------------------------------------------------------------ cosine maths
def test_cosine_of_identical_orthogonal_and_opposite_vectors():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)


def test_cosine_ignores_magnitude():
    assert cosine_similarity([1, 1], [10, 10]) == pytest.approx(1.0)


def test_cosine_known_angle_and_distance():
    assert cosine_similarity([1, 0], [1, 1]) == pytest.approx(1 / math.sqrt(2))
    assert cosine_distance([1, 0], [1, 1]) == pytest.approx(1 - 1 / math.sqrt(2))


def test_cosine_zero_vector_and_dimension_mismatch():
    assert cosine_similarity([0, 0], [1, 1]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1, 2], [1, 2, 3])


# ------------------------------------------------------------------ normalisation
@pytest.mark.parametrize("a,b", [
    ("Node.js", "NodeJS"), ("node", "Node.js"), ("Postgres", "PostgreSQL"), ("k8s", "Kubernetes"),
    ("REST APIs", "RESTful API"), ("C#", "c sharp"), ("React.js", "React"), ("Golang", "Go"),
    ("scikit-learn", "sklearn"), (" Python ", "python"),
])
def test_obvious_variants_normalise_to_the_same_key(a, b):
    assert normalize_skill(a) == normalize_skill(b)


@pytest.mark.parametrize("a,b", [("C", "C++"), ("C#", "C++"), ("Java", "JavaScript"), ("MySQL", "PostgreSQL"), ("R", "Rust")])
def test_different_skills_are_not_merged(a, b):
    assert normalize_skill(a) != normalize_skill(b)


def test_candidate_skills_flatten_profile_keep_original_names_and_dedupe():
    skills = candidate_skills_from_profile(RESUME_PROFILE)
    names = [s.name for s in skills]
    assert "Postgres" in names  # original wording kept
    assert "Docker" in names  # from project technologies
    assert len(names) == len({s.key for s in skills})
    assert {s.category for s in skills if s.name == "Docker"} == {"project_tech"}


def test_candidate_skills_handle_missing_data():
    assert candidate_skills_from_profile({}) == []


def test_requirements_are_deduplicated_across_categories():
    required, preferred = dedupe_requirements(["Python", "python", "Postgres"], ["PostgreSQL", "Docker", "Python"])
    assert required == ["Python", "Postgres"]
    assert preferred == ["Docker"]


# ------------------------------------------------------------------ matching
SKILLS = [CandidateSkill("Postgres", "databases"), CandidateSkill("MySQL", "databases"), CandidateSkill("Flask", "frameworks")]


def test_exact_match_uses_normalised_names_and_keeps_originals():
    [m] = match_requirements(["PostgreSQL"], SKILLS, {}, {}, threshold=0.8)
    assert m.match_type == EXACT
    assert m.requirement == "PostgreSQL" and m.matched_skill == "Postgres"


def test_semantic_match_above_threshold_explains_with_skill_and_score():
    req_vecs = {"Django": unit(0, 1)}
    skill_vecs = {"Flask": unit(0, 1, 2), "MySQL": unit(5), "Postgres": unit(6)}
    expected = cosine_similarity(unit(0, 1), unit(0, 1, 2))  # ~0.816
    [m] = match_requirements(["Django"], SKILLS, req_vecs, skill_vecs, threshold=0.8)
    assert m.match_type == SEMANTIC
    assert m.matched_skill == "Flask"
    assert m.similarity == pytest.approx(expected, abs=1e-4)
    assert "Flask" in m.explanation and "Partial credit" in m.explanation


def test_similarity_below_threshold_is_missing_but_closest_is_reported():
    req_vecs = {"Django": unit(0, 1)}
    skill_vecs = {"Flask": unit(0, 1, 2), "MySQL": unit(5), "Postgres": unit(6)}
    [m] = match_requirements(["Django"], SKILLS, req_vecs, skill_vecs, threshold=0.9)
    assert m.match_type == MISSING
    assert m.matched_skill is None  # never claims the skill
    assert m.closest_below_threshold == "Flask"


def test_threshold_boundary_is_inclusive():
    vec = unit(0, 1)
    sim = cosine_similarity(vec, unit(0, 1, 2))
    [m] = match_requirements(["Django"], [CandidateSkill("Flask", "f")], {"Django": vec}, {"Flask": unit(0, 1, 2)}, threshold=sim)
    assert m.match_type == SEMANTIC


def test_unrelated_skills_do_not_match():
    """A requirement must not be matched just because SOME skill exists (incorrect-match guard)."""
    [m] = match_requirements(
        ["Kubernetes"], SKILLS, {"Kubernetes": unit(10)},
        {"Flask": unit(0), "MySQL": unit(5), "Postgres": unit(6)}, threshold=0.8,
    )
    assert m.match_type == MISSING
    assert m.similarity == pytest.approx(0.0)


def test_best_semantic_candidate_is_chosen():
    req = unit(0, 1, 2, 3)
    skill_vecs = {"Flask": unit(0, 1, 2), "MySQL": unit(0), "Postgres": unit(9)}
    [m] = match_requirements(["Django"], SKILLS, {"Django": req}, skill_vecs, threshold=0.5)
    assert m.matched_skill == "Flask"


def test_exact_takes_precedence_over_semantic():
    vecs = {"PostgreSQL": unit(0)}
    [m] = match_requirements(["PostgreSQL"], SKILLS, vecs, {"MySQL": unit(0)}, threshold=0.5)
    assert m.match_type == EXACT and m.matched_skill == "Postgres"


def test_missing_embeddings_and_empty_candidate():
    [m] = match_requirements(["Django"], SKILLS, {}, {}, threshold=0.8)
    assert m.match_type == MISSING and m.similarity is None
    [m] = match_requirements(["Python"], [], {}, {}, threshold=0.8)
    assert m.match_type == MISSING
    assert match_requirements([], SKILLS, {}, {}, threshold=0.8) == []
