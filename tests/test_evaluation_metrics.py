import pytest

from evaluation.dataset_loader import load_cases
from evaluation.metrics import (
    exact_match_rate, label_accuracy, macro_average, precision_recall_f1, unsupported_claim_rate,
)


def test_precision_recall_f1_basic():
    result = precision_recall_f1(["Python", "Django", "Rust"], ["Python", "Django", "Docker", "Git"])
    assert (result["tp"], result["fp"], result["fn"]) == (2, 1, 2)
    assert result["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5), abs=1e-4)
    assert result["false_positives"] == ["rust"]


def test_prf_uses_normalised_names():
    result = precision_recall_f1(["Postgres", "NodeJS"], ["PostgreSQL", "Node.js"])
    assert result["f1"] == 1.0


def test_prf_empty_set_conventions():
    assert precision_recall_f1([], [])["f1"] == 1.0
    nothing_predicted = precision_recall_f1([], ["Python"])
    assert nothing_predicted["precision"] == 0.0 and nothing_predicted["recall"] == 0.0 and nothing_predicted["f1"] == 0.0
    nothing_expected = precision_recall_f1(["Python"], [])
    assert nothing_expected["precision"] == 0.0 and nothing_expected["recall"] == 0.0


def test_exact_match_rate():
    pairs = [("Ann Lee", "ann  lee"), ("a@x.com", "a@x.com"), (None, "+1 555"), (3.0, 3.0)]
    assert exact_match_rate(pairs) == 0.75
    assert exact_match_rate([]) is None
    assert exact_match_rate([(None, None)]) == 1.0


def test_label_accuracy_and_confusion():
    result = label_accuracy(
        {"Python": "exact", "node.js": "missing", "AWS": "missing"},
        {"Python": "exact", "Node.js": "semantic", "AWS": "missing", "Go": "missing"},
    )
    assert result["accuracy"] == 0.5
    assert result["confusion"]["semantic"] == {"missing": 1}
    assert result["confusion"]["missing"] == {"missing": 1, "not_predicted": 1}
    assert label_accuracy({}, {})["accuracy"] is None


def test_unsupported_claim_rate():
    evidence = {"Python": [{"chunk_id": 1}], "Go": [], "SQL": [{"chunk_id": 3}]}
    assessments = [
        {"requirement": "Python", "status": "demonstrated", "evidence_chunk_ids": [1]},  # supported
        {"requirement": "Go", "status": "demonstrated", "evidence_chunk_ids": []},  # unsupported
        {"requirement": "SQL", "status": "partially_demonstrated", "evidence_chunk_ids": [3, 9]},  # 9 invalid
        {"requirement": "Rust", "status": "not_found", "evidence_chunk_ids": []},  # not a claim
    ]
    result = unsupported_claim_rate(assessments, evidence)
    assert result["claims"] == 3 and result["unsupported"] == 2
    assert result["rate"] == pytest.approx(0.6667, abs=1e-4)
    assert result["unsupported_requirements"] == ["Go", "SQL"]
    assert unsupported_claim_rate([], evidence)["rate"] is None


def test_macro_average_skips_none():
    assert macro_average([1.0, None, 0.5]) == 0.75
    assert macro_average([None]) is None


def test_dataset_is_complete_and_consistent():
    cases = load_cases()
    assert len(cases) >= 4
    for case in cases:
        assert case["resume_text"].strip() and case["job_description"].strip()
        requirements = case["expected_job"]["required_skills"] + case["expected_job"]["preferred_skills"]
        assert set(case["expected_match_labels"]) == set(requirements)
        assert set(case["expected_match_labels"].values()) <= {"exact", "semantic", "missing"}


def test_offline_evaluation_runs_deterministically():
    from evaluation.run_offline_eval import evaluate

    first, second = evaluate(), evaluate()
    assert first == second
    assert 0.0 <= first["overall_exact_class"]["f1"] <= 1.0
