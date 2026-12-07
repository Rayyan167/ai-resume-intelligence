"""
Offline evaluation - no API key, no database, fully deterministic.

What it measures: the EXACT-matching layer (skill-name normalisation + exact lookup) on the
hand-labelled cases, using the gold (human-labelled) skills and requirements as input.
It can only predict "exact" or "missing" (semantic matching needs live embeddings), so it
reports precision/recall/F1 for the "exact" class, plus how many gold "semantic" pairs
would need the embedding step.

Run from the project folder (the one containing manage.py):
    python -m evaluation.run_offline_eval
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django  # noqa: E402

django.setup()

from apps.ai_engine.matching import match_requirements  # noqa: E402
from apps.ai_engine.skills import CandidateSkill  # noqa: E402
from evaluation.dataset_loader import load_cases  # noqa: E402
from evaluation.metrics import precision_recall_f1  # noqa: E402


def evaluate() -> dict:
    per_case, all_pred_exact, all_gold_exact = [], [], []
    for case in load_cases():
        skills = [CandidateSkill(name, "gold") for name in case["expected_candidate"]["technical_skills"]]
        requirements = case["expected_job"]["required_skills"] + case["expected_job"]["preferred_skills"]
        matches = match_requirements(requirements, skills, {}, {}, threshold=1.01)
        pred_exact = [f"{case['id']}::{m.requirement}" for m in matches if m.match_type == "exact"]
        gold_exact = [f"{case['id']}::{r}" for r, label in case["expected_match_labels"].items() if label == "exact"]
        all_pred_exact += pred_exact
        all_gold_exact += gold_exact
        per_case.append({
            "case": case["id"],
            "exact_class": precision_recall_f1(pred_exact, gold_exact, key=str.lower),
            "gold_semantic_pairs_needing_embeddings": [
                r for r, label in case["expected_match_labels"].items() if label == "semantic"
            ],
        })
    return {
        "evaluation": "offline exact-matching layer (gold inputs, no AI)",
        "cases": per_case,
        "overall_exact_class": precision_recall_f1(all_pred_exact, all_gold_exact, key=str.lower),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
