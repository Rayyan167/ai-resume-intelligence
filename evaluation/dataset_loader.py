"""Loads the hand-labelled evaluation dataset (evaluation/dataset/labels.json + text files)."""
import json
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent / "dataset"


def load_cases() -> list[dict]:
    data = json.loads((DATASET_DIR / "labels.json").read_text(encoding="utf-8"))
    cases = []
    for case in data["cases"]:
        case = dict(case)
        case["resume_text"] = (DATASET_DIR / case["resume_file"]).read_text(encoding="utf-8")
        case["job_description"] = (DATASET_DIR / case["job_description_file"]).read_text(encoding="utf-8")
        cases.append(case)
    return cases
