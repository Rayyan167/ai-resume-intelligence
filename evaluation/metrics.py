"""
Deterministic evaluation metrics (pure Python, unit-tested in tests/test_evaluation_metrics.py).

Conventions for empty sets (documented so results are reproducible):
* precision = TP / (TP + FP); if nothing was predicted it is 1.0 when nothing was expected, else 0.0
* recall    = TP / (TP + FN); if nothing was expected it is 1.0 when nothing was predicted, else 0.0
* F1        = 2PR / (P + R), 0.0 when P + R = 0
Items are compared by their normalised skill key (so "Postgres" == "PostgreSQL").
"""
from collections.abc import Callable, Iterable

from apps.ai_engine.skills import normalize_skill


def _keys(items: Iterable[str], key: Callable[[str], str]) -> set[str]:
    return {key(i) for i in items if i and key(i)}


def precision_recall_f1(predicted: Iterable[str], expected: Iterable[str], key: Callable[[str], str] = normalize_skill) -> dict:
    pred, gold = _keys(predicted, key), _keys(expected, key)
    tp, fp, fn = len(pred & gold), len(pred - gold), len(gold - pred)
    precision = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else (1.0 if fp == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
        "false_positives": sorted(pred - gold), "false_negatives": sorted(gold - pred),
    }


def _norm_scalar(value) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).lower().split())
    return text or None


def exact_match_rate(pairs: Iterable[tuple[object, object]]) -> float | None:
    """Fraction of (predicted, expected) pairs that are equal after case/whitespace normalisation."""
    pairs = list(pairs)
    if not pairs:
        return None
    hits = sum(1 for predicted, expected in pairs if _norm_scalar(predicted) == _norm_scalar(expected))
    return round(hits / len(pairs), 4)


def label_accuracy(predicted: dict[str, str], expected: dict[str, str]) -> dict:
    """Accuracy of match labels (exact/semantic/missing) over the expected requirements + confusion counts."""
    if not expected:
        return {"accuracy": None, "total": 0, "correct": 0, "confusion": {}}
    pred_by_key = {normalize_skill(k): v for k, v in predicted.items()}
    correct, confusion = 0, {}
    for requirement, gold_label in expected.items():
        got = pred_by_key.get(normalize_skill(requirement), "not_predicted")
        confusion.setdefault(gold_label, {}).setdefault(got, 0)
        confusion[gold_label][got] += 1
        correct += got == gold_label
    return {"accuracy": round(correct / len(expected), 4), "total": len(expected), "correct": correct, "confusion": confusion}


def unsupported_claim_rate(assessments: list[dict], evidence: dict[str, list[dict]]) -> dict:
    """Share of positive claims ("demonstrated"/"partially_demonstrated") NOT backed by retrieved evidence.

    A claim is unsupported if it cites no chunk id, or cites any id that was not retrieved
    for that requirement. Returns rate=None when there are no positive claims.
    """
    claims = unsupported = 0
    examples = []
    for item in assessments:
        if item.get("status") not in ("demonstrated", "partially_demonstrated"):
            continue
        claims += 1
        allowed = {c["chunk_id"] for c in evidence.get(item.get("requirement"), [])}
        cited = item.get("evidence_chunk_ids") or []
        if not cited or any(cid not in allowed for cid in cited):
            unsupported += 1
            examples.append(item.get("requirement"))
    return {"rate": round(unsupported / claims, 4) if claims else None, "claims": claims,
            "unsupported": unsupported, "unsupported_requirements": examples}


def macro_average(values: Iterable[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None
