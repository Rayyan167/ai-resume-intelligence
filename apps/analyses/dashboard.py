"""Dashboard statistics (pure database/Python aggregation - no AI involved)."""
from collections import Counter

from django.db.models import Avg

from apps.ai_engine.skills import normalize_skill

from .models import ResumeAnalysis

MISSING_SKILLS_WINDOW = 200  # analyse the most recent N analyses for "common missing skills"


def common_missing_skills(limit: int = 10) -> list[dict]:
    counts: Counter = Counter()
    display: dict[str, str] = {}
    recent = ResumeAnalysis.objects.only("match_results")[:MISSING_SKILLS_WINDOW]
    for analysis in recent:
        results = analysis.match_results or {}
        seen_here = set()
        for category in ("required_technical", "preferred"):
            for match in results.get(category, []):
                if match.get("match_type") != "missing":
                    continue
                key = normalize_skill(match.get("requirement", ""))
                if key and key not in seen_here:
                    seen_here.add(key)
                    counts[key] += 1
                    display.setdefault(key, match["requirement"])
    return [{"skill": display[key], "count": count} for key, count in counts.most_common(limit)]


def dashboard_stats() -> dict:
    qs = ResumeAnalysis.objects.all()
    average = qs.filter(score__isnull=False).aggregate(avg=Avg("score"))["avg"]
    recent = list(qs.values("id", "original_filename", "job_title", "score", "created_at")[:5])
    return {
        "total_analyses": qs.count(),
        "average_score": round(average, 1) if average is not None else None,
        "latest_analysis": recent[0] if recent else None,
        "recent_analyses": recent,
        "common_missing_skills": common_missing_skills(),
        "score_label": "Estimated alignment score",
    }
