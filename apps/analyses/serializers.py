from rest_framework import serializers

from .models import ResumeAnalysis

PERSONAL_DATA_NOTICE = (
    "Saved analyses contain personal data extracted from the resume (name, contact details, work history). "
    "Delete an analysis when it is no longer needed."
)
AI_NOTICE = (
    "'recommendations' is AI-generated text and may contain mistakes. 'retrieved_evidence' is verbatim resume "
    "text found by vector search. The score is computed by a fixed Python formula, not by the AI."
)


class AnalyzeRequestSerializer(serializers.Serializer):
    file = serializers.FileField(allow_empty_file=True)  # emptiness is reported by document_processing
    job_description = serializers.CharField(allow_blank=True, trim_whitespace=True)


class AnalysisListSerializer(serializers.ModelSerializer):
    candidate_name = serializers.SerializerMethodField()

    class Meta:
        model = ResumeAnalysis
        fields = ["id", "original_filename", "job_title", "candidate_name", "score", "created_at"]

    def get_candidate_name(self, obj) -> str | None:
        return (obj.candidate_data or {}).get("name")


class AnalysisDetailSerializer(serializers.ModelSerializer):
    candidate = serializers.JSONField(source="candidate_data")
    notices = serializers.SerializerMethodField()
    chunk_count = serializers.SerializerMethodField()

    class Meta:
        model = ResumeAnalysis
        fields = [
            "id", "original_filename", "file_type", "job_title", "created_at",
            "candidate", "job_requirements",
            "score", "score_breakdown", "match_results",
            "retrieved_evidence", "recommendations", "recommendations_error",
            "llm_model", "embedding_model", "chunk_count", "notices",
        ]

    def get_notices(self, obj) -> dict:
        return {"personal_data": PERSONAL_DATA_NOTICE, "ai_content": AI_NOTICE}

    def get_chunk_count(self, obj) -> int:
        return obj.chunks.count()
