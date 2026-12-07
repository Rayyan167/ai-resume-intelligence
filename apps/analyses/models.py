from django.db import models


class ResumeAnalysis(models.Model):
    """
    One resume-vs-job-description analysis. The original file is NOT stored; only its
    name, the structured data extracted from it, and the analysis results.

    NOTE: candidate_data contains personal data (name, email, phone). Deleting an analysis
    removes it together with all its chunks and embeddings (ON DELETE CASCADE).
    """

    original_filename = models.CharField(max_length=255)
    file_type = models.CharField(max_length=10)  # "pdf" | "docx"
    job_title = models.CharField(max_length=255, blank=True)
    job_description = models.TextField()

    candidate_data = models.JSONField(default=dict)  # validated CandidateProfile
    job_requirements = models.JSONField(default=dict)  # validated JobRequirements

    # Python-computed estimated alignment score (0-100). Null when the JD had no requirements.
    score = models.FloatField(null=True, blank=True)
    score_breakdown = models.JSONField(default=dict)
    match_results = models.JSONField(default=dict)  # exact / semantic / missing per requirement

    retrieved_evidence = models.JSONField(default=dict)  # requirement -> retrieved chunks (not AI text)
    recommendations = models.JSONField(null=True, blank=True)  # AI output after post-validation
    recommendations_error = models.CharField(max_length=255, blank=True)

    llm_model = models.CharField(max_length=100, blank=True)
    embedding_model = models.CharField(max_length=100, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        indexes = [models.Index(fields=["-created_at"], name="analysis_created_idx")]

    def __str__(self) -> str:
        return f"Analysis #{self.pk} - {self.job_title or 'Untitled role'}"
