from django.db import models
from pgvector.django import VectorField

from apps.ai_engine.embeddings import EMBEDDING_DIMENSIONS


class JobRequirementEmbedding(models.Model):
    """One requirement extracted from the job description, with its embedding."""

    class Category(models.TextChoices):
        REQUIRED_TECHNICAL = "required_technical", "Required technical skill"
        PREFERRED = "preferred", "Preferred skill"

    analysis = models.ForeignKey(
        "analyses.ResumeAnalysis", on_delete=models.CASCADE, related_name="requirement_embeddings"
    )
    category = models.CharField(max_length=30, choices=Category.choices)
    text = models.CharField(max_length=300)  # original wording from the JD
    normalized_text = models.CharField(max_length=300)
    match_type = models.CharField(max_length=20)  # exact | semantic | missing
    embedding = VectorField(dimensions=EMBEDDING_DIMENSIONS)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=["analysis", "category"], name="req_analysis_cat_idx")]

    def __str__(self) -> str:
        return f"{self.category}: {self.text}"
