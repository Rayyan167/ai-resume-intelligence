"""
API views (JSON) and page views (HTML shells; the pages load their data from the API with JS).

The views are thin: validation and orchestration live in services.py, AI logic in apps/ai_engine.
"""
import logging

from django.conf import settings
from django.db import connection
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from drf_spectacular.utils import extend_schema
from rest_framework import generics, status
from rest_framework.parsers import MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.ai_engine import gemini_client

from .dashboard import dashboard_stats
from .models import ResumeAnalysis
from .serializers import AnalysisDetailSerializer, AnalysisListSerializer, AnalyzeRequestSerializer
from .services import run_analysis

logger = logging.getLogger("apps.analyses")


# ------------------------------------------------------------------ API
class AnalyzeView(APIView):
    parser_classes = [MultiPartParser]

    @extend_schema(request={"multipart/form-data": AnalyzeRequestSerializer}, responses={201: AnalysisDetailSerializer})
    def post(self, request):
        serializer = AnalyzeRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        upload = serializer.validated_data["file"]
        if upload.size > settings.MAX_UPLOAD_SIZE_BYTES:  # check before reading into memory
            from apps.resumes.document_processing import FileTooLargeError

            raise FileTooLargeError(f"The file is larger than the {settings.MAX_UPLOAD_SIZE_MB} MB limit.")
        file_bytes = upload.read()
        analysis = run_analysis(
            client_factory=gemini_client.get_ai_client,  # looked up at call time (patched in tests)
            filename=upload.name,
            file_bytes=file_bytes,
            job_description=serializer.validated_data["job_description"],
        )
        return Response(AnalysisDetailSerializer(analysis).data, status=status.HTTP_201_CREATED)


class AnalysisListView(generics.ListAPIView):
    queryset = ResumeAnalysis.objects.all()
    serializer_class = AnalysisListSerializer


class AnalysisDetailView(generics.RetrieveDestroyAPIView):
    """GET returns the full analysis; DELETE removes it plus its chunks and embeddings (CASCADE)."""

    queryset = ResumeAnalysis.objects.all()
    serializer_class = AnalysisDetailSerializer


class DashboardView(APIView):
    @extend_schema(responses={200: dict})
    def get(self, request):
        return Response(dashboard_stats())


class HealthView(APIView):
    @extend_schema(responses={200: dict})
    def get(self, request):
        database_ok, pgvector = True, None
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                if connection.vendor == "postgresql":
                    cursor.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
                    pgvector = cursor.fetchone() is not None
        except Exception:  # noqa: BLE001 - report status only, never the error text
            database_ok = False
        body = {
            "status": "ok" if database_ok else "degraded",
            "database": "ok" if database_ok else "unavailable",
            "database_vendor": connection.vendor,
            "pgvector_installed": pgvector,  # null when not using PostgreSQL
            "gemini_configured": bool(settings.GEMINI_API_KEY),  # never the key itself
        }
        return Response(body, status=status.HTTP_200_OK if database_ok else status.HTTP_503_SERVICE_UNAVAILABLE)


# ------------------------------------------------------------------ Pages
def _page(template: str, **context):
    @ensure_csrf_cookie
    def view(request, **kwargs):
        return render(request, template, {**context, **kwargs, "max_upload_mb": settings.MAX_UPLOAD_SIZE_MB})

    return view


dashboard_page = _page("pages/dashboard.html", active="dashboard")
analyze_page = _page("pages/analyze.html", active="analyze")
history_page = _page("pages/history.html", active="history")
detail_page = _page("pages/analysis_detail.html", active="history")
