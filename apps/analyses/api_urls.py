from django.urls import path

from . import views

urlpatterns = [
    path("analyze/", views.AnalyzeView.as_view(), name="api-analyze"),
    path("analyses/", views.AnalysisListView.as_view(), name="api-analysis-list"),
    path("analyses/<int:pk>/", views.AnalysisDetailView.as_view(), name="api-analysis-detail"),
    path("dashboard/", views.DashboardView.as_view(), name="api-dashboard"),
    path("health/", views.HealthView.as_view(), name="api-health"),
]
