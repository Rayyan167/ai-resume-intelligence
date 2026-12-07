from django.urls import path

from . import views

urlpatterns = [
    path("", views.dashboard_page, name="dashboard"),
    path("analyze/", views.analyze_page, name="analyze"),
    path("history/", views.history_page, name="history"),
    path("analyses/<int:pk>/", views.detail_page, name="analysis-detail"),
]
