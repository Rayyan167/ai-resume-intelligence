"""
Settings used by pytest (see pytest.ini).

Default: an in-memory SQLite database, no API key -> the unit suite needs NO external
services (no PostgreSQL, no pgvector, no Gemini). Every Gemini call is replaced by fakes.

To also run the pgvector integration tests against a real PostgreSQL that has the `vector`
extension, set RUN_PGVECTOR_TESTS=1 (and the DB_* variables) before running pytest.
"""
import os

from .settings import *  # noqa: F401,F403

RUN_PGVECTOR_TESTS = os.getenv("RUN_PGVECTOR_TESTS", "").lower() in {"1", "true", "yes"}

if not RUN_PGVECTOR_TESTS:
    DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}}

GEMINI_API_KEY = ""  # guarantees no test can reach the real API
SECRET_KEY = "test-only-secret-key"
DEBUG = False
ALLOWED_HOSTS = ["testserver", "localhost", "127.0.0.1"]
SKILL_SIMILARITY_THRESHOLD = 0.80
SEMANTIC_MATCH_CREDIT = 0.5
EVIDENCE_TOP_K = 3
EVIDENCE_MIN_SIMILARITY = 0.55
MIN_RESUME_TEXT_CHARS = 150
MAX_UPLOAD_SIZE_MB = 5
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
