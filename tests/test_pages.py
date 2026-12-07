import pytest

pytestmark = pytest.mark.django_db


@pytest.mark.parametrize("url,marker", [
    ("/", b"Dashboard"),
    ("/analyze/", b'id="analyze-form"'),
    ("/history/", b'id="history-body"'),
    ("/analyses/5/", b'data-analysis-id="5"'),
])
def test_pages_render(client, url, marker):
    response = client.get(url)
    assert response.status_code == 200
    assert marker in response.content
    assert b"personal data" in response.content
    assert "csrftoken" in response.cookies


def test_pages_never_contain_the_api_key(client, settings):
    settings.GEMINI_API_KEY = "AIza-secret-test-key"
    for url in ("/", "/analyze/", "/history/", "/analyses/1/"):
        assert b"AIza-secret-test-key" not in client.get(url).content


def test_frontend_js_never_uses_innerhtml():
    """XSS guard: API data must be rendered with textContent, never innerHTML."""
    from pathlib import Path

    from django.conf import settings

    for path in Path(settings.BASE_DIR, "static", "js").glob("*.js"):
        assert "innerHTML" not in path.read_text(encoding="utf-8").replace("innerHTML is never used", ""), path.name
