"""GeminiClient: response validation and failure handling, with a fake SDK object (no network)."""
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from apps.ai_engine import exceptions as ai_exc
from apps.ai_engine.gemini_client import GeminiClient, _strip_code_fences, get_ai_client, l2_normalize
from apps.ai_engine.schemas import CandidateProfile, JobRequirements


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def _next(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def generate_content(self, **kwargs):
        return self._next(**kwargs)

    def embed_content(self, **kwargs):
        return self._next(**kwargs)


def make_client(outcomes, max_retries=2, dims=4):
    models = FakeModels(outcomes)
    sleeps = []
    client = GeminiClient(
        sdk_client=SimpleNamespace(models=models), model="test-model", embedding_model="test-embed",
        embedding_dimensions=dims, max_retries=max_retries, sleep=sleeps.append,
    )
    return client, models, sleeps


def text_response(text):
    return SimpleNamespace(text=text)


def api_error(code):
    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(code, {"error": {"code": code, "message": "secret internal detail", "status": "X"}})


def test_missing_api_key_raises_configuration_error(settings):
    settings.GEMINI_API_KEY = ""
    with pytest.raises(ai_exc.AIConfigurationError):
        get_ai_client()


def test_valid_json_is_parsed_and_validated():
    client, models, _ = make_client([text_response('{"name": "Ann", "technical_skills": {"languages": ["Go"]}}')])
    profile = client.generate_json(system_instruction="sys", prompt="p", schema=CandidateProfile)
    assert profile.name == "Ann"
    assert profile.technical_skills.languages == ["Go"]
    assert profile.email is None and profile.experience == []  # missing -> null / empty, never invented
    config = models.calls[0]["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema["title"] == "CandidateProfile"
    assert models.calls[0]["model"] == "test-model"


def test_json_wrapped_in_code_fences_is_accepted():
    client, _, _ = make_client([text_response('```json\n{"title": "Dev"}\n```')])
    assert client.generate_json(system_instruction="s", prompt="p", schema=JobRequirements).title == "Dev"


def test_malformed_json_is_retried_then_succeeds():
    client, models, sleeps = make_client([text_response("{not json"), text_response('{"title": "Dev"}')])
    result = client.generate_json(system_instruction="s", prompt="p", schema=JobRequirements)
    assert result.title == "Dev"
    assert len(models.calls) == 2 and len(sleeps) == 1


def test_malformed_json_after_all_retries_raises_response_error():
    client, models, _ = make_client([text_response("nope")] * 3, max_retries=2)
    with pytest.raises(ai_exc.AIResponseError):
        client.generate_json(system_instruction="s", prompt="p", schema=JobRequirements)
    assert len(models.calls) == 3


def test_schema_violation_is_rejected():
    # requirement_assessments must be a list of objects with a valid status
    from apps.ai_engine.schemas import EvidenceAnalysis

    bad = '{"requirement_assessments": [{"requirement": "Python", "status": "probably"}]}'
    client, _, _ = make_client([text_response(bad)], max_retries=0)
    with pytest.raises(ai_exc.AIResponseError):
        client.generate_json(system_instruction="s", prompt="p", schema=EvidenceAnalysis)


def test_empty_response_raises_response_error():
    client, _, _ = make_client([text_response("")], max_retries=0)
    with pytest.raises(ai_exc.AIResponseError):
        client.generate_json(system_instruction="s", prompt="p", schema=JobRequirements)


def test_rate_limit_is_retried_with_backoff_then_reported():
    client, models, sleeps = make_client([api_error(429)] * 3, max_retries=2)
    with pytest.raises(ai_exc.AIRateLimitError) as info:
        client.generate_json(system_instruction="s", prompt="p", schema=JobRequirements)
    assert len(models.calls) == 3
    assert sleeps == [2, 4]
    assert "secret internal detail" not in info.value.message


def test_server_error_then_success():
    client, _, _ = make_client([api_error(503), text_response('{"title": "Dev"}')])
    assert client.generate_json(system_instruction="s", prompt="p", schema=JobRequirements).title == "Dev"


def test_bad_api_key_is_not_retried():
    client, models, _ = make_client([api_error(403)])
    with pytest.raises(ai_exc.AIConfigurationError):
        client.generate_json(system_instruction="s", prompt="p", schema=JobRequirements)
    assert len(models.calls) == 1


def test_bad_request_is_not_retried():
    client, models, _ = make_client([api_error(400)])
    with pytest.raises(ai_exc.AIServiceError):
        client.generate_json(system_instruction="s", prompt="p", schema=JobRequirements)
    assert len(models.calls) == 1


def test_timeout_is_mapped_to_timeout_error():
    client, _, _ = make_client([TimeoutError("read timed out")], max_retries=0)
    with pytest.raises(ai_exc.AITimeoutError):
        client.generate_json(system_instruction="s", prompt="p", schema=JobRequirements)


def test_unknown_transport_error_is_hidden():
    client, _, _ = make_client([ConnectionError("dns failure at 10.0.0.1")], max_retries=0)
    with pytest.raises(ai_exc.AIUnavailableError) as info:
        client.generate_json(system_instruction="s", prompt="p", schema=JobRequirements)
    assert "10.0.0.1" not in info.value.message


def test_embeddings_are_normalised_and_batched(monkeypatch):
    import apps.ai_engine.gemini_client as gc

    monkeypatch.setattr(gc, "EMBED_BATCH_SIZE", 2)
    emb = lambda *vals: SimpleNamespace(values=list(vals))  # noqa: E731
    outcomes = [
        SimpleNamespace(embeddings=[emb(3, 4, 0, 0), emb(0, 0, 0, 2)]),
        SimpleNamespace(embeddings=[emb(1, 1, 1, 1)]),
    ]
    client, models, _ = make_client(outcomes)
    vectors = client.embed(["a", "b", "c"], "SEMANTIC_SIMILARITY")
    assert vectors[0] == pytest.approx([0.6, 0.8, 0, 0])
    assert vectors[1] == pytest.approx([0, 0, 0, 1])
    assert vectors[2] == pytest.approx([0.5, 0.5, 0.5, 0.5])
    assert [c["contents"] for c in models.calls] == [["a", "b"], ["c"]]
    assert models.calls[0]["config"].task_type == "SEMANTIC_SIMILARITY"
    assert models.calls[0]["config"].output_dimensionality == 4


def test_wrong_embedding_count_or_size_is_rejected():
    client, _, _ = make_client([SimpleNamespace(embeddings=[])], max_retries=0)
    with pytest.raises(ai_exc.AIResponseError):
        client.embed(["a"], "SEMANTIC_SIMILARITY")
    client, _, _ = make_client([SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 2.0])])], max_retries=0)
    with pytest.raises(ai_exc.AIResponseError):
        client.embed(["a"], "SEMANTIC_SIMILARITY")


def test_embed_empty_list_makes_no_call():
    client, models, _ = make_client([])
    assert client.embed([], "RETRIEVAL_QUERY") == []
    assert models.calls == []


def test_helpers():
    assert _strip_code_fences("```\n{}\n```") == "{}"
    assert l2_normalize([0, 0]) == [0, 0]
