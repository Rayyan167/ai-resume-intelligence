"""
Thin wrapper around the official Google Gen AI SDK (`google-genai`).

Responsibilities:
* read the API key / model names from Django settings (environment variables only)
* structured JSON generation, validated with Pydantic
* batch embeddings, L2-normalised
* retries with backoff for rate limits, server errors, timeouts and malformed JSON
* translate SDK/network errors into the app's safe AIServiceError subclasses

Views never call the SDK directly - they receive a GeminiClient (easy to replace with a fake in tests).
"""
import json
import logging
import math
import re
import time
from typing import TypeVar

from django.conf import settings
from pydantic import BaseModel, ValidationError

from .exceptions import (
    AIConfigurationError,
    AIRateLimitError,
    AIResponseError,
    AIServiceError,
    AITimeoutError,
    AIUnavailableError,
)

logger = logging.getLogger("apps.ai_engine")
T = TypeVar("T", bound=BaseModel)

EMBED_BATCH_SIZE = 100  # max inputs per embed_content request


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
    return match.group(1) if match else text


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return list(vector)
    return [v / norm for v in vector]


def _translate_error(exc: Exception) -> AIServiceError:
    """Map SDK / transport exceptions to safe, user-facing errors. Logs the type and code only."""
    from google.genai import errors as genai_errors

    if isinstance(exc, AIServiceError):
        return exc
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        logger.warning("Gemini API error: code=%s type=%s", code, type(exc).__name__)
        if code == 429:
            return AIRateLimitError()
        if code in (401, 403):
            return AIConfigurationError("The AI service rejected the server's API key.")
        if code == 504:
            return AITimeoutError()
        if isinstance(exc, genai_errors.ServerError) or (code and code >= 500):
            return AIUnavailableError()
        return AIServiceError("The AI service rejected the request.")
    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
        logger.warning("Gemini request timed out")
        return AITimeoutError()
    logger.warning("Gemini transport error: %s", type(exc).__name__)
    return AIUnavailableError()


def _is_retryable(error: AIServiceError) -> bool:
    return isinstance(error, (AIRateLimitError, AIUnavailableError, AITimeoutError, AIResponseError))


class GeminiClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        embedding_model: str | None = None,
        embedding_dimensions: int | None = None,
        timeout_seconds: int | None = None,
        max_retries: int | None = None,
        sdk_client=None,
        sleep=time.sleep,
    ):
        from .embeddings import EMBEDDING_DIMENSIONS

        self.model = model or settings.GEMINI_MODEL
        self.embedding_model = embedding_model or settings.GEMINI_EMBEDDING_MODEL
        self.embedding_dimensions = embedding_dimensions or EMBEDDING_DIMENSIONS
        self.max_retries = settings.GEMINI_MAX_RETRIES if max_retries is None else max_retries
        self._sleep = sleep
        if sdk_client is not None:
            self._client = sdk_client
            return
        api_key = api_key if api_key is not None else settings.GEMINI_API_KEY
        if not api_key:
            raise AIConfigurationError()
        from google import genai
        from google.genai import types

        timeout_ms = (timeout_seconds or settings.GEMINI_TIMEOUT_SECONDS) * 1000
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))

    # ------------------------------------------------------------------ helpers
    def _with_retries(self, operation, describe: str):
        attempt = 0
        while True:
            try:
                return operation()
            except Exception as exc:  # noqa: BLE001 - translated below, never exposed raw
                error = _translate_error(exc)
                if attempt >= self.max_retries or not _is_retryable(error):
                    raise error from exc
                attempt += 1
                delay = min(2 ** attempt, 20)
                logger.info("Retrying %s (attempt %d) after %s", describe, attempt + 1, error.code)
                self._sleep(delay)

    # ------------------------------------------------------------------ generation
    def generate_json(self, *, system_instruction: str, prompt: str, schema: type[T], temperature: float = 0.1) -> T:
        """Call Gemini with a JSON schema and return a validated Pydantic object."""
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
        )

        def call():
            response = self._client.models.generate_content(model=self.model, contents=prompt, config=config)
            text = getattr(response, "text", None)
            if not text:
                raise AIResponseError("The AI service returned an empty response.")
            try:
                data = json.loads(_strip_code_fences(text))
                return schema.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as exc:
                logger.warning("Gemini returned invalid JSON for %s: %s", schema.__name__, type(exc).__name__)
                raise AIResponseError() from exc

        return self._with_retries(call, f"generate:{schema.__name__}")

    # ------------------------------------------------------------------ embeddings
    def embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        """Embed texts in batches. Returns one L2-normalised vector per input, same order."""
        from google.genai import types

        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start:start + EMBED_BATCH_SIZE]
            config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.embedding_dimensions)

            def call(batch=batch, config=config):
                result = self._client.models.embed_content(model=self.embedding_model, contents=batch, config=config)
                embeddings = getattr(result, "embeddings", None) or []
                if len(embeddings) != len(batch):
                    raise AIResponseError("The AI service returned the wrong number of embeddings.")
                out = []
                for item in embeddings:
                    values = list(getattr(item, "values", None) or [])
                    if len(values) != self.embedding_dimensions:
                        raise AIResponseError("The AI service returned embeddings of an unexpected size.")
                    out.append(l2_normalize(values))
                return out

            vectors.extend(self._with_retries(call, "embed"))
        return vectors


def get_ai_client() -> GeminiClient:
    """Factory used by the views (patched in tests). Raises AIConfigurationError without a key."""
    return GeminiClient()
