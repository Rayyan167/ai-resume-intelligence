"""Errors raised by the Gemini layer. Messages are safe to show to users (no internals)."""
from rest_framework import status

from config.exceptions import AppError


class AIServiceError(AppError):
    status_code = status.HTTP_502_BAD_GATEWAY
    code = "ai_service_error"
    default_message = "The AI service returned an error. Please try again later."


class AIConfigurationError(AIServiceError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "ai_not_configured"
    default_message = "The AI service is not configured on the server (GEMINI_API_KEY is missing)."


class AITimeoutError(AIServiceError):
    status_code = status.HTTP_504_GATEWAY_TIMEOUT
    code = "ai_timeout"
    default_message = "The AI service took too long to respond. Please try again."


class AIRateLimitError(AIServiceError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    code = "ai_rate_limited"
    default_message = "The AI service rate limit was reached. Please wait a minute and try again."


class AIUnavailableError(AIServiceError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "ai_unavailable"
    default_message = "The AI service is temporarily unavailable. Please try again later."


class AIResponseError(AIServiceError):
    code = "ai_invalid_response"
    default_message = "The AI service returned a response that could not be validated."
