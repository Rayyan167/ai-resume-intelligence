"""
Application errors and the DRF exception handler.

Every API error is returned in ONE shape:

    {"error": {"code": "file_too_large", "message": "Human readable text", "details": {...}}}

Internal exception messages / stack traces are never sent to the client.
"""
import logging

from django.http import Http404
from rest_framework import exceptions as drf_exceptions
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import exception_handler as drf_default_handler

logger = logging.getLogger("config.exceptions")


class AppError(Exception):
    """Base class for expected, user-facing errors. Subclasses set code/status/message."""

    status_code = status.HTTP_400_BAD_REQUEST
    code = "bad_request"
    default_message = "The request could not be processed."

    def __init__(self, message: str | None = None, details: dict | None = None):
        self.message = message or self.default_message
        self.details = details or {}
        super().__init__(self.message)


def error_response(code: str, message: str, http_status: int, details: dict | None = None) -> Response:
    body = {"error": {"code": code, "message": message}}
    if details:
        body["error"]["details"] = details
    return Response(body, status=http_status)


def api_exception_handler(exc, context):
    if isinstance(exc, AppError):
        return error_response(exc.code, exc.message, exc.status_code, exc.details)

    if isinstance(exc, Http404):
        return error_response("not_found", "The requested resource was not found.", status.HTTP_404_NOT_FOUND)

    if isinstance(exc, drf_exceptions.ValidationError):
        return error_response(
            "validation_error", "Some fields are invalid.", status.HTTP_400_BAD_REQUEST, {"fields": exc.detail}
        )

    response = drf_default_handler(exc, context)
    if response is not None:  # other DRF errors: 405, 415, parse errors, ...
        code = getattr(exc, "default_code", "error")
        message = str(getattr(exc, "detail", "Request failed."))
        return error_response(code, message, response.status_code)

    # Unexpected: log the type only (the message could contain document text), hide details.
    logger.error("Unhandled %s in %s", type(exc).__name__, context.get("view").__class__.__name__)
    return error_response("internal_error", "An unexpected error occurred.", status.HTTP_500_INTERNAL_SERVER_ERROR)
