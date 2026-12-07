"""
Resume file validation and text extraction.

Rules:
* Only .pdf and .docx are accepted, and the file CONTENT must match the extension
  (PDF starts with "%PDF-", DOCX is a ZIP that contains word/document.xml).
* Size is limited (settings.MAX_UPLOAD_SIZE_BYTES).
* The upload is written to a randomly-named temporary file, parsed, and the temporary
  file is deleted in a `finally` block. The original file is never stored.
* Empty / corrupted / password-protected / scanned documents raise clear errors.
* Nothing in this module logs document text.
"""
import io
import logging
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass

import docx
import pymupdf
from django.conf import settings
from rest_framework import status

from config.exceptions import AppError

logger = logging.getLogger("apps.resumes")

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
PDF_MAGIC = b"%PDF-"
ZIP_MAGIC = b"PK\x03\x04"
MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # zip-bomb guard


class DocumentError(AppError):
    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
    code = "document_error"
    default_message = "The document could not be processed."


class UnsupportedFileTypeError(DocumentError):
    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    code = "unsupported_file_type"
    default_message = "Only PDF and DOCX resumes are supported."


class FileTooLargeError(DocumentError):
    status_code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
    code = "file_too_large"


class EmptyDocumentError(DocumentError):
    code = "empty_document"
    default_message = "The document does not contain enough readable text."


class CorruptedDocumentError(DocumentError):
    code = "corrupted_document"
    default_message = "The document appears to be corrupted or could not be opened."


class ScannedPdfError(DocumentError):
    code = "scanned_pdf_not_supported"
    default_message = (
        "This PDF looks like a scanned image: almost no text could be extracted. "
        "OCR is not supported - please upload a text-based PDF or a DOCX file."
    )


@dataclass
class ExtractedDocument:
    text: str
    file_type: str  # "pdf" | "docx"
    page_count: int | None = None


def get_extension(filename: str) -> str:
    return os.path.splitext(filename or "")[1].lower()


def validate_upload(filename: str, data: bytes) -> str:
    """Check extension, size and magic bytes. Returns the file type ("pdf" or "docx")."""
    ext = get_extension(filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError()

    if len(data) == 0:
        raise EmptyDocumentError("The uploaded file is empty.")
    if len(data) > settings.MAX_UPLOAD_SIZE_BYTES:
        raise FileTooLargeError(f"The file is larger than the {settings.MAX_UPLOAD_SIZE_MB} MB limit.")

    if ext == ".pdf":
        if not data.startswith(PDF_MAGIC):
            raise UnsupportedFileTypeError("The file has a .pdf extension but its content is not a PDF.")
        return "pdf"

    # .docx: must be a ZIP archive containing the main Word document part.
    if not data.startswith(ZIP_MAGIC):
        raise UnsupportedFileTypeError("The file has a .docx extension but its content is not a Word document.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
            total = sum(info.file_size for info in archive.infolist())
    except zipfile.BadZipFile as exc:
        raise CorruptedDocumentError() from exc
    if "word/document.xml" not in names:
        raise UnsupportedFileTypeError("The file is a ZIP archive but not a Word (.docx) document.")
    if total > MAX_DOCX_UNCOMPRESSED_BYTES:
        raise FileTooLargeError("The document expands to an unreasonably large size.")
    return "docx"


def clean_text(text: str) -> str:
    """Normalise whitespace while keeping line breaks (needed for section detection)."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t ]+", " ", text)
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _extract_pdf(path: str) -> ExtractedDocument:
    try:
        document = pymupdf.open(path)
    except Exception as exc:  # PyMuPDF raises several internal error types
        raise CorruptedDocumentError() from exc
    try:
        if document.needs_pass:
            raise CorruptedDocumentError("Password-protected PDFs are not supported.")
        if document.page_count == 0:
            raise EmptyDocumentError("The PDF has no pages.")
        if document.page_count > settings.MAX_PDF_PAGES:
            raise DocumentError(f"Resumes longer than {settings.MAX_PDF_PAGES} pages are not supported.")
        page_texts, has_images = [], False
        for page in document:
            page_texts.append(page.get_text("text"))
            if page.get_images(full=False):
                has_images = True
        text = clean_text("\n".join(page_texts))
        if len(text) < settings.MIN_RESUME_TEXT_CHARS:
            # Little text + images is the classic signature of a scanned resume.
            if has_images:
                raise ScannedPdfError()
            raise EmptyDocumentError()
        return ExtractedDocument(text=text, file_type="pdf", page_count=document.page_count)
    finally:
        document.close()


def _extract_docx(path: str) -> ExtractedDocument:
    try:
        document = docx.Document(path)
    except Exception as exc:  # python-docx raises KeyError / PackageNotFoundError / XML errors
        raise CorruptedDocumentError() from exc
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:  # many resume templates put content in tables
        for row in table.rows:
            cells = []
            for cell in row.cells:
                if cell.text not in cells:  # merged cells repeat their text
                    cells.append(cell.text)
            parts.append(" | ".join(cells))
    text = clean_text("\n".join(parts))
    if len(text) < settings.MIN_RESUME_TEXT_CHARS:
        raise EmptyDocumentError()
    return ExtractedDocument(text=text, file_type="docx")


def extract_text(filename: str, data: bytes) -> ExtractedDocument:
    """Validate, write to a temporary file, extract text, always delete the temporary file."""
    file_type = validate_upload(filename, data)
    # Random name from mkstemp; the user-supplied filename is never used as a path.
    fd, temp_path = tempfile.mkstemp(suffix=f".{file_type}", prefix="resume_")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if file_type == "pdf":
            result = _extract_pdf(temp_path)
        else:
            result = _extract_docx(temp_path)
        logger.info("Extracted %s document: %d characters", file_type, len(result.text))
        return result
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            logger.warning("Could not delete a temporary upload file")
