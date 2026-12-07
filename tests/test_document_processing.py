import glob
import os
import tempfile

import pytest

from apps.resumes import document_processing as dp
from tests.conftest import make_docx, make_pdf, make_scanned_pdf


def test_pdf_text_is_extracted(pdf_bytes):
    result = dp.extract_text("resume.pdf", pdf_bytes)
    assert result.file_type == "pdf"
    assert result.page_count == 1
    assert "Django REST Framework" in result.text
    assert "EXPERIENCE" in result.text


def test_docx_text_is_extracted_including_tables():
    data = make_docx(
        ["Jane Doe", "Experienced engineer " * 10],
        table_rows=[["Skills", "Python, Django"], ["Tools", "Git, Docker"]],
    )
    result = dp.extract_text("cv.DOCX", data)  # extension check is case-insensitive
    assert result.file_type == "docx"
    assert "Python, Django" in result.text
    assert "Git, Docker" in result.text


@pytest.mark.parametrize("filename", ["resume.txt", "resume.doc", "resume", "resume.pdf.exe"])
def test_unsupported_extensions_are_rejected(filename, pdf_bytes):
    with pytest.raises(dp.UnsupportedFileTypeError):
        dp.extract_text(filename, pdf_bytes)


def test_pdf_extension_with_non_pdf_content_is_rejected(docx_bytes):
    with pytest.raises(dp.UnsupportedFileTypeError, match="not a PDF"):
        dp.extract_text("resume.pdf", docx_bytes)


def test_docx_extension_with_non_zip_content_is_rejected(pdf_bytes):
    with pytest.raises(dp.UnsupportedFileTypeError):
        dp.extract_text("resume.docx", pdf_bytes)


def test_zip_that_is_not_a_word_document_is_rejected():
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("hello.txt", "not word")
    with pytest.raises(dp.UnsupportedFileTypeError, match="not a Word"):
        dp.extract_text("resume.docx", buffer.getvalue())


def test_empty_file_is_rejected():
    with pytest.raises(dp.EmptyDocumentError):
        dp.extract_text("resume.pdf", b"")


def test_oversized_file_is_rejected(settings):
    settings.MAX_UPLOAD_SIZE_BYTES = 1000
    with pytest.raises(dp.FileTooLargeError):
        dp.extract_text("resume.pdf", b"%PDF-" + b"0" * 2000)


def test_corrupted_pdf_is_detected():
    with pytest.raises(dp.CorruptedDocumentError):
        dp.extract_text("resume.pdf", b"%PDF-1.7\n this is not really a pdf \x00\x01")


def test_corrupted_docx_is_detected():
    with pytest.raises(dp.CorruptedDocumentError):
        dp.extract_text("resume.docx", b"PK\x03\x04 broken zip content")


def test_pdf_with_too_little_text_is_empty():
    with pytest.raises(dp.EmptyDocumentError):
        dp.extract_text("resume.pdf", make_pdf("Hi"))


def test_scanned_pdf_reports_ocr_not_supported():
    with pytest.raises(dp.ScannedPdfError, match="OCR is not supported"):
        dp.extract_text("scan.pdf", make_scanned_pdf())


def test_docx_with_too_little_text_is_empty():
    with pytest.raises(dp.EmptyDocumentError):
        dp.extract_text("resume.docx", make_docx(["Too short"]))


def test_temporary_files_are_deleted(pdf_bytes):
    pattern = os.path.join(tempfile.gettempdir(), "resume_*")
    before = set(glob.glob(pattern))
    dp.extract_text("resume.pdf", pdf_bytes)
    with pytest.raises(dp.EmptyDocumentError):
        dp.extract_text("resume.pdf", make_pdf("x"))  # failure path also cleans up
    assert set(glob.glob(pattern)) == before


def test_clean_text_normalises_whitespace_but_keeps_lines():
    assert dp.clean_text("a  \t b\r\n\r\n\r\n\r\nc\x00") == "a b\n\nc"
