import io

import docx
import pymupdf
import pytest

RESUME_TEXT = """Test Candidate
test.candidate@example.com | +1 555 0100

SUMMARY
Backend developer who builds Django REST APIs and PostgreSQL databases.

EXPERIENCE
Backend Developer - Acme
Jan 2021 - Jan 2024
- Built REST APIs with Django REST Framework serving 2 million requests per day.
- Designed PostgreSQL schemas and wrote migrations.

EDUCATION
BSc Computer Science, Test University, 2020

SKILLS
Python, SQL, Django, Django REST Framework, Postgres, Git, Docker
"""

JOB_DESCRIPTION = (
    "Backend Engineer. Required: Python, PostgreSQL, REST APIs, Kubernetes. "
    "Preferred: Docker, Celery. 3+ years of backend development. Bachelor's degree in Computer Science."
)


def make_pdf(text: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), text, fontsize=9)
    data = document.tobytes()
    document.close()
    return data


def make_scanned_pdf() -> bytes:
    """A PDF whose only content is an image (no text layer) - like a scanned page."""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), False)
    pix.clear_with(200)
    document = pymupdf.open()
    page = document.new_page()
    page.insert_image(pymupdf.Rect(50, 50, 400, 400), stream=pix.tobytes("png"))
    data = document.tobytes()
    document.close()
    return data


def make_docx(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    document = docx.Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r, row in enumerate(table_rows):
            for c, value in enumerate(row):
                table.cell(r, c).text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.fixture
def resume_text():
    return RESUME_TEXT


@pytest.fixture
def job_description():
    return JOB_DESCRIPTION


@pytest.fixture
def pdf_bytes():
    return make_pdf(RESUME_TEXT)


@pytest.fixture
def docx_bytes():
    return make_docx(RESUME_TEXT.split("\n"))
