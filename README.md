# AI Resume Intelligence & Job Matching System

A Django + PostgreSQL/pgvector + Google Gemini application that reads a resume (PDF/DOCX), extracts structured data with an LLM, matches it against a job description with **exact + semantic (embedding) matching**, computes a transparent **Python-calculated alignment score**, and generates **evidence-grounded recommendations** with retrieval-augmented generation (RAG).

> Built to show sound backend engineering *and* responsible use of AI: validated structured output, prompt-injection defences, no AI-generated scores, cited evidence, and an evaluation harness.

---

## Features

| Area | What it does |
|---|---|
| **Upload** | PDF/DOCX only, checked by extension **and** file content (magic bytes), size limit, zip-bomb guard. Text is extracted through a temporary file that is always deleted; the original file is never stored. Empty, corrupted, password-protected and **scanned PDFs** are detected (OCR is not supported and the app says so). |
| **AI extraction** | Gemini structured output (JSON schema) for the resume (contact info, skills grouped into languages/frameworks/libraries/databases/tools/cloud, experience, education, certifications, projects, accomplishments) and the job description (required/preferred/soft skills, experience, education, responsibilities). Every response is validated with **Pydantic**; missing data becomes `null`/`[]`, never invented. |
| **Prompt engineering** | Four separate prompt templates. Documents are wrapped in `<untrusted_document>` tags and explicitly treated as data, not instructions. |
| **Semantic matching** | Skill-name normalisation (Node.js = NodeJS, Postgres = PostgreSQL), then Gemini embeddings + cosine similarity with a configurable threshold. Each requirement is labelled **exact**, **semantic** (with the similar resume skill and its score) or **missing**. A similar skill is never reported as the required skill. |
| **Scoring (Python, not AI)** | Required technical 50% · Preferred 20% · Experience 20% · Education 10%. Semantic matches earn partial credit. Per-category contribution, weight redistribution for non-applicable categories, labelled as an *estimated alignment score*, not a hiring probability. |
| **RAG** | Section-aware resume chunks stored with embeddings in pgvector (`ResumeChunk`, HNSW index). Top-k chunks per requirement are retrieved with `CosineDistance` and passed to Gemini, which must cite chunk ids. Citations are post-validated; unsupported claims are downgraded. Retrieved evidence and AI text are shown separately. |
| **Evaluation** | Hand-labelled dataset (4 resume/JD pairs incl. a prompt-injection case), deterministic metrics (precision, recall, F1, exact-match rate, label accuracy, unsupported-claim rate) with unit tests, an offline script and a live script (runs only with an API key). |
| **History & dashboard** | List/detail/delete (cascade deletes chunks and embeddings), totals, average score, latest/recent analyses, most common missing skills. |
| **API** | REST API with consistent error JSON and OpenAPI/Swagger docs (drf-spectacular). |
| **Frontend** | Plain HTML/CSS/vanilla JS served by Django; everything rendered XSS-safe with `textContent`. |

## Tech stack

Python 3.12+ (developed on 3.14.6) · Django 5.2 LTS · Django REST Framework · drf-spectacular · PostgreSQL + pgvector (`pgvector` Django integration) · `google-genai` SDK (Gemini `gemini-3.8-flash` + `gemini-embedding-001`, both configurable) · Pydantic · PyMuPDF · python-docx · pytest + pytest-django.

No LangChain, no agents, no separate vector database, no microservices - just Django, PostgreSQL and the official SDK.

## Architecture (short)

```
Browser (HTML/JS) ──fetch──> DRF views ──> services.run_analysis()  (13-step pipeline)
                                             ├─ resumes/document_processing.py  (validate + extract)
                                             ├─ ai_engine/extraction.py + prompts.py + gemini_client.py
                                             ├─ ai_engine/skills.py + matching.py + embeddings.py
                                             ├─ ai_engine/scoring.py           (pure Python)
                                             ├─ resumes/chunking.py + ai_engine/retrieval.py (pgvector)
                                             └─ ai_engine/recommendations.py   (RAG + post-validation)
                                           PostgreSQL + pgvector  <── Django ORM / migrations
```

## Quick start (Windows, PowerShell)

> **Every command below is run from the project folder** - the folder that contains `manage.py`:
> `C:\Users\<you>\...\ResumeIntelligence`. Running them from the parent folder causes "file not found" errors.

```powershell
cd "C:\path\to\ResumeIntelligence"
```
```powershell
python -m venv .venv
```
```powershell
.\.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt
```
```powershell
Copy-Item .env.example .env
```
Edit `.env`: set `DB_PASSWORD`, `GEMINI_API_KEY`, and a random `DJANGO_SECRET_KEY`. Create the database and make sure pgvector is installed (see the [pgvector Windows install guide](https://github.com/pgvector/pgvector#windows)), then:
```powershell
python manage.py migrate
```
```powershell
python manage.py runserver
```
Open http://127.0.0.1:8000/ - API docs at http://127.0.0.1:8000/api/docs/.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `DJANGO_SECRET_KEY` | dev placeholder | Django secret - set your own |
| `DJANGO_DEBUG` | `False` | Debug mode |
| `DJANGO_ALLOWED_HOSTS` | `127.0.0.1,localhost` | Allowed hosts |
| `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT` | `resume_intelligence`, `postgres`, empty, `127.0.0.1`, `5432` | PostgreSQL connection |
| `USE_SQLITE` | `False` | Quick local UI work without PostgreSQL (vector search falls back to Python) |
| `GEMINI_API_KEY` | empty | Gemini key - **server-side only**, never sent to the browser |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Generation model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model (768-dim output) |
| `GEMINI_TIMEOUT_SECONDS` | `60` | Per-request timeout |
| `GEMINI_MAX_RETRIES` | `2` | Retries for 429/5xx/timeouts/malformed JSON |
| `SKILL_SIMILARITY_THRESHOLD` | `0.80` | Cosine threshold for a semantic match |
| `SEMANTIC_MATCH_CREDIT` | `0.5` | Credit for a semantic match (exact = 1.0) |
| `EVIDENCE_TOP_K` | `3` | Chunks retrieved per requirement |
| `EVIDENCE_MIN_SIMILARITY` | `0.55` | Minimum similarity for a chunk to count as evidence |
| `MAX_UPLOAD_SIZE_MB` | `5` | Upload limit |
| `MIN_RESUME_TEXT_CHARS` | `150` | Below this a document is "empty" (or "scanned" if it has images) |

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/analyze/` | multipart: `file` (PDF/DOCX) + `job_description` → `201` full analysis |
| `GET` | `/api/analyses/` | Paginated history (`?page=`) |
| `GET` | `/api/analyses/{id}/` | Full analysis |
| `DELETE` | `/api/analyses/{id}/` | Delete analysis + chunks + embeddings → `204` |
| `GET` | `/api/dashboard/` | Statistics |
| `GET` | `/api/health/` | DB / pgvector / Gemini-configured status (never the key) |
| `GET` | `/api/schema/`, `/api/docs/` | OpenAPI schema / Swagger UI |

Errors always look like `{"error": {"code": "scanned_pdf_not_supported", "message": "...", "details": {...}}}` with a matching HTTP status (400, 404, 405, 413, 415, 422, 429, 500, 502, 503, 504). Internal exception text is never returned.

## Testing

```powershell
pytest
```
The unit suite needs **no external services**: it uses in-memory SQLite and fake Gemini clients. Last run: **154 collected → 151 passed, 3 skipped**. The 3 skipped tests (`-m pgvector`) need a real PostgreSQL with the `vector` extension; run them with:
```powershell
$env:RUN_PGVECTOR_TESTS = "1"; pytest -m pgvector
```

## Evaluation

```powershell
python -m evaluation.run_offline_eval
```
Deterministic, no API: evaluates the exact-matching/normalisation layer on the gold labels (current result: exact-class precision/recall/F1 = 1.0 on 13 exact pairs - a sanity check on a small dataset written alongside the normaliser, not a benchmark).

```powershell
python -m evaluation.run_live_eval
```
Runs only if `GEMINI_API_KEY` is set; computes extraction P/R/F1, field exact-match rate, match-label accuracy, unsupported-claim rate and a prompt-injection check, and saves `evaluation/results/live_results.json`. **It has not been run yet** (no API key was available during development), so no live metrics are reported here.

## Limitations (honest)

- No OCR: scanned PDFs are rejected with a clear message.
- Live Gemini calls and the real pgvector path were **not executed during development** (no API key, pgvector not installed on the dev machine). The Gemini layer is tested with faked SDK responses and the pgvector retrieval path has integration tests that skip without a database. Model names were taken from Google's docs in December 2026 and are configurable.
- The similarity threshold (0.80) and evidence cut-off (0.55) are starting values; they must be tuned on real embeddings with the live evaluation.
- Experience years are estimated from date ranges in the resume (overlaps merged); unusual date formats are skipped.
- Analyses run synchronously in the request (20-60 s with a real model); production would use a task queue.
- No authentication, rate limiting or per-user data separation: **production needs auth, rate limiting, PII protection (encryption, retention policy) and HTTPS.**
