"""
Section-aware resume chunking for RAG.

1. Detect section headings (lines such as "EXPERIENCE", "Education:", "Technical Skills").
2. Inside each section, group paragraphs/bullets into chunks of at most MAX_CHUNK_CHARS.
3. Very long single paragraphs are split on sentence boundaries.

Each chunk keeps its section name so evidence can be shown as "Experience, chunk 3".
"""
import re
from dataclasses import dataclass

MAX_CHUNK_CHARS = 700

# Canonical section name -> heading words that map to it.
SECTION_ALIASES = {
    "summary": ["summary", "professional summary", "profile", "about me", "objective", "career objective"],
    "experience": [
        "experience", "work experience", "professional experience", "employment history",
        "employment", "work history", "internships", "internship experience",
    ],
    "education": ["education", "academic background", "education and training", "qualifications"],
    "skills": ["skills", "technical skills", "core skills", "key skills", "technologies", "tech stack", "competencies"],
    "projects": ["projects", "personal projects", "academic projects", "selected projects"],
    "certifications": ["certifications", "certificates", "licenses and certifications", "courses"],
    "accomplishments": ["accomplishments", "achievements", "awards", "honors", "honours", "awards and achievements"],
}
_HEADING_LOOKUP = {alias: name for name, aliases in SECTION_ALIASES.items() for alias in aliases}


@dataclass
class Chunk:
    section: str
    index: int
    text: str


def detect_heading(line: str) -> str | None:
    """Return the canonical section name if the line is a heading, else None."""
    candidate = line.strip().strip(":").strip()
    if not candidate or len(candidate) > 40:
        return None
    key = re.sub(r"[^a-z& ]", "", candidate.lower()).replace("&", "and")
    key = re.sub(r"\s+", " ", key).strip()
    return _HEADING_LOOKUP.get(key)


def split_into_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("header", [])]
    for line in text.split("\n"):
        heading = detect_heading(line)
        if heading:
            sections.append((heading, []))
        else:
            sections[-1][1].append(line)
    result = []
    for name, lines in sections:
        body = "\n".join(lines).strip()
        if body:
            result.append((name, body))
    return result


def _split_long(paragraph: str, limit: int) -> list[str]:
    if len(paragraph) <= limit:
        return [paragraph]
    sentences = re.split(r"(?<=[.!?;])\s+", paragraph)
    pieces, current = [], ""
    for sentence in sentences:
        while len(sentence) > limit:  # a single giant "sentence": hard split
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:limit])
            sentence = sentence[limit:]
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_resume(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, body in split_into_sections(text):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[-*•])", body) if p.strip()]
        current = ""
        for paragraph in paragraphs:
            for piece in _split_long(paragraph, max_chars):
                if current and len(current) + 1 + len(piece) > max_chars:
                    chunks.append(Chunk(section, len(chunks), current))
                    current = piece
                else:
                    current = f"{current}\n{piece}".strip()
        if current:
            chunks.append(Chunk(section, len(chunks), current))
    return chunks
