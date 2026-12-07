from apps.resumes.chunking import chunk_resume, detect_heading, split_into_sections


def test_heading_detection_variants():
    assert detect_heading("EXPERIENCE") == "experience"
    assert detect_heading("Work Experience:") == "experience"
    assert detect_heading("Technical Skills") == "skills"
    assert detect_heading("Awards & Achievements") == "accomplishments"
    assert detect_heading("Awards and Achievements") == "accomplishments"
    assert detect_heading("I gained experience in Django") is None  # a sentence is not a heading


def test_sections_are_split_with_header_first(resume_text):
    names = [name for name, _ in split_into_sections(resume_text)]
    assert names == ["header", "summary", "experience", "education", "skills"]


def test_chunks_keep_section_and_sequential_index(resume_text):
    chunks = chunk_resume(resume_text)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    experience = [c for c in chunks if c.section == "experience"]
    assert experience and "Acme" in experience[0].text
    assert all(c.text.strip() for c in chunks)


def test_long_sections_are_split_under_the_limit():
    text = "EXPERIENCE\n" + "\n".join(f"- Built feature number {i} with Django and tests." for i in range(60))
    chunks = chunk_resume(text, max_chars=300)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.section == "experience" for c in chunks)


def test_giant_paragraph_without_punctuation_is_hard_split():
    chunks = chunk_resume("SUMMARY\n" + "word " * 500, max_chars=200)
    assert all(len(c.text) <= 200 for c in chunks)


def test_no_text_is_lost(resume_text):
    joined = " ".join(c.text for c in chunk_resume(resume_text))
    for word in ("Acme", "2020", "Django", "Test University"):
        assert word in joined


def test_empty_text_gives_no_chunks():
    assert chunk_resume("") == []
