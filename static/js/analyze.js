"use strict";

(function setupAnalyzeForm() {
  const form = document.getElementById("analyze-form");
  const fileInput = document.getElementById("resume-file");
  const jdInput = document.getElementById("job-description");
  const jdCount = document.getElementById("jd-count");
  const errorBox = document.getElementById("form-error");
  const submitBtn = document.getElementById("submit-btn");
  const loading = document.getElementById("loading");
  const loadingStep = document.getElementById("loading-step");
  const maxBytes = (window.MAX_UPLOAD_MB || 5) * 1024 * 1024;

  jdInput.addEventListener("input", () => { jdCount.textContent = jdInput.value.length; });

  function clientSideErrors() {
    const file = fileInput.files[0];
    if (!file) return "Please choose a resume file.";
    const name = file.name.toLowerCase();
    if (!name.endsWith(".pdf") && !name.endsWith(".docx")) return "Only PDF and DOCX files are supported.";
    if (file.size > maxBytes) return `The file is larger than ${window.MAX_UPLOAD_MB} MB.`;
    const jd = jdInput.value.trim();
    if (jd.length < 50) return "Please paste a job description of at least 50 characters.";
    if (jd.length > 20000) return "The job description is longer than 20,000 characters.";
    return null;
  }

  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    submitBtn.textContent = isLoading ? "Analyzing…" : "Analyze resume";
    loading.classList.toggle("hidden", !isLoading);
  }

  // Purely cosmetic progress text; the real work is one API request.
  const steps = [
    "Extracting text from the document…",
    "Extracting resume and job requirements with Gemini…",
    "Embedding skills and matching requirements…",
    "Retrieving evidence from the resume…",
    "Generating evidence-grounded recommendations…",
  ];

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    hideAlert(errorBox);
    const problem = clientSideErrors();
    if (problem) { showAlert(errorBox, problem); return; }

    const data = new FormData();
    data.append("file", fileInput.files[0]);
    data.append("job_description", jdInput.value.trim());

    setLoading(true);
    let i = 0;
    loadingStep.textContent = steps[0];
    const timer = setInterval(() => { i = Math.min(i + 1, steps.length - 1); loadingStep.textContent = steps[i]; }, 6000);
    try {
      const result = await api("/api/analyze/", { method: "POST", body: data });
      window.location.href = `/analyses/${Number(result.id)}/`;
    } catch (err) {
      showAlert(errorBox, err.message);
      setLoading(false);
    } finally {
      clearInterval(timer);
    }
  });
})();
