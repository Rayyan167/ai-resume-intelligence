"use strict";

/* Renders one analysis. Retrieved evidence (verbatim resume text) and AI-generated text are
   rendered in visually separate, clearly labelled sections. All data goes through h(). */
(function setupDetail() {
  const root = document.getElementById("detail-root");
  const errorBox = document.getElementById("detail-error");
  const deleteBtn = document.getElementById("delete-btn");
  const id = Number(root.dataset.analysisId);

  const CATEGORY_NAMES = {
    required_technical: "Required technical skills",
    preferred: "Preferred skills",
    experience: "Experience",
    education: "Education",
  };
  const MATCH_LABELS = { exact: "Exact match", semantic: "Semantic match", missing: "Missing" };
  const STATUS_LABELS = { demonstrated: "Demonstrated", partially_demonstrated: "Partially demonstrated", not_found: "Not found" };

  const pct = (v) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(0)}%`);
  const list = (items, cls) => (items && items.length ? h("ul", { class: cls || "" }, items.map((i) => h("li", {}, i))) : h("p", { class: "muted small" }, "None found in the resume."));
  const chips = (items) => h("div", { class: "chips" }, items.map((i) => h("span", { class: "chip" }, i)));
  const section = (title, ...children) => h("section", { class: "card" }, h("h2", {}, title), ...children);
  const chunkRef = (cid) => h("a", { href: `#chunk-${Number(cid)}`, class: "chunk-ref" }, `chunk ${cid}`);

  function scoreSection(a) {
    const b = a.score_breakdown || {};
    const rows = Object.entries(b.categories || {}).map(([key, c]) => {
      const d = c.details || {};
      let detail = "";
      if (key === "required_technical" || key === "preferred") {
        detail = c.applicable ? `${d.exact} exact, ${d.semantic} semantic (×${d.semantic_credit_each}), ${d.missing} missing of ${d.requirements}` : "No requirements in the JD";
      } else if (key === "experience") {
        detail = c.applicable ? `${d.candidate_years ?? "unknown"} yrs found / ${d.required_years} yrs required` : d.reason;
      } else {
        detail = c.applicable ? `${d.candidate_level || "none found"} vs required ${d.required_level}` : d.reason;
      }
      return h("tr", { class: c.applicable ? "" : "muted" },
        h("td", {}, CATEGORY_NAMES[key] || key),
        h("td", {}, pct(c.weight)),
        h("td", {}, c.applicable ? pct(c.effective_weight) : "n/a"),
        h("td", {}, c.applicable ? pct(c.score) : "n/a"),
        h("td", {}, c.applicable ? `${Number(c.contribution).toFixed(1)}` : "–"),
        h("td", { class: "small" }, detail || ""));
    });
    return section("Estimated alignment score",
      h("div", { class: "score-hero" }, scoreBadge(a.score), h("div", {},
        h("strong", {}, b.label || "Estimated alignment score"),
        h("p", { class: "muted small" }, b.disclaimer || ""))),
      h("table", { class: "table" },
        h("thead", {}, h("tr", {}, ["Category", "Base weight", "Effective weight", "Category score", "Points", "How"].map((t) => h("th", {}, t)))),
        h("tbody", {}, rows)),
      (b.notes || []).map((n) => h("p", { class: "muted small" }, n)),
      h("p", { class: "muted small" }, "Computed in Python from the match results below - not by the AI."));
  }

  function candidateSection(c) {
    const tech = c.technical_skills || {};
    const groups = ["languages", "frameworks", "libraries", "databases", "tools", "cloud"]
      .filter((g) => (tech[g] || []).length)
      .map((g) => h("div", { class: "skill-group" }, h("h4", {}, g[0].toUpperCase() + g.slice(1)), chips(tech[g])));
    const experience = (c.experience || []).map((e) => h("div", { class: "entry" },
      h("strong", {}, [e.title, e.organization].filter(Boolean).join(" · ") || "Role"),
      h("div", { class: "muted small" }, e.duration || "Dates not stated"),
      e.responsibilities.length ? list(e.responsibilities) : null,
      e.achievements.length ? h("div", {}, h("em", {}, "Achievements:"), list(e.achievements)) : null));
    const education = (c.education || []).map((e) => h("div", { class: "entry" },
      h("strong", {}, e.degree || "Degree not stated"), h("div", { class: "muted small" }, [e.institution, e.year].filter(Boolean).join(" · "))));
    const projects = (c.projects || []).map((p) => h("div", { class: "entry" },
      h("strong", {}, p.name || "Project"), p.description ? h("p", {}, p.description) : null, p.technologies.length ? chips(p.technologies) : null));

    return section("Candidate (extracted by AI from the resume)",
      h("dl", { class: "kv" },
        h("dt", {}, "Name"), h("dd", {}, c.name || "Not found"),
        h("dt", {}, "Email"), h("dd", {}, c.email || "Not found"),
        h("dt", {}, "Phone"), h("dd", {}, c.phone || "Not found")),
      c.summary ? h("p", {}, c.summary) : null,
      h("h3", {}, "Technical skills"), groups.length ? groups : h("p", { class: "muted small" }, "None found in the resume."),
      h("h3", {}, "Soft skills"), (c.soft_skills || []).length ? chips(c.soft_skills) : h("p", { class: "muted small" }, "None found in the resume."),
      h("div", { class: "grid-2" },
        h("div", {}, h("h3", {}, "Experience"), experience.length ? experience : h("p", { class: "muted small" }, "None found in the resume.")),
        h("div", {}, h("h3", {}, "Education"), education.length ? education : h("p", { class: "muted small" }, "None found in the resume."),
          h("h3", {}, "Certifications"), list(c.certifications))),
      h("h3", {}, "Projects"), projects.length ? projects : h("p", { class: "muted small" }, "None found in the resume."),
      h("h3", {}, "Accomplishments"), list(c.accomplishments));
  }

  function matchTable(title, matches) {
    if (!matches || !matches.length) return h("div", {}, h("h3", {}, title), h("p", { class: "muted small" }, "The job description lists none."));
    return h("div", {}, h("h3", {}, title), h("table", { class: "table" },
      h("thead", {}, h("tr", {}, ["Requirement", "Result", "Resume skill", "Similarity", "Explanation"].map((t) => h("th", {}, t)))),
      h("tbody", {}, matches.map((m) => h("tr", {},
        h("td", {}, m.requirement),
        h("td", {}, h("span", { class: `match-badge match-${m.match_type}` }, MATCH_LABELS[m.match_type] || m.match_type)),
        h("td", {}, m.matched_skill || (m.closest_below_threshold ? h("span", { class: "muted" }, `closest: ${m.closest_below_threshold} (not counted)`) : "–")),
        h("td", {}, m.similarity === null || m.similarity === undefined ? "–" : Number(m.similarity).toFixed(2)),
        h("td", { class: "small" }, m.explanation))))));
  }

  function matchSection(a) {
    const r = a.match_results || {};
    const missing = [...(r.required_technical || []), ...(r.preferred || [])].filter((m) => m.match_type === "missing");
    return section("Requirement matching",
      h("p", { class: "muted small" },
        `Exact = same skill after normalising names. Semantic = a different but similar resume skill (cosine similarity ≥ ${r.threshold}); it earns partial credit and does NOT mean the candidate has the required skill.`),
      matchTable("Required technical skills", r.required_technical),
      matchTable("Preferred skills", r.preferred),
      h("h3", {}, "Missing requirements"),
      missing.length ? chips(missing.map((m) => m.requirement)) : h("p", { class: "muted small" }, "No missing skill requirements."));
  }

  function evidenceSection(a) {
    const entries = Object.entries(a.retrieved_evidence || {});
    const body = entries.length ? entries.map(([req, chunks]) => h("div", { class: "evidence-req" },
      h("h4", {}, req),
      chunks.length ? chunks.map((c) => h("blockquote", { class: "evidence", id: `chunk-${Number(c.chunk_id)}` },
        h("div", { class: "evidence-meta" }, `chunk ${c.chunk_id} · section: ${c.section} · similarity ${Number(c.similarity).toFixed(2)}`),
        h("div", { class: "evidence-text" }, c.text)))
        : h("p", { class: "muted small no-evidence" }, "No evidence found in the resume for this requirement."))) : h("p", { class: "muted" }, "No requirements were searched.");
    return h("section", { class: "card evidence-card" },
      h("h2", {}, "Retrieved evidence ", h("span", { class: "tag tag-evidence" }, "verbatim resume text")),
      h("p", { class: "muted small" }, "Found by vector similarity search over resume chunks. This is the candidate's own text, not AI-generated."),
      body);
  }

  function aiSection(a) {
    const card = h("section", { class: "card ai-card" },
      h("h2", {}, "AI analysis & recommendations ", h("span", { class: "tag tag-ai" }, "AI-generated")),
      h("p", { class: "muted small" }, "Generated by Gemini from the retrieved evidence only. It can be wrong - check the cited chunks."));
    if (!a.recommendations) {
      card.appendChild(h("div", { class: "alert warning" }, `Recommendations are unavailable: ${a.recommendations_error || "unknown reason"}. The score and evidence above are still valid.`));
      return card;
    }
    const ev = a.recommendations.evidence_analysis || {};
    if (ev.overall_summary) card.appendChild(h("p", { class: "ai-summary" }, ev.overall_summary));
    card.appendChild(h("h3", {}, "Requirement assessments"));
    card.appendChild(h("table", { class: "table" },
      h("thead", {}, h("tr", {}, ["Requirement", "Status", "Cited evidence", "Explanation"].map((t) => h("th", {}, t)))),
      h("tbody", {}, (ev.requirement_assessments || []).map((x) => h("tr", {},
        h("td", {}, x.requirement),
        h("td", {}, h("span", { class: `status-badge status-${x.status}` }, STATUS_LABELS[x.status] || x.status)),
        h("td", {}, x.evidence_chunk_ids.length ? x.evidence_chunk_ids.map((cid) => [chunkRef(cid), " "]) : "none"),
        h("td", { class: "small" }, x.explanation))))));

    card.appendChild(h("h3", {}, "Recommendations"));
    const recs = a.recommendations.improvements || [];
    card.appendChild(recs.length ? h("ol", { class: "recs" }, recs.map((r) => h("li", {},
      h("strong", {}, r.title), " ",
      h("span", { class: `tag ${r.kind === "address_gap" ? "tag-gap" : "tag-present"}` }, r.kind === "address_gap" ? "Gap to work on" : "Present better"),
      h("p", {}, r.detail),
      r.related_requirements.length ? h("div", { class: "small muted" }, `Related: ${r.related_requirements.join(", ")}`) : null,
      r.supporting_chunk_ids.length ? h("div", { class: "small" }, "Supported by: ", r.supporting_chunk_ids.map((cid) => [chunkRef(cid), " "])) : null)))
      : h("p", { class: "muted small" }, "No recommendations returned."));

    const v = a.recommendations.validation || {};
    const removed = (v.removed_chunk_ids || []).length, downgraded = (v.downgraded_requirements || []).length;
    card.appendChild(h("p", { class: "muted small" },
      `Post-validation: ${removed} invalid chunk citation(s) removed, ${downgraded} unsupported claim(s) downgraded to "not found".`));
    return card;
  }

  function render(a) {
    document.getElementById("detail-title").textContent = `${a.job_title || "Untitled role"} · Analysis #${a.id}`;
    clear(root).append(
      h("p", { class: "muted small" }, `${a.original_filename} (${a.file_type.toUpperCase()}) · ${formatDate(a.created_at)} · ${a.chunk_count} chunks · models: ${a.llm_model} / ${a.embedding_model}`),
      h("div", { class: "alert warning small" }, a.notices.personal_data),
      scoreSection(a), matchSection(a), candidateSection(a.candidate || {}), evidenceSection(a), aiSection(a));
  }

  deleteBtn.addEventListener("click", async () => {
    if (!confirm(`Delete analysis #${id}? Its extracted data, chunks and embeddings will be permanently removed.`)) return;
    try {
      await api(`/api/analyses/${id}/`, { method: "DELETE" });
      window.location.href = "/history/";
    } catch (err) { showAlert(errorBox, err.message); }
  });

  api(`/api/analyses/${id}/`).then(render).catch((err) => {
    clear(root);
    deleteBtn.classList.add("hidden");
    showAlert(errorBox, err.message);
  });
})();
