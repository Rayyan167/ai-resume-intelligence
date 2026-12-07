"use strict";

(async function loadDashboard() {
  const errorBox = document.getElementById("dashboard-error");
  const recentEl = document.getElementById("recent-list");
  const missingEl = document.getElementById("missing-list");
  try {
    const data = await api("/api/dashboard/");
    document.getElementById("stat-total").textContent = data.total_analyses;
    document.getElementById("stat-average").textContent =
      data.average_score === null ? "–" : `${data.average_score.toFixed(1)} / 100`;

    const latestEl = clear(document.getElementById("stat-latest"));
    if (data.latest_analysis) {
      const latest = data.latest_analysis;
      latestEl.appendChild(
        h("a", { href: `/analyses/${latest.id}/` }, latest.job_title || latest.original_filename, " ", scoreBadge(latest.score))
      );
    } else {
      latestEl.textContent = "None yet";
    }

    clear(recentEl);
    if (!data.recent_analyses.length) {
      recentEl.appendChild(h("p", { class: "muted" }, "No analyses yet. ", h("a", { href: "/analyze/" }, "Run your first analysis.")));
    } else {
      const list = h("ul", { class: "plain-list" });
      for (const item of data.recent_analyses) {
        list.appendChild(
          h("li", {},
            h("a", { href: `/analyses/${item.id}/` }, `#${item.id} ${item.job_title || "Untitled role"}`),
            " ", scoreBadge(item.score),
            h("div", { class: "muted small" }, `${item.original_filename} · ${formatDate(item.created_at)}`))
        );
      }
      recentEl.appendChild(list);
    }

    clear(missingEl);
    if (!data.common_missing_skills.length) {
      missingEl.appendChild(h("p", { class: "muted" }, "No missing skills recorded yet."));
    } else {
      const list = h("ul", { class: "bar-list" });
      const max = data.common_missing_skills[0].count;
      for (const item of data.common_missing_skills) {
        const bar = h("div", { class: "bar" });
        bar.style.width = `${Math.max(8, (item.count / max) * 100)}%`;
        list.appendChild(h("li", {}, h("span", { class: "bar-label" }, item.skill), bar, h("span", { class: "bar-count" }, String(item.count))));
      }
      missingEl.appendChild(list);
    }
  } catch (err) {
    showAlert(errorBox, err.message);
    clear(recentEl);
    clear(missingEl);
  }
})();
