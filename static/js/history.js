"use strict";

(function setupHistory() {
  const body = document.getElementById("history-body");
  const errorBox = document.getElementById("history-error");
  const prevBtn = document.getElementById("prev-page");
  const nextBtn = document.getElementById("next-page");
  const pageInfo = document.getElementById("page-info");
  let page = 1;

  async function remove(id) {
    if (!confirm(`Delete analysis #${id}? Its extracted data, chunks and embeddings will be permanently removed.`)) return;
    try {
      await api(`/api/analyses/${id}/`, { method: "DELETE" });
      load(page); // refresh rows and the total count
    } catch (err) {
      showAlert(errorBox, err.message);
    }
  }

  async function load(target) {
    hideAlert(errorBox);
    try {
      const data = await api(`/api/analyses/?page=${target}`);
      page = target;
      clear(body);
      if (!data.results.length) {
        body.appendChild(h("tr", {}, h("td", { colspan: "7", class: "muted" }, "No analyses saved.")));
      }
      for (const item of data.results) {
        const row = h("tr", {},
          h("td", {}, String(item.id)),
          h("td", {}, item.candidate_name || "–"),
          h("td", {}, h("a", { href: `/analyses/${item.id}/` }, item.job_title || "Untitled role")),
          h("td", { class: "small" }, item.original_filename),
          h("td", {}, scoreBadge(item.score)),
          h("td", { class: "small" }, formatDate(item.created_at)),
          h("td", {}));
        row.lastChild.appendChild(h("button", { class: "btn danger small", onclick: () => remove(item.id) }, "Delete"));
        body.appendChild(row);
      }
      prevBtn.disabled = !data.previous;
      nextBtn.disabled = !data.next;
      pageInfo.textContent = `Page ${page} · ${data.count} total`;
    } catch (err) {
      clear(body);
      if (err.status === 404 && target > 1) { load(target - 1); return; } // last item on a page was deleted
      showAlert(errorBox, err.message);
    }
  }

  prevBtn.addEventListener("click", () => load(page - 1));
  nextBtn.addEventListener("click", () => load(page + 1));
  load(1);
})();
