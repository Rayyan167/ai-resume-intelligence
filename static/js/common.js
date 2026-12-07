/*
 * Shared helpers. XSS safety rule for the whole frontend: data from the API (which includes
 * resume text and AI output) is only ever inserted with textContent / createTextNode via h().
 * innerHTML is never used with API data.
 */
"use strict";

/** Create an element. attrs: {class, href, title, ...}; children: strings (as text) or nodes. */
function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "href") el.setAttribute("href", safeHref(value));
    else if (key.startsWith("on") && typeof value === "function") el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, String(value));
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.appendChild(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

/** Only allow same-site relative links (blocks javascript: URLs). */
function safeHref(value) {
  const text = String(value);
  return text.startsWith("/") && !text.startsWith("//") ? text : "#";
}

function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

function getCookie(name) {
  const match = document.cookie.split("; ").find((row) => row.startsWith(name + "="));
  return match ? decodeURIComponent(match.split("=")[1]) : "";
}

/** fetch wrapper: returns parsed JSON or throws Error(message) from the API error shape. */
async function api(path, options = {}) {
  const opts = { ...options, headers: { Accept: "application/json", ...(options.headers || {}) } };
  if (opts.method && opts.method !== "GET") opts.headers["X-CSRFToken"] = getCookie("csrftoken");
  let response;
  try {
    response = await fetch(path, opts);
  } catch (err) {
    throw new Error("Could not reach the server. Is it running?");
  }
  if (response.status === 204) return null;
  let body = null;
  try { body = await response.json(); } catch (err) { /* non-JSON error page */ }
  if (!response.ok) {
    const message = body && body.error ? body.error.message : `Request failed (HTTP ${response.status}).`;
    const error = new Error(message);
    error.status = response.status;
    error.code = body && body.error ? body.error.code : null;
    throw error;
  }
  return body;
}

function showAlert(el, message) {
  el.textContent = message;
  el.classList.remove("hidden");
}

function hideAlert(el) {
  el.textContent = "";
  el.classList.add("hidden");
}

function formatDate(iso) {
  if (!iso) return "–";
  const d = new Date(iso);
  return isNaN(d) ? "–" : d.toLocaleString();
}

function scoreClass(score) {
  if (score === null || score === undefined) return "score-none";
  if (score >= 70) return "score-high";
  if (score >= 45) return "score-mid";
  return "score-low";
}

function scoreBadge(score) {
  const text = score === null || score === undefined ? "n/a" : `${Number(score).toFixed(1)}`;
  return h("span", { class: `score-badge ${scoreClass(score)}`, title: "Estimated alignment score (0–100)" }, text);
}
