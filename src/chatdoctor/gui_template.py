"""HTML/CSS/JS clinical workspace template for ChatDoctor's QWebEngineView.

Renders live streaming Markdown replies, collapsible ``pi`` Agent Tool Call
timelines (``predict_disease``, ``lookup_medicine``, ``search_medical_kb``,
``generate_visit_brief``), structured Pre-Visit Clinical Brief cards, and
interactive onboarding prompts via ``QWebChannel``.
"""

from __future__ import annotations

import json
from typing import Any


def build_js_call(fn_name: str, *args: Any) -> str:
    """Safely serialize arguments into a ``window.chatApi.<fn>(...)`` invocation."""
    parts: list[str] = []
    for arg in args:
        serialized = (
            json.dumps(arg, ensure_ascii=False)
            .replace("</", "<\\/")
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
        )
        parts.append(serialized)
    encoded = ", ".join(parts)
    return f"window.chatApi && window.chatApi.{fn_name}({encoded});"


WORKSPACE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ChatDoctor × pi</title>
<script src="qrc:///qtwebchannel/qwebchannel.js"></script>
<style>
:root {
  --bg: #F6F8F7;
  --surface: #FFFFFF;
  --surface-muted: #EFF4F3;
  --border: #DCE6E4;
  --border-strong: #C5D6D3;
  --ink: #132226;
  --ink-secondary: #486065;
  --ink-muted: #70878C;
  --teal: #0E7C7B;
  --teal-hover: #0B6564;
  --teal-soft: #E6F4F3;
  --teal-border: #B8DFDC;
  --amber-bg: #FFF8EB;
  --amber-border: #F2D299;
  --amber-ink: #8A5309;
  --red-bg: #FEF2F2;
  --red-border: #F8C5C5;
  --red-ink: #A62626;
  --green-bg: #ECFDF5;
  --green-ink: #0F7652;
  --user-bg: #0E7C7B;
  --user-ink: #FFFFFF;
  --radius-lg: 14px;
  --radius-md: 10px;
  --radius-sm: 7px;
  --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", "PingFang SC", "Helvetica Neue", sans-serif;
  --font-mono: ui-monospace, "SF Mono", "Menlo", "Consolas", monospace;
}

* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  height: 100%;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 14.5px;
  line-height: 1.62;
  -webkit-font-smoothing: antialiased;
}

#scroll-root {
  height: 100%;
  overflow-y: auto;
  padding: 24px 28px 36px;
  scroll-behavior: smooth;
}

#chat-column {
  max-width: 820px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 18px;
}

/* Empty / onboarding state */
.empty-state {
  margin: 34px auto 12px;
  max-width: 720px;
  text-align: center;
}
.empty-badge {
  width: 52px;
  height: 52px;
  margin: 0 auto 14px;
  border-radius: 14px;
  background: var(--teal);
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 26px;
  font-weight: 700;
  box-shadow: 0 8px 20px rgba(14, 124, 123, 0.22);
}
.empty-state h1 {
  margin: 0 0 8px;
  font-size: 22px;
  font-weight: 650;
  letter-spacing: -0.02em;
  color: var(--ink);
}
.empty-state p {
  margin: 0 auto 22px;
  max-width: 560px;
  color: var(--ink-secondary);
  font-size: 14px;
}
.starter-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
  text-align: left;
}
.starter-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 15px 16px;
  cursor: pointer;
  transition: border-color 140ms ease, transform 140ms ease, box-shadow 140ms ease;
}
.starter-card:hover {
  border-color: var(--teal);
  transform: translateY(-1px);
  box-shadow: 0 6px 18px rgba(19, 34, 38, 0.06);
}
.starter-tag {
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 11.5px;
  font-weight: 600;
  color: var(--teal);
  background: var(--teal-soft);
  padding: 2px 8px;
  border-radius: 999px;
  margin-bottom: 8px;
}
.starter-title {
  font-size: 14px;
  font-weight: 600;
  color: var(--ink);
  margin-bottom: 4px;
}
.starter-desc {
  font-size: 12.5px;
  color: var(--ink-secondary);
  line-height: 1.48;
}
.sandbox-note {
  margin-top: 18px;
  font-size: 12px;
  color: var(--ink-muted);
}

/* Message rows */
.msg-row {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.msg-row.user {
  align-items: flex-end;
}
.msg-row.assistant {
  align-items: flex-start;
}
.msg-meta {
  font-size: 11.5px;
  color: var(--ink-muted);
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 0 4px;
}
.msg-role-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--teal);
}

.user-bubble {
  max-width: 78%;
  background: var(--user-bg);
  color: var(--user-ink);
  padding: 11px 16px;
  border-radius: 16px 16px 4px 16px;
  font-size: 14.5px;
  white-space: pre-wrap;
  word-break: break-word;
  box-shadow: 0 2px 8px rgba(14, 124, 123, 0.16);
}

.assistant-card {
  width: 100%;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 4px 16px 16px 16px;
  padding: 16px 18px;
  box-shadow: 0 2px 10px rgba(19, 34, 38, 0.035);
}

/* Collapsible Agent Tool Timeline */
.tool-timeline {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-bottom: 14px;
}
.tool-timeline:empty {
  display: none;
  margin-bottom: 0;
}
.tool-step {
  border: 1px solid var(--border);
  background: #FAFDFC;
  border-radius: var(--radius-md);
  overflow: hidden;
}
.tool-step.running {
  border-color: var(--teal-border);
  background: #F3FAFA;
}
.tool-step.error {
  border-color: var(--red-border);
  background: var(--red-bg);
}
.tool-header {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 8px 12px;
  cursor: pointer;
  user-select: none;
  font-size: 12.5px;
}
.tool-header:hover {
  background: rgba(14, 124, 123, 0.04);
}
.tool-icon {
  width: 18px;
  height: 18px;
  border-radius: 50%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 11px;
  font-weight: 700;
  flex-shrink: 0;
}
.tool-step.running .tool-icon {
  border: 2px solid var(--teal-border);
  border-top-color: var(--teal);
  animation: spin 0.8s linear infinite;
}
.tool-step.done .tool-icon {
  background: var(--green-bg);
  color: var(--green-ink);
}
.tool-step.error .tool-icon {
  background: #FEE2E2;
  color: var(--red-ink);
}
@keyframes spin {
  to { transform: rotate(360deg); }
}
.tool-name {
  font-family: var(--font-mono);
  font-weight: 600;
  color: var(--ink);
  font-size: 12px;
}
.tool-summary {
  color: var(--ink-secondary);
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.tool-duration {
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--ink-muted);
  background: var(--surface-muted);
  padding: 1px 7px;
  border-radius: 999px;
  flex-shrink: 0;
}
.tool-chevron {
  font-size: 10px;
  color: var(--ink-muted);
  transition: transform 140ms ease;
}
.tool-step.expanded .tool-chevron {
  transform: rotate(90deg);
}
.tool-body {
  display: none;
  border-top: 1px solid var(--border);
  padding: 10px 12px 12px;
  background: var(--surface);
  font-size: 12.5px;
}
.tool-step.expanded .tool-body {
  display: block;
}

/* Structured tool visualizers */
.cand-row {
  display: grid;
  grid-template-columns: 165px 1fr 48px;
  align-items: center;
  gap: 10px;
  margin-bottom: 6px;
}
.cand-name {
  font-weight: 600;
  color: var(--ink);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.cand-track {
  height: 7px;
  border-radius: 999px;
  background: var(--surface-muted);
  overflow: hidden;
}
.cand-fill {
  height: 100%;
  background: var(--teal);
  border-radius: 999px;
}
.cand-pct {
  font-family: var(--font-mono);
  font-size: 11.5px;
  color: var(--ink-secondary);
  text-align: right;
}
.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 8px;
}
.chip {
  font-size: 11.5px;
  padding: 2px 8px;
  border-radius: 999px;
  background: var(--surface-muted);
  color: var(--ink-secondary);
  border: 1px solid var(--border);
}
.med-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
}
.med-table th, .med-table td {
  text-align: left;
  padding: 6px 8px;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}
.med-table th {
  color: var(--ink-muted);
  font-weight: 600;
}
.kb-item {
  padding: 8px 10px;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  margin-bottom: 6px;
  background: #FAFDFC;
}
.kb-head {
  display: flex;
  justify-content: space-between;
  font-size: 11.5px;
  margin-bottom: 3px;
}
.kb-source {
  font-family: var(--font-mono);
  color: var(--teal);
  font-weight: 600;
}
.kb-text {
  color: var(--ink-secondary);
  font-size: 12px;
  line-height: 1.48;
}

/* Pre-Visit Clinical Brief Card */
.brief-container:empty {
  display: none;
}
.brief-card {
  margin: 0 0 14px;
  border: 1.5px solid var(--teal-border);
  border-left: 4px solid var(--teal);
  border-radius: var(--radius-md);
  background: linear-gradient(180deg, #F4FBFB 0%, #FFFFFF 45%);
  padding: 14px 16px;
}
.brief-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 10px;
}
.brief-title {
  font-size: 14px;
  font-weight: 700;
  color: var(--teal);
}
.brief-export-btn {
  border: 1px solid var(--teal-border);
  background: var(--surface);
  color: var(--teal);
  font-size: 12px;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 7px;
  cursor: pointer;
}
.brief-export-btn:hover {
  background: var(--teal-soft);
}
.brief-kv {
  font-size: 13px;
  margin-bottom: 6px;
  color: var(--ink);
}
.brief-kv strong {
  color: var(--ink-secondary);
}
.brief-section-label {
  font-size: 12px;
  font-weight: 700;
  color: var(--ink-secondary);
  margin: 10px 0 4px;
}
.brief-redflag {
  background: var(--red-bg);
  border: 1px solid var(--red-border);
  color: var(--red-ink);
  border-radius: var(--radius-sm);
  padding: 8px 11px;
  font-size: 12.5px;
  margin-top: 8px;
}
.brief-list {
  margin: 4px 0 0;
  padding-left: 18px;
  font-size: 13px;
}
.brief-list li {
  margin-bottom: 3px;
}

/* Thinking block (collapsible for deepseek-reasoner) */
.thinking-box {
  display: none;
  margin-bottom: 12px;
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius-sm);
  background: #F9FBFA;
  padding: 8px 11px;
  font-size: 12.5px;
  color: var(--ink-secondary);
}
.thinking-box.has-content {
  display: block;
}
.thinking-box summary {
  cursor: pointer;
  font-weight: 600;
  color: var(--ink-muted);
}
.thinking-content {
  margin-top: 6px;
  white-space: pre-wrap;
  line-height: 1.5;
}

/* Markdown answer body */
.md-body {
  color: var(--ink);
  font-size: 14.5px;
  line-height: 1.66;
  word-break: break-word;
}
.md-body h1, .md-body h2, .md-body h3 {
  margin: 14px 0 6px;
  font-weight: 650;
  color: var(--ink);
  line-height: 1.35;
}
.md-body h1 { font-size: 17px; }
.md-body h2 { font-size: 15.5px; }
.md-body h3 { font-size: 14.5px; }
.md-body h1:first-child, .md-body h2:first-child, .md-body h3:first-child, .md-body p:first-child {
  margin-top: 0;
}
.md-body p { margin: 0 0 9px; }
.md-body p:last-child { margin-bottom: 0; }
.md-body ul, .md-body ol {
  margin: 4px 0 10px;
  padding-left: 20px;
}
.md-body li { margin-bottom: 4px; }
.md-body code {
  font-family: var(--font-mono);
  font-size: 12.5px;
  background: var(--surface-muted);
  padding: 1px 5px;
  border-radius: 5px;
}
.md-body hr {
  border: 0;
  border-top: 1px solid var(--border);
  margin: 12px 0;
}
.md-body blockquote {
  margin: 8px 0;
  padding: 6px 12px;
  border-left: 3px solid var(--teal);
  background: var(--teal-soft);
  border-radius: 0 6px 6px 0;
  color: var(--ink-secondary);
}

.stream-cursor {
  display: inline-block;
  width: 7px;
  height: 15px;
  background: var(--teal);
  border-radius: 2px;
  vertical-align: -2px;
  margin-left: 3px;
  animation: blink 0.9s steps(2) infinite;
}
@keyframes blink {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.15; }
}

/* System / error banner */
.notice-banner {
  border-radius: var(--radius-md);
  padding: 10px 14px;
  font-size: 13px;
  border: 1px solid var(--amber-border);
  background: var(--amber-bg);
  color: var(--amber-ink);
}
.notice-banner.error {
  border-color: var(--red-border);
  background: var(--red-bg);
  color: var(--red-ink);
}
.notice-banner.info {
  border-color: var(--teal-border);
  background: var(--teal-soft);
  color: #0B5554;
}
</style>
</head>
<body>
<div id="scroll-root">
  <div id="chat-column"></div>
</div>
<script>
(function () {
  let pyBridge = null;
  if (window.qt && window.qt.webChannelTransport) {
    new QWebChannel(window.qt.webChannelTransport, function (channel) {
      pyBridge = channel.objects.pyBridge;
    });
  }

  const root = document.getElementById("scroll-root");
  const col = document.getElementById("chat-column");

  let activeTurn = null;

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderInline(text) {
    let s = escapeHtml(text);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, "$1<em>$2</em>");
    return s;
  }

  function renderMarkdown(md) {
    const raw = String(md ?? "").replace(/\r\n/g, "\n");
    if (!raw.trim()) return "";
    const lines = raw.split("\n");
    const html = [];
    let inUl = false;
    let inOl = false;

    function closeLists() {
      if (inUl) { html.push("</ul>"); inUl = false; }
      if (inOl) { html.push("</ol>"); inOl = false; }
    }

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) {
        closeLists();
        continue;
      }
      if (/^---+$/.test(trimmed)) {
        closeLists();
        html.push("<hr/>");
        continue;
      }
      const hMatch = trimmed.match(/^(#{1,3})\s+(.*)$/);
      if (hMatch) {
        closeLists();
        const level = hMatch[1].length;
        html.push(`<h${level}>${renderInline(hMatch[2])}</h${level}>`);
        continue;
      }
      const bqMatch = trimmed.match(/^>\s?(.*)$/);
      if (bqMatch) {
        closeLists();
        html.push(`<blockquote>${renderInline(bqMatch[1])}</blockquote>`);
        continue;
      }
      const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/);
      if (ulMatch) {
        if (inOl) { html.push("</ol>"); inOl = false; }
        if (!inUl) { html.push("<ul>"); inUl = true; }
        html.push(`<li>${renderInline(ulMatch[1])}</li>`);
        continue;
      }
      const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
      if (olMatch) {
        if (inUl) { html.push("</ul>"); inUl = false; }
        if (!inOl) { html.push("<ol>"); inOl = true; }
        html.push(`<li>${renderInline(olMatch[1])}</li>`);
        continue;
      }
      closeLists();
      html.push(`<p>${renderInline(trimmed)}</p>`);
    }
    closeLists();
    return html.join("");
  }

  function scrollToBottom() {
    root.scrollTop = root.scrollHeight;
  }

  function formatDuration(ms) {
    if (ms === null || ms === undefined) return "";
    if (ms < 1000) return `${Math.round(ms)} ms`;
    return `${(ms / 1000).toFixed(1)} s`;
  }

  function summarizeArgs(args) {
    if (!args || typeof args !== "object") return "";
    if (Array.isArray(args.symptoms)) return args.symptoms.join(", ");
    if (args.query) return `"${args.query}"`;
    if (args.chief_complaint) return args.chief_complaint;
    const keys = Object.keys(args);
    return keys.length ? `${keys[0]}=${JSON.stringify(args[keys[0]])}` : "";
  }

  function renderToolBodyHtml(toolName, args, details, isError) {
    if (isError) {
      return `<div style="color:var(--red-ink)">${escapeHtml(details?.error || details?.summary || "Tool execution failed.")}</div>`;
    }
    if (!details || Object.keys(details).length === 0) {
      return `<div style="color:var(--ink-muted)">Arguments: <code>${escapeHtml(JSON.stringify(args || {}))}</code></div>`;
    }

    if (toolName === "predict_disease" && Array.isArray(details.candidates)) {
      let out = "";
      if (Array.isArray(details.matched_symptoms) && details.matched_symptoms.length) {
        out += `<div style="margin-bottom:8px;color:var(--ink-secondary)"><strong>Matched symptoms:</strong> ${escapeHtml(details.matched_symptoms.join(", "))}</div>`;
      }
      details.candidates.forEach(c => {
        const pct = Math.max(0, Math.min(100, Number(c.percent ?? 0)));
        out += `<div class="cand-row">
          <div class="cand-name">${escapeHtml(c.disease)}</div>
          <div class="cand-track"><div class="cand-fill" style="width:${pct}%"></div></div>
          <div class="cand-pct">${pct.toFixed(0)}%</div>
        </div>`;
      });
      if (Array.isArray(details.followup_symptoms) && details.followup_symptoms.length) {
        out += `<div style="margin-top:8px;font-size:11.5px;color:var(--ink-muted)">Suggested discriminative follow-ups:</div><div class="chip-row">`;
        details.followup_symptoms.forEach(s => {
          out += `<span class="chip">${escapeHtml(s)}</span>`;
        });
        out += `</div>`;
      }
      return out;
    }

    if (toolName === "lookup_medicine" && Array.isArray(details.medicines)) {
      if (!details.medicines.length) {
        return `<div style="color:var(--ink-muted)">No matching entries in local medicine catalog.</div>`;
      }
      let out = `<table class="med-table"><thead><tr><th>Medicine</th><th>Documented Uses</th></tr></thead><tbody>`;
      details.medicines.slice(0, 8).forEach(m => {
        out += `<tr><td><strong>${escapeHtml(m.name)}</strong></td><td>${escapeHtml((m.uses || []).join(" · "))}</td></tr>`;
      });
      out += `</tbody></table>`;
      return out;
    }

    if (toolName === "search_medical_kb" && Array.isArray(details.chunks)) {
      if (!details.chunks.length) {
        return `<div style="color:var(--ink-muted)">No matching local knowledge snippets.</div>`;
      }
      return details.chunks.map(ch => `
        <div class="kb-item">
          <div class="kb-head">
            <span class="kb-source">${escapeHtml(ch.source)} · ${escapeHtml(ch.title || "")}</span>
            <span style="color:var(--ink-muted)">score ${Number(ch.score || 0).toFixed(2)}</span>
          </div>
          <div class="kb-text">${escapeHtml(String(ch.text || "").slice(0, 260))}${String(ch.text || "").length > 260 ? "…" : ""}</div>
        </div>`).join("");
    }

    return `<pre style="margin:0;white-space:pre-wrap;font-family:var(--font-mono);font-size:11.5px;color:var(--ink-secondary)">${escapeHtml(JSON.stringify(details, null, 2).slice(0, 1200))}</pre>`;
  }

  function renderBriefCard(brief) {
    if (!brief || typeof brief !== "object") return "";
    const symptomsHtml = (brief.symptoms || []).map(s => `<span class="chip">${escapeHtml(s)}</span>`).join("");
    const condHtml = (brief.suspected_conditions || []).map(c => {
      const badge = c.likelihood ? ` <span style="color:var(--teal);font-weight:600">(${escapeHtml(c.likelihood)})</span>` : "";
      const note = c.note ? ` — ${escapeHtml(c.note)}` : "";
      return `<li><strong>${escapeHtml(c.name)}</strong>${badge}${note}</li>`;
    }).join("");
    const medHtml = (brief.medication_notes || []).map(m => `<li>${escapeHtml(m)}</li>`).join("");
    const redHtml = (brief.red_flags || []).map(f => `<li>${escapeHtml(f)}</li>`).join("");
    const qHtml = (brief.suggested_questions || []).map(q => `<li>${escapeHtml(q)}</li>`).join("");

    return `
      <div class="brief-card">
        <div class="brief-top">
          <div class="brief-title">Pre-Visit Clinical Brief</div>
          <button class="brief-export-btn" data-action="export-html">Export HTML</button>
        </div>
        <div class="brief-kv"><strong>Chief Complaint:</strong> ${escapeHtml(brief.chief_complaint || "")}</div>
        ${brief.duration ? `<div class="brief-kv"><strong>Timeline:</strong> ${escapeHtml(brief.duration)}</div>` : ""}
        ${symptomsHtml ? `<div class="chip-row" style="margin-bottom:8px">${symptomsHtml}</div>` : ""}
        ${condHtml ? `<div class="brief-section-label">Differential Considerations (Non-Diagnostic)</div><ul class="brief-list">${condHtml}</ul>` : ""}
        ${medHtml ? `<div class="brief-section-label">Medication Notes</div><ul class="brief-list">${medHtml}</ul>` : ""}
        ${redHtml ? `<div class="brief-redflag"><strong>Seek Urgent Care If:</strong><ul class="brief-list">${redHtml}</ul></div>` : ""}
        ${qHtml ? `<div class="brief-section-label">Questions to Ask Your Clinician</div><ol class="brief-list">${qHtml}</ol>` : ""}
      </div>`;
  }

  function removeEmptyState() {
    const el = col.querySelector(".empty-state");
    if (el) el.remove();
  }

  function renderEmptyState() {
    col.innerHTML = `
      <div class="empty-state">
        <div class="empty-badge">+</div>
        <h1>ChatDoctor × pi Health Workspace</h1>
        <p>Describe symptoms, check medications, or prepare a doctor-ready visit brief. Every answer is grounded by local sandboxed medical tools with full auditability.</p>
        <div class="starter-grid">
          <div class="starter-card" data-prompt="/triage I have had high fever, headache, and chills for 2 days.">
            <span class="starter-tag">/triage</span>
            <div class="starter-title">Symptom Triage</div>
            <div class="starter-desc">Run local ML classification, discriminative follow-ups, and red-flag checks.</div>
          </div>
          <div class="starter-card" data-prompt="/meds What is paracetamol used for and what safety checks matter?">
            <span class="starter-tag">/meds</span>
            <div class="starter-title">Medication Reference</div>
            <div class="starter-desc">Search the local medicine catalog for uses, ingredients, and precautions.</div>
          </div>
          <div class="starter-card" data-prompt="/brief Summarize my symptoms and prepare questions for my doctor visit.">
            <span class="starter-tag">/brief</span>
            <div class="starter-title">Pre-Visit Brief</div>
            <div class="starter-desc">Generate a structured clinical summary ready for one-click HTML export.</div>
          </div>
        </div>
        <div class="sandbox-note">Sandboxed pi RPC runtime · Built-in shell/file tools disabled · Educational reference only, not a medical diagnosis</div>
      </div>`;
    col.querySelectorAll(".starter-card").forEach(card => {
      card.addEventListener("click", () => {
        const prompt = card.getAttribute("data-prompt");
        if (pyBridge && prompt) pyBridge.sendQuickPrompt(prompt);
      });
    });
  }

  function createAssistantTurnDom(timeLabel, streaming) {
    removeEmptyState();
    const row = document.createElement("div");
    row.className = "msg-row assistant";
    row.innerHTML = `
      <div class="msg-meta"><span class="msg-role-dot"></span><span>ChatDoctor</span>${timeLabel ? `<span>· ${escapeHtml(timeLabel)}</span>` : ""}</div>
      <div class="assistant-card">
        <details class="thinking-box"><summary>Clinical reasoning</summary><div class="thinking-content"></div></details>
        <div class="tool-timeline"></div>
        <div class="brief-container"></div>
        <div class="md-body"></div>
      </div>`;
    col.appendChild(row);
    const turn = {
      row,
      thinkingBox: row.querySelector(".thinking-box"),
      thinkingContent: row.querySelector(".thinking-content"),
      timeline: row.querySelector(".tool-timeline"),
      briefContainer: row.querySelector(".brief-container"),
      mdBody: row.querySelector(".md-body"),
      tools: {},
      rawText: "",
      rawThinking: "",
      streaming: !!streaming,
    };
    if (streaming) {
      turn.mdBody.innerHTML = `<span class="stream-cursor"></span>`;
    }
    scrollToBottom();
    return turn;
  }

  function upsertToolIntoTurn(turn, payload) {
    const id = String(payload.tool_call_id || `tool-${Object.keys(turn.tools).length + 1}`);
    const name = String(payload.tool_name || "tool");
    const status = String(payload.status || "running");
    const args = payload.args || {};
    const details = payload.details || {};
    const isError = !!payload.is_error;
    const duration = formatDuration(payload.duration_ms);

    let step = turn.tools[id];
    if (!step) {
      step = document.createElement("div");
      step.className = `tool-step ${status}`;
      step.innerHTML = `
        <div class="tool-header">
          <span class="tool-icon"></span>
          <span class="tool-name"></span>
          <span class="tool-summary"></span>
          <span class="tool-duration"></span>
          <span class="tool-chevron">▸</span>
        </div>
        <div class="tool-body"></div>`;
      step.querySelector(".tool-header").addEventListener("click", () => {
        step.classList.toggle("expanded");
      });
      turn.timeline.appendChild(step);
      turn.tools[id] = step;
    }

    step.className = `tool-step ${isError ? "error" : status}${step.classList.contains("expanded") ? " expanded" : ""}`;
    step.querySelector(".tool-icon").textContent = status === "running" ? "" : (isError ? "!" : "✓");
    step.querySelector(".tool-name").textContent = name;

    const summaryText = status === "running"
      ? (summarizeArgs(args) || "Running local medical tool…")
      : (details.summary || summarizeArgs(args) || "Completed");
    step.querySelector(".tool-summary").textContent = summaryText;

    const durEl = step.querySelector(".tool-duration");
    durEl.textContent = duration;
    durEl.style.display = duration ? "inline-block" : "none";

    step.querySelector(".tool-body").innerHTML = renderToolBodyHtml(name, args, details, isError);

    if (name === "generate_visit_brief" && status === "done" && !isError && details.brief) {
      turn.briefContainer.innerHTML = renderBriefCard(details.brief);
      const exportBtn = turn.briefContainer.querySelector("[data-action='export-html']");
      if (exportBtn) {
        exportBtn.addEventListener("click", () => {
          if (pyBridge) pyBridge.requestExportHtml();
        });
      }
    }

    scrollToBottom();
  }

  function refreshTurnBody(turn) {
    const rendered = renderMarkdown(turn.rawText);
    if (turn.streaming) {
      turn.mdBody.innerHTML = rendered + `<span class="stream-cursor"></span>`;
    } else {
      turn.mdBody.innerHTML = rendered;
    }
    scrollToBottom();
  }

  window.chatApi = {
    clearChat() {
      activeTurn = null;
      renderEmptyState();
    },

    addUserMessage(text, timeLabel) {
      removeEmptyState();
      const row = document.createElement("div");
      row.className = "msg-row user";
      row.innerHTML = `
        <div class="msg-meta"><span>You</span>${timeLabel ? `<span>· ${escapeHtml(timeLabel)}</span>` : ""}</div>
        <div class="user-bubble">${escapeHtml(text)}</div>`;
      col.appendChild(row);
      scrollToBottom();
    },

    beginAssistantTurn(timeLabel) {
      activeTurn = createAssistantTurnDom(timeLabel || "", true);
    },

    appendTextDelta(delta, separateTurn) {
      if (!activeTurn) {
        activeTurn = createAssistantTurnDom("", true);
      }
      if (separateTurn && activeTurn.rawText && !activeTurn.rawText.endsWith("\n\n")) {
        activeTurn.rawText += "\n\n";
      }
      activeTurn.rawText += String(delta ?? "");
      refreshTurnBody(activeTurn);
    },

    appendThinkingDelta(delta) {
      if (!activeTurn) {
        activeTurn = createAssistantTurnDom("", true);
      }
      activeTurn.rawThinking += String(delta ?? "");
      activeTurn.thinkingContent.textContent = activeTurn.rawThinking;
      activeTurn.thinkingBox.classList.add("has-content");
      scrollToBottom();
    },

    upsertToolCall(payload) {
      if (!activeTurn) {
        activeTurn = createAssistantTurnDom("", true);
      }
      upsertToolIntoTurn(activeTurn, payload || {});
    },

    finishAssistantTurn() {
      if (!activeTurn) return;
      activeTurn.streaming = false;
      refreshTurnBody(activeTurn);
      activeTurn = null;
    },

    addSystemNotice(text, level) {
      removeEmptyState();
      const div = document.createElement("div");
      div.className = `notice-banner ${level || "info"}`;
      div.textContent = String(text ?? "");
      col.appendChild(div);
      scrollToBottom();
    },

    renderTranscript(items) {
      activeTurn = null;
      col.innerHTML = "";
      if (!Array.isArray(items) || items.length === 0) {
        renderEmptyState();
        return;
      }
      items.forEach(item => {
        if (item.role === "user") {
          window.chatApi.addUserMessage(item.text || "", item.time_label || "");
        } else {
          const turn = createAssistantTurnDom(item.time_label || "", false);
          if (item.thinking) {
            turn.rawThinking = item.thinking;
            turn.thinkingContent.textContent = item.thinking;
            turn.thinkingBox.classList.add("has-content");
          }
          (item.tool_calls || []).forEach(tc => upsertToolIntoTurn(turn, tc));
          turn.rawText = item.text || "";
          refreshTurnBody(turn);
        }
      });
      scrollToBottom();
    },
  };

  renderEmptyState();
})();
</script>
</body>
</html>
"""
