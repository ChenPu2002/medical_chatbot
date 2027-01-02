"""Modern PyQt5 desktop interface for ChatDoctor.

Features:
- Clinical-clarity visual hierarchy with segmented mode switch and integrated RAG toggle
- Safe JSON-encoded Python <-> QWebEngineView bridge (no JS template string injection)
- QWebChannel quick-reply chips so users can click symptoms, Yes/No, or medicines directly
- Background QThread worker for LLM/RAG requests so the UI stays responsive
- Full session reset across Local Check and AI Consult modes
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from typing import Any

from PyQt5.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtWebChannel import QWebChannel
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from chatdoctor.engine import DiseaseEngine, MedicineStore
from chatdoctor.llm import PROVIDER_PRESETS, LLMClient, save_env_settings
from chatdoctor.predictors import APIPredictor, PredictorReply, TreePredictor
from chatdoctor.rag import LocalKnowledgeRetriever


def build_js_call(func_name: str, payload: Any) -> str:
    """Safely serialize ``payload`` as JSON for ``QWebEnginePage.runJavaScript``."""
    encoded = json.dumps(payload, ensure_ascii=False)
    # Guard against closing script tags or JS line separators inside JSON strings.
    encoded = (
        encoded.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return f"window.{func_name} && window.{func_name}({encoded});"


def serialize_reply(reply: PredictorReply) -> dict[str, Any]:
    """Convert a ``PredictorReply`` dataclass into a JSON-safe payload for the UI."""
    return {
        "sender": "bot",
        "text": reply.text,
        "timestamp": datetime.now().strftime("%H:%M"),
        "isError": reply.is_error,
        "quickReplies": [asdict(item) for item in reply.quick_replies],
        "sources": [asdict(item) for item in reply.sources],
    }


CHAT_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<script src="qrc:///qtwebchannel/qwebchannel.js"></script>
<style>
  :root {
    --bg-canvas: #F7F9FA;
    --bg-surface: #FFFFFF;
    --bg-subtle: #EEF3F5;
    --border-hairline: #E2E9EE;
    --ink-primary: #13222B;
    --ink-secondary: #546A76;
    --ink-muted: #7C909C;
    --accent: #0E6BA8;
    --accent-hover: #0B568A;
    --accent-soft: #E6F2FA;
    --sage: #1B7A68;
    --sage-soft: #E6F4F1;
    --err-bg: #FEF2F2;
    --err-border: #FECACA;
    --err-ink: #991B1B;
  }

  * { box-sizing: border-box; }

  html, body {
    margin: 0;
    padding: 0;
    height: 100%;
    background: var(--bg-canvas);
    color: var(--ink-primary);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI",
                 "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 15px;
    line-height: 1.62;
    -webkit-font-smoothing: antialiased;
  }

  #scroll-root {
    height: 100vh;
    overflow-y: auto;
    scroll-behavior: smooth;
    padding: 24px 20px 36px;
  }

  #chat {
    max-width: 760px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }

  .msg-row {
    display: flex;
    flex-direction: column;
    animation: msgReveal 160ms ease-out;
  }

  .msg-row.user {
    align-items: flex-end;
  }

  .msg-row.bot {
    align-items: flex-start;
  }

  @keyframes msgReveal {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0); }
  }

  .msg-meta {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
    font-size: 12px;
    color: var(--ink-muted);
  }

  .bot-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--accent);
    display: inline-block;
  }

  .bot-name {
    font-weight: 600;
    color: var(--ink-secondary);
  }

  .user-bubble {
    max-width: 76%;
    background: var(--accent);
    color: #FFFFFF;
    padding: 11px 16px;
    border-radius: 18px 18px 4px 18px;
    word-break: break-word;
    white-space: pre-wrap;
    box-shadow: 0 1px 2px rgba(14, 107, 168, 0.14);
  }

  .bot-card {
    max-width: 92%;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 4px 16px 16px 16px;
    padding: 15px 18px;
    color: var(--ink-primary);
    box-shadow: 0 1px 2px rgba(19, 34, 43, 0.04);
  }

  .bot-card.error {
    background: var(--err-bg);
    border-color: var(--err-border);
    color: var(--err-ink);
  }

  .bot-content h3 {
    margin: 0 0 8px 0;
    font-size: 16px;
    font-weight: 650;
    color: var(--ink-primary);
    letter-spacing: -0.01em;
  }

  .bot-content p {
    margin: 0 0 8px 0;
  }

  .bot-content p:last-child {
    margin-bottom: 0;
  }

  .bot-content ul, .bot-content ol {
    margin: 6px 0 10px 0;
    padding-left: 22px;
  }

  .bot-content li {
    margin: 3px 0;
  }

  .bot-content hr {
    border: none;
    border-top: 1px solid var(--border-hairline);
    margin: 12px 0;
  }

  .bot-content code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
    background: var(--bg-subtle);
    color: var(--ink-primary);
    padding: 1px 5px;
    border-radius: 5px;
  }

  .bot-content em {
    color: var(--ink-secondary);
    font-size: 13.5px;
  }

  .sources-box {
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid var(--border-hairline);
    font-size: 13px;
  }

  .sources-box summary {
    cursor: pointer;
    color: var(--sage);
    font-weight: 600;
    list-style: none;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    user-select: none;
  }

  .sources-box summary::before {
    content: "▸";
    font-size: 11px;
    transition: transform 120ms ease;
  }

  .sources-box[open] summary::before {
    transform: rotate(90deg);
  }

  .sources-box summary::-webkit-details-marker { display: none; }

  .sources-list {
    margin-top: 8px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .source-item {
    background: var(--bg-canvas);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 8px 10px;
  }

  .source-header {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    font-weight: 600;
    color: var(--ink-primary);
    font-size: 12.5px;
    margin-bottom: 3px;
  }

  .source-file {
    color: var(--ink-muted);
    font-weight: 500;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
  }

  .source-snippet {
    color: var(--ink-secondary);
    font-size: 12.5px;
    line-height: 1.48;
  }

  .quick-replies {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
    max-width: 92%;
  }

  .quick-replies.stale {
    opacity: 0.45;
    pointer-events: none;
  }

  .chip-btn {
    border: 1px solid var(--border-hairline);
    background: var(--bg-surface);
    color: var(--ink-primary);
    border-radius: 999px;
    padding: 6px 13px;
    font-size: 13.5px;
    font-weight: 500;
    cursor: pointer;
    transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
    font-family: inherit;
  }

  .chip-btn:hover {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
  }

  .chip-btn.primary {
    background: var(--accent-soft);
    border-color: #B9DDF5;
    color: var(--accent);
    font-weight: 600;
  }

  .chip-btn.primary:hover {
    background: var(--accent);
    border-color: var(--accent);
    color: #FFFFFF;
  }

  .chip-btn.subtle {
    background: var(--bg-subtle);
    border-color: transparent;
    color: var(--ink-secondary);
  }

  .chip-btn.subtle:hover {
    background: var(--accent-soft);
    color: var(--accent);
  }

  .typing-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px 16px;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 4px 16px 16px 16px;
    color: var(--ink-secondary);
    font-size: 13.5px;
  }

  .dots {
    display: inline-flex;
    gap: 4px;
    align-items: center;
  }

  .dots span {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent);
    opacity: 0.35;
    animation: pulse 1.1s infinite ease-in-out;
  }

  .dots span:nth-child(2) { animation-delay: 0.18s; }
  .dots span:nth-child(3) { animation-delay: 0.36s; }

  @keyframes pulse {
    0%, 80%, 100% { opacity: 0.3; transform: scale(0.85); }
    40% { opacity: 1; transform: scale(1); }
  }

  ::-webkit-scrollbar { width: 8px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: #CFDCE3; border-radius: 999px; }
  ::-webkit-scrollbar-thumb:hover { background: #B0C4CF; }
</style>
</head>
<body>
  <div id="scroll-root">
    <div id="chat"></div>
  </div>
<script>
  let pyBridge = null;
  if (typeof QWebChannel !== "undefined" && typeof qt !== "undefined") {
    new QWebChannel(qt.webChannelTransport, function(channel) {
      pyBridge = channel.objects.chatBridge;
    });
  }

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderInline(line) {
    let s = escapeHtml(line);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    return s;
  }

  function renderMarkdown(raw) {
    const lines = String(raw || "").split(/\r?\n/);
    const out = [];
    let listType = null;

    function closeList() {
      if (listType) {
        out.push(listType === "ol" ? "</ol>" : "</ul>");
        listType = null;
      }
    }

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        closeList();
        continue;
      }
      if (/^---+$/.test(line)) {
        closeList();
        out.push("<hr />");
        continue;
      }
      const h3 = line.match(/^#{1,3}\s+(.+)$/);
      if (h3) {
        closeList();
        out.push("<h3>" + renderInline(h3[1]) + "</h3>");
        continue;
      }
      const ol = line.match(/^\d+\.\s+(.+)$/);
      if (ol) {
        if (listType !== "ol") {
          closeList();
          out.push("<ol>");
          listType = "ol";
        }
        out.push("<li>" + renderInline(ol[1]) + "</li>");
        continue;
      }
      const ul = line.match(/^[-*]\s+(.+)$/);
      if (ul) {
        if (listType !== "ul") {
          closeList();
          out.push("<ul>");
          listType = "ul";
        }
        out.push("<li>" + renderInline(ul[1]) + "</li>");
        continue;
      }
      closeList();
      out.push("<p>" + renderInline(line) + "</p>");
    }
    closeList();
    return out.join("");
  }

  function scrollToBottom() {
    const root = document.getElementById("scroll-root");
    root.scrollTop = root.scrollHeight;
  }

  function markPreviousChipsStale() {
    document.querySelectorAll(".quick-replies").forEach(el => el.classList.add("stale"));
  }

  window.clearChat = function() {
    document.getElementById("chat").innerHTML = "";
  };

  window.setTyping = function(payload) {
    const chat = document.getElementById("chat");
    const existing = document.getElementById("typing-indicator");
    if (existing) existing.remove();
    if (!payload || !payload.active) return;

    const row = document.createElement("div");
    row.id = "typing-indicator";
    row.className = "msg-row bot";
    const box = document.createElement("div");
    box.className = "typing-row";
    box.innerHTML =
      '<div class="dots"><span></span><span></span><span></span></div>' +
      '<span>' + escapeHtml(payload.label || "Thinking…") + '</span>';
    row.appendChild(box);
    chat.appendChild(row);
    scrollToBottom();
  };

  window.appendMessage = function(payload) {
    window.setTyping({ active: false });
    markPreviousChipsStale();

    const chat = document.getElementById("chat");
    const row = document.createElement("div");
    const sender = payload.sender === "user" ? "user" : "bot";
    row.className = "msg-row " + sender;

    if (sender === "user") {
      const bubble = document.createElement("div");
      bubble.className = "user-bubble";
      bubble.textContent = payload.text || "";
      row.appendChild(bubble);
    } else {
      const meta = document.createElement("div");
      meta.className = "msg-meta";
      meta.innerHTML =
        '<span class="bot-dot"></span>' +
        '<span class="bot-name">ChatDoctor</span>' +
        '<span>' + escapeHtml(payload.timestamp || "") + '</span>';
      row.appendChild(meta);

      const card = document.createElement("div");
      card.className = "bot-card" + (payload.isError ? " error" : "");

      const content = document.createElement("div");
      content.className = "bot-content";
      content.innerHTML = renderMarkdown(payload.text || "");
      card.appendChild(content);

      const sources = Array.isArray(payload.sources) ? payload.sources : [];
      if (sources.length > 0) {
        const details = document.createElement("details");
        details.className = "sources-box";
        const summary = document.createElement("summary");
        summary.textContent = "Referenced local knowledge (" + sources.length + ")";
        details.appendChild(summary);

        const list = document.createElement("div");
        list.className = "sources-list";
        for (const src of sources) {
          const item = document.createElement("div");
          item.className = "source-item";
          item.innerHTML =
            '<div class="source-header">' +
              '<span>' + escapeHtml(src.title || "Reference") + '</span>' +
              '<span class="source-file">' + escapeHtml(src.source || "") + '</span>' +
            '</div>' +
            '<div class="source-snippet">' + escapeHtml(src.snippet || "") + '</div>';
          list.appendChild(item);
        }
        details.appendChild(list);
        card.appendChild(details);
      }

      row.appendChild(card);

      const chips = Array.isArray(payload.quickReplies) ? payload.quickReplies : [];
      if (chips.length > 0) {
        const strip = document.createElement("div");
        strip.className = "quick-replies";
        for (const chip of chips) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "chip-btn " + (chip.variant || "default");
          btn.textContent = chip.label || chip.value || "";
          btn.addEventListener("click", function() {
            if (pyBridge && typeof pyBridge.submitQuickReply === "function") {
              pyBridge.submitQuickReply(String(chip.value || ""));
            }
          });
          strip.appendChild(btn);
        }
        row.appendChild(strip);
      }
    }

    chat.appendChild(row);
    scrollToBottom();
  };
</script>
</body>
</html>
"""


class ChatBridge(QObject):
    """QWebChannel bridge receiving quick-reply clicks from the HTML view."""

    quickReplyClicked = pyqtSignal(str)

    @pyqtSlot(str)
    def submitQuickReply(self, value: str) -> None:
        self.quickReplyClicked.emit(value)


class ResponseWorker(QThread):
    """Run potentially slow predictor/LLM/RAG calls off the Qt main thread."""

    finishedReply = pyqtSignal(object)

    def __init__(self, predictor: Any, user_input: str, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._predictor = predictor
        self._user_input = user_input

    def run(self) -> None:
        try:
            reply = self._predictor.respond(self._user_input)
        except Exception as exc:
            reply = PredictorReply(
                text=f"**Unexpected error**\n\n{exc}",
                is_error=True,
            )
        self.finishedReply.emit(reply)


APP_STYLESHEET = """
QMainWindow {
  background-color: #F7F9FA;
}

#HeaderBar {
  background-color: #FFFFFF;
  border-bottom: 1px solid #E2E9EE;
}

#BrandMark {
  background-color: #0E6BA8;
  color: #FFFFFF;
  border-radius: 8px;
  font-size: 16px;
  font-weight: 700;
}

#BrandTitle {
  color: #13222B;
  font-size: 16px;
  font-weight: 700;
}

#StatusPill {
  background-color: #E6F4F1;
  color: #1B7A68;
  border-radius: 12px;
  padding: 2px 10px;
  font-size: 11.5px;
  font-weight: 600;
}

#StatusPill[mode="api"] {
  background-color: #E6F2FA;
  color: #0E6BA8;
}

#ModeSegment {
  background-color: #EEF3F5;
  border-radius: 10px;
}

QPushButton[segment="true"] {
  background-color: transparent;
  color: #546A76;
  border: none;
  border-radius: 7px;
  padding: 0 14px;
  font-size: 13px;
  font-weight: 600;
}

QPushButton[segment="true"]:checked {
  background-color: #FFFFFF;
  color: #13222B;
}

#RagToggle {
  background-color: #EEF3F5;
  color: #546A76;
  border: 1px solid transparent;
  border-radius: 9px;
  padding: 0 12px;
  font-size: 12.5px;
  font-weight: 600;
}

#RagToggle:checked {
  background-color: #E6F4F1;
  color: #1B7A68;
  border: 1px solid #B7E1D6;
}

#RagToggle:disabled {
  color: #9EB0BA;
  background-color: #F2F5F7;
}

#ResetButton, #SettingsButton {
  background-color: #FFFFFF;
  color: #546A76;
  border: 1px solid #D5E0E6;
  border-radius: 9px;
  padding: 0 13px;
  font-size: 12.5px;
  font-weight: 600;
}

#ResetButton:hover, #SettingsButton:hover {
  background-color: #F2F6F8;
  color: #13222B;
  border-color: #B7C8D2;
}

QDialog#SettingsDialog {
  background-color: #FFFFFF;
}

QDialog#SettingsDialog QLabel {
  color: #13222B;
  font-size: 13px;
  font-weight: 500;
}

QDialog#SettingsDialog QLineEdit, QDialog#SettingsDialog QComboBox {
  background-color: #F7F9FA;
  color: #13222B;
  border: 1.5px solid #DCE5EA;
  border-radius: 8px;
  padding: 7px 10px;
  font-size: 13.5px;
}

QDialog#SettingsDialog QLineEdit:focus, QDialog#SettingsDialog QComboBox:focus {
  background-color: #FFFFFF;
  border-color: #0E6BA8;
}

#DisclaimerBar {
  background-color: #FDF8EC;
  border-bottom: 1px solid #F0E3C0;
}

#DisclaimerLabel {
  color: #7A540E;
  font-size: 12px;
  font-weight: 500;
}

#ComposerBar {
  background-color: #FFFFFF;
  border-top: 1px solid #E2E9EE;
}

#ComposerInput {
  background-color: #F7F9FA;
  color: #13222B;
  border: 1.5px solid #DCE5EA;
  border-radius: 12px;
  padding: 10px 14px;
  font-size: 14.5px;
}

#ComposerInput:focus {
  background-color: #FFFFFF;
  border-color: #0E6BA8;
}

#SendButton {
  background-color: #0E6BA8;
  color: #FFFFFF;
  border: none;
  border-radius: 12px;
  padding: 10px 22px;
  font-size: 14px;
  font-weight: 600;
}

#SendButton:hover {
  background-color: #0B568A;
}

#SendButton:disabled {
  background-color: #B7D3E6;
}
"""


class ProviderSettingsDialog(QDialog):
    """Modal dialog for configuring DeepSeek, OpenAI, or custom compatible APIs."""

    def __init__(self, llm_client: LLMClient, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._llm = llm_client
        self.setObjectName("SettingsDialog")
        self.setWindowTitle("AI Provider Settings")
        self.setMinimumWidth(460)
        self.setStyleSheet(APP_STYLESHEET)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(14)

        heading = QLabel("Configure AI Consult Provider", self)
        heading.setStyleSheet("font-size: 16px; font-weight: 700; color: #13222B;")
        subtitle = QLabel(
            "Keys are saved only to your local .env file (git-ignored) and applied immediately.",
            self,
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("font-size: 12.5px; color: #546A76;")
        layout.addWidget(heading)
        layout.addWidget(subtitle)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self.provider_combo = QComboBox(self)
        for pid, preset in PROVIDER_PRESETS.items():
            self.provider_combo.addItem(preset.label, pid)
        current_idx = self.provider_combo.findData(self._llm.provider_id)
        if current_idx >= 0:
            self.provider_combo.setCurrentIndex(current_idx)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)

        self.model_combo = QComboBox(self)
        self.model_combo.setEditable(True)

        self.base_url_input = QLineEdit(self)
        self.base_url_input.setPlaceholderText("Leave blank for SDK default")

        key_row = QWidget(self)
        key_layout = QHBoxLayout(key_row)
        key_layout.setContentsMargins(0, 0, 0, 0)
        key_layout.setSpacing(6)
        self.api_key_input = QLineEdit(key_row)
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.api_key_input.setPlaceholderText("sk-...")
        self.toggle_key_btn = QPushButton("Show", key_row)
        self.toggle_key_btn.setObjectName("ResetButton")
        self.toggle_key_btn.setFixedHeight(34)
        self.toggle_key_btn.setCheckable(True)
        self.toggle_key_btn.toggled.connect(self._on_toggle_key)
        key_layout.addWidget(self.api_key_input, 1)
        key_layout.addWidget(self.toggle_key_btn)

        form.addRow("Provider", self.provider_combo)
        form.addRow("Model", self.model_combo)
        form.addRow("Base URL", self.base_url_input)
        form.addRow("API Key", key_row)
        layout.addLayout(form)

        # Populate initial fields from active client
        self._populate_models(self._llm.provider_id, selected=self._llm.model)
        self.base_url_input.setText(self._llm.base_url)
        self.api_key_input.setText(self._llm.api_key)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.setObjectName("ResetButton")
        cancel_btn.setFixedHeight(36)
        cancel_btn.clicked.connect(self.reject)

        save_btn = QPushButton("Save & Apply", self)
        save_btn.setObjectName("SendButton")
        save_btn.setFixedHeight(36)
        save_btn.clicked.connect(self._save_and_accept)

        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

    def _populate_models(self, provider_id: str, selected: str = "") -> None:
        preset = PROVIDER_PRESETS[provider_id]
        self.model_combo.clear()
        for model_name in preset.suggested_models:
            self.model_combo.addItem(model_name)
        target = selected or preset.default_model
        idx = self.model_combo.findText(target)
        if idx >= 0:
            self.model_combo.setCurrentIndex(idx)
        else:
            self.model_combo.setEditText(target)

    def _on_provider_changed(self, _index: int) -> None:
        provider_id = str(self.provider_combo.currentData())
        preset = PROVIDER_PRESETS[provider_id]
        self._populate_models(provider_id)
        self.base_url_input.setText(preset.default_base_url)

    def _on_toggle_key(self, checked: bool) -> None:
        self.api_key_input.setEchoMode(QLineEdit.Normal if checked else QLineEdit.Password)
        self.toggle_key_btn.setText("Hide" if checked else "Show")

    def _save_and_accept(self) -> None:
        provider_id = str(self.provider_combo.currentData())
        preset = PROVIDER_PRESETS[provider_id]
        model = self.model_combo.currentText().strip() or preset.default_model
        base_url = self.base_url_input.text().strip()
        api_key = self.api_key_input.text().strip()

        self._llm.configure(
            provider=provider_id,
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        updates = {
            "LLM_PROVIDER": provider_id,
            preset.model_env: model,
            preset.base_url_env: base_url,
        }
        if api_key:
            updates[preset.key_env] = api_key
        save_env_settings(updates)
        self.accept()


class ChatWindow(QMainWindow):
    """Main desktop window hosting Local Check and AI Consult (+ RAG) modes."""

    def __init__(
        self,
        tree_predictor: TreePredictor | None = None,
        api_predictor: APIPredictor | None = None,
        retriever: LocalKnowledgeRetriever | None = None,
    ) -> None:
        super().__init__()
        self._retriever = retriever or LocalKnowledgeRetriever()
        self._tree_predictor = tree_predictor or TreePredictor(
            disease_engine=DiseaseEngine(),
            medicine_store=MedicineStore(),
        )
        self._api_predictor = api_predictor or APIPredictor(
            llm_client=LLMClient(),
            retriever=self._retriever,
            rag_enabled=self._retriever.has_corpus(),
        )
        self.mode = "tree"  # "tree" | "api"
        self._busy = False
        self._page_ready = False
        self._pending_js: list[str] = []
        self._worker: ResponseWorker | None = None

        self.setWindowTitle("ChatDoctor — Health Information Assistant")
        self.resize(960, 720)
        self.setMinimumSize(760, 560)
        self.setStyleSheet(APP_STYLESHEET)

        self._build_layout()
        self._setup_web_view()
        self._sync_header_state()

    @property
    def active_predictor(self) -> TreePredictor | APIPredictor:
        """Return the predictor matching the currently selected mode."""
        return self._tree_predictor if self.mode == "tree" else self._api_predictor

    def _build_layout(self) -> None:
        root = QWidget(self)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # --- Header bar ---
        header = QFrame(root)
        header.setObjectName("HeaderBar")
        header.setFixedHeight(62)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 0, 20, 0)
        header_layout.setSpacing(12)

        brand_mark = QLabel("+", header)
        brand_mark.setObjectName("BrandMark")
        brand_mark.setFixedSize(30, 30)
        brand_mark.setAlignment(Qt.AlignCenter)

        brand_title = QLabel("ChatDoctor", header)
        brand_title.setObjectName("BrandTitle")

        self.status_pill = QLabel("Offline ML", header)
        self.status_pill.setObjectName("StatusPill")
        self.status_pill.setFixedHeight(24)
        self.status_pill.setAlignment(Qt.AlignCenter)

        header_layout.addWidget(brand_mark, 0, Qt.AlignVCenter)
        header_layout.addWidget(brand_title, 0, Qt.AlignVCenter)
        header_layout.addWidget(self.status_pill, 0, Qt.AlignVCenter)
        header_layout.addStretch(1)

        # Segmented mode switcher
        segment = QFrame(header)
        segment.setObjectName("ModeSegment")
        segment.setFixedHeight(36)
        seg_layout = QHBoxLayout(segment)
        seg_layout.setContentsMargins(3, 3, 3, 3)
        seg_layout.setSpacing(2)

        self.tree_mode_btn = QPushButton("Local Check", segment)
        self.tree_mode_btn.setProperty("segment", True)
        self.tree_mode_btn.setFixedHeight(30)
        self.tree_mode_btn.setCheckable(True)
        self.tree_mode_btn.setChecked(True)
        self.tree_mode_btn.setCursor(Qt.PointingHandCursor)
        self.tree_mode_btn.clicked.connect(lambda: self.switch_mode("tree"))

        self.api_mode_btn = QPushButton("AI Consult", segment)
        self.api_mode_btn.setProperty("segment", True)
        self.api_mode_btn.setFixedHeight(30)
        self.api_mode_btn.setCheckable(True)
        self.api_mode_btn.setCursor(Qt.PointingHandCursor)
        self.api_mode_btn.clicked.connect(lambda: self.switch_mode("api"))

        seg_layout.addWidget(self.tree_mode_btn)
        seg_layout.addWidget(self.api_mode_btn)
        header_layout.addWidget(segment, 0, Qt.AlignVCenter)

        # RAG toggle
        self.rag_toggle = QPushButton("RAG", header)
        self.rag_toggle.setObjectName("RagToggle")
        self.rag_toggle.setFixedHeight(34)
        self.rag_toggle.setCheckable(True)
        self.rag_toggle.setChecked(self._api_predictor.rag_enabled)
        self.rag_toggle.setCursor(Qt.PointingHandCursor)
        self.rag_toggle.toggled.connect(self._on_rag_toggled)
        header_layout.addWidget(self.rag_toggle, 0, Qt.AlignVCenter)

        header_layout.addStretch(1)

        # Settings & New session buttons
        self.settings_button = QPushButton("Settings", header)
        self.settings_button.setObjectName("SettingsButton")
        self.settings_button.setFixedHeight(34)
        self.settings_button.setCursor(Qt.PointingHandCursor)
        self.settings_button.setToolTip("Configure DeepSeek, OpenAI, or custom API provider")
        self.settings_button.clicked.connect(self.open_settings)
        header_layout.addWidget(self.settings_button, 0, Qt.AlignVCenter)

        self.reset_button = QPushButton("New session", header)
        self.reset_button.setObjectName("ResetButton")
        self.reset_button.setFixedHeight(34)
        self.reset_button.setCursor(Qt.PointingHandCursor)
        self.reset_button.clicked.connect(self.reset_chat)
        header_layout.addWidget(self.reset_button, 0, Qt.AlignVCenter)

        root_layout.addWidget(header)

        # --- Clinical disclaimer banner ---
        disclaimer = QFrame(root)
        disclaimer.setObjectName("DisclaimerBar")
        disclaimer.setFixedHeight(32)
        disc_layout = QHBoxLayout(disclaimer)
        disc_layout.setContentsMargins(20, 0, 20, 0)
        disc_label = QLabel(
            "Informational reference only — not a substitute for professional medical diagnosis or treatment.",
            disclaimer,
        )
        disc_label.setObjectName("DisclaimerLabel")
        disc_label.setAlignment(Qt.AlignCenter)
        disc_layout.addWidget(disc_label)
        root_layout.addWidget(disclaimer)

        # --- Chat viewport ---
        self.view = QWebEngineView(root)
        self.view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root_layout.addWidget(self.view, 1)

        # --- Bottom composer bar ---
        composer = QFrame(root)
        composer.setObjectName("ComposerBar")
        composer_outer = QHBoxLayout(composer)
        composer_outer.setContentsMargins(20, 14, 20, 16)
        composer_outer.addStretch(1)

        composer_inner = QWidget(composer)
        composer_inner.setMaximumWidth(780)
        composer_inner.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        inner_layout = QHBoxLayout(composer_inner)
        inner_layout.setContentsMargins(0, 0, 0, 0)
        inner_layout.setSpacing(10)

        self.input = QLineEdit(composer_inner)
        self.input.setObjectName("ComposerInput")
        self.input.setMinimumHeight(44)
        self.input.returnPressed.connect(self.send_current_input)

        self.send_button = QPushButton("Send", composer_inner)
        self.send_button.setObjectName("SendButton")
        self.send_button.setMinimumHeight(44)
        self.send_button.setCursor(Qt.PointingHandCursor)
        self.send_button.clicked.connect(self.send_current_input)

        inner_layout.addWidget(self.input, 1)
        inner_layout.addWidget(self.send_button)

        composer_outer.addWidget(composer_inner, 8)
        composer_outer.addStretch(1)
        root_layout.addWidget(composer)

        self.setCentralWidget(root)

    def _setup_web_view(self) -> None:
        self._bridge = ChatBridge(self)
        self._bridge.quickReplyClicked.connect(self.submit_message)

        self._channel = QWebChannel(self.view.page())
        self._channel.registerObject("chatBridge", self._bridge)
        self.view.page().setWebChannel(self._channel)

        self.view.loadFinished.connect(self._on_page_loaded)
        self.view.setHtml(CHAT_HTML)

    def _on_page_loaded(self, ok: bool) -> None:
        if not ok:
            return
        self._page_ready = True
        for js in self._pending_js:
            self.view.page().runJavaScript(js)
        self._pending_js.clear()
        self._render_welcome()

    def _run_js(self, script: str) -> None:
        if self._page_ready:
            self.view.page().runJavaScript(script)
        else:
            self._pending_js.append(script)

    def _sync_header_state(self) -> None:
        is_api = self.mode == "api"
        self.tree_mode_btn.setChecked(not is_api)
        self.api_mode_btn.setChecked(is_api)

        has_corpus = self._retriever.has_corpus()
        self.rag_toggle.setEnabled(is_api and has_corpus)
        if not has_corpus:
            self.rag_toggle.setText("RAG: No corpus")
            self.rag_toggle.setToolTip(
                "Add .txt/.md files to data/rag_data or set RAG_CORPUS_DIR to enable RAG."
            )
        elif not is_api:
            self.rag_toggle.setText("RAG")
            self.rag_toggle.setToolTip("Switch to AI Consult to enable local RAG retrieval.")
        else:
            state_txt = "On" if self._api_predictor.rag_enabled else "Off"
            self.rag_toggle.setText(f"RAG: {state_txt}")
            self.rag_toggle.setToolTip(
                "Retrieve relevant notes from built-in knowledge triples and RAG_CORPUS_DIR."
            )

        if is_api:
            provider = getattr(self._api_predictor.llm_client, "provider_label", "LLM")
            pill_text = f"{provider} + RAG" if (self._api_predictor.rag_enabled and has_corpus) else provider
            self.status_pill.setText(pill_text)
            self.status_pill.setProperty("mode", "api")
        else:
            self.status_pill.setText("Offline ML")
            self.status_pill.setProperty("mode", "tree")

        # Refresh dynamic property styling on QLabel.
        self.status_pill.style().unpolish(self.status_pill)
        self.status_pill.style().polish(self.status_pill)
        self.input.setPlaceholderText(self.active_predictor.placeholder())

    def _on_rag_toggled(self, checked: bool) -> None:
        self._api_predictor.rag_enabled = checked
        self._sync_header_state()

    def switch_mode(self, mode: str) -> None:
        """Switch between ``tree`` (Offline ML) and ``api`` (LLM + RAG)."""
        if mode not in {"tree", "api"} or self._busy:
            self._sync_header_state()
            return
        if mode == self.mode:
            self._sync_header_state()
            return
        self.mode = mode
        self._sync_header_state()
        self.reset_chat()

    def _set_busy(self, busy: bool, label: str = "") -> None:
        self._busy = busy
        self.input.setDisabled(busy)
        self.send_button.setDisabled(busy)
        self.tree_mode_btn.setDisabled(busy)
        self.api_mode_btn.setDisabled(busy)
        self.reset_button.setDisabled(busy)
        self._run_js(build_js_call("setTyping", {"active": busy, "label": label}))

    def _render_welcome(self) -> None:
        self._run_js(build_js_call("clearChat", None))
        welcome = self.active_predictor.welcome_reply()
        self._run_js(build_js_call("appendMessage", serialize_reply(welcome)))
        self.input.setPlaceholderText(self.active_predictor.placeholder())

    def send_current_input(self) -> None:
        """Submit the text currently typed in the composer box."""
        text = self.input.text().strip()
        if not text:
            return
        self.input.clear()
        self.submit_message(text)

    def submit_message(self, user_message: str) -> None:
        """Render ``user_message`` and dispatch it to the active predictor."""
        cleaned = user_message.strip()
        if not cleaned or self._busy:
            return

        self._run_js(
            build_js_call(
                "appendMessage",
                {
                    "sender": "user",
                    "text": cleaned,
                    "timestamp": datetime.now().strftime("%H:%M"),
                },
            )
        )

        if self.mode == "api":
            label = (
                "Searching local knowledge & consulting model…"
                if self._api_predictor.rag_enabled and self._retriever.has_corpus()
                else "Consulting model…"
            )
        else:
            label = "Analyzing…"

        self._set_busy(True, label=label)
        worker = ResponseWorker(self.active_predictor, cleaned, parent=self)
        worker.finishedReply.connect(self._on_reply_ready)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def _on_reply_ready(self, reply: PredictorReply) -> None:
        self._worker = None
        self._set_busy(False)
        self._run_js(build_js_call("appendMessage", serialize_reply(reply)))
        self.input.setPlaceholderText(self.active_predictor.placeholder())
        self.input.setFocus()

        if reply.should_reset:
            QTimer.singleShot(800, self.reset_chat)

    def open_settings(self) -> None:
        """Open the AI provider configuration dialog and refresh state if updated."""
        if self._busy:
            return
        dialog = ProviderSettingsDialog(self._api_predictor.llm_client, parent=self)
        if dialog.exec_() == QDialog.Accepted:
            self._sync_header_state()
            if self.mode == "api" and not self._api_predictor.history:
                self._render_welcome()

    def reset_chat(self) -> None:
        """Reset predictor state and clear the chat view."""
        if self._busy:
            return
        self._tree_predictor.reset()
        self._api_predictor.reset()
        self._render_welcome()
        self.input.setFocus()


def launch_app() -> int:
    """Create and run the PyQt5 application."""
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication([])
    app.setStyle("Fusion")
    window = ChatWindow()
    window.show()
    return app.exec_()
