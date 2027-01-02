"""Tests for GUI JS serialization safety, settings dialog, and headless ChatWindow."""

from __future__ import annotations

import json
import os

from chatdoctor.gui import build_js_call, serialize_reply
from chatdoctor.llm import LLMClient
from chatdoctor.predictors import PredictorReply, QuickReply, SourceCitation


def test_build_js_call_safely_escapes_backticks_and_script_tags():
    dangerous = "test `backtick` ${alert(1)} \\ </script> \u2028 line"
    js = build_js_call("appendMessage", {"sender": "bot", "text": dangerous})
    assert js.startswith("window.appendMessage && window.appendMessage(")
    assert "</script>" not in js
    assert "\u2028" not in js

    arg_str = js[len("window.appendMessage && window.appendMessage(") : -2]
    parsed = json.loads(arg_str)
    assert parsed["text"] == dangerous


def test_serialize_reply_preserves_chips_and_sources():
    reply = PredictorReply(
        text="### Summary\n**Hydrate well.**",
        quick_replies=[QuickReply("Yes", "yes", "primary")],
        sources=[SourceCitation("10.txt", "Cholera", "Oral rehydration...", 0.85)],
        is_error=False,
    )
    payload = serialize_reply(reply)
    assert payload["sender"] == "bot"
    assert payload["quickReplies"][0]["value"] == "yes"
    assert payload["sources"][0]["source"] == "10.txt"


def test_chat_window_mode_switch_deepseek_pill_and_settings_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from chatdoctor.gui import ChatWindow, ProviderSettingsDialog
    from chatdoctor.predictors import APIPredictor

    app = QApplication.instance() or QApplication([])
    ds_client = LLMClient(provider="deepseek", api_key="sk-placeholder", model="deepseek-chat")
    window = ChatWindow(api_predictor=APIPredictor(llm_client=ds_client, rag_enabled=False))

    assert window.mode == "tree"
    assert not window.rag_toggle.isEnabled()

    window.switch_mode("api")
    assert window.mode == "api"
    assert window.status_pill.text() == "DeepSeek"
    assert window.rag_toggle.isEnabled() is True

    # Settings dialog initializes with DeepSeek preset defaults.
    dialog = ProviderSettingsDialog(ds_client, parent=window)
    assert dialog.provider_combo.currentData() == "deepseek"
    assert dialog.base_url_input.text() == "https://api.deepseek.com"
    assert dialog.model_combo.currentText() == "deepseek-chat"
    dialog.close()

    window.reset_chat()
    assert window._api_predictor.history == []
    window.close()
    app.processEvents()
