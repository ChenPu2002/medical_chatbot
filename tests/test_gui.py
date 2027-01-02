"""Tests for the ChatDoctor × ``pi`` desktop GUI, JS serialization, and event handling."""

from __future__ import annotations

import json
import os
from pathlib import Path

from chatdoctor.gui_template import WORKSPACE_HTML, build_js_call
from chatdoctor.llm import LLMClient
from chatdoctor.pi_runtime import PiRpcClient, PiRpcEvent, PiRuntimeConfig


class _StubPiClient(PiRpcClient):
    """In-memory stub ``PiRpcClient`` for deterministic headless GUI testing."""

    def __init__(self, config: PiRuntimeConfig) -> None:
        super().__init__(config)
        self._running = True
        self._version = "1.4.0-stub"
        self.commands: list[tuple[str, dict]] = []

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True

    def stop(self, timeout: float = 3.0) -> None:
        self._running = False

    def get_state(self) -> dict:
        return {
            "sessionFile": str(self.config.session_dir / "sess-1.jsonl"),
            "sessionName": "Fever triage",
        }

    def prompt(self, message: str, *, streaming_behavior: str | None = None) -> dict:
        self.commands.append(("prompt", {"message": message}))
        return {"disposition": "started"}

    def set_session_name(self, name: str) -> None:
        self.commands.append(("set_session_name", {"name": name}))

    def new_session(self) -> dict:
        self.commands.append(("new_session", {}))
        return {"cancelled": False}

    def clone_session(self) -> dict:
        self.commands.append(("clone", {}))
        return {"cancelled": False}


def test_build_js_call_safely_escapes_script_tags_and_separators():
    dangerous = "test `backtick` ${alert(1)} \\ </script> \u2028 line"
    js = build_js_call("appendTextDelta", dangerous, True)
    assert js.startswith("window.chatApi && window.chatApi.appendTextDelta(")
    assert "</script>" not in js
    assert "\u2028" not in js

    inner = js[len("window.chatApi && window.chatApi.appendTextDelta(") : -2]
    parsed = json.loads(f"[{inner}]")
    assert parsed[0] == dangerous
    assert parsed[1] is True


def test_workspace_html_exposes_expected_chat_api():
    for fn in (
        "clearChat",
        "addUserMessage",
        "beginAssistantTurn",
        "appendTextDelta",
        "appendThinkingDelta",
        "upsertToolCall",
        "finishAssistantTurn",
        "addSystemNotice",
        "renderTranscript",
    ):
        assert fn in WORKSPACE_HTML


def test_chat_window_pi_workspace_events_and_settings_offscreen(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
    from PyQt5.QtWidgets import QApplication

    from chatdoctor.gui import ChatWindow, ProviderSettingsDialog

    app = QApplication.instance() or QApplication([])
    ds_client = LLMClient(provider="deepseek", api_key="sk-placeholder", model="deepseek-chat")
    cfg = PiRuntimeConfig.from_llm_client(ds_client, session_dir=tmp_path / "sessions")
    stub = _StubPiClient(cfg)

    window = ChatWindow(llm_client=ds_client, pi_client=stub, auto_start=False)
    assert "DeepSeek" in window.model_pill.text()
    assert "deepseek-chat" in window.model_pill.text()
    assert window.send_btn.text() == "Send"

    # Simulate streaming lifecycle events through the Qt slot.
    window._set_streaming(True)
    assert window.send_btn.text() == "Stop"

    window._handle_pi_event(
        PiRpcEvent(
            "tool_start",
            {"tool_call_id": "t1", "tool_name": "predict_disease", "args": {"symptoms": ["fever"]}},
        )
    )
    window._handle_pi_event(
        PiRpcEvent(
            "tool_end",
            {
                "tool_call_id": "t1",
                "tool_name": "predict_disease",
                "duration_ms": 38,
                "is_error": False,
                "details": {"summary": "Top match: Malaria (21%)"},
            },
        )
    )
    window._handle_pi_event(PiRpcEvent("text_delta", {"content_index": 0, "delta": "Hello"}))
    window._handle_pi_event(PiRpcEvent("agent_settled", {"aborted": False}))
    assert window.send_btn.text() == "Send"
    assert any("upsertToolCall" in s for s in window._pending_js)
    assert any("appendTextDelta" in s for s in window._pending_js)
    assert any("finishAssistantTurn" in s for s in window._pending_js)

    # Skill chip populates composer input.
    window._apply_skill_chip("/triage")
    assert window.prompt_input.toPlainText().startswith("/triage ")

    # Settings dialog initializes cleanly with DeepSeek preset.
    dlg = ProviderSettingsDialog(ds_client, pi_binary="/usr/local/bin/pi", parent=window)
    assert dlg.provider_combo.currentData() == "deepseek"
    assert dlg.base_url_edit.text() == "https://api.deepseek.com"
    assert dlg.model_combo.currentText() == "deepseek-chat"
    assert dlg.pi_bin_edit.text() == "/usr/local/bin/pi"
    dlg.close()

    window.close()
    app.processEvents()
