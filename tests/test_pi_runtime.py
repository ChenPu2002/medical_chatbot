"""Unit and protocol tests for ``chatdoctor.pi_runtime`` and ``chatdoctor.pi_sessions``."""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from chatdoctor.pi_runtime import (
    PiRpcClient,
    PiRpcEvent,
    PiRuntimeConfig,
    PiRuntimeError,
    build_pi_command,
    build_pi_env,
)
from chatdoctor.pi_sessions import (
    derive_session_title,
    extract_transcript,
    list_sessions,
    normalize_skill_prompt,
)


def _create_fake_pi_executable(tmp_path: Path) -> Path:
    """Create a tiny Python-backed fake ``pi`` executable speaking strict JSONL RPC."""
    script = tmp_path / "fake_pi"
    script.write_text(
        f"""#!{sys.executable}
import json
import sys

if "--version" in sys.argv:
    print("1.4.0-test")
    sys.exit(0)

while raw := sys.stdin.buffer.readline():
    line = raw.rstrip(b"\\r\\n")
    if not line:
        continue
    cmd = json.loads(line.decode("utf-8"))
    req_id = cmd.get("id")
    ctype = cmd.get("type")

    def emit(obj):
        sys.stdout.buffer.write(json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\\n")
        sys.stdout.buffer.flush()

    if ctype == "get_state":
        emit({{
            "id": req_id,
            "type": "response",
            "command": "get_state",
            "success": True,
            "data": {{
                "sessionId": "sess-001",
                "sessionName": "Fever triage",
                "isStreaming": False,
                "messageCount": 2,
            }},
        }})
    elif ctype == "prompt":
        msg = cmd.get("message", "")
        emit({{
            "id": req_id,
            "type": "response",
            "command": "prompt",
            "success": True,
            "data": {{"disposition": "started"}},
        }})
        emit({{"type": "agent_start"}})
        emit({{
            "type": "tool_execution_start",
            "toolCallId": "tc-1",
            "toolName": "predict_disease",
            "args": {{"symptoms": ["high fever", "headache"]}},
        }})
        emit({{
            "type": "tool_execution_end",
            "toolCallId": "tc-1",
            "toolName": "predict_disease",
            "durationMs": 42,
            "isError": False,
            "result": {{
                "content": [{{"type": "text", "text": "ok"}}],
                "details": {{"tool": "predict_disease", "summary": "Top match: Malaria (21%)"}},
            }},
        }})
        # Include Unicode line separator U+2028 inside JSON string to verify strict LF framing.
        emit({{
            "type": "message_update",
            "assistantMessageEvent": {{
                "type": "text_delta",
                "contentIndex": 0,
                "delta": "Echo:\\u2028" + msg,
            }},
        }})
        emit({{"type": "agent_settled", "aborted": False}})
    elif ctype == "export_html":
        out = cmd.get("outputPath") or "/tmp/out.html"
        emit({{
            "id": req_id,
            "type": "response",
            "command": "export_html",
            "success": True,
            "data": {{"path": out}},
        }})
    elif ctype == "fail_me":
        emit({{
            "id": req_id,
            "type": "response",
            "command": "fail_me",
            "success": False,
            "error": "Simulated RPC failure",
        }})
    else:
        emit({{
            "id": req_id,
            "type": "response",
            "command": ctype,
            "success": True,
            "data": {{}},
        }})
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_normalize_skill_prompt_and_title():
    assert normalize_skill_prompt("/triage high fever") == "/skill:triage high fever"
    assert normalize_skill_prompt("/MEDS paracetamol") == "/skill:meds paracetamol"
    assert normalize_skill_prompt("/brief") == "/skill:brief"
    assert normalize_skill_prompt("/skill:triage chills") == "/skill:triage chills"
    assert normalize_skill_prompt("hello doctor") == "hello doctor"

    assert derive_session_title("/triage   Fever & headache for 3 days") == "Fever & headache for 3 days"
    assert derive_session_title("   ") == "New consultation"
    assert derive_session_title("a" * 60, max_len=20).endswith("…")


def test_build_pi_command_is_sandboxed(tmp_path):
    cfg = PiRuntimeConfig(
        provider="deepseek",
        model="deepseek-chat",
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        session_dir=tmp_path / "sessions",
    )
    cmd = build_pi_command(cfg, "/usr/local/bin/pi")
    assert cmd[:4] == ["/usr/local/bin/pi", "--mode", "rpc", "--no-builtin-tools"]
    assert "--no-extensions" in cmd
    assert "--no-skills" in cmd
    assert "--no-context-files" in cmd
    assert "--no-mcp" in cmd
    assert "--provider" in cmd and "deepseek" in cmd
    assert "--model" in cmd and "deepseek-chat" in cmd
    # API key must NEVER appear in argv.
    assert "sk-test" not in " ".join(cmd)

    env = build_pi_env(cfg, base_env={})
    assert env["DEEPSEEK_API_KEY"] == "sk-test"
    assert env["DEEPSEEK_BASE_URL"] == "https://api.deepseek.com"
    assert env["CHATDOCTOR_PYTHON"] == sys.executable


def test_build_pi_env_for_custom_provider(tmp_path):
    cfg = PiRuntimeConfig(
        provider="custom",
        model="my-med-model",
        api_key="custom-key",
        base_url="https://llm.example.com/v1",
        session_dir=tmp_path / "sessions",
    )
    assert cfg.pi_provider_id == "chatdoctor-custom"
    env = build_pi_env(cfg, base_env={})
    assert env["CHATDOCTOR_CUSTOM_BASE_URL"] == "https://llm.example.com/v1"
    assert env["CHATDOCTOR_CUSTOM_MODEL"] == "my-med-model"
    assert env["OPENAI_API_KEY"] == "custom-key"


def test_list_sessions_parses_jsonl_and_sorts_newest_first(tmp_path):
    older = tmp_path / "older.jsonl"
    older.write_text(
        "\n".join(
            [
                json.dumps({"type": "session", "id": "id-old"}),
                json.dumps(
                    {
                        "type": "message",
                        "message": {"role": "user", "content": "What is paracetamol used for?"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    os.utime(older, (time.time() - 86400 * 3, time.time() - 86400 * 3))

    newer = tmp_path / "newer.jsonl"
    newer.write_text(
        "\n".join(
            [
                json.dumps({"type": "session", "id": "id-new"}),
                json.dumps({"type": "session_info", "name": "3-Day Fever & Migraine"}),
                json.dumps(
                    {
                        "type": "message",
                        "message": {"role": "user", "content": "Fever and headache"},
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "message": {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sessions = list_sessions(tmp_path)
    assert len(sessions) == 2
    assert sessions[0].session_id == "id-new"
    assert sessions[0].title == "3-Day Fever & Migraine"
    assert sessions[0].bucket == "Today"
    assert sessions[0].message_count == 2
    assert sessions[1].session_id == "id-old"
    assert sessions[1].bucket == "Earlier"


def test_extract_transcript_merges_tool_loop_turns():
    raw_messages = [
        {"role": "user", "content": "I have fever and chills"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Run predict_disease first"},
                {
                    "type": "toolCall",
                    "id": "call-1",
                    "name": "predict_disease",
                    "arguments": {"symptoms": ["high fever", "chills"]},
                },
            ],
        },
        {
            "role": "toolResult",
            "toolCallId": "call-1",
            "content": [{"type": "text", "text": "{}"}],
            "details": {"summary": "Top match: Malaria"},
            "isError": False,
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Here are the possibilities."}],
        },
    ]

    transcript = extract_transcript(raw_messages)
    assert len(transcript) == 2
    assert transcript[0].role == "user"
    assert transcript[1].role == "assistant"
    assert transcript[1].text == "Here are the possibilities."
    assert len(transcript[1].tool_calls) == 1
    assert transcript[1].tool_calls[0].tool_name == "predict_disease"
    assert transcript[1].tool_calls[0].details["summary"] == "Top match: Malaria"


def test_pi_rpc_client_roundtrip_streaming_and_lf_framing(tmp_path):
    fake_pi = _create_fake_pi_executable(tmp_path)
    cfg = PiRuntimeConfig(
        pi_binary=str(fake_pi),
        session_dir=tmp_path / "sessions",
    )

    received: list[PiRpcEvent] = []
    settled = threading.Event()

    def on_event(ev: PiRpcEvent) -> None:
        received.append(ev)
        if ev.kind == "agent_settled":
            settled.set()

    with PiRpcClient(cfg) as client:
        client.add_listener(on_event)
        assert client.is_running
        assert client.version == "1.4.0-test"

        state = client.get_state()
        assert state["sessionId"] == "sess-001"

        res = client.prompt("/triage fever")
        assert res["disposition"] == "started"
        assert settled.wait(timeout=5.0)

        exported = client.export_html(str(tmp_path / "brief.html"))
        assert exported == str(tmp_path / "brief.html")

        with pytest.raises(PiRuntimeError, match="Simulated RPC failure"):
            client.send_command({"type": "fail_me"})

    kinds = [ev.kind for ev in received]
    assert "agent_start" in kinds
    assert "tool_start" in kinds
    assert "tool_end" in kinds
    assert "text_delta" in kinds
    assert "agent_settled" in kinds

    delta_ev = next(ev for ev in received if ev.kind == "text_delta")
    assert "\u2028" in delta_ev.data["delta"]
    assert "/skill:triage fever" in delta_ev.data["delta"]

    tool_end_ev = next(ev for ev in received if ev.kind == "tool_end")
    assert tool_end_ev.data["duration_ms"] == 42
    assert tool_end_ev.data["details"]["tool"] == "predict_disease"
