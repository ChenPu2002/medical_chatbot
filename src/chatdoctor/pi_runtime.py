"""Native Python subprocess controller for ``pi --mode rpc``.

Implements the strict binary LF-framed JSONL RPC protocol documented by
``@earendil-works/pi-coding-agent`` with continuous background stdout/stderr
consumption, request-ID correlation, typed streaming event dispatch, and
sandboxed medical extension/skill wiring.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chatdoctor.llm import LLMClient
from chatdoctor.paths import (
    pi_extension_path,
    pi_system_prompt_path,
    project_root,
    sessions_dir,
    skills_dir,
)
from chatdoctor.pi_sessions import normalize_skill_prompt


class PiRuntimeError(RuntimeError):
    """Raised when the ``pi`` RPC runtime cannot start or rejects a command."""


@dataclass(frozen=True)
class PiRuntimeConfig:
    """Launch configuration for a sandboxed ChatDoctor ``pi`` RPC process."""

    provider: str = "deepseek"
    model: str = "deepseek-chat"
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    pi_binary: str = ""
    session_dir: Path = field(default_factory=sessions_dir)
    extension_path: Path = field(default_factory=pi_extension_path)
    skills_path: Path = field(default_factory=skills_dir)
    system_prompt_path: Path = field(default_factory=pi_system_prompt_path)
    python_executable: str = field(default_factory=lambda: sys.executable)
    no_session: bool = False

    @classmethod
    def from_llm_client(
        cls,
        client: LLMClient | None = None,
        *,
        pi_binary: str = "",
        session_dir: Path | None = None,
        no_session: bool = False,
    ) -> PiRuntimeConfig:
        """Build a runtime config from an existing ``LLMClient`` or environment."""
        llm = client or LLMClient()
        return cls(
            provider=llm.provider_id,
            model=llm.model,
            api_key=llm.api_key,
            base_url=llm.base_url,
            pi_binary=pi_binary.strip() or os.getenv("PI_BIN", "").strip(),
            session_dir=session_dir or sessions_dir(),
            no_session=no_session,
        )

    @property
    def pi_provider_id(self) -> str:
        """Map ChatDoctor provider preset ID to the ``pi`` provider name."""
        if self.provider == "custom" and self.base_url:
            return "chatdoctor-custom"
        return self.provider


@dataclass(frozen=True)
class PiRpcEvent:
    """Normalized streaming event emitted by ``PiRpcClient``."""

    kind: str
    data: dict[str, Any] = field(default_factory=dict)


EventListener = Callable[[PiRpcEvent], None]


def find_pi_binary(explicit: str = "") -> str | None:
    """Locate the ``pi`` CLI executable from override, ``PATH``, or user installs."""
    candidates: list[str] = []
    if explicit.strip():
        candidates.append(explicit.strip())
    env_bin = os.getenv("PI_BIN", "").strip()
    if env_bin:
        candidates.append(env_bin)

    which_bin = shutil.which("pi")
    if which_bin:
        candidates.append(which_bin)

    home = Path.home()
    candidates.extend(
        [
            str(home / ".local" / "bin" / "pi"),
            str(home / ".pi" / "agent" / "bin" / "pi"),
        ]
    )

    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def get_pi_version(binary: str) -> str:
    """Return the version string reported by ``pi --version`` (or ``unknown``)."""
    try:
        proc = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        output = (proc.stdout or proc.stderr or "").strip()
        return output.splitlines()[0].strip() if output else "unknown"
    except Exception:
        return "unknown"


def build_pi_command(config: PiRuntimeConfig, binary: str) -> list[str]:
    """Assemble the sandboxed ``pi --mode rpc`` argv vector."""
    cmd = [
        binary,
        "--mode",
        "rpc",
        "--no-builtin-tools",
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--no-mcp",
        "--extension",
        str(config.extension_path),
        "--skill",
        str(config.skills_path),
    ]

    if config.system_prompt_path.is_file():
        cmd.extend(["--system-prompt", str(config.system_prompt_path)])

    if config.no_session:
        cmd.append("--no-session")
    else:
        cmd.extend(["--session-dir", str(config.session_dir)])

    if config.pi_provider_id and config.model:
        cmd.extend(["--provider", config.pi_provider_id, "--model", config.model])

    return cmd


def build_pi_env(config: PiRuntimeConfig, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Construct child-process environment passing provider keys securely via env."""
    env = dict(os.environ if base_env is None else base_env)
    env["CHATDOCTOR_PYTHON"] = config.python_executable
    env["CHATDOCTOR_HOME"] = str(project_root())

    if config.provider == "deepseek":
        if config.api_key:
            env["DEEPSEEK_API_KEY"] = config.api_key
        if config.base_url:
            env["DEEPSEEK_BASE_URL"] = config.base_url
    elif config.provider == "custom":
        if config.api_key:
            env["OPENAI_API_KEY"] = config.api_key
        if config.base_url:
            env["CHATDOCTOR_CUSTOM_BASE_URL"] = config.base_url
            env["OPENAI_BASE_URL"] = config.base_url
        if config.model:
            env["CHATDOCTOR_CUSTOM_MODEL"] = config.model
    else:
        if config.api_key:
            env["OPENAI_API_KEY"] = config.api_key
        if config.base_url:
            env["OPENAI_BASE_URL"] = config.base_url

    return env


def _normalize_record_to_events(record: dict[str, Any]) -> list[PiRpcEvent]:
    """Translate one stdout ``pi`` JSONL event record into UI-friendly ``PiRpcEvent``s."""
    rec_type = str(record.get("type", ""))
    events: list[PiRpcEvent] = []

    if rec_type == "agent_start":
        events.append(PiRpcEvent("agent_start"))
    elif rec_type == "agent_settled":
        events.append(PiRpcEvent("agent_settled", {"aborted": bool(record.get("aborted", False))}))
    elif rec_type == "turn_start":
        events.append(PiRpcEvent("turn_start"))
    elif rec_type == "turn_end":
        events.append(PiRpcEvent("turn_end", {"tool_results": record.get("toolResults") or []}))
    elif rec_type == "message_update":
        ame = record.get("assistantMessageEvent")
        if isinstance(ame, dict):
            ame_type = str(ame.get("type", ""))
            idx = int(ame.get("contentIndex", 0))
            if ame_type == "text_delta":
                events.append(
                    PiRpcEvent(
                        "text_delta",
                        {"content_index": idx, "delta": str(ame.get("delta", ""))},
                    )
                )
            elif ame_type == "text_end":
                events.append(
                    PiRpcEvent(
                        "text_end",
                        {"content_index": idx, "content": str(ame.get("content", ""))},
                    )
                )
            elif ame_type == "thinking_delta":
                events.append(
                    PiRpcEvent(
                        "thinking_delta",
                        {"content_index": idx, "delta": str(ame.get("delta", ""))},
                    )
                )
            elif ame_type == "thinking_end":
                events.append(
                    PiRpcEvent(
                        "thinking_end",
                        {"content_index": idx, "content": str(ame.get("content", ""))},
                    )
                )
            elif ame_type == "error":
                err_obj = ame.get("error")
                err_msg = (
                    str(err_obj.get("errorMessage") or err_obj)
                    if isinstance(err_obj, dict)
                    else str(err_obj or "Provider stream error")
                )
                events.append(PiRpcEvent("error", {"message": err_msg}))
    elif rec_type == "message_end":
        msg = record.get("message")
        if isinstance(msg, dict):
            role = str(msg.get("role", ""))
            stop_reason = str(msg.get("stopReason", ""))
            error_message = str(msg.get("errorMessage", "") or "")
            events.append(
                PiRpcEvent(
                    "message_end",
                    {
                        "role": role,
                        "message": msg,
                        "stop_reason": stop_reason,
                        "error_message": error_message,
                    },
                )
            )
            if role == "assistant" and (stop_reason == "error" or error_message):
                events.append(
                    PiRpcEvent(
                        "error",
                        {"message": error_message or "Model request failed."},
                    )
                )
    elif rec_type == "tool_execution_start":
        events.append(
            PiRpcEvent(
                "tool_start",
                {
                    "tool_call_id": str(record.get("toolCallId", "")),
                    "tool_name": str(record.get("toolName", "")),
                    "args": dict(record.get("args") or {}),
                },
            )
        )
    elif rec_type == "tool_execution_update":
        events.append(
            PiRpcEvent(
                "tool_update",
                {
                    "tool_call_id": str(record.get("toolCallId", "")),
                    "tool_name": str(record.get("toolName", "")),
                    "partial_result": record.get("partialResult") or {},
                },
            )
        )
    elif rec_type == "tool_execution_end":
        result = record.get("result")
        details = result.get("details") if isinstance(result, dict) else {}
        events.append(
            PiRpcEvent(
                "tool_end",
                {
                    "tool_call_id": str(record.get("toolCallId", "")),
                    "tool_name": str(record.get("toolName", "")),
                    "result": result if isinstance(result, dict) else {},
                    "details": details if isinstance(details, dict) else {},
                    "is_error": bool(record.get("isError", False)),
                    "duration_ms": record.get("durationMs"),
                },
            )
        )
    elif rec_type == "session_info_changed":
        events.append(PiRpcEvent("session_info_changed", {"name": record.get("name") or ""}))
    elif rec_type == "auto_retry_start":
        events.append(
            PiRpcEvent(
                "retry",
                {
                    "attempt": record.get("attempt", 1),
                    "max_attempts": record.get("maxAttempts", 1),
                    "error": str(record.get("errorMessage", "")),
                },
            )
        )
    elif rec_type == "auto_retry_end" and not record.get("success", True):
        events.append(
            PiRpcEvent("error", {"message": str(record.get("finalError", "Retry failed"))})
        )

    return events


class PiRpcClient:
    """Long-lived JSONL RPC client managing one sandboxed ``pi`` subprocess."""

    def __init__(
        self,
        config: PiRuntimeConfig,
        *,
        popen_factory: Callable[..., Any] = subprocess.Popen,
    ) -> None:
        self.config = config
        self._popen_factory = popen_factory
        self._process: subprocess.Popen[bytes] | None = None
        self._binary: str = ""
        self._version: str = ""
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[str, Future[dict[str, Any]]] = {}
        self._listeners_lock = threading.Lock()
        self._listeners: list[EventListener] = []
        self._stderr_lines: deque[str] = deque(maxlen=40)
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stopping = False

    @property
    def is_running(self) -> bool:
        """Return True while the ``pi`` child process is alive."""
        return self._process is not None and self._process.poll() is None

    @property
    def binary_path(self) -> str:
        return self._binary

    @property
    def version(self) -> str:
        return self._version

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines)

    def add_listener(self, listener: EventListener) -> None:
        with self._listeners_lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: EventListener) -> None:
        with self._listeners_lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def start(self) -> None:
        """Spawn ``pi --mode rpc`` and start continuous stdout/stderr readers."""
        if self.is_running:
            return

        binary = find_pi_binary(self.config.pi_binary)
        if not binary:
            raise PiRuntimeError(
                "Could not locate the `pi` CLI executable. Install `@earendil-works/pi-coding-agent` "
                "(or set `PI_BIN` in Settings / .env) and restart ChatDoctor."
            )

        if not self.config.no_session:
            self.config.session_dir.mkdir(parents=True, exist_ok=True)

        self._binary = binary
        self._version = get_pi_version(binary)
        self._stopping = False
        self._stderr_lines.clear()

        cmd = build_pi_command(self.config, binary)
        env = build_pi_env(self.config)

        try:
            proc = self._popen_factory(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(project_root()),
                env=env,
            )
        except OSError as exc:
            raise PiRuntimeError(f"Failed to start `pi` runtime ({binary}): {exc}") from exc

        self._process = proc
        self._reader_thread = threading.Thread(
            target=self._reader_loop, args=(proc,), name="pi-rpc-stdout", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop, args=(proc,), name="pi-rpc-stderr", daemon=True
        )
        self._reader_thread.start()
        self._stderr_thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        """Gracefully close stdin and wait for the ``pi`` subprocess to exit."""
        self._stopping = True
        proc = self._process
        self._process = None
        if proc is None:
            return

        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass

        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)

        self._fail_pending(PiRuntimeError("`pi` runtime was stopped."))

    def restart(self, new_config: PiRuntimeConfig | None = None) -> None:
        """Stop the current subprocess, update config if given, and start fresh."""
        self.stop()
        if new_config is not None:
            self.config = new_config
        self.start()

    def __enter__(self) -> PiRpcClient:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _emit(self, event: PiRpcEvent) -> None:
        with self._listeners_lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                # Listener errors must never stall the stdout pump.
                pass

    def _fail_pending(self, exc: Exception) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for fut in pending:
            if not fut.done():
                fut.set_exception(exc)

    def _stderr_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            while raw := stream.readline():
                text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    self._stderr_lines.append(text)
        except OSError:
            pass

    def _reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            # Strict LF framing on raw bytes — never split on U+2028/U+2029.
            while raw := stream.readline():
                line = raw.rstrip(b"\r\n")
                if not line:
                    continue
                try:
                    record = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if not isinstance(record, dict):
                    continue

                if record.get("type") == "response":
                    req_id = record.get("id")
                    if isinstance(req_id, str):
                        with self._pending_lock:
                            fut = self._pending.pop(req_id, None)
                        if fut is not None and not fut.done():
                            fut.set_result(record)
                    elif not record.get("success", True):
                        self._emit(
                            PiRpcEvent(
                                "error",
                                {"message": str(record.get("error", "RPC protocol error"))},
                            )
                        )
                    continue

                for event in _normalize_record_to_events(record):
                    self._emit(event)
        except OSError:
            pass
        finally:
            rc = proc.wait()
            if not self._stopping:
                tail = self.stderr_tail
                err_msg = f"`pi` process exited unexpectedly (code {rc})."
                if tail:
                    err_msg = f"{err_msg}\n{tail}"
                self._fail_pending(PiRuntimeError(err_msg))
                self._emit(PiRpcEvent("process_exit", {"returncode": rc, "stderr": tail}))

    def send_command(
        self,
        command: dict[str, Any],
        *,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Send one JSONL RPC command and wait for its correlated response ``data``."""
        if not self.is_running:
            self.start()
        assert self._process is not None
        assert self._process.stdin is not None

        req_id = f"req-{uuid.uuid4().hex[:12]}"
        envelope = {"id": req_id, **command}
        payload = json.dumps(envelope, ensure_ascii=False).encode("utf-8") + b"\n"

        fut: Future[dict[str, Any]] = Future()
        with self._pending_lock:
            self._pending[req_id] = fut

        try:
            with self._write_lock:
                self._process.stdin.write(payload)
                self._process.stdin.flush()
        except OSError as exc:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise PiRuntimeError(f"Failed writing command to `pi` stdin: {exc}") from exc

        try:
            response = fut.result(timeout=timeout)
        except FutureTimeoutError as exc:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise PiRuntimeError(
                f"Timed out waiting for `pi` response to `{command.get('type')}`."
            ) from exc

        if not response.get("success", False):
            raise PiRuntimeError(
                str(response.get("error") or f"`pi` command `{command.get('type')}` failed.")
            )

        data = response.get("data")
        return data if isinstance(data, dict) else {}

    # --- High-level typed RPC commands ---

    def prompt(
        self,
        message: str,
        *,
        streaming_behavior: str | None = None,
    ) -> dict[str, Any]:
        """Submit a user prompt (expanding ``/triage``, ``/meds``, ``/brief``)."""
        expanded = normalize_skill_prompt(message)
        cmd: dict[str, Any] = {"type": "prompt", "message": expanded}
        if streaming_behavior:
            cmd["streamingBehavior"] = streaming_behavior
        return self.send_command(cmd)

    def abort(self) -> None:
        """Clear any queued prompts and abort the active run."""
        try:
            self.send_command({"type": "clear_queue"}, timeout=5.0)
        except PiRuntimeError:
            pass
        self.send_command({"type": "abort"}, timeout=15.0)

    def get_state(self) -> dict[str, Any]:
        return self.send_command({"type": "get_state"})

    def get_messages(self) -> list[dict[str, Any]]:
        data = self.send_command({"type": "get_messages"})
        msgs = data.get("messages")
        return list(msgs) if isinstance(msgs, list) else []

    def get_session_stats(self) -> dict[str, Any]:
        return self.send_command({"type": "get_session_stats"})

    def new_session(self) -> dict[str, Any]:
        return self.send_command({"type": "new_session"})

    def switch_session(self, session_path: str) -> dict[str, Any]:
        return self.send_command({"type": "switch_session", "sessionPath": session_path})

    def set_session_name(self, name: str) -> None:
        self.send_command({"type": "set_session_name", "name": name})

    def clone_session(self) -> dict[str, Any]:
        return self.send_command({"type": "clone"})

    def get_fork_messages(self) -> list[dict[str, str]]:
        data = self.send_command({"type": "get_fork_messages"})
        msgs = data.get("messages")
        return list(msgs) if isinstance(msgs, list) else []

    def fork_session(self, entry_id: str) -> dict[str, Any]:
        return self.send_command({"type": "fork", "entryId": entry_id})

    def export_html(self, output_path: str | None = None) -> str:
        cmd: dict[str, Any] = {"type": "export_html"}
        if output_path:
            cmd["outputPath"] = output_path
        data = self.send_command(cmd, timeout=30.0)
        return str(data.get("path", ""))

    def set_model(self, provider: str, model_id: str) -> dict[str, Any]:
        return self.send_command({"type": "set_model", "provider": provider, "modelId": model_id})

    def get_commands(self) -> list[dict[str, Any]]:
        data = self.send_command({"type": "get_commands"})
        cmds = data.get("commands")
        return list(cmds) if isinstance(cmds, list) else []
