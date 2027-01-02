"""Session tree discovery, transcript normalization, and slash-skill expansion for ``pi``."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

BUNDLED_SKILLS = ("triage", "meds", "brief")
_SHORT_SKILL_RE = re.compile(r"^/(triage|meds|brief)(?=\s|$)(.*)$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class PiSessionSummary:
    """Metadata summary for a persisted ``pi`` consultation session file."""

    session_id: str
    path: str
    title: str
    updated_at: float
    updated_label: str
    bucket: str  # "Today" or "Earlier"
    message_count: int


@dataclass
class TranscriptToolCall:
    """Normalized representation of one tool call + result for UI rendering."""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    text_result: str = ""
    is_error: bool = False
    duration_ms: int | None = None
    status: str = "done"


@dataclass
class TranscriptItem:
    """A single rendered turn item reconstructed from ``pi`` session messages."""

    role: str  # "user" | "assistant"
    text: str = ""
    thinking: str = ""
    tool_calls: list[TranscriptToolCall] = field(default_factory=list)
    timestamp: int | None = None


def normalize_skill_prompt(prompt: str) -> str:
    """Expand shorthand ``/triage``, ``/meds``, ``/brief`` to ``/skill:<name>``."""
    stripped = prompt.strip()
    match = _SHORT_SKILL_RE.match(stripped)
    if not match:
        return stripped
    skill_name = match.group(1).lower()
    rest = match.group(2)
    return f"/skill:{skill_name}{rest}"


def derive_session_title(first_message: str, max_len: int = 44) -> str:
    """Create a concise, readable consultation title from the opening message."""
    cleaned = first_message.strip()
    cleaned = re.sub(r"^/(?:skill:)?(triage|meds|brief)\b\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return "New consultation"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return ""


def _parse_session_file(path: Path, today_date: Any) -> PiSessionSummary | None:
    session_id = path.stem
    custom_name = ""
    first_user_text = ""
    message_count = 0

    try:
        raw_bytes = path.read_bytes()
    except OSError:
        return None

    for raw_line in raw_bytes.split(b"\n"):
        line = raw_line.rstrip(b"\r").strip()
        if not line:
            continue
        try:
            entry = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(entry, dict):
            continue

        entry_type = entry.get("type")
        if entry_type == "session" and entry.get("id"):
            session_id = str(entry["id"])
        elif entry_type == "session_info":
            name = str(entry.get("name", "")).strip()
            if name:
                custom_name = name
        elif entry_type == "message":
            msg = entry.get("message")
            if isinstance(msg, dict):
                role = msg.get("role")
                if role in {"user", "assistant"}:
                    message_count += 1
                if role == "user" and not first_user_text:
                    first_user_text = _extract_text_from_content(msg.get("content"))

    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0

    dt = datetime.fromtimestamp(mtime)
    bucket = "Today" if dt.date() == today_date else "Earlier"
    updated_label = dt.strftime("%H:%M") if bucket == "Today" else dt.strftime("%b %d")
    title = custom_name or derive_session_title(first_user_text)

    return PiSessionSummary(
        session_id=session_id,
        path=str(path),
        title=title,
        updated_at=mtime,
        updated_label=updated_label,
        bucket=bucket,
        message_count=message_count,
    )


def list_sessions(session_dir: Path, limit: int = 50) -> list[PiSessionSummary]:
    """Scan ``session_dir`` for ``pi`` ``.jsonl`` session files, newest first."""
    if not session_dir.is_dir():
        return []

    today_date = datetime.now().date()
    summaries: list[PiSessionSummary] = []
    for path in session_dir.glob("*.jsonl"):
        if not path.is_file():
            continue
        summary = _parse_session_file(path, today_date)
        if summary is not None:
            summaries.append(summary)

    summaries.sort(key=lambda item: item.updated_at, reverse=True)
    return summaries[:limit]


def extract_transcript(messages: Sequence[dict[str, Any]]) -> list[TranscriptItem]:
    """Convert raw ``pi`` ``get_messages`` records into grouped UI transcript items."""
    items: list[TranscriptItem] = []
    tool_index: dict[str, TranscriptToolCall] = {}

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        ts = msg.get("timestamp") if isinstance(msg.get("timestamp"), int) else None

        if role == "user":
            text = _extract_text_from_content(msg.get("content"))
            if text:
                items.append(TranscriptItem(role="user", text=text, timestamp=ts))
            continue

        if role == "assistant":
            content = msg.get("content")
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[TranscriptToolCall] = []

            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text":
                        txt = str(block.get("text", ""))
                        if txt:
                            text_parts.append(txt)
                    elif btype == "thinking":
                        thk = str(block.get("thinking", "") or block.get("text", ""))
                        if thk:
                            thinking_parts.append(thk)
                    elif btype == "toolCall":
                        call_id = str(block.get("id", ""))
                        call = TranscriptToolCall(
                            tool_call_id=call_id,
                            tool_name=str(block.get("name", "tool")),
                            args=dict(block.get("arguments") or {}),
                            status="done",
                        )
                        tool_calls.append(call)
                        if call_id:
                            tool_index[call_id] = call

            # Merge consecutive assistant turns belonging to the same user query (tool loop).
            if items and items[-1].role == "assistant":
                prev = items[-1]
                if thinking_parts:
                    prev.thinking = (
                        f"{prev.thinking}\n\n" + "\n".join(thinking_parts)
                        if prev.thinking
                        else "\n".join(thinking_parts)
                    )
                if tool_calls:
                    prev.tool_calls.extend(tool_calls)
                if text_parts:
                    joined = "\n\n".join(text_parts)
                    prev.text = f"{prev.text}\n\n{joined}" if prev.text else joined
                if ts is not None:
                    prev.timestamp = ts
            else:
                items.append(
                    TranscriptItem(
                        role="assistant",
                        text="\n\n".join(text_parts),
                        thinking="\n".join(thinking_parts),
                        tool_calls=tool_calls,
                        timestamp=ts,
                    )
                )
            continue

        if role == "toolResult":
            call_id = str(msg.get("toolCallId", ""))
            target = tool_index.get(call_id)
            if target is not None:
                target.text_result = _extract_text_from_content(msg.get("content"))
                details = msg.get("details")
                if isinstance(details, dict):
                    target.details = details
                target.is_error = bool(msg.get("isError", False))
                target.status = "error" if target.is_error else "done"

    return items
