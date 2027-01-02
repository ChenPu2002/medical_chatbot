"""Path resolution helpers independent of the current working directory."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Locate the repository/project root containing the data directory."""
    env_root = os.getenv("CHATDOCTOR_HOME")
    if env_root:
        return Path(env_root).expanduser().resolve()

    # src/chatdoctor/paths.py -> parents[2] is repository root
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "data").exists():
        return candidate

    cwd = Path.cwd()
    if (cwd / "data").exists():
        return cwd

    return candidate


def data_dir() -> Path:
    """Return the directory holding CSV datasets and built-in knowledge base."""
    override = os.getenv("CHATDOCTOR_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / "data"


def model_dir() -> Path:
    """Return the directory holding serialized ML models."""
    override = os.getenv("CHATDOCTOR_MODEL_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / "model"


def cache_dir() -> Path:
    """Return the directory used for local index/model caches."""
    override = os.getenv("CHATDOCTOR_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / ".cache"


def sessions_dir() -> Path:
    """Return the directory holding local ``pi`` consultation session trees."""
    override = os.getenv("CHATDOCTOR_SESSIONS_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / ".chatdoctor" / "sessions"


def package_dir() -> Path:
    """Return the installed ``chatdoctor`` package directory."""
    return Path(__file__).resolve().parent


def pi_extension_path() -> Path:
    """Return the entry file of the bundled ChatDoctor ``pi`` extension."""
    return package_dir() / "pi_extension" / "index.ts"


def pi_system_prompt_path() -> Path:
    """Return the medical safety system prompt file for ``pi``."""
    return package_dir() / "pi_extension" / "system_prompt.md"


def skills_dir() -> Path:
    """Return the directory containing bundled medical Agent Skills."""
    return package_dir() / "skills"


def rag_corpus_dirs() -> list[Path]:
    """Return built-in and optional user-mounted RAG corpus directories.

    Additional directories can be configured via ``RAG_CORPUS_DIR`` using
    ``os.pathsep`` (``:`` on macOS/Linux, ``;`` on Windows).
    """
    dirs: list[Path] = []
    builtin = data_dir() / "rag_data"
    if builtin.is_dir():
        dirs.append(builtin)

    extra = os.getenv("RAG_CORPUS_DIR", "").strip()
    if extra:
        for raw in extra.split(os.pathsep):
            raw = raw.strip()
            if not raw:
                continue
            path = Path(raw).expanduser().resolve()
            if path.is_dir() and path not in dirs:
                dirs.append(path)

    return dirs
