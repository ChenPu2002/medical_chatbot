"""Lightweight local RAG retriever integrated directly into ChatDoctor.

Uses scikit-learn's TF-IDF vectorizer + cosine similarity with on-disk index
caching, requiring no external vector database or cloud upload. Supports:
- Built-in medical knowledge triple files (``subject\\trelation\\tobject``)
- Optional user-mounted ``.txt`` / ``.md`` documents via ``RAG_CORPUS_DIR``
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from chatdoctor.paths import cache_dir, rag_corpus_dirs


@dataclass(frozen=True)
class RetrievedChunk:
    """A single retrieved knowledge snippet with provenance."""

    source: str
    title: str
    text: str
    score: float


def _parse_triple_file(path: Path, lines: list[str], lines_per_chunk: int = 18) -> list[tuple[str, str]]:
    """Convert tab-separated knowledge triples into natural-language chunks."""
    sentences: list[str] = []
    first_subject = ""
    for line in lines:
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(parts) >= 3:
            if not first_subject:
                first_subject = parts[0]
            sentence = f"{parts[0]} {parts[1]} {' '.join(parts[2:])}."
            sentences.append(sentence)
        elif parts:
            sentences.append(" ".join(parts))

    if not sentences:
        return []

    title = first_subject.title() if first_subject else path.stem
    chunks: list[tuple[str, str]] = []
    for start in range(0, len(sentences), lines_per_chunk):
        block = " ".join(sentences[start : start + lines_per_chunk])
        chunks.append((title, block))
    return chunks


def _chunk_free_text(
    path: Path, text: str, max_chars: int = 750, overlap: int = 120
) -> list[tuple[str, str]]:
    """Split markdown/plain text documents into overlapping readable chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    title = path.stem.replace("_", " ").replace("-", " ").title()
    chunks: list[tuple[str, str]] = []
    start = 0
    step = max(1, max_chars - overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        snippet = cleaned[start:end].strip()
        if snippet:
            chunks.append((title, snippet))
        if end >= len(cleaned):
            break
        start += step
    return chunks


def load_corpus_documents(corpus_dirs: Sequence[Path]) -> list[tuple[str, str, str]]:
    """Load ``(source_label, title, text)`` chunks from all ``corpus_dirs``."""
    documents: list[tuple[str, str, str]] = []
    supported_suffixes = {".txt", ".md"}

    for directory in corpus_dirs:
        if not directory.is_dir():
            continue
        files = sorted(
            p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in supported_suffixes
        )
        for path in files:
            try:
                raw = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            non_empty = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            if not non_empty:
                continue

            rel_source = str(path.relative_to(directory))
            sample = non_empty[:20]
            tab_ratio = sum(1 for ln in sample if "\t" in ln) / len(sample)

            if tab_ratio >= 0.6:
                parsed = _parse_triple_file(path, non_empty)
            else:
                parsed = _chunk_free_text(path, raw)

            for title, chunk_text in parsed:
                documents.append((rel_source, title, chunk_text))

    return documents


def _corpus_fingerprint(corpus_dirs: Sequence[Path]) -> str:
    """Compute a fast fingerprint over file paths, sizes, and mtimes."""
    hasher = hashlib.sha256()
    hasher.update(b"rag-v1")
    supported_suffixes = {".txt", ".md"}
    for directory in corpus_dirs:
        if not directory.is_dir():
            continue
        hasher.update(str(directory.resolve()).encode("utf-8"))
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in supported_suffixes:
                stat = path.stat()
                entry = f"{path.relative_to(directory)}:{stat.st_size}:{stat.st_mtime_ns}"
                hasher.update(entry.encode("utf-8"))
    return hasher.hexdigest()


class LocalKnowledgeRetriever:
    """TF-IDF retriever over built-in triples and optional external documents."""

    def __init__(
        self,
        corpus_dirs: Sequence[Path] | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self._corpus_dirs = list(corpus_dirs) if corpus_dirs is not None else rag_corpus_dirs()
        self._cache_path = cache_path if cache_path is not None else (cache_dir() / "rag_index.joblib")
        self._loaded = False
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._sources: list[str] = []
        self._titles: list[str] = []
        self._texts: list[str] = []

    @property
    def corpus_dirs(self) -> list[Path]:
        """Return configured corpus directories."""
        return list(self._corpus_dirs)

    @property
    def document_count(self) -> int:
        """Return the number of indexed chunks."""
        self._ensure_loaded()
        return len(self._texts)

    def has_corpus(self) -> bool:
        """Return True if at least one readable corpus file exists."""
        for directory in self._corpus_dirs:
            if directory.is_dir():
                for path in directory.rglob("*"):
                    if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
                        return True
        return False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        fingerprint = _corpus_fingerprint(self._corpus_dirs)
        if self._cache_path and self._cache_path.is_file():
            try:
                cached = joblib.load(self._cache_path)
                if cached.get("fingerprint") == fingerprint:
                    self._vectorizer = cached["vectorizer"]
                    self._matrix = cached["matrix"]
                    self._sources = cached["sources"]
                    self._titles = cached["titles"]
                    self._texts = cached["texts"]
                    self._loaded = True
                    return
            except Exception:
                pass

        docs = load_corpus_documents(self._corpus_dirs)
        self._sources = [src for src, _, _ in docs]
        self._titles = [title for _, title, _ in docs]
        self._texts = [text for _, _, text in docs]

        if self._texts:
            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
                max_features=60000,
            )
            self._matrix = vectorizer.fit_transform(self._texts)
            self._vectorizer = vectorizer

            if self._cache_path:
                try:
                    self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(
                        {
                            "fingerprint": fingerprint,
                            "vectorizer": self._vectorizer,
                            "matrix": self._matrix,
                            "sources": self._sources,
                            "titles": self._titles,
                            "texts": self._texts,
                        },
                        self._cache_path,
                    )
                except OSError:
                    pass

        self._loaded = True

    def search(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.08,
        max_per_source: int = 2,
    ) -> list[RetrievedChunk]:
        """Retrieve up to ``top_k`` relevant snippets for ``query``."""
        cleaned = query.strip()
        if not cleaned:
            return []

        self._ensure_loaded()
        if self._vectorizer is None or self._matrix is None or not self._texts:
            return []

        q_vec = self._vectorizer.transform([cleaned])
        scores = linear_kernel(q_vec, self._matrix).ravel()
        if scores.size == 0:
            return []

        ranked_indices = np.argsort(scores)[::-1]
        results: list[RetrievedChunk] = []
        per_source_counts: dict[str, int] = {}
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < min_score:
                break
            src = self._sources[idx]
            if per_source_counts.get(src, 0) >= max_per_source:
                continue
            per_source_counts[src] = per_source_counts.get(src, 0) + 1
            results.append(
                RetrievedChunk(
                    source=src,
                    title=self._titles[idx],
                    text=self._texts[idx],
                    score=score,
                )
            )
            if len(results) >= top_k:
                break
        return results

    @staticmethod
    def format_context(chunks: Sequence[RetrievedChunk]) -> str:
        """Format retrieved chunks into a concise reference block for an LLM."""
        if not chunks:
            return ""
        lines = [
            "Reference medical notes retrieved from the local knowledge base "
            "(use only where directly relevant and never fabricate facts):"
        ]
        for idx, chunk in enumerate(chunks, start=1):
            excerpt = chunk.text[:600].strip()
            lines.append(f"[{idx}] {chunk.title} ({chunk.source}): {excerpt}")
        return "\n".join(lines)
