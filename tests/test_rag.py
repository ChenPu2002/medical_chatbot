"""Tests for the integrated local RAG retriever."""

from __future__ import annotations

from pathlib import Path

from chatdoctor.rag import LocalKnowledgeRetriever


def test_retriever_parses_triples_and_free_text_and_caches(tmp_path: Path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "10.txt").write_text(
        "cholera\tis a\tbacterial infection\n"
        "vibrio cholerae\tcauses\tcholera\n"
        "oral rehydration solution\tis used to\ttreat dehydration\n"
        "cholera\tis transmitted through\tcontaminated water\n",
        encoding="utf-8",
    )
    (corpus_dir / "migraine_notes.md").write_text(
        "# Migraine Notes\n"
        "Migraine is a neurological condition often presenting with unilateral throbbing "
        "headache, photophobia, and nausea. Rest in a dark quiet room can ease symptoms.",
        encoding="utf-8",
    )
    cache_file = tmp_path / "cache" / "rag.joblib"

    retriever = LocalKnowledgeRetriever(corpus_dirs=[corpus_dir], cache_path=cache_file)
    assert retriever.has_corpus() is True

    cholera_hits = retriever.search("cholera contaminated water dehydration")
    assert cholera_hits
    assert cholera_hits[0].source == "10.txt"
    assert "oral rehydration solution" in cholera_hits[0].text.lower()
    assert cache_file.is_file()

    # Second instance should load cleanly from the disk cache.
    cached_retriever = LocalKnowledgeRetriever(corpus_dirs=[corpus_dir], cache_path=cache_file)
    migraine_hits = cached_retriever.search("throbbing headache photophobia nausea")
    assert migraine_hits
    assert migraine_hits[0].source == "migraine_notes.md"

    ctx = LocalKnowledgeRetriever.format_context(migraine_hits)
    assert "[1]" in ctx
    assert "migraine_notes.md" in ctx


def test_retriever_handles_builtin_triple_corpus():
    retriever = LocalKnowledgeRetriever()
    assert retriever.has_corpus() is True
    hits = retriever.search("vibrio cholerae severe diarrhea oral rehydration")
    assert len(hits) >= 1
    assert any("cholera" in h.text.lower() for h in hits)
