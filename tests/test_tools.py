"""Unit and CLI protocol tests for ``chatdoctor.tools``."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from chatdoctor.tools import (
    TOOL_REGISTRY,
    dispatch_tool,
    generate_visit_brief,
    lookup_medicine,
    predict_disease,
    search_medical_kb,
)


def test_predict_disease_matches_and_suggests_followups():
    result = predict_disease(["high fever", "headache", "chills"], top_k=4)
    assert result["matched_symptoms"] == ["high fever", "headache", "chills"]
    assert result["unmatched_symptoms"] == []
    assert result["top_condition"] is not None
    assert 1 <= len(result["candidates"]) <= 4
    assert isinstance(result["followup_symptoms"], list)
    assert all(s not in result["matched_symptoms"] for s in result["followup_symptoms"])
    assert "disclaimer" in result


def test_predict_disease_fuzzy_correction_and_unknown_symptoms():
    result = predict_disease(["headach", "completely_fake_xyz_symptom"], top_k=3)
    assert "headache" in result["matched_symptoms"]
    assert "completely_fake_xyz_symptom" in result["unmatched_symptoms"]
    assert result["corrections"].get("headach") == "headache"


def test_predict_disease_empty_match_returns_samples():
    result = predict_disease(["totally_nonexistent_zzz"])
    assert result["matched_symptoms"] == []
    assert result["top_condition"] is None
    assert len(result["sample_known_symptoms"]) > 0


def test_lookup_medicine_by_name_and_indication():
    by_name = lookup_medicine("paracetamol", limit=5)
    assert by_name["match_mode"] == "name"
    assert by_name["count"] > 0
    assert any("paracetamol" in item["name"].lower() for item in by_name["medicines"])

    by_indication = lookup_medicine("Treatment of Fever", limit=3)
    assert by_indication["match_mode"] == "indication"
    assert by_indication["count"] > 0


def test_search_medical_kb_returns_provenance():
    result = search_medical_kb("fever headache chills", top_k=3)
    assert result["count"] > 0
    assert len(result["sources"]) > 0
    first = result["chunks"][0]
    assert {"source", "title", "score", "text"} <= set(first.keys())


def test_generate_visit_brief_structure_and_defaults():
    result = generate_visit_brief(
        chief_complaint="3 days of fever and headache",
        duration="3 days",
        symptoms=["high fever", "headache", "chills"],
        suspected_conditions=[
            {"name": "Viral Fever", "likelihood": "Primary", "note": "Acute onset with chills"}
        ],
        medication_notes=["Paracetamol 500mg taken last night"],
    )
    brief = result["brief"]
    assert brief["chief_complaint"] == "3 days of fever and headache"
    assert brief["duration"] == "3 days"
    assert len(brief["red_flags"]) >= 1
    assert len(brief["suggested_questions"]) >= 1
    assert "## Pre-Visit Clinical Brief" in result["markdown"]
    assert "Educational reference only" in result["markdown"]


def test_dispatch_tool_unknown_raises():
    with pytest.raises(ValueError, match="Unknown medical tool"):
        dispatch_tool("nonexistent_tool", {})


def test_tools_cli_json_stdin_roundtrip():
    assert set(TOOL_REGISTRY.keys()) == {
        "predict_disease",
        "lookup_medicine",
        "search_medical_kb",
        "generate_visit_brief",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "chatdoctor.tools", "lookup_medicine"],
        input=json.dumps({"query": "paracetamol", "limit": 2}),
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["ok"] is True
    assert payload["tool"] == "lookup_medicine"
    assert payload["data"]["count"] == 2
