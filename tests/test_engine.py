"""Tests for DiseaseEngine, MedicineStore, and symptom matching helpers."""

from __future__ import annotations

from pathlib import Path

from chatdoctor.engine import (
    DiseaseEngine,
    MedicineStore,
    check_pattern,
    format_symptom_choices,
)


def test_check_pattern_finds_matching_symptom():
    found, matches = check_pattern(["itching", "skin_rash", "headache"], "itching")
    assert found == 1
    assert matches == ["itching"]


def test_check_pattern_normalizes_spaces_and_case():
    found, matches = check_pattern(["skin_rash", "high_fever"], "Skin Rash")
    assert found == 1
    assert matches == ["skin_rash"]


def test_check_pattern_escapes_regex_metacharacters():
    found, matches = check_pattern(["headache", "skin_rash"], "(")
    assert found == 0
    assert matches == []

    found_star, matches_star = check_pattern(["headache", "skin_rash"], ".*")
    assert found_star == 0
    assert matches_star == []


def test_format_symptom_choices_single_and_multiple():
    single = format_symptom_choices(["continuous_sneezing"])
    assert "1. continuous sneezing" in single
    assert "Confirm this symptom" in single

    multi = format_symptom_choices(["headache", "stomach_pain"])
    assert "1–2" in multi


def test_disease_engine_deterministic_followups_and_diagnosis():
    engine = DiseaseEngine()
    assert len(engine.symptoms_dict) == len(engine.symptom_names)
    assert len(engine.descriptions) > 0
    assert len(engine.precautions) > 0

    prompt, found, matches = engine.search_symptoms("headache")
    assert found == 1
    assert "headache" in matches
    assert "headache" in prompt

    # Deterministic across repeated calls (no randomness).
    followups_a = engine.select_followup_symptoms("headache")
    followups_b = engine.select_followup_symptoms("headache")
    assert followups_a == followups_b
    assert 0 < len(followups_a) <= 8

    diagnosis = engine.diagnose(["headache", *followups_a[:3]])
    assert diagnosis.disease
    assert 0.0 < diagnosis.confidence <= 1.0
    md = diagnosis.format_markdown()
    assert "Possible condition:" in md
    assert "not a medical diagnosis" in md


def test_disease_engine_fuzzy_matches_misspelled_phrase():
    engine = DiseaseEngine()
    _, found, matches = engine.search_symptoms("I have headach today")
    assert found == 1
    assert "headache" in matches


def test_medicine_store_search_is_case_insensitive_and_safe(tmp_path: Path):
    csv_path = tmp_path / "meds.csv"
    csv_path.write_text(
        "name,use0,use1\n"
        "Augmentin 625 Duo Tablet,Treatment of Bacterial infections,\n"
        "Paracetamol 500mg,Pain relief,Fever reduction\n"
        "Paracetamol Plus,Pain relief,\n",
        encoding="utf-8",
    )
    store = MedicineStore(csv_path=csv_path)

    matches = store.search("paracetamol")
    assert [m.name for m in matches] == ["Paracetamol Plus", "Paracetamol 500mg"]
    assert matches[1].uses == ["Pain relief", "Fever reduction"]

    # Special regex chars must not crash.
    assert store.search("(") == []
    assert store.search("   ") == []
