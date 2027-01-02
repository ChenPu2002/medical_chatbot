"""Validation tests for bundled medical Agent Skills."""

from __future__ import annotations

import re

from chatdoctor.paths import skills_dir

EXPECTED_SKILLS = {"triage", "meds", "brief"}
NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _parse_frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    assert lines and lines[0].strip() == "---", "SKILL.md must start with YAML frontmatter"
    closing = lines.index("---", 1)
    result: dict[str, str] = {}
    for line in lines[1:closing]:
        if ":" in line:
            key, val = line.split(":", 1)
            result[key.strip()] = val.strip()
    return result


def test_expected_medical_skills_exist_and_follow_spec():
    root = skills_dir()
    assert root.is_dir()

    found = {p.parent.name for p in root.glob("*/SKILL.md")}
    assert EXPECTED_SKILLS <= found

    for skill_name in sorted(EXPECTED_SKILLS):
        skill_file = root / skill_name / "SKILL.md"
        content = skill_file.read_text(encoding="utf-8")
        meta = _parse_frontmatter(content)

        assert meta.get("name") == skill_name
        assert NAME_PATTERN.match(meta["name"])
        assert len(meta["name"]) <= 64

        desc = meta.get("description", "")
        assert 20 <= len(desc) <= 1024, f"{skill_name} description should be clear and routing-ready"


def test_skills_reference_sandboxed_medical_tools():
    root = skills_dir()
    assert "predict_disease" in (root / "triage" / "SKILL.md").read_text(encoding="utf-8")
    assert "search_medical_kb" in (root / "triage" / "SKILL.md").read_text(encoding="utf-8")
    assert "lookup_medicine" in (root / "meds" / "SKILL.md").read_text(encoding="utf-8")
    assert "generate_visit_brief" in (root / "brief" / "SKILL.md").read_text(encoding="utf-8")
