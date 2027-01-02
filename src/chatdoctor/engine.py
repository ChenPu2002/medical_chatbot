"""Local machine-learning disease prediction and medicine lookup engines.

Importing this module performs no disk I/O. Data and models are loaded lazily
on first use so unit tests, CLI tools, and API-only sessions start quickly.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from spellwise import Levenshtein

from chatdoctor.paths import data_dir, model_dir


@dataclass(frozen=True)
class DiagnosisResult:
    """Structured result from the local Random Forest disease classifier."""

    disease: str
    confidence: float
    top_candidates: list[tuple[str, float]]
    description: str
    precautions: list[str]

    def format_markdown(self) -> str:
        """Render the diagnosis into clean Markdown for chat display."""
        lines = [
            f"### Possible condition: {self.disease}",
            f"**Model match confidence:** {self.confidence * 100:.0f}%",
        ]
        if len(self.top_candidates) > 1:
            others = ", ".join(
                f"{name} ({prob * 100:.0f}%)"
                for name, prob in self.top_candidates[1:]
                if prob >= 0.05
            )
            if others:
                lines.append(f"**Other possibilities to consider:** {others}")

        if self.description:
            lines.extend(["", self.description])

        if self.precautions:
            lines.extend(["", "**Recommended precautions:**"])
            for idx, item in enumerate(self.precautions, start=1):
                lines.append(f"{idx}. {item}")

        lines.extend(
            [
                "",
                "---",
                "*This local model output is for educational reference only and is not a "
                "medical diagnosis. Please consult a qualified clinician for medical advice.*",
            ]
        )
        return "\n".join(lines)


@dataclass(frozen=True)
class MedicineEntry:
    """A single medicine record and its documented uses."""

    name: str
    uses: list[str]


def check_pattern(search_list: Iterable[str], user_input: str) -> tuple[int, list[str]]:
    """Return ``(1, matches)`` if ``user_input`` matches items in ``search_list``."""
    cleaned = user_input.strip().replace(" ", "_")
    if not cleaned:
        return 0, []
    regexp = re.compile(re.escape(cleaned), re.IGNORECASE)
    matches = [item for item in search_list if regexp.search(item)]
    if matches:
        return 1, matches
    return 0, []


def format_symptom_choices(matches: list[str]) -> str:
    """Format candidate symptoms as a readable Markdown prompt."""
    lines = ["Matching symptoms found:"]
    for idx, item in enumerate(matches, start=1):
        lines.append(f"{idx}. {item.replace('_', ' ')}")
    if len(matches) == 1:
        lines.append("\nConfirm this symptom (type **1** or click below), or type **0** to search again.")
    else:
        lines.append(
            f"\nSelect the symptom that fits best (**1–{len(matches)}** or click below), "
            "or type **0** to search again."
        )
    return "\n".join(lines)


class FuzzySymptomMatcher:
    """Cached Levenshtein matcher backed by ``fuzzy_dictionary_unique.txt``."""

    def __init__(self, dictionary_path: Path | None = None) -> None:
        self._path = dictionary_path or (data_dir() / "fuzzy_dictionary_unique.txt")
        self._algo: Levenshtein | None = None

    def _ensure_loaded(self) -> Levenshtein:
        if self._algo is None:
            algo = Levenshtein()
            if self._path.is_file():
                algo.add_from_path(str(self._path))
            self._algo = algo
        return self._algo

    def match(self, user_input: str, max_distance: int = 1) -> str:
        """Return the first fuzzy-matched dictionary token from ``user_input``."""
        algo = self._ensure_loaded()
        for raw_word in re.findall(r"[A-Za-z_]+", user_input.lower()):
            suggestions = algo.get_suggestions(raw_word, max_distance=max_distance)
            if suggestions:
                return str(suggestions[0]["word"])
        return user_input.strip()


class DiseaseEngine:
    """Lazy-loaded local ML symptom matcher and Random Forest predictor."""

    def __init__(
        self,
        data_root: Path | None = None,
        model_root: Path | None = None,
    ) -> None:
        self._data_root = data_root or data_dir()
        self._model_root = model_root or model_dir()
        self._loaded = False

        self._training: pd.DataFrame | None = None
        self._disease_means: pd.DataFrame | None = None
        self._cols: list[str] = []
        self._symptoms_dict: dict[str, int] = {}
        self._descriptions: dict[str, str] = {}
        self._precautions: dict[str, list[str]] = {}
        self._model: RandomForestClassifier | None = None
        self._fuzzy: FuzzySymptomMatcher | None = None

    @property
    def symptom_names(self) -> list[str]:
        """Return all known symptom feature names."""
        self._ensure_loaded()
        return list(self._cols)

    @property
    def symptoms_dict(self) -> dict[str, int]:
        """Return mapping from symptom name to feature index."""
        self._ensure_loaded()
        return dict(self._symptoms_dict)

    @property
    def descriptions(self) -> dict[str, str]:
        """Return mapping from disease name to description."""
        self._ensure_loaded()
        return dict(self._descriptions)

    @property
    def precautions(self) -> dict[str, list[str]]:
        """Return mapping from disease name to precaution list."""
        self._ensure_loaded()
        return dict(self._precautions)

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        training_path = self._data_root / "training.csv"
        training = pd.read_csv(training_path)
        cols = list(training.columns[:-1])

        self._training = training
        self._disease_means = training.groupby("prognosis").mean(numeric_only=True)
        self._cols = cols
        self._symptoms_dict = {symptom: idx for idx, symptom in enumerate(cols)}
        self._descriptions = self._load_descriptions(self._data_root / "symptom_Description.csv")
        self._precautions = self._load_precautions(self._data_root / "symptom_precaution.csv")
        self._model = self._load_or_train_model(training, cols)
        self._fuzzy = FuzzySymptomMatcher(self._data_root / "fuzzy_dictionary_unique.txt")
        self._loaded = True

    @staticmethod
    def _load_descriptions(path: Path) -> dict[str, str]:
        result: dict[str, str] = {}
        with path.open(mode="r", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            for row in reader:
                if len(row) >= 2 and row[0] != "Disease":
                    result[row[0].strip()] = row[1].strip()
        return result

    @staticmethod
    def _load_precautions(path: Path) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        with path.open(mode="r", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            for row in reader:
                if len(row) >= 2 and row[0] != "Disease":
                    items = [cell.strip() for cell in row[1:] if cell.strip()]
                    result[row[0].strip()] = items
        return result

    def _load_or_train_model(
        self, training: pd.DataFrame, cols: list[str]
    ) -> RandomForestClassifier:
        model_path = self._model_root / "rfc.model"
        if model_path.is_file():
            try:
                loaded = joblib.load(model_path)
                if hasattr(loaded, "predict") and getattr(loaded, "n_features_in_", len(cols)) == len(cols):
                    return loaded
            except Exception:
                # Fall back to retraining when a pickle was built by an incompatible sklearn version.
                pass

        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(training[cols], training["prognosis"])
        try:
            self._model_root.mkdir(parents=True, exist_ok=True)
            joblib.dump(clf, model_path)
        except OSError:
            pass
        return clf

    def search_symptoms(self, user_input: str) -> tuple[str, int, list[str]]:
        """Match ``user_input`` directly first, then via fuzzy dictionary lookup."""
        self._ensure_loaded()
        conf, matches = check_pattern(self._cols, user_input)
        if conf == 0 and self._fuzzy is not None:
            corrected = self._fuzzy.match(user_input)
            if corrected and corrected.lower() != user_input.strip().lower():
                conf, matches = check_pattern(self._cols, corrected)
        return format_symptom_choices(matches), conf, matches

    def select_followup_symptoms(
        self, initial_symptom: str, max_questions: int = 8
    ) -> list[str]:
        """Deterministically choose high-signal follow-up symptoms for ``initial_symptom``.

        Ranks co-occurring symptoms by how strongly they separate candidate diseases
        (variance across candidate diseases, then mean prevalence), avoiding redundant
        tokens sharing the same stem.
        """
        self._ensure_loaded()
        assert self._disease_means is not None
        symptom_key = initial_symptom.strip().replace(" ", "_")
        if symptom_key not in self._disease_means.columns:
            return []

        df = self._disease_means
        candidate_diseases = df[df[symptom_key] > 0.9].index.tolist()
        if not candidate_diseases:
            candidate_diseases = df[df[symptom_key] > 0.5].index.tolist()
        if not candidate_diseases:
            return []

        sub = df.loc[candidate_diseases]
        present_mask = (sub > 0.5).any(axis=0)
        candidates = [
            col for col in sub.columns if present_mask[col] and col != symptom_key
        ]
        if not candidates:
            return []

        # Score by discriminative power across candidate diseases, tie-breaking deterministically.
        scores: dict[str, tuple[float, float, str]] = {}
        for col in candidates:
            series = sub[col]
            std = float(series.std(ddof=0))
            mean = float(series.mean())
            scores[col] = (round(std, 6), round(mean, 6), col)

        ranked = sorted(candidates, key=lambda c: (-scores[c][0], -scores[c][1], c))

        # Deduplicate symptoms sharing an informative word so questions stay diverse.
        seen_words: set[str] = set()
        selected: list[str] = []
        stop_words = {"of", "in", "on", "the", "and", "to", "with", "pain"}
        word_groups: dict[str, list[str]] = defaultdict(list)
        for col in ranked:
            for token in col.split("_"):
                if token and token not in stop_words:
                    word_groups[token].append(col)

        for col in ranked:
            tokens = [t for t in col.split("_") if t and t not in stop_words]
            if any(t in seen_words and len(word_groups[t]) > 1 for t in tokens):
                continue
            selected.append(col.replace("_", " "))
            seen_words.update(tokens)
            if len(selected) >= max_questions:
                break

        return selected

    def diagnose(self, reported_symptoms: Iterable[str]) -> DiagnosisResult:
        """Predict the most likely condition from ``reported_symptoms``."""
        self._ensure_loaded()
        assert self._model is not None

        input_vector = np.zeros(len(self._symptoms_dict), dtype=float)
        for raw in reported_symptoms:
            key = raw.strip().replace(" ", "_")
            if key in self._symptoms_dict:
                input_vector[self._symptoms_dict[key]] = 1.0

        features = pd.DataFrame([input_vector], columns=self._cols)
        probs = self._model.predict_proba(features)[0]
        classes = list(self._model.classes_)
        ranked_idx = np.argsort(probs)[::-1]

        top_candidates = [
            (str(classes[idx]).strip(), float(probs[idx]))
            for idx in ranked_idx[:3]
        ]
        best_disease, best_prob = top_candidates[0]

        description = self._descriptions.get(best_disease, "")
        precautions = self._precautions.get(best_disease, [])
        return DiagnosisResult(
            disease=best_disease,
            confidence=best_prob,
            top_candidates=top_candidates,
            description=description,
            precautions=precautions,
        )


class MedicineStore:
    """Cached lookup index for ``data/medicine_use.csv``."""

    def __init__(self, csv_path: Path | None = None) -> None:
        self._path = csv_path or (data_dir() / "medicine_use.csv")
        self._df: pd.DataFrame | None = None

    def _ensure_loaded(self) -> pd.DataFrame:
        if self._df is None:
            df = pd.read_csv(self._path, dtype=str).fillna("")
            df["_name_lower"] = df["name"].str.lower()
            self._df = df
        return self._df

    def search(self, query: str, limit: int = 20) -> list[MedicineEntry]:
        """Case-insensitive, non-regex substring search with prefix matches first."""
        cleaned = query.strip().lower()
        if not cleaned:
            return []

        df = self._ensure_loaded()
        mask = df["_name_lower"].str.contains(cleaned, regex=False, na=False)
        matched = df.loc[mask]
        if matched.empty:
            return []

        # Prioritize prefix matches and shorter exact names before truncating.
        prefix_rank = (~matched["_name_lower"].str.startswith(cleaned)).astype(int)
        length_rank = matched["_name_lower"].str.len()
        ordered = (
            matched.assign(_p=prefix_rank, _l=length_rank)
            .sort_values(by=["_p", "_l", "_name_lower"])
            .head(limit)
        )

        use_cols = [c for c in df.columns if c not in {"name", "_name_lower"}]
        entries: list[MedicineEntry] = []
        for _, row in ordered.iterrows():
            uses = [str(row[c]).strip() for c in use_cols if str(row[c]).strip()]
            entries.append(MedicineEntry(name=str(row["name"]).strip(), uses=uses))
        return entries
