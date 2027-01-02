"""Train and save the local Random Forest disease prediction model."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chatdoctor.paths import data_dir, model_dir  # noqa: E402


def train_and_save() -> Path:
    """Train the Random Forest classifier on ``data/training.csv`` and persist it."""
    train = pd.read_csv(data_dir() / "training.csv")
    cols = list(train.columns[:-1])
    x = train[cols]
    y = train["prognosis"]

    rfc = RandomForestClassifier(n_estimators=100, random_state=42)
    rfc.fit(x, y)

    out_dir = model_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rfc.model"
    joblib.dump(rfc, out_path)
    return out_path


if __name__ == "__main__":
    saved = train_and_save()
    print(f"Saved Random Forest model to {saved}")
