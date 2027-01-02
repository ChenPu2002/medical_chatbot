# Data & Model Reference

## `data/` Directory

| Path | Description |
| --- | --- |
| `training.csv` | Primary ML training set: 132 binary symptom features + `prognosis` target column |
| `dataset.csv` | Raw symptom-disease dataset retained for reference and notebook exploration |
| `symptom_Description.csv` | Disease name → plain-language description (`Disease, Description`) |
| `symptom_precaution.csv` | Disease name → up to 4 precautionary steps (`Disease, Precaution_1..4`) |
| `medicine_use.csv` | Medicine catalog (`name, use0..use4`) indexed lazily by `MedicineStore` |
| `fuzzy_dictionary_unique.txt` | Symptom vocabulary loaded once by `FuzzySymptomMatcher` |
| `rag_data/*.txt` | 652 compact medical knowledge-triple files (`subject\trelation\tobject`) bundled for local RAG |

## Mounting External RAG Documents

Commercial textbooks are intentionally excluded from the repository to keep git history lean and license-clean. You can mount any local directory of `.txt` or `.md` clinical notes at runtime via `.env`:

```env
RAG_CORPUS_DIR=/path/to/medical_notes
```

`LocalKnowledgeRetriever` automatically detects changes in `data/rag_data/` and `RAG_CORPUS_DIR` using file size and modification timestamps, caching the TF-IDF index in `.cache/rag_index.joblib`.

## `model/` Directory

| Path | Description |
| --- | --- |
| `model/rfc.model` | Serialized `RandomForestClassifier` trained on `data/training.csv`. If missing or incompatible with the installed `scikit-learn` version, `DiseaseEngine` retrains it automatically. |
