# CivicLens: NLP-Based Multilingual Public Grievance Intelligence System

CivicLens is a local-first, explainable NLP platform for municipal grievance triage, context-aware urgency prioritization, cross-lingual duplicate detection, and emerging civic issue discovery across **English**, **Hindi (Devanagari)**, and **Hinglish (Romanized / Code-Mixed Hindi)**. All inference, calibration, OOD gating, and operational indexing run locally with zero external LLM or paid API dependencies.

---

## Key Capabilities

- **Multilingual Department Classification & Calibration**: Classifies grievances across municipal departments (`Water Supply`, `Electricity`, `Roads & Infrastructure`, `Sanitation & Waste`, `Drainage & Sewage`, `Public Health`, `Transportation & Traffic`, `Environment & Trees`, `Public Safety`, `Other`, `Out-of-Scope`) using `LinearSVC (Calibrated)` with `Word+Char TF-IDF` features and post-hoc Temperature Scaling.
- **Separated OOD & Human-Review Routing**: Keeps department prediction separate from out-of-domain (`TfidfCentroidOOD` + civic domain anchor guard) and entropy/confidence thresholding, ensuring critical safety complaints and low-confidence municipal grievances preserve their suggested department while routing to the **Human Review Queue**.
- **Context-Aware Urgency Prediction**: Ordinal cost-sensitive hybrid model combining linguistic urgency features, negation-aware safety checks, and calibrated thresholds (`Low`, `Medium`, `High`, `Critical`).
- **Operational Cross-Lingual Duplicate Intelligence**: Searches strictly over live operational complaints persisted in SQLite (`data/civiclens.db`)—never mixing training/validation/test splits—using hybrid multilingual semantic similarity, lexical overlap, incident-type/category compatibility, location matching, and temporal proximity, with persistent Confirm/Reject reviewer decisions and incident linking.
- **Emerging Issues & Topic Discovery**: Supports separate **Live Operational Analysis** (LDA, NMF, K-Means, DBSCAN over filtered SQLite complaints) and **Historical Research Analysis** modes.
- **Explainability & NER**: Token-level linear attribution, counterfactual edits, and bilingual/code-mixed entity extraction (`COMI-LINGUA BIO-CRF` + civic gazetteer).

---

## Architecture Overview

```
React + TypeScript + Vite (frontend/)
        │  REST (/api/*, /health)
        ▼
FastAPI Backend (backend/app.py)
  ├── NLP Engine (src/)
  │     ├── Preprocessing & Language Detection (src/preprocessing/)
  │     ├── Department Classifier & Neural Baselines (src/classification/)
  │     ├── Temperature Scaling & OOD Detector (src/uncertainty/)
  │     ├── Context-Aware Urgency (src/urgency/)
  │     ├── Multilingual NER (src/ner/)
  │     ├── Explainability & Counterfactuals (src/explainability/)
  │     ├── Hybrid Duplicate Detector (src/duplicates/)
  │     └── Topic Discovery (src/clustering/)
  └── Operational Persistence (backend/db.py -> SQLite data/civiclens.db)
        ├── complaints
        ├── incidents
        └── duplicate_feedback
```

---

## Repository Structure

```text
.
├── backend/                  # FastAPI application and SQLite persistence layer
│   ├── app.py                # REST endpoints, model loading, live & historical analytics
│   └── db.py                 # Operational SQLite schema, incident linking, review queue
├── configs/                  # YAML configuration for datasets, splits, and models
├── data/
│   └── annotations/          # Curated training & multilingual evaluation benchmarks
├── frontend/                 # React + TypeScript + Tailwind + Vite dashboard
│   └── src/
│       ├── pages/            # Analyze, Batch, Pipeline Explorer, Duplicates, Emerging, Review, Overview, Model Lab, Research
│       └── utils/            # Persisted UI state hooks
├── notebooks/                # End-to-end EDA, modeling, calibration, and ablation notebooks (01–11)
├── reports/                  # Saved evaluation JSON metrics, ablation results, and figures
├── scripts/                  # Reproducible data download, preprocessing, training, and eval scripts
├── src/                      # Core NLP modules (classification, urgency, NER, duplicates, OOD, XAI)
├── tests/                    # Pytest unit, operational duplicate, live emerging, and API integration tests
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Environment Setup

```bash
# Python environment
uv venv .venv --python python3
uv pip install --python .venv/bin/python -r requirements.txt

# Frontend dependencies
cd frontend && npm install && cd ..
```

### 2. Data Preparation, Training & Evaluation

```bash
# Acquire public datasets (BBMP, NYC 311, COMI-LINGUA)
.venv/bin/python scripts/download_data.py

# Preprocess & create leakage-free, incident-disjoint splits
.venv/bin/python scripts/preprocess.py

# Train classical baselines, Temperature Scaling, OOD detector, and neural models
.venv/bin/python scripts/train_baselines.py
.venv/bin/python scripts/train_models.py --mode full

# Run held-out evaluation, duplicate evaluation, ablations, and robustness checks
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/python scripts/evaluate.py
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/python scripts/eval_duplicates.py
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/python scripts/run_ablation.py
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/python scripts/run_robustness.py
```

### 3. Run Locally

```bash
# Terminal 1: FastAPI Backend (http://127.0.0.1:8000)
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8000

# Terminal 2: React Frontend (http://localhost:5173)
cd frontend && npm run dev
```

---

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service health and loaded model status |
| `POST` | `/api/login` | Dashboard operator / admin session sign-in |
| `POST` | `/api/analyze` | Full NLP triage, XAI, duplicate check, and SQLite persistence |
| `POST` | `/api/batch-analyze` | Bulk CSV ingestion (up to 2 MB / 200 rows) into operational DB |
| `POST` | `/api/classify` | Department classification with calibrated probabilities & OOD score |
| `POST` | `/api/urgency` | Context-aware urgency prediction |
| `POST` | `/api/entities` | Multilingual NER extraction |
| `POST` | `/api/duplicates` | Operational cross-lingual duplicate retrieval |
| `GET` | `/api/duplicates/stats` | Operational complaint & incident linkage counts |
| `POST` | `/api/duplicate-feedback` | Persist Confirm / Reject duplicate decisions |
| `GET` | `/api/topics/live` | Live operational topic discovery & filtered analytics |
| `GET` | `/api/topics/historical` | Historical dataset topic discovery (BBMP / NYC 311) |
| `GET` | `/api/review-queue` | Fetch operational complaints for human review |
| `POST` | `/api/feedback` | Save human-reviewed department / urgency overrides |
| `GET` | `/api/analytics` | Overview dashboard metrics & recent complaints |
| `GET` | `/api/models` / `/api/metrics` | Registered model metadata and benchmark evaluation reports |

---

## Measured Evaluation Results

All benchmark evaluations are conducted on leakage-free, incident-disjoint splits:

- **Department Classification** (`n_train=28,382`, `n_val=5,998`, `n_test=5,620`):
  - `LinearSVC (Calibrated) (Word+Char TF-IDF)`: Val Macro F1 `0.9635`, Test Macro F1 `0.9895`, Test Accuracy `0.9920`.
  - `BiLSTM+Attention (full mode)`: Val Macro F1 `0.9564`, Test Macro F1 `0.9860`, Test Accuracy `0.9918`.
  - `TextCNN (full mode)`: Val Macro F1 `0.9619`, Test Macro F1 `0.9830`, Test Accuracy `0.9899`.
- **Calibration & OOD**:
  - Temperature Scaling (`T = 0.8094`) reduced ECE from `0.0818` to `0.0385` (Brier score `0.0252` -> `0.0169`).
  - `TfidfCentroidOOD` (`percentile=99.5`, saved threshold `0.96`) with civic domain anchors and safety rules.
- **Urgency Prediction** (24-sample human-annotated multilingual benchmark):
  - `Ordinal Cost-Sensitive Hybrid (Val-Tuned)`: Macro F1 `0.5485` (vs Text-only TF-IDF `0.1623`), Critical Precision `0.8000`, Critical Recall `0.5714`, Ordinal MAE `0.5833`.
- **Cross-Lingual Duplicate Detection** (`eval_duplicates.py`, 42 incident-disjoint pairs):
  - Gold Location: `Lexical-only` F1 `0.0000`, `Semantic-only` F1 `0.4444`, `Complete Hybrid` F1 `1.0000` (`PR-AUC = 1.0000`).
  - End-to-End Predicted NER Location: `Semantic + Location + Temporal` F1 `0.8000` (`PR-AUC = 1.0000`).
- **Named Entity Recognition**:
  - `COMI-LINGUA BIO-CRF`: Precision `0.7657`, Recall `0.7134`, F1 `0.7191`.
  - `Civic Rule+Gazetteer NER`: Precision `0.2800`, Recall `0.2917`, F1 `0.2857`.

---

## Testing & Verification

```bash
# Backend unit, operational duplicate, live topic, and API integration tests
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/pytest -v

# Frontend TypeScript check & production build
cd frontend && npm run build
```
