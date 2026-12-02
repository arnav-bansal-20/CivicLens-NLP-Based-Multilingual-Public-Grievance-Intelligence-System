<div align="center">

# CivicLens

**NLP-Based Multilingual Public Grievance Intelligence System**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![PyTorch](https://img.shields.io/badge/PyTorch-BiLSTM%20%2F%20TextCNN-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LinearSVC-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SQLite](https://img.shields.io/badge/SQLite-Operational%20Store-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)

*Local-first, explainable municipal grievance triage across **English**, **Hindi (Devanagari)**, and **Hinglish (Code-Mixed)** — with zero external LLM or paid API dependencies.*

[Capabilities](#capabilities) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Quickstart](#quickstart) · [API](#api-reference)

</div>

---

## Why CivicLens?

Municipal grievance portals fail in three predictable ways: code-mixed citizen complaints get misrouted, high-risk safety issues are buried in flat FIFO queues, and duplicate reports flood departments without linking to the same underlying incident.

CivicLens solves this end-to-end on local compute:

- **Multilingual & Code-Mixed Native**: Handles English, Hindi (`Devanagari`), and Romanized Hinglish without translation APIs.
- **Separated Classification & OOD Safety**: Department prediction is decoupled from out-of-domain (`TfidfCentroidOOD` + civic anchor guard) and entropy gating—so critical or uncertain civic complaints retain their top municipal department and route to human review instead of being silently dropped as `Out-of-Scope`.
- **Operational Duplicate Isolation**: Live duplicate search indexes **only** newly registered SQLite complaints (never training/validation/test splits), combining multilingual embeddings, lexical overlap, incident-type compatibility, location matching, and temporal proximity.

---

## Capabilities

| Module | What It Does | Core Technique |
| --- | --- | --- |
| **Department Triage** | Routes grievances to 10 municipal departments + `Out-of-Scope` | `LinearSVC` (`Word+Char TF-IDF`) + Temperature Scaling |
| **Urgency Prioritization** | Scores `Low` / `Medium` / `High` / `Critical` with negation awareness | Ordinal cost-sensitive hybrid + safety rules |
| **Duplicate Intelligence** | Cross-lingual duplicate & incident linking with Confirm/Reject persistence | Multilingual embeddings + hybrid compatibility scoring |
| **Emerging Issues** | Separate **Live Operational** vs **Historical Research** topic discovery | LDA, NMF, K-Means, DBSCAN + trend filtering |
| **Explainability (XAI)** | Token-level attributions and minimal counterfactual edits | Linear feature attribution + perturbation search |
| **Multilingual NER** | Extracts locations, civic assets, and temporal expressions | `COMI-LINGUA BIO-CRF` + civic gazetteer rules |
| **Human Review Queue** | Surfaces flagged/critical complaints for override and audit export | SQLite-backed review & feedback loop |

---

## Architecture

```mermaid
flowchart LR
    UI["React + Vite Dashboard<br/>(frontend/)"] -->|REST /api/*| API["FastAPI Server<br/>(backend/app.py)"]
    API --> NLP["NLP Pipeline (src/)"]
    subgraph NLP
        direction TB
        P["Preprocessing & LangID"] --> C["Classifier + Temp Scaling + OOD"]
        P --> U["Context-Aware Urgency"]
        P --> N["Multilingual NER"]
        C --> X["Token XAI & Counterfactuals"]
        P --> D["Hybrid Duplicate Detector"]
        P --> T["Topic Discovery (LDA/NMF/K-Means)"]
    end
    API <--> DB[("SQLite (data/civiclens.db)<br/>complaints · incidents · duplicate_feedback")]
```

---

## Benchmarks

Evaluated on leakage-free, incident-disjoint splits (`n_train=28,382`, `n_val=5,998`, `n_test=5,620`):

### Department Classification & Calibration

| Model | Features | Val Macro F1 | Test Macro F1 | Test Accuracy |
| --- | --- | :---: | :---: | :---: |
| **LinearSVC (Calibrated)** | `Word + Char TF-IDF` | **0.9635** | **0.9895** | **0.9920** |
| **TextCNN** | Full neural mode | 0.9619 | 0.9830 | 0.9899 |
| **BiLSTM + Attention** | Full neural mode | 0.9564 | 0.9860 | 0.9918 |

- **Post-hoc Temperature Scaling** (`T = 0.8094`): Reduced Expected Calibration Error (ECE) from `0.0818` → **`0.0385`** and Brier score from `0.0252` → **`0.0169`**.
- **OOD Gating**: `TfidfCentroidOOD` (`percentile=99.5`, saved threshold `0.96`) with civic domain anchor coverage.

### Downstream Tasks

| Task | Benchmark | Result |
| --- | --- | --- |
| **Urgency Prediction** | 24-sample human-annotated multilingual set | Macro F1 **`0.5485`** (vs TF-IDF `0.1623`), Critical Precision **`0.8000`**, MAE `0.5833` |
| **Duplicate Detection (Gold Loc)** | 42 incident-disjoint cross-lingual pairs | Complete Hybrid F1 **`1.0000`** (`PR-AUC = 1.0000`) vs Semantic-only `0.4444` |
| **Duplicate Detection (NER Loc)** | End-to-end predicted locations | Semantic + Location + Temporal F1 **`0.8000`** (`PR-AUC = 1.0000`) |
| **NER (`COMI-LINGUA BIO-CRF`)** | General code-mixed NER | Precision `0.7657` · Recall `0.7134` · F1 **`0.7191`** |

<details>
<summary><b>View Evaluation Figures</b></summary>

<br/>

| Confusion Matrix | Calibration Reliability |
| :---: | :---: |
| ![Confusion Matrix](reports/figures/fig_confusion_matrix.png) | ![Calibration Reliability](reports/figures/fig_calibration_reliability.png) |

| Cross-Language Performance | Ablation Studies |
| :---: | :---: |
| ![Language Performance](reports/figures/fig_language_performance.png) | ![Ablation Studies](reports/figures/fig_ablation_studies.png) |

</details>

---

## Quickstart

### 1. Install Dependencies

```bash
# Python environment
uv venv .venv --python python3
uv pip install --python .venv/bin/python -r requirements.txt

# Frontend dependencies
cd frontend && npm install && cd ..
```

### 2. Run the Application

```bash
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 \
  .venv/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8000

# Terminal 2 — React Frontend (http://localhost:5173)
cd frontend && npm run dev
```

#### Demo Sign-In Credentials

| Role | Username | Password | Access |
| --- | --- | --- | --- |
| Municipal Operator | `operator` | `civiclens123` | Triage, Batch, Pipeline Explorer, Duplicates, Emerging Issues, Review Queue |
| System Administrator | `admin` | `admin123` | Full operator access + Overview Dashboard, Model Lab, Research |

### 3. Reproduce Data & Training Pipeline (Optional)

```bash
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/preprocess.py
.venv/bin/python scripts/train_baselines.py
.venv/bin/python scripts/train_models.py --mode full
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/python scripts/evaluate.py
```

---

## Testing

```bash
# Backend unit, operational duplicate, live emerging issues & API integration tests
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/pytest -v

# Frontend TypeScript check & production build
cd frontend && npm run build
```

---

## API Reference

<details>
<summary><b>16 REST Endpoints (FastAPI)</b></summary>

<br/>

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health and loaded model status |
| `POST` | `/api/login` | Operator / administrator authentication |
| `POST` | `/api/analyze` | Full NLP triage, XAI, duplicate check, and SQLite persistence |
| `POST` | `/api/batch-analyze` | Bulk CSV ingestion (max 2 MB / 200 rows) into operational DB |
| `POST` | `/api/classify` | Department classification, calibrated probabilities, and OOD score |
| `POST` | `/api/urgency` | Context-aware urgency prediction |
| `POST` | `/api/entities` | Multilingual NER extraction |
| `POST` | `/api/duplicates` | Operational cross-lingual duplicate retrieval |
| `GET` | `/api/duplicates/stats` | Operational complaint & linked incident counts |
| `POST` | `/api/duplicate-feedback` | Persist Confirm / Reject duplicate decisions |
| `GET` | `/api/topics/live` | Live operational topic discovery & filtered analytics |
| `GET` | `/api/topics/historical` | Historical dataset topic discovery (BBMP / NYC 311) |
| `GET` | `/api/review-queue` | Operational complaints queued for human review |
| `POST` | `/api/feedback` | Save human-reviewed department / urgency overrides |
| `GET` | `/api/analytics` | Overview dashboard metrics & recent complaints |
| `GET` | `/api/models`, `/api/metrics` | Model registry and benchmark evaluation JSONs |

</details>

---

## Project Structure

```text
.
├── backend/            # FastAPI server (app.py) & SQLite persistence (db.py)
├── configs/            # Pipeline & dataset configuration (config.yaml)
├── data/annotations/   # Curated training & multilingual evaluation benchmarks
├── frontend/           # React + TypeScript + Tailwind + Vite dashboard
├── notebooks/          # End-to-end EDA, modeling, calibration & ablation notebooks (01–11)
├── reports/            # Benchmark metrics JSONs & evaluation figures
├── scripts/            # Data acquisition, preprocessing, training & evaluation scripts
├── src/                # Modular NLP engine (classification, urgency, NER, duplicates, OOD, XAI)
└── tests/              # Pytest suite (unit, operational duplicates, live topics, FastAPI)
```
