# CivicLens: Explainable Multilingual Public Grievance Intelligence

**Title:** *CivicLens: Explainable Multilingual Public Grievance Intelligence with Context-Aware Prioritization and Cross-Lingual Duplicate Detection*

CivicLens is an end-to-end, local-first NLP system for municipal grievance triage across **English**, **Hindi (Devanagari)**, and **Hinglish (Romanized/Code-Mixed Hindi)**. All inference runs locally without paid APIs or external LLM calls.

## Reproducible Setup

```bash
# 1. Create virtual environment & install Python dependencies
uv venv .venv --python python3
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Install frontend dependencies
cd frontend && npm install && cd ..

# 3. Acquire real public datasets (BBMP, NYC 311, COMI-LINGUA)
python scripts/download_data.py

# 4. Preprocess, map top-level taxonomy (leakage-free), and create incident-disjoint splits
python scripts/preprocess.py

# 5. Generate EDA figures & evaluation charts
python scripts/run_eda.py
python scripts/generate_figures.py

# 6. Train classical baselines, full neural models, urgency, OOD, and COMI-LINGUA CRF NER
python scripts/train_baselines.py
python scripts/train_models.py --mode full

# 7. Run held-out evaluation, duplicate evaluation, ablations, and robustness tests
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 python scripts/evaluate.py
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 python scripts/eval_duplicates.py
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 python scripts/run_ablation.py
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 python scripts/run_robustness.py

# 8. Run automated unit & integration tests
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 pytest -v
```

## Measured Experimental Results (Leakage-Free Incident-Disjoint Splits)

- **Department Classification** (`n_train=28,382`, `n_val=5,998`, `n_test=5,620`):
  - `LinearSVC (Calibrated) (Word+Char TF-IDF)`: Val Macro F1 `0.9644`, Test Macro F1 `0.9894`, Test Acc `0.9920`.
  - `BiLSTM+Attention (full mode)`: Val Macro F1 `0.9564`, Test Macro F1 `0.9860`, Test Acc `0.9918`, Free-form BBMP `Staff Remarks` Acc `0.2834`.
  - `TextCNN (full mode)`: Val Macro F1 `0.9619`, Test Macro F1 `0.9830`, Test Acc `0.9899`, Free-form BBMP `Staff Remarks` Acc `0.3276` (Classical Best: `0.3599`).
- **Urgency Prediction** (24-sample human-annotated multilingual benchmark):
  - `Ordinal Cost-Sensitive Hybrid (Val-Tuned)`: Macro F1 `0.5485` (vs Text-only TF-IDF `0.1623`), Critical Precision `0.8000` (vs Keyword `0.6667`), Critical Recall `0.5714`, Ordinal MAE `0.5833` (vs Keyword `0.7083`).
- **Cross-Lingual Duplicate Detection** (`eval_duplicates.py`, 42 incident-disjoint pairs):
  - Gold Location: `Lexical-only` F1 `0.0000`, `Semantic-only` F1 `0.4444`, `Complete Hybrid` F1 `1.0000` (`PR-AUC = 1.0000`).
  - Predicted NER Location (end-to-end): `Semantic + Location + Temporal` F1 `0.8000` (`PR-AUC = 1.0000`) vs `Semantic-only` `0.4444`.
- **Named Entity Recognition**:
  - `COMI-LINGUA BIO-CRF` (general-purpose code-mixed NER): P `0.7657`, R `0.7134`, F1 `0.7191`.
  - `Civic Rule+Gazetteer NER` (municipal benchmark): P `0.2800`, R `0.2917`, F1 `0.2857`.
- **Calibration, OOD & Robustness**:
  - Temperature Scaling reduced ECE from `0.0804` to `0.0417` (`train_baselines.py`).
  - `TfidfCentroidOOD` (95th percentile val threshold `0.8774`) + safety rules achieved `9/9` (`100%`) pass rate on `run_robustness.py`.

## Launching CivicLens Locally

```bash
# Terminal 1: FastAPI Backend (port 8000)
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8000

# Terminal 2: React Frontend (port 5173)
cd frontend && npm run dev
```
Open `http://localhost:5173`.
