# CivicLens Duplicate Intelligence Audit Report

**Audit Date:** 2026-12-02  
**Scope:** Read-only diagnostic audit of `src/duplicates/detector.py`, `backend/app.py`, `backend/db.py`, `configs/config.yaml`, `data/civiclens.db`, and `data/splits/`.

---

## 1. Current Retrieval Architecture & Exact File Paths

- **Core Detector & Scoring:** `src/duplicates/detector.py` (`HybridDuplicateDetector`, `BM25Retriever`, `normalize_location`, `compute_location_compatibility`, `compute_incident_compatibility`, `compute_temporal_proximity`)
- **Backend Indexing & Endpoints:** `backend/app.py` (`CivicLensEngine._seed_duplicate_index`, `analyze_full`, `POST /api/analyze`, `POST /api/batch-analyze`, `POST /api/duplicates`, `POST /api/duplicate-feedback`)
- **SQLite Persistence:** `backend/db.py` (`CivicLensDB` — tables `complaints` and `duplicate_feedback` in `data/civiclens.db`)
- **Configuration:** `configs/config.yaml` (`duplicates.semantic_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"`, `top_k = 5`, `default_threshold = 0.48`)
- **Frontend Page:** `frontend/src/pages/DuplicatesPage.tsx`

### Retrieval & Scoring Formula (Verified in Code)
1. **Semantic Index:** Lazy-loaded `SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")` with L2-normalized embeddings stored in `faiss.IndexFlatIP` and cached in `_emb_cache`. Top-`max(top_k*6, 30)` ANN candidates are retrieved.
2. **Lexical Similarity:** $S_{\text{lex}} = 0.5 \cdot \text{TFIDF\_cos} + 0.25 \cdot \text{Jaccard} + 0.25 \cdot \text{Char3Gram}$ over `MultilingualPreprocessor` output (with Hindi/Hinglish glossing).
3. **Metadata Compatibility:**
   - **Category:** `1.0` if match; `0.4` if `min_conf < 0.55` (`category_uncertain`); `0.0` if confident mismatch (`category_mismatch`); `0.5` if missing.
   - **Location:** `normalize_location()` maps Devanagari/Hinglish/English names; `1.0` match, `0.0` mismatch, `0.5` (`missing_location`) when absent.
   - **Temporal:** $\exp(-\Delta t_{\text{hours}} / 72.0)$; `0.5` (`missing_timestamp`) when absent. Missing metadata is **never** treated as a positive match.
   - **Incident Domain:** `1.0` match, `0.0` mismatch, `0.5` unknown.
4. **Hybrid Score & Penalties:**
   $$S_{\text{hybrid}} = 0.50\,S_{\text{sem}} + 0.14\,S_{\text{lex}} + 0.14\,S_{\text{cat}} + 0.14\,S_{\text{loc}} + 0.08\,S_{\text{time}}$$
   - `location_mismatch`: `score *= 0.25`
   - `incident_mismatch`: `score *= 0.40` (or `0.55` for `category_mismatch`)
   - Location-only cap: if $S_{\text{sem}} < 0.35$ and $S_{\text{lex}} < 0.25$, `score = min(score, 0.35)`.
   - Duplicate decision: `hybrid_score >= 0.48` AND `location_status != "location_mismatch"` AND `incident_status != "incident_mismatch"` AND `semantic >= 0.40`.

---

## 2. Actual Complaint Sources & Index Coverage

Measured directly via `get_engine().dup_detector.records` (prior to Test 4 submissions):

| Source | Indexed Count | Total Available | Notes |
| :--- | :---: | :---: | :--- |
| **BBMP Historical Dataset** (`unified_grievances.parquet.head(300)`) | **300** | 25,000 (1.23M raw) | Split overlap: 217 `train`, 38 `val`, 45 `test` |
| **NYC 311 Historical Dataset** | **0** | 15,000 | **Excluded** because `.head(300)` only reads top BBMP rows |
| **Multilingual Benchmark (`ANN_`)** | **24** | 24 | Loaded from `data/annotations/multilingual_eval_benchmark.csv` |
| **Live & Batch Complaints (`CL_` in SQLite)** | **36** | 36 | Loaded from `data/civiclens.db` (`complaints` table) |
| **Total Indexed at Startup** | **360** | **40,060** | Only **0.90%** of the 40,000 historical complaints are indexed |

---

## 3. Test 2: 20-Sample Training Dataset Retrieval Diagnostic

Randomly sampled 20 complaints across all 10 categories from `data/splits/train.parquet` (12 BBMP, 8 NYC 311) and queried `/api/duplicates`:

- **In Index:** `0 / 20` (none happened to fall in `unified_grievances.parquet.head(300)`)
- **Exact ID Retrieved via API:** `0 / 20` (both due to missing index coverage and production exact-text self-match exclusion `rec["text"].strip().lower() == q_clean`)

| # | Expected ID | Source | Category | In Index | Retrieved Top ID | Rank | Hybrid Score | Pass/Fail |
| :---: | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| 1 | `NYC311_71296721` | NYC311 | Drainage & Sewage | No | `BBMP_20342074` | — | 0.0453 | Fail (not indexed) |
| 2 | `NYC311_71315752` | NYC311 | Drainage & Sewage | No | `BBMP_20342074` | — | 0.0481 | Fail (not indexed) |
| 3 | `BBMP_20612753` | BBMP | Electricity | No | `BBMP_20263748` | — | 0.1903 | Fail (not indexed) |
| 4 | `BBMP_20122814` | BBMP | Electricity | No | `BBMP_20774139` | — | 0.1786 | Fail (not indexed) |
| 5 | `BBMP_20755737` | BBMP | Environment & Trees | No | `BBMP_20507318` | — | 0.1795 | Fail (not indexed) |
| 6 | `BBMP_20973453` | BBMP | Environment & Trees | No | `BBMP_20579613` | — | 0.1900 | Fail (not indexed) |
| 7 | `BBMP_21048043` | BBMP | Other | No | `BBMP_20780207` | — | 0.1173 | Fail (not indexed) |
| 8 | `NYC311_71313950` | NYC311 | Other | No | `BBMP_20459078` | — | 0.0896 | Fail (not indexed) |
| 9 | `BBMP_21072748` | BBMP | Public Health | No | `BBMP_20420175` | — | 0.3500 | Fail (not indexed) |
| 10 | `BBMP_20788871` | BBMP | Public Health | No | `BBMP_20873577` | — | 0.2422 | Fail (not indexed) |
| 11 | `BBMP_20608791` | BBMP | Public Safety | No | `BBMP_20872641` | — | 0.2950 | Fail (not indexed) |
| 12 | `NYC311_71314414` | NYC311 | Public Safety | No | `BBMP_20815682` | — | 0.0364 | Fail (not indexed) |
| 13 | `BBMP_20023607` | BBMP | Roads & Infrastructure | No | `BBMP_20855886` | — | 0.1631 | Fail (not indexed) |
| 14 | `NYC311_71303923` | NYC311 | Roads & Infrastructure | No | `BBMP_21214693` | — | 0.1045 | Fail (not indexed) |
| 15 | `BBMP_20554377` | BBMP | Sanitation & Waste | No | `BBMP_20363288` | — | 0.2615 | Fail (not indexed) |
| 16 | `BBMP_20685199` | BBMP | Sanitation & Waste | No | `BBMP_20683033` | — | 0.1875 | Fail (not indexed) |
| 17 | `NYC311_71309286` | NYC311 | Transportation & Traffic | No | `CL_347532F0` | — | 0.0420 | Fail (not indexed) |
| 18 | `NYC311_71297233` | NYC311 | Transportation & Traffic | No | `None` | — | 0.0000 | Fail (not indexed) |
| 19 | `NYC311_71301209` | NYC311 | Water Supply | No | `BBMP_20414429` | — | 0.0415 | Fail (not indexed) |
| 20 | `NYC311_71313905` | NYC311 | Water Supply | No | `None` | — | 0.0000 | Fail (not indexed) |

---

## 4. Test 3: 10-Sample Semantic & Cross-Lingual Retrieval Diagnostic

*Note: All paraphrases/translations below are **diagnostic test inputs** generated from 10 genuine `train.parquet` complaints (5 in-index BBMP + 5 out-of-index BBMP), not independently collected real-world evaluation data.*

### Retrieval Metrics (Across All 10 vs. 5 Actually Indexed)
| Query Variant | R@1 (All 10) | R@5 (All 10) | R@10 (All 10) | MRR (All 10) | R@5 (5 Indexed Only) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **English Paraphrase** | `0.20` | `0.40` | `0.40` | `0.258` | **`0.80` (4/5)** |
| **Hindi Translation** | `0.30` | `0.40` | `0.40` | `0.350` | **`0.80` (4/5)** |
| **Hinglish Version** | `0.30` | `0.50` | `0.50` | `0.370` | **`1.00` (5/5)** |
| **Different Location Negative (Whitefield)** | `0.00` | `0.00` | `0.00` | `0.000` | `0.00` |
| **Same Location Different Incident Negative** | `0.10` | `0.10` | `0.10` | `0.100` | `0.20` (1/5) |

### Independent Ground-Truth Duplicate Classification Metrics (`reports/metrics/duplicate_eval.json`, 42 incident-disjoint pairs)
- **Gold Location:** `Complete Hybrid` — Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, PR-AUC `1.0000`.
- **Predicted NER Location (End-to-End):** `Semantic + Location + Temporal` — Precision `1.0000`, Recall `0.8333`, F1 `0.9091`, PR-AUC `1.0000`; `Complete Hybrid` — Precision `1.0000`, Recall `0.6667`, F1 `0.8000`, PR-AUC `0.9762`.

---

## 5. Test 4: Live & Batch Retrieval Verification (Observed)

- **Live `/api/analyze`:** Submitted `CL_F1C815B2` (*"Broken water main flooding 100 Feet Road Indiranagar"*). Immediately queried `/api/duplicates` with *"Water main broken on 100 Feet Road in Indiranagar"* **without restarting**: retrieved `CL_F1C815B2` at **Rank 1 (`0.8745`)**.
- **Batch `/api/batch-analyze`:** Uploaded 2-row CSV (`CL_4C3B149E`, `CL_D32741B8`). Immediately queried `/api/duplicates` **without restarting**: retrieved `CL_4C3B149E` at **Rank 1 (`0.9214`)** and `CL_D32741B8` at **Rank 1 (`0.9096`)**.

---

## 6. Identified Bugs & Source Transparency Recommendations

1. **Severe Historical Index Truncation (`head(300)`):** `_seed_duplicate_index()` in `backend/app.py` reads only the first 300 rows of `unified_grievances.parquet`, indexing `300` BBMP rows and **`0` NYC 311 rows** while leaving `39,700` historical complaints unsearchable.
2. **Train/Val/Test Split Mixing in Index:** Those 300 rows mix `train` (`217`), `val` (`38`), and `test` (`45`), which should be separated so only `train` + `SQLite` are indexed during evaluation.
3. **Missing Source Provenance Fields:** Retrieved results currently return `complaint_id` (prefix `BBMP_`, `NYC311_`, `ANN_`, `CL_`) but omit explicit `source` (`BBMP Historical Dataset`, `NYC 311 Historical Dataset`, `Multilingual Benchmark`, `Live Complaint — SQLite`, `Batch Uploaded Complaint`) and `dataset_split` (`train`/`val`/`test`/`live`).

---

## 7. Direct Answers to Audit Questions

1. **Does Duplicate Intelligence retrieve complaints from the training dataset?** Partially — only **217** training complaints (from `unified_grievances.parquet.head(300)`) are indexed; 99.2% of `train.parquet` is absent.
2. **Does it search all 40,000 historical complaints?** **No.** It searches only 300 BBMP records and 0 NYC 311 records.
3. **How many complaints are actually indexed?** **360** at startup (300 BBMP + 24 Multilingual Benchmark + 36 SQLite).
4. **Does it retrieve newly submitted complaints?** **Yes**, immediately (`CL_F1C815B2`, `0.8745`) without restarting.
5. **Does it retrieve complaints uploaded through Batch Analysis?** **Yes**, immediately (`CL_4C3B149E` `0.9214`, `CL_D32741B8` `0.9096`) without restarting.
6. **Does cross-lingual semantic retrieval genuinely work?** **Yes**, for indexed complaints: Hindi reached `0.80` R@5 and Hinglish reached `1.00` R@5 on the 5 indexed training complaints, and `0.80`–`1.00` F1 on independent cross-lingual benchmark pairs.
7. **Which components are complete vs. incomplete?** Complete: multilingual embeddings (`MiniLM`), FAISS ANN, embedding cache, lexical/char/TF-IDF similarity, location normalization & mismatch penalty, incident-domain compatibility, live SQLite + batch indexing. Incomplete: full 40k historical index (currently capped at 300), split isolation in `_seed_duplicate_index()`, and explicit `source`/`dataset_split` provenance fields in API/UI.
8. **What changes are required to make it reliable?** (1) Index `train.parquet` (or a balanced/precomputed FAISS index of all 28,382 training complaints across both BBMP and NYC 311, cached to disk for fast startup), (2) exclude `val`/`test` from the production/eval retrieval index, and (3) add explicit `source` and `dataset_split` metadata fields to every retrieved match.
