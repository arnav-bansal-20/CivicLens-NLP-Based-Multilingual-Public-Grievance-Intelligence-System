# CivicLens — Project Status

Last updated: 2026-12-02

## Completed Fixes & Verified Results
- **POS Tagging, Lemmatization & Stemming** (`src/preprocessing/pipeline.py`): Replaced weak suffix rules with NLTK `averaged_perceptron_tagger_eng` + Hindi/Hinglish postposition/auxiliary rules (`near`/`since` -> `ADP`, `not` -> `NEG`) and POS-aware `WordNetLemmatizer` (`fallen` -> `fall` when verb, `morning` -> `morning`), with `PorterStemmer` exposed separately as `stems`.
- **NER Boundaries & Location Extraction** (`src/ner/extractor.py`, `backend/app.py`): Added compound civic landmark regex (`Government Primary School gate` -> `LANDMARK`), prioritized regex/gazetteer spans over CRF, filtered noisy CRF `MISC` spans, and prioritized `LOCATION` (`Indiranagar`) over `LANDMARK` (`School`) for automatic location extraction.
- **Classification, OOD & Out-of-Scope** (`src/uncertainty/ood.py`, `data/annotations/curated_train_civic.csv`): Added `Out-of-Scope` category when `TfidfCentroidOOD` exceeds calibrated threshold (`0.96`); non-critical in-domain complaints now route automatically (`requires_human_review: false`) while OOD and `Critical` complaints flag human review.
- **Clustering & Topic Discovery** (`src/clustering/discovery.py`, `EmergingIssuesPage.tsx`): L2-normalized SVD before K-Means & cosine DBSCAN (`KMeans` Silhouette `0.2726`, `DBSCAN` `11` clusters with Silhouette `0.1076`), preserved negations in stopwords, added interpretable topic labels, and displayed undefined metrics as `N/A`.
- **Latency Reporting** (`backend/app.py`): `/api/analyze` reports `latency_ms.model_only_ms` (~5 ms) and `latency_ms.total_pipeline_ms` separately.
- **Operational-Only Duplicate Intelligence** (`backend/db.py`, `backend/app.py`, `src/duplicates/detector.py`, `frontend/src/pages/DuplicatesPage.tsx`):
  - Separated operational duplicate retrieval (SQLite `complaints` + `incidents` tables) from offline historical/benchmark research evaluation (`eval_duplicates.py`).
  - Added parent-incident & linked-complaint architecture (`INC_*` incidents with `Open`, `In Progress`, `Resolved` statuses; resolved incidents do not absorb new recurrences).
- **Live vs. Historical Emerging Issues & Topic Discovery** (`src/clustering/discovery.py`, `backend/db.py`, `backend/app.py`, `frontend/src/pages/EmergingIssuesPage.tsx`):
  - Separated Live Registered Complaints (default, SQLite operational only) from Historical Research Analysis (`combined`, `bbmp`, `nyc311`).
  - Dynamic topic count (`MIN_DOCS_FOR_TOPICS = 8`), duplicate-aware incident counts, temporal trend distinction (frequent vs. emerging vs. critical), cache invalidation, and `/api/topics/{id}/complaints` inspection.
  - Verified all **10 live/historical Emerging Issues scenarios** (`tests/test_emerging_live.py`) and **10 operational duplicate scenarios** (`tests/test_operational_duplicates.py`) — `pytest -v`: **10/10 passed**.

## Remaining Limitations
- Structured BBMP/NYC descriptors (`test` Acc `0.9918`) differ from administrative `Staff Remarks` (`freeform_test` Acc `0.3761`).
- `ROB_01` heavy multi-typo input (`"Electrcity stretlight not wrking nr scool gate"`) falls back to low-confidence human review (`0.2509`).
- Multilingual curated pilot benchmark has `24` samples; expand via `scripts/annotation_cli.py` or the Review Queue.
