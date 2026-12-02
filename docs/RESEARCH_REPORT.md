# CivicLens: Academic Research & Technical Report

## 1. Abstract
Municipal authorities process high volumes of citizen grievances across English, Hindi (Devanagari), and Hinglish (Romanized/code-mixed Hindi). Manual routing suffers from misallocation, delayed escalation of life-safety hazards, duplicate incident inflation, and lack of transparency. **CivicLens** is an end-to-end, local-first NLP intelligence system combining: (1) a configurable multilingual preprocessing pipeline with Romanized/Devanagari civic glossing and PII redaction; (2) classical and from-scratch neural department classifiers; (3) context-aware urgency prioritization with negation-scoped hazard discounting; (4) cross-lingual, location- and time-aware duplicate detection using FAISS; (5) hybrid rule/gazetteer/CRF named entity recognition; (6) unsupervised emerging-issue discovery with temporal z-score anomaly detection; and (7) post-hoc Temperature Scaling with selective human review.

## 2. System Architecture & Data Flow

```mermaid
flowchart LR
    A["Citizen Grievance\n(EN / HI / Hinglish)"] --> B["Multilingual Preprocessor\n(NFC, PII, Script/Lang ID, Translit)"]
    B --> C["Module A: Dept Classifier\n(LinearSVC / TextCNN / BiLSTM+Attn)"]
    B --> D["Module B: Context Urgency\n(TF-IDF + Negation/Danger/Duration)"]
    B --> E["Module D: Hybrid NER\n(Regex + Gazetteers + BIO-CRF)"]
    C --> F["Module G: Calibration & Uncertainty\n(Temp Scaling, Entropy, OOD, Safety Override)"]
    D --> F
    B --> G["Module C: Duplicate Intelligence\n(MiniLM + FAISS + Lexical + Loc/Time)"]
    C --> H["Module F: Explainable NLP\n(Linear Weights, LIME, IG, Counterfactuals)"]
    F --> I["FastAPI + SQLite + React Dashboard\n(Auto-Route vs Human Review Queue)"]
    G --> I
    H --> I
```

## 3. Mathematical Foundations

- **TF-IDF**: $\text{tfidf}(t, d) = \text{tf}(t, d) \cdot \log\frac{N}{1 + \text{df}(t)}$ with sublinear $\text{tf} = 1 + \log(\text{count})$.
- **Cosine Similarity**: $\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$.
- **Multinomial Naive Bayes**: $\hat{y} = \arg\max_c \left[\log P(c) + \sum_i x_i \log P(w_i \mid c)\right]$.
- **Linear SVM**: $\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_i \max(0, 1 - y_i(\mathbf{w}^\top \mathbf{x}_i + b))$.
- **LSTM & BiLSTM**: Gated recurrent state updates ($i_t, f_t, o_t, c_t, h_t$) with bidirectional concatenation $[\overrightarrow{h}_t; \overleftarrow{h}_t]$.
- **Additive Attention (Bahdanau)**: $e_t = v^\top \tanh(W_h h_t)$, $\alpha_t = \text{softmax}(e_t)$, $c = \sum_t \alpha_t h_t$.
- **Linear-Chain CRF**: $P(\mathbf{y} \mid \mathbf{x}) = \frac{1}{Z(\mathbf{x})} \exp\left(\sum_t \sum_k \lambda_k f_k(y_{t-1}, y_t, \mathbf{x}, t)\right)$.
- **Cross-Entropy Loss**: $\mathcal{L} = -\sum_{c=1}^{K} y_c \log \hat{p}_c$.
- **Hybrid Duplicate Similarity**: $S(a, b) = w_s S_{\text{sem}} + w_l S_{\text{lex}} + w_c S_{\text{cat}} + w_{\text{loc}} S_{\text{loc}} + w_t S_{\text{time}}$, with explicit mismatch penalty when $S_{\text{loc}} = 0$ and neutral $0.5$ when metadata is missing.
- **Temperature Scaling**: $\hat{p}_i = \text{softmax}(\mathbf{z}_i / T)$ with $T > 0$ fitted via NLL minimization on validation logits; evaluated by Expected Calibration Error $\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{n} |\text{acc}(B_m) - \text{conf}(B_m)|$.

## 4. Datasets Used
1. **BBMP Sahaaya 2.0 Citizen Grievances** (`Vonter/bbmp-citizen-grievances`, ODbL, 1,230,890 total rows; 25,000 sampled).
2. **NYC 311 Service Requests** (`data.cityofnewyork.us`, Public Domain, 25,000 sampled; 15,000 unified).
3. **COMI-LINGUA** (`lingo-iitgn/COMI-LINGUA`, EMNLP 2025 Findings, 19,913 NER train / 5,000 NER test).
4. **Curated Multilingual Evaluation Benchmark** (`data/annotations/multilingual_eval_benchmark.csv`, 24 human-annotated English/Hindi/Hinglish grievances with urgency, NER, and cross-lingual duplicate incident IDs).

## 5. Experimental Results (Observed)

### Department Classification (Held-Out Test, $n=6,125$, Leakage-Safe Group Split)
- **LinearSVC (Calibrated, Word+Char TF-IDF)**: Val F1 = **0.9798**, Test Macro F1 = **0.9821**, Test Acc = **0.9838**.
- **LogisticRegression (Word+Char TF-IDF)**: Val F1 = **0.9775**, Test Macro F1 = **0.9813**, Test Acc = **0.9832**.
- **TextCNN (From Scratch, PyTorch)**: Val F1 = **0.9567**, Test Macro F1 = **0.9600**, Test Acc = **0.9709**.
- **BiLSTM+Attention (From Scratch, PyTorch)**: Val F1 = **0.9414**, Test Macro F1 = **0.9565**, Test Acc = **0.9719**.
- **FastTextSubword + LR**: Test Macro F1 = **0.8544** vs **ScratchWord2Vec + LR**: Test Macro F1 = **0.7555**.

### Calibration & Selective Review
- Temperature Scaling ($T$ fitted on validation): ECE reduced from **0.0823** to **0.0113** on test (`train_baselines.py`).

### Ablation Highlights
- **Duplicate Detection**: Lexical-only F1 = **0.0**, Semantic-only F1 = **0.6316**, Semantic+Location F1 = **1.0000**, Complete Hybrid F1 = **0.9474** (PR-AUC = **1.0000**).
- **Multilingual Glossing + Char n-grams**: Hindi/Hinglish accuracy improved from **9.09%** (no transliteration) to **72.73%** (complete multilingual pipeline).

## 6. Ethical Considerations & Limitations
- **PII Redaction**: Phone numbers, emails, IDs, and self-reported names are redacted prior to storage/modeling.
- **Limitations**: BBMP and NYC 311 contain structured short descriptors rather than long multi-sentence citizen narratives; Devanagari/Hinglish classification relies on domain glosses when training corpora are English-dominant; human-annotated multilingual benchmark is small ($n=24$), so expanding human annotations via the Review Queue is an immediate next step.
