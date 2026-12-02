"""Generate Exploratory Data Analysis (EDA) charts and JSON summary report."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_civiclens")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from wordcloud import WordCloud

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_dir, load_config


def find_devanagari_font() -> str | None:
    candidates = [
        "/System/Library/Fonts/Kohinoor.ttc",
        "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
        "/Library/Fonts/NotoSansDevanagari-Regular.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def main() -> None:
    cfg = load_config()
    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    figures_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["figures_dir"])
    metrics_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["metrics_dir"])
    ann_path = PROJECT_ROOT / cfg["paths"]["annotations_dir"] / "multilingual_eval_benchmark.csv"

    df = pd.read_parquet(processed_dir / "unified_grievances.parquet")
    df_ann = pd.read_csv(ann_path) if ann_path.exists() else pd.DataFrame()

    sns.set_theme(style="whitegrid")

    # 1. Category distribution
    plt.figure(figsize=(10, 5))
    cat_counts = df["category"].value_counts()
    sns.barplot(x=cat_counts.values, y=cat_counts.index, palette="viridis")
    plt.title("CivicLens Unified Grievance Category Distribution")
    plt.xlabel("Count")
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_category_distribution.png", dpi=150)
    plt.close()

    # 2. Source & Language distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df["source"].value_counts().plot(kind="bar", ax=axes[0], color=["#2563eb", "#0d9488"])
    axes[0].set_title("Dataset Source Distribution")
    axes[0].tick_params(axis="x", rotation=0)

    if not df_ann.empty:
        df_ann["language"].value_counts().plot(kind="bar", ax=axes[1], color=["#3b82f6", "#f59e0b", "#8b5cf6"])
        axes[1].set_title("Curated Multilingual Benchmark Languages")
        axes[1].tick_params(axis="x", rotation=0)
    else:
        df["detected_language"].value_counts().plot(kind="bar", ax=axes[1])
        axes[1].set_title("Detected Languages")
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_source_language.png", dpi=150)
    plt.close()

    # 3. Text length distribution by category
    df["word_len"] = df["text"].str.split().str.len()
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, y="category", x="word_len", showfliers=False, palette="Set2")
    plt.title("Complaint Word Length Distribution by Category")
    plt.xlabel("Word Count")
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_length_by_category.png", dpi=150)
    plt.close()

    # 4. Top Unigrams & Bigrams
    vec1 = CountVectorizer(max_features=20, stop_words="english")
    X1 = vec1.fit_transform(df["text"].fillna(""))
    uni_counts = sorted(zip(vec1.get_feature_names_out(), X1.sum(axis=0).A1), key=lambda x: x[1], reverse=True)

    vec2 = CountVectorizer(ngram_range=(2, 2), max_features=15, stop_words="english")
    X2 = vec2.fit_transform(df["text"].fillna(""))
    bi_counts = sorted(zip(vec2.get_feature_names_out(), X2.sum(axis=0).A1), key=lambda x: x[1], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh([w for w, _ in uni_counts[::-1]], [int(c) for _, c in uni_counts[::-1]], color="#2563eb")
    axes[0].set_title("Top 20 Unigrams")
    axes[1].barh([w for w, _ in bi_counts[::-1]], [int(c) for _, c in bi_counts[::-1]], color="#7c3aed")
    axes[1].set_title("Top 15 Bigrams")
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_ngrams.png", dpi=150)
    plt.close()

    # 5. Temporal trend (where timestamps exist)
    df["ts"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df_ts = df.dropna(subset=["ts"]).copy()
    if not df_ts.empty:
        df_ts["month"] = df_ts["ts"].dt.to_period("M").astype(str)
        monthly = df_ts.groupby(["month", "source"]).size().unstack(fill_value=0).tail(18)
        monthly.plot(kind="line", marker="o", figsize=(10, 4))
        plt.title("Monthly Complaint Volume Trend (Recent 18 Months)")
        plt.ylabel("Complaints")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(figures_dir / "eda_temporal_trend.png", dpi=150)
        plt.close()

    # 6. Word Cloud (including Devanagari font rendering on multilingual benchmark)
    font_path = find_devanagari_font()
    if not df_ann.empty:
        hi_text = " ".join(df_ann[df_ann["language"] == "hi"]["text"].tolist())
        if hi_text.strip():
            wc = WordCloud(width=800, height=400, background_color="white", font_path=font_path, regexp=r"[\u0900-\u097F]+|\w+").generate(hi_text)
            plt.figure(figsize=(8, 4))
            plt.imshow(wc, interpolation="bilinear")
            plt.axis("off")
            plt.title("Hindi (Devanagari) Grievance Word Cloud")
            plt.tight_layout()
            plt.savefig(figures_dir / "eda_wordcloud_hindi.png", dpi=150)
            plt.close()

    en_text = " ".join(df["text"].sample(min(5000, len(df)), random_state=42).tolist())
    wc_en = WordCloud(width=800, height=400, background_color="white").generate(en_text)
    plt.figure(figsize=(8, 4))
    plt.imshow(wc_en, interpolation="bilinear")
    plt.axis("off")
    plt.title("Civic Grievances Word Cloud")
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_wordcloud_main.png", dpi=150)
    plt.close()

    # 7. PCA visualization of TF-IDF complaint embeddings
    sample_df = df.sample(min(2500, len(df)), random_state=42)
    tfidf = TfidfVectorizer(max_features=2000, stop_words="english")
    X_tf = tfidf.fit_transform(sample_df["text"])
    coords = TruncatedSVD(n_components=2, random_state=42).fit_transform(X_tf)
    plt.figure(figsize=(9, 6))
    sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=sample_df["category"], alpha=0.6, s=22, legend="brief")
    plt.title("2D SVD/PCA Projection of Complaint TF-IDF Representations")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_embedding_pca.png", dpi=150)
    plt.close()

    # Compute vocabulary & OOV stats
    vocab_counter = Counter()
    for t in df["text"]:
        vocab_counter.update(t.lower().split())

    eda_summary = {
        "total_complaints": int(len(df)),
        "duplicate_exact_texts": int(df.duplicated(subset=["text_group"]).sum()),
        "vocab_size": int(len(vocab_counter)),
        "avg_word_length": round(float(df["word_len"].mean()), 2),
        "median_word_length": float(df["word_len"].median()),
        "category_distribution": {k: int(v) for k, v in cat_counts.items()},
        "source_distribution": {k: int(v) for k, v in df["source"].value_counts().items()},
        "top_unigrams": [[w, int(c)] for w, c in uni_counts[:10]],
        "top_bigrams": [[w, int(c)] for w, c in bi_counts[:10]],
        "devanagari_font_used": font_path,
    }
    with open(metrics_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2, ensure_ascii=False)
    print("EDA complete. Figures saved to", figures_dir)
    print(json.dumps(eda_summary, indent=2))


if __name__ == "__main__":
    main()
