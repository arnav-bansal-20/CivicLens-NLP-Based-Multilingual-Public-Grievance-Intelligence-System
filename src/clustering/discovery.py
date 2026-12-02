"""Unsupervised emerging civic issue discovery: LDA, NMF, K-Means, DBSCAN, and temporal anomaly detection."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import LatentDirichletAllocation, NMF, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import Normalizer

from src.preprocessing.pipeline import ENGLISH_STOPWORDS, MultilingualPreprocessor, PreprocessingConfig

MIN_DOCS_FOR_TOPICS = 8
MIN_DOCS_FOR_TRENDS = 6

# Generic civic location/filler terms down-weighted in topic discovery so topics reflect issues, not ward names
TOPIC_NOISE_WORDS = {
    "near", "at", "attended", "resolved", "ward", "zone", "block", "stage", "sector",
    "nagar", "layout", "street", "road", "avenue", "brooklyn", "manhattan", "queens",
    "bronx", "staten", "island", "bengaluru", "bangalore", "indiranagar", "koramangala",
    "whitefield", "jayanagar", "malleshwaram", "yelahanka", "hebbal", "shivajinagar",
    "gandhi", "bus", "stop", "paas", "hai", "hain", "raha", "rahi", "din", "se", "ke", "ki", "ka", "me",
}


def compute_umass_coherence(dtm, feature_names: list[str], top_words_list: list[list[str]]) -> float:
    """Compute UMass topic coherence over document-term matrix (higher/less-negative is better)."""
    word_to_idx = {w: i for i, w in enumerate(feature_names)}
    X_bin = (dtm > 0).astype(int)
    coherences = []
    for words in top_words_list:
        idxs = [word_to_idx[w] for w in words if w in word_to_idx]
        if len(idxs) < 2:
            continue
        score = 0.0
        pairs = 0
        for i in range(1, len(idxs)):
            for j in range(i):
                wi, wj = idxs[i], idxs[j]
                d_wj = int(X_bin[:, wj].sum())
                d_wi_wj = int((X_bin[:, wi].multiply(X_bin[:, wj])).sum())
                score += np.log((d_wi_wj + 1.0) / max(d_wj, 1))
                pairs += 1
        if pairs > 0:
            coherences.append(score / pairs)
    return float(np.mean(coherences)) if coherences else 0.0


def _infer_topic_label(keywords: list[str], rep_texts: list[str] | None = None) -> str:
    joined = (" ".join(keywords) + " " + " ".join(rep_texts or [])).lower()
    if any(k in joined for k in ("wire", "streetlight", "street light", "transformer", "electrical", "electricity", "power")):
        return "Electrical & Streetlights"
    if any(k in joined for k in ("water", "pipeline", "pipe", "drinking", "tap", "heat", "hot water", "plumbing")):
        return "Water Supply & Pipelines"
    if any(k in joined for k in ("sewage", "sewer", "manhole", "drain", "swd", "storm water")):
        return "Drainage & Sewage"
    if any(k in joined for k in ("garbage", "waste", "trash", "dump", "sweeping", "unsanitary", "dirty")):
        return "Solid Waste & Sanitation"
    if any(k in joined for k in ("pothole", "footpath", "encroachment", "sidewalk", "pavement", "asphalt")):
        return "Roads & Footpaths"
    if any(k in joined for k in ("building", "construction", "illegal", "plan", "wall", "structure", "collapse")):
        return "Building & Construction"
    if any(k in joined for k in ("parking", "driveway", "traffic", "signal", "abandoned vehicle")):
        return "Parking & Traffic"
    if any(k in joined for k in ("noise", "loud", "music", "party")):
        return "Noise Nuisance"
    if any(k in joined for k in ("tree", "branch", "forest", "dog", "animal", "dengue", "mosquito")):
        return "Trees, Health & Animal Control"
    return " / ".join(w.title() for w in keywords[:3]) if keywords else "General Civic Issues"


def analyze_temporal_trends(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute time-series frequency, category spikes, and frequent vs emerging vs critical distinction."""
    if not records:
        return {
            "trend_status": "empty",
            "trend_message": "No registered complaints available for trend analysis.",
            "series": [],
            "frequent_issues": [],
            "emerging_issues": [],
            "critical_issues": [],
        }

    df = pd.DataFrame(records)
    cat_counts = df["category"].value_counts().to_dict()
    frequent_issues = [
        {"category": k, "count": int(v), "share_pct": round(100.0 * v / len(df), 1)}
        for k, v in list(cat_counts.items())[:5]
    ]

    crit_df = df[df["urgency"].isin(["Critical", "High"])]
    critical_issues = [
        {"category": k, "count": int(v)}
        for k, v in crit_df["category"].value_counts().head(5).items()
    ]

    df["ts"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df_ts = df.dropna(subset=["ts"]).sort_values("ts")

    series = []
    emerging_issues = []
    if len(df_ts) > 0:
        df_ts["day"] = df_ts["ts"].dt.strftime("%Y-%m-%d")
        daily = df_ts.groupby("day").size().reset_index(name="count")
        series = daily.to_dict(orient="records")

    if len(df_ts) < MIN_DOCS_FOR_TRENDS or df_ts["ts"].nunique() < 2:
        return {
            "trend_status": "insufficient_temporal_data",
            "trend_message": f"Insufficient temporal observations ({len(df_ts)} timestamped complaints) for statistical emerging-trend detection.",
            "series": series,
            "frequent_issues": frequent_issues,
            "emerging_issues": [],
            "critical_issues": critical_issues,
        }

    # Compare equal halves of the observed time window (or daily periods if >= 4 days)
    mid_ts = df_ts["ts"].median()
    earlier = df_ts[df_ts["ts"] <= mid_ts]
    recent = df_ts[df_ts["ts"] > mid_ts]
    if recent.empty:
        mid_idx = len(df_ts) // 2
        earlier = df_ts.iloc[:mid_idx]
        recent = df_ts.iloc[mid_idx:]

    early_cats = earlier["category"].value_counts().to_dict()
    recent_cats = recent["category"].value_counts().to_dict()
    for cat, rec_cnt in recent_cats.items():
        ear_cnt = early_cats.get(cat, 0)
        pct_change = ((rec_cnt - ear_cnt) / max(ear_cnt, 1)) * 100.0
        # Emerging requires genuine growth in the recent window (not just high static count)
        if rec_cnt >= 2 and rec_cnt > ear_cnt and pct_change >= 50.0:
            emerging_issues.append(
                {
                    "category": cat,
                    "earlier_count": int(ear_cnt),
                    "recent_count": int(rec_cnt),
                    "pct_change": round(pct_change, 1),
                    "signal": "Increasing reporting frequency",
                }
            )
    emerging_issues.sort(key=lambda x: x["pct_change"], reverse=True)

    return {
        "trend_status": "ok" if emerging_issues else "stable",
        "trend_message": None if emerging_issues else "No statistically significant emerging spikes detected in the selected window.",
        "series": series,
        "frequent_issues": frequent_issues,
        "emerging_issues": emerging_issues,
        "critical_issues": critical_issues,
    }


def run_topic_and_cluster_discovery(
    texts: list[str],
    timestamps: list[str] | None = None,
    locations: list[str] | None = None,
    complaint_ids: list[str] | None = None,
    incident_ids: list[str] | None = None,
    urgencies: list[str] | None = None,
    n_topics: int = 8,
    max_features: int = 4000,
    seed: int = 42,
    is_live: bool = False,
) -> dict[str, Any]:
    """Compare LDA, NMF, K-Means, and DBSCAN with dynamic topic count and small-dataset guards."""
    n_docs = len(texts)
    if n_docs == 0:
        return {
            "status": "empty",
            "status_message": "No registered complaints available for live analysis.",
            "min_docs_required": MIN_DOCS_FOR_TOPICS,
            "topics": [],
            "comparison": [],
            "temporal_trends": [],
            "emerging_alerts": [],
            "embedding_points": [],
        }

    distinct_count = len({t.strip().lower() for t in texts if t.strip()})
    if n_docs < MIN_DOCS_FOR_TOPICS or distinct_count < 4:
        return {
            "status": "insufficient_for_topics",
            "status_message": f"Insufficient complaints for reliable topic discovery ({n_docs} available, minimum {MIN_DOCS_FOR_TOPICS} required). Register more complaints to enable this feature.",
            "min_docs_required": MIN_DOCS_FOR_TOPICS,
            "topics": [],
            "comparison": [],
            "temporal_trends": [],
            "emerging_alerts": [],
            "embedding_points": [],
        }

    # Dynamically adapt topic count to dataset size
    if is_live:
        n_topics = min(6, max(2, distinct_count // 4))
    else:
        n_topics = min(n_topics, max(2, distinct_count // 5))

    pre = MultilingualPreprocessor(PreprocessingConfig(mode="classical", transliterate_hinglish=True, remove_stopwords=True))
    proc_texts = [pre.process(t).model_input_text or t for t in texts]

    stop_list = sorted(ENGLISH_STOPWORDS | TOPIC_NOISE_WORDS)
    min_df_val = 1 if n_docs < 40 else 2

    tfidf_vec = TfidfVectorizer(max_features=max_features, stop_words=stop_list, ngram_range=(1, 2), min_df=min_df_val)
    X_tfidf = tfidf_vec.fit_transform(proc_texts)
    tfidf_names = list(tfidf_vec.get_feature_names_out())

    count_vec = CountVectorizer(max_features=max_features, stop_words=stop_list, min_df=min_df_val)
    X_counts = count_vec.fit_transform(proc_texts)
    count_names = list(count_vec.get_feature_names_out())

    if len(tfidf_names) < 2 or len(count_names) < 2:
        return {
            "status": "insufficient_for_topics",
            "status_message": "Insufficient distinct vocabulary for reliable topic discovery.",
            "min_docs_required": MIN_DOCS_FOR_TOPICS,
            "topics": [],
            "comparison": [],
            "temporal_trends": [],
            "emerging_alerts": [],
            "embedding_points": [],
        }

    # 1. LDA
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=seed, max_iter=15)
    lda.fit(X_counts)
    lda_topics = [[count_names[i] for i in comp.argsort()[-8:][::-1]] for comp in lda.components_]
    lda_coherence = compute_umass_coherence(X_counts, count_names, lda_topics)

    # 2. NMF
    nmf = NMF(n_components=n_topics, random_state=seed, max_iter=400)
    nmf_doc_topics = nmf.fit_transform(X_tfidf)
    nmf_topics = [[tfidf_names[i] for i in comp.argsort()[-8:][::-1]] for comp in nmf.components_]
    nmf_coherence = compute_umass_coherence(X_counts, count_names, nmf_topics)

    # 3. L2-Normalized SVD + K-Means + DBSCAN
    n_comp = min(30, X_tfidf.shape[1] - 1, X_tfidf.shape[0] - 1)
    svd = TruncatedSVD(n_components=max(2, n_comp), random_state=seed)
    X_emb = Normalizer(copy=False).fit_transform(svd.fit_transform(X_tfidf))

    kmeans = KMeans(n_clusters=n_topics, random_state=seed, n_init=10)
    km_labels = kmeans.fit_predict(X_emb)
    km_sil = round(float(silhouette_score(X_emb, km_labels)), 4) if 1 < len(set(km_labels)) < n_docs else None
    km_db = round(float(davies_bouldin_score(X_emb, km_labels)), 4) if 1 < len(set(km_labels)) < n_docs else None

    min_samp = 3 if n_docs < 50 else 8
    best_db_sil = None
    best_db_db = None
    best_db_clusters = 0
    for eps in (0.12, 0.18, 0.25, 0.35):
        db = DBSCAN(eps=eps, min_samples=min_samp, metric="cosine")
        lbls = db.fit_predict(X_emb)
        valid_mask = lbls != -1
        n_clust = len(set(lbls[valid_mask]))
        if n_clust >= 2 and valid_mask.sum() > n_clust:
            sil = float(silhouette_score(X_emb[valid_mask], lbls[valid_mask]))
            dbi = float(davies_bouldin_score(X_emb[valid_mask], lbls[valid_mask]))
            if best_db_sil is None or sil > best_db_sil:
                best_db_sil = round(sil, 4)
                best_db_db = round(dbi, 4)
                best_db_clusters = n_clust

    assigned_topics = nmf_doc_topics.argmax(axis=1)
    topic_summaries = []
    for k in range(n_topics):
        idxs_k = [i for i in range(n_docs) if assigned_topics[i] == k]
        count_k = len(idxs_k)
        if count_k == 0:
            continue
        rep_texts = [texts[i] for i in idxs_k[:3]]
        cids_k = [complaint_ids[i] for i in idxs_k] if complaint_ids else []
        uniq_incs = len({incident_ids[i] for i in idxs_k if incident_ids and incident_ids[i]}) if incident_ids else count_k

        top_locs: list[dict[str, Any]] = []
        if locations is not None:
            loc_series = pd.Series([locations[i] for i in idxs_k if locations[i]])
            if not loc_series.empty:
                top_locs = [{"location": str(loc), "count": int(c)} for loc, c in loc_series.value_counts().head(3).items()]

        urg_dist = dict(Counter(urgencies[i] for i in idxs_k if urgencies and urgencies[i])) if urgencies else {}

        first_dt = most_recent_dt = None
        if timestamps is not None:
            ts_valid = pd.to_datetime([timestamps[i] for i in idxs_k if timestamps[i]], errors="coerce")
            ts_valid = ts_valid.dropna()
            if len(ts_valid) > 0:
                first_dt = ts_valid.min().isoformat()
                most_recent_dt = ts_valid.max().isoformat()

        topic_summaries.append(
            {
                "topic_id": k,
                "label": _infer_topic_label(nmf_topics[k], rep_texts),
                "keywords": nmf_topics[k],
                "document_count": count_k,
                "unique_incident_count": uniq_incs,
                "representative_texts": rep_texts,
                "complaint_ids": cids_k,
                "top_locations": top_locs,
                "urgency_distribution": urg_dist,
                "first_reported": first_dt,
                "most_recent_reported": most_recent_dt,
            }
        )

    temporal_trends = []
    emerging_alerts = []
    if timestamps is not None:
        df_t = pd.DataFrame({"ts": pd.to_datetime(timestamps, errors="coerce", utc=True), "topic": assigned_topics}).dropna(subset=["ts"])
        if not df_t.empty:
            freq = "D" if is_live else "M"
            df_t["period"] = df_t["ts"].dt.to_period(freq).astype(str)
            grouped = df_t.groupby(["period", "topic"]).size().reset_index(name="count")
            temporal_trends = grouped.to_dict(orient="records")
            periods = sorted(df_t["period"].unique())
            if len(periods) >= 3:
                latest_p = periods[-1]
                for t_sum in topic_summaries:
                    k = t_sum["topic_id"]
                    series_k = grouped[grouped["topic"] == k].set_index("period")["count"].reindex(periods, fill_value=0)
                    hist = series_k.iloc[:-1]
                    mean_h = float(hist.mean())
                    std_h = float(hist.std()) if float(hist.std()) > 0 else 1.0
                    latest_v = float(series_k.iloc[-1])
                    z = (latest_v - mean_h) / std_h
                    if z >= 1.5 and latest_v >= (2 if is_live else 5):
                        emerging_alerts.append(
                            {
                                "topic_id": k,
                                "label": t_sum["label"],
                                "keywords": t_sum["keywords"][:5],
                                "period": latest_p,
                                "count": int(latest_v),
                                "baseline_mean": round(mean_h, 2),
                                "z_score": round(z, 2),
                            }
                        )

    comparison = [
        {"method": "LDA", "n_topics": n_topics, "umass_coherence": round(lda_coherence, 4), "silhouette": None, "davies_bouldin": None},
        {"method": "NMF", "n_topics": n_topics, "umass_coherence": round(nmf_coherence, 4), "silhouette": None, "davies_bouldin": None},
        {"method": "KMeans (Norm SVD)", "n_topics": n_topics, "umass_coherence": None, "silhouette": km_sil, "davies_bouldin": km_db},
        {"method": "DBSCAN (Cosine Norm SVD)", "n_topics": best_db_clusters, "umass_coherence": None, "silhouette": best_db_sil, "davies_bouldin": best_db_db},
    ]

    label_by_id = {t["topic_id"]: t["label"] for t in topic_summaries}
    coords_2d = X_emb[:, :2]
    sample_n = min(n_docs, 500)
    viz_points = [
        {
            "x": round(float(coords_2d[i, 0]), 4),
            "y": round(float(coords_2d[i, 1]), 4),
            "topic_id": int(assigned_topics[i]),
            "topic_label": label_by_id.get(int(assigned_topics[i]), f"Topic #{assigned_topics[i]}"),
            "text_preview": texts[i][:120],
            "location": locations[i] if locations else None,
        }
        for i in range(sample_n)
    ]

    return {
        "status": "ok",
        "status_message": None,
        "min_docs_required": MIN_DOCS_FOR_TOPICS,
        "comparison": comparison,
        "topics": topic_summaries,
        "temporal_trends": temporal_trends,
        "emerging_alerts": emerging_alerts,
        "embedding_points": viz_points,
    }
