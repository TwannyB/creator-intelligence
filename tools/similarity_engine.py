"""Historical-similarity engine (prototype v1): retrieve comparable earlier videos from pre-publication inputs only.

Design (approved 2026-11-27):
- Selection inputs are ONLY: caption (video_description), duration and inf_product_category. post_datetime is used
  only to decide which videos are eligible (chronology), never as a similarity feature.
- Outcomes are structurally separated from selection: `retrieve` accepts only a frame with exactly
  SELECTION_COLUMNS and refuses any outcome, engagement or post-publication column. Outcomes are joined by id only
  in `summarize_outcomes`, after the neighbor list is fixed.
- Chronology (retrieval): a query sees only videos posted at least KNOWN_OUTCOME_DAYS (30) days before it (their
  outcome was already known), never itself. The TF-IDF vocabulary is fitted on that eligible index only.
- Similarity = weighted sum of three per-family similarities, each in [0, 1], so a weight is the maximum share of
  similarity that family can contribute:
      text     cosine of L2-normalized TF-IDF vectors (non-negative, so in [0, 1]; 0 if a caption is empty)
      category 1 if the same inf_product_category, else 0
      duration exp(-|log1p(d_q) - log1p(d_n)|)   (1 = same length, ~0.5 at 2x longer or shorter; nothing fitted)
  R1 = text 0.5 / category 0.3 / duration 0.2 (primary; also the KNN-classifier distance as 1 - similarity).
  R2 = same-category candidates only, then text 0.7 / duration 0.3; falls back to R1 when fewer than K
       same-category videos are eligible (retrieval only).
  These weights are fixed for the prototype and are not tuned on outcomes.

Usage:  .venv\\Scripts\\python.exe tools\\similarity_engine.py --self-test
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

SELECTION_COLUMNS = ["id", "post_datetime", "video_description", "duration", "inf_product_category"]
FORBIDDEN_WORDS = ("order", "sale", "gmv", "commission", "view", "like", "comment", "share", "tier", "target",
                   "refund", "items", "made_", "gt_", "audit", "v1_", "v2_", "hook", "face", "price", "demo")
TFIDF_PARAMS = {"max_features": 500, "ngram_range": (1, 2)}          # same as the Stage 1 reference text block
KNOWN_OUTCOME_DAYS = 30
R1 = {"text": 0.5, "category": 0.3, "duration": 0.2}
R2 = {"text": 0.7, "duration": 0.3}
CONFIGS = {"R1": R1, "R2": R2}


def check_selection_frame(df: pd.DataFrame) -> None:
    """Selection may see only the five allowed columns: no outcomes, engagement, labels or content features."""
    assert list(df.columns) == SELECTION_COLUMNS, f"selection frame must have exactly {SELECTION_COLUMNS}"
    assert not any(w in c.lower() for c in df.columns for w in FORBIDDEN_WORDS if c not in SELECTION_COLUMNS)
    assert df["id"].is_unique


def fill_caption(captions: pd.Series) -> pd.Series:
    return captions.fillna("").astype(str)


def fit_vectorizer(index_df: pd.DataFrame) -> TfidfVectorizer:
    """TF-IDF fitted on the eligible index only (never on the query or on later videos)."""
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    vec.fit(fill_caption(index_df["video_description"]))
    return vec


def component_similarities(q_df: pd.DataFrame, idx_df: pd.DataFrame, vec: TfidfVectorizer) -> dict:
    """Per-family similarity matrices (n_query x n_index), each in [0, 1]."""
    tq = vec.transform(fill_caption(q_df["video_description"]))
    ti = vec.transform(fill_caption(idx_df["video_description"]))
    text = np.asarray((tq @ ti.T).todense()).clip(0.0, 1.0)              # rows are L2-normalized -> cosine
    cat = (q_df["inf_product_category"].astype(str).to_numpy()[:, None]
           == idx_df["inf_product_category"].astype(str).to_numpy()[None, :]).astype(float)
    lq = np.log1p(q_df["duration"].astype(float).to_numpy())[:, None]
    li = np.log1p(idx_df["duration"].astype(float).to_numpy())[None, :]
    dur = np.exp(-np.abs(lq - li))
    return {"text": text, "category": cat, "duration": dur}


def combine(components: dict, weights: dict) -> np.ndarray:
    assert math.isclose(sum(weights.values()), 1.0), weights
    return sum(w * components[k] for k, w in weights.items())


def knn_distance(train_df: pd.DataFrame, query_df: pd.DataFrame) -> np.ndarray:
    """R1 distance (1 - similarity) for the KNN classifier; TF-IDF fitted on the training rows only."""
    check_selection_frame(train_df)
    check_selection_frame(query_df)
    vec = fit_vectorizer(train_df)
    return (1.0 - combine(component_similarities(query_df, train_df, vec), R1)).clip(0.0, 1.0)


def eligible_index(query: pd.Series, history: pd.DataFrame, gap_days: int = KNOWN_OUTCOME_DAYS) -> pd.DataFrame:
    """Videos posted at least gap_days before the query (outcome already known), excluding the query itself."""
    cutoff = query["post_datetime"] - pd.Timedelta(days=gap_days)
    return history[(history["post_datetime"] <= cutoff) & (history["id"] != query["id"])]


def retrieve(query_id: str, history: pd.DataFrame, k: int, config: str = "R1",
             gap_days: int = KNOWN_OUTCOME_DAYS) -> dict:
    """Top-k earlier comparables for one query. Sees selection columns only; returns ids and similarity parts.

    Result: {"status": "ok" | "insufficient history", "mode": "R1" | "R2" | "R2->R1 fallback",
             "n_eligible": int, "neighbors": DataFrame(rank, id, similarity, text, category, duration,
             days_before)}."""
    check_selection_frame(history)
    query = history.loc[history["id"] == query_id].iloc[0]
    index = eligible_index(query, history, gap_days)
    out = {"query_id": query_id, "config": config, "k": k, "n_eligible": len(index)}
    if len(index) < k:
        return {**out, "status": "insufficient history", "mode": config, "neighbors": pd.DataFrame()}
    mode, weights, cand = "R1", R1, index
    if config == "R2":
        same = index[index["inf_product_category"].astype(str) == str(query["inf_product_category"])]
        if len(same) >= k:
            mode, weights, cand = "R2", R2, same
        else:
            mode = "R2->R1 fallback"
    vec = fit_vectorizer(index)                                 # vocabulary from the eligible index only
    comp = component_similarities(query.to_frame().T, cand, vec)
    sim = combine(comp, weights)[0]
    order = np.lexsort((cand["id"].to_numpy(), -sim))[:k]       # highest similarity; ties broken by id
    nb = pd.DataFrame({"rank": np.arange(1, len(order) + 1), "id": cand["id"].to_numpy()[order],
                       "similarity": sim[order], "text": comp["text"][0][order],
                       "category": comp["category"][0][order], "duration": comp["duration"][0][order],
                       "days_before": ((pd.Timestamp(query["post_datetime"]) - cand["post_datetime"].iloc[order])
                                       .dt.total_seconds() / 86400).to_numpy()})
    return {**out, "status": "ok", "mode": mode, "neighbors": nb}


def summarize_outcomes(neighbor_ids: list, outcomes: pd.DataFrame) -> dict:
    """Descriptive outcomes of already-selected neighbors. `outcomes` is indexed by id with made_sale, orders."""
    o = outcomes.loc[list(neighbor_ids)]
    orders = o["orders"].astype(float).to_numpy()
    sold = orders[o["made_sale"].to_numpy(dtype=bool)]
    return {"n": len(o), "n_sold": int(o["made_sale"].sum()), "sale_rate": float(o["made_sale"].mean()),
            "median_orders": float(np.median(orders)), "q1_orders": float(np.percentile(orders, 25)),
            "q3_orders": float(np.percentile(orders, 75)), "min_orders": float(orders.min()),
            "max_orders": float(orders.max()),
            "median_orders_among_sold": float(np.median(sold)) if len(sold) else float("nan")}


def self_test() -> None:
    t0 = pd.Timestamp("2025-06-01")
    hist = pd.DataFrame({
        "id": ["a", "b", "c", "d", "e", "q", "f"],
        "post_datetime": [t0, t0 + pd.Timedelta(days=1), t0 + pd.Timedelta(days=2), t0 + pd.Timedelta(days=3),
                          t0 + pd.Timedelta(days=50), t0 + pd.Timedelta(days=60), t0 + pd.Timedelta(days=90)],
        "video_description": ["best cologne ever smells amazing", "ab machine workout core", "cologne smells amazing",
                              None, "cologne smells amazing brand new", "cologne smells amazing", "cologne"],
        "duration": [20, 30, 20, 25, 20, 20, 20],
        "inf_product_category": ["fragrance", "fitness_equipment", "fragrance", "fragrance", "fragrance",
                                 "fragrance", "fragrance"],
    })
    check_selection_frame(hist)
    try:                                                        # outcome columns are refused
        check_selection_frame(hist.assign(unique_orders=0))
        raise AssertionError("outcome column accepted")
    except AssertionError as e:
        assert "outcome column accepted" not in str(e)
    r = retrieve("q", hist, k=3, config="R1")
    ids = set(r["neighbors"]["id"])
    assert r["status"] == "ok" and r["n_eligible"] == 4, r      # a,b,c,d only: e is < 30 days, f is later, q itself
    assert not ids & {"q", "e", "f"}
    assert (r["neighbors"]["days_before"] >= 30).all()
    assert r["neighbors"]["id"].iloc[0] == "c"                  # identical caption + category + duration
    assert math.isclose(r["neighbors"]["similarity"].iloc[0], 1.0)
    assert ((r["neighbors"]["similarity"] >= 0) & (r["neighbors"]["similarity"] <= 1)).all()
    d = r["neighbors"].set_index("id")
    if "d" in d.index:                                          # empty caption -> text similarity 0
        assert d.loc["d", "text"] == 0.0
    assert retrieve("q", hist, k=5)["status"] == "insufficient history"
    r2 = retrieve("q", hist, k=3, config="R2")                  # 3 same-category eligible (a, c, d) -> R2
    assert r2["mode"] == "R2" and set(r2["neighbors"]["id"]) <= {"a", "c", "d"}
    assert retrieve("q", hist, k=4, config="R2")["mode"] == "R2->R1 fallback"
    vec = fit_vectorizer(eligible_index(hist[hist["id"] == "q"].iloc[0], hist))
    assert "brand" not in vec.vocabulary_                       # a word only in a later video is not in the vocabulary
    dist = knn_distance(hist.iloc[:4], hist.iloc[[5]])
    assert dist.shape == (1, 4) and dist.min() >= 0 and math.isclose(dist[0, 2], 0.0, abs_tol=1e-12)
    out = pd.DataFrame({"made_sale": [True, False, True], "orders": [3, 0, 1]}, index=["a", "b", "c"])
    s = summarize_outcomes(["a", "b", "c"], out)
    assert s["n_sold"] == 2 and math.isclose(s["sale_rate"], 2 / 3) and s["median_orders"] == 1
    assert s["median_orders_among_sold"] == 2 and s["min_orders"] == 0 and s["max_orders"] == 3
    for w in CONFIGS.values():
        assert math.isclose(sum(w.values()), 1.0)
    print("similarity_engine self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.parse_args()
    self_test()
