"""Train the Stage 1 production artifact (frozen recipe) on all 465 mature labeled videos.

Runs only after the final held-out evaluation is documented (docs/stage1_holdout_results.md); the holdout is spent.

What it does (no tuning, no API calls):
1. Re-executes the frozen notebook cells (build_demo_payload.reproduce_reference asserts development ROC-AUC 0.627).
2. Equivalence check: the production pipeline is fitted on only the three columns the recipe uses
   (video_description, duration, inf_product_category). Fitting that way on each development fold's training rows,
   and on the 372 development rows for the holdout, must reproduce the stored out-of-fold scores and the locked
   held-out scores exactly, so the column subset changes nothing.
3. Fits the frozen recipe on all 465 mature videos (372 development + 93 holdout). Never immature videos or
   post-publication engagement.
4. Freezes the time-respecting score comparison pool: the 285 expanding-window development out-of-fold scores plus the
   93 held-out scores (model trained on the 372 earlier videos). Every pool score comes from a model trained only on
   videos posted before the scored video. Per-source score distributions are printed and stored.
5. Saves data/models/stage1_production_v1.joblib (+ _meta.json); private, gitignored (the TF-IDF vocabulary comes
   from private captions). Refuses to overwrite an existing artifact.

Usage:  .venv\\Scripts\\python.exe tools\\train_production_model.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_demo_payload import reproduce_reference  # noqa: E402

MODEL_DIR = ROOT / "data/models"
ARTIFACT = MODEL_DIR / "stage1_production_v1.joblib"
META = MODEL_DIR / "stage1_production_v1_meta.json"
HOLDOUT_RESULTS = ROOT / "data/processed/stage1_holdout_eval_v1.json"
COLUMNS_SIDECAR = ROOT / "data/processed/shop_videos_modeling_columns.json"
PROD_COLUMNS = ["video_description", "duration", "inf_product_category"]


def stage1(df: pd.DataFrame) -> pd.Series:
    return pd.Series(np.where(df["performance_tier"] == "low", "no_sale", "sale"), index=df.index)


def main() -> None:
    warnings.filterwarnings("ignore")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    assert not ARTIFACT.exists(), f"{ARTIFACT.name} exists; the production artifact is not overwritten"
    assert HOLDOUT_RESULTS.exists(), "the final held-out evaluation must be run and locked first"
    holdout_res = json.loads(HOLDOUT_RESULTS.read_text(encoding="utf-8"))

    ns = reproduce_reference()
    # Point the frozen text block at the importable copy of the notebook's own fill_caption (needed for pickling).
    import stage1_recipe
    fill_step = ns["FEATURE_BLOCKS"]["text"][0].steps[0][1]
    assert fill_step.func.__name__ == "fill_caption"
    fill_step.func = stage1_recipe.fill_caption
    build = lambda: ns["build_stage_model"](ns["STAGE_BLOCKS"]["model_B_inputs"])   # noqa: E731
    dev, hold = ns["dev_df"].copy(), ns["holdout_df"].copy()
    dev["stage1_target"], hold["stage1_target"] = stage1(dev), stage1(hold)
    assert (dev["stage1_target"] == ns["dev_df"]["stage1_target"]).all()

    # ---- 2. equivalence of the three-column fit ----
    stored = ns["stage1_preds"]
    stored = stored[stored["recipe"] == "model_B_inputs"].reset_index(drop=True)
    oof = []
    for fold, tr_idx, va_idx in ns["folds"]:
        tr, va = dev.loc[tr_idx], dev.loc[va_idx]
        m = build().fit(tr[PROD_COLUMNS], tr["stage1_target"])
        oof.append(pd.DataFrame({"fold": fold, "id": va["id"].astype(str).values,
                                 "score": m.predict_proba(va[PROD_COLUMNS])[:, list(m.classes_).index("sale")]}))
    oof = pd.concat(oof, ignore_index=True)
    assert list(oof["id"]) == list(stored["id"].astype(str)), "fold order differs"
    assert np.allclose(oof["score"], stored["score"], atol=1e-12), "3-column fit does not reproduce the OOF scores"
    m = build().fit(dev[PROD_COLUMNS], dev["stage1_target"])
    hold_score = m.predict_proba(hold[PROD_COLUMNS])[:, list(m.classes_).index("sale")]
    assert list(hold["id"].astype(str)) == holdout_res["per_video"]["id"]
    assert np.allclose(hold_score, holdout_res["per_video"]["score"], atol=1e-12), "held-out scores not reproduced"
    print("equivalence: 3-column fit reproduces 285 OOF scores and 93 held-out scores exactly")

    # ---- 3. production fit on all 465 mature videos ----
    train = pd.concat([dev, hold], ignore_index=True)
    assert len(train) == 465 and train["id"].is_unique
    model = build().fit(train[PROD_COLUMNS], train["stage1_target"])
    assert list(model.classes_) == ["no_sale", "sale"]

    # ---- 4. time-respecting comparison pool ----
    pool = pd.concat([oof[["fold", "score"]].rename(columns={"fold": "source"}),
                      pd.DataFrame({"source": "held-out (trained on 372)", "score": hold_score})], ignore_index=True)
    n_train_by_source = {"fold 1": 87, "fold 2": 201, "fold 3": 297, "held-out (trained on 372)": 372}
    dist = pool.groupby("source", sort=False)["score"].describe(percentiles=[0.25, 0.5, 0.75])[
        ["count", "mean", "25%", "50%", "75%", "min", "max"]]
    print("\nComparison pool by source (each score from a model trained only on earlier videos):")
    print(dist.round(3).to_string())
    print(f"pool total: {len(pool)} scores")

    sidecar = json.loads(COLUMNS_SIDECAR.read_text(encoding="utf-8"))
    id_hash = hashlib.sha256("\n".join(f"{i}:{t}" for i, t in sorted(zip(train["id"].astype(str),
                                                                           train["stage1_target"]))).encode()).hexdigest()
    meta = {
        "artifact": "stage1_production_v1", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "recipe": "caption TF-IDF (500, 1-2-grams) + log1p(duration)->StandardScaler + inf_product_category one-hot "
                  "(min_frequency=5); LogisticRegression(class_weight='balanced', C=1.0, max_iter=5000)",
        "input_columns": PROD_COLUMNS, "classes": list(model.classes_),
        "training": {"n": len(train), "n_sales": int((train["stage1_target"] == "sale").sum()),
                     "posted_from": str(train["post_datetime"].min().date()),
                     "posted_to": str(train["post_datetime"].max().date()),
                     "rows": "all 465 mature labeled videos (372 development + 93 spent holdout); no immature videos, "
                             "no engagement", "id_target_sha256": id_hash},
        "evaluation": {"development_pooled_oof_roc_auc": 0.627,
                       "heldout_roc_auc": holdout_res["metrics"]["roc_auc"],
                       "heldout_roc_auc_ci95": holdout_res["roc_auc_ci95"], "heldout_reading": holdout_res["reading"],
                       "heldout_category_base_rate_roc_auc": holdout_res["baselines"]["category_base_rate"]["roc_auc"]},
        "comparison_pool": {"n": len(pool), "definition": "285 expanding-window development out-of-fold scores + 93 "
                            "held-out scores; each from a model trained only on earlier videos",
                            "n_train_by_source": n_train_by_source,
                            "by_source": dist.round(4).reset_index().to_dict(orient="records")},
        "category_counts": train["inf_product_category"].value_counts().to_dict(),
        "duration_range_s": [float(train["duration"].min()), float(train["duration"].max())],
        "order_data_end": sidecar["order_data_end"], "maturity_cutoff": sidecar["maturity_cutoff"],
        "sklearn_version": sklearn.__version__,
        "fill_caption_source_sha256": stage1_recipe.FILL_CAPTION_SOURCE_SHA256,
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = ARTIFACT.with_suffix(".joblib.tmp")                       # atomic save: no partial artifact on failure
    joblib.dump({"model": model, "pool_scores": pool["score"].to_numpy(), "pool_sources": pool["source"].tolist(),
                 "meta": meta}, tmp)
    check = joblib.load(tmp)["model"]                               # reload and re-score before publishing it
    assert np.allclose(check.predict_proba(train[PROD_COLUMNS]), model.predict_proba(train[PROD_COLUMNS]))
    tmp.replace(ARTIFACT)
    META.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"\nproduction fit: {meta['training']['n']} videos ({meta['training']['n_sales']} sales), "
          f"{meta['training']['posted_from']} to {meta['training']['posted_to']}")
    print(f"wrote {ARTIFACT.relative_to(ROOT)} and {META.name} (private, gitignored)")


if __name__ == "__main__":
    main()
