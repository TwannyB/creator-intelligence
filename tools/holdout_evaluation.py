"""Final held-out evaluation of the frozen Stage 1 reference (pre-registered 2026-12-08, run once).

PRE-REGISTRATION (written before the holdout is scored; nothing below may change after the run)

Data
- Train: the 372 mature development videos (mature_split == "train"), all of them.
- Evaluate: the 93 mature holdout videos (mature_split == "test"), posted 2026-05-27 to 2026-10-22, every one of them.
- Target: stage1_target = "no_sale" if performance_tier == "low" else "sale" (same definition as development).
- Prior-exposure caveat: this period was evaluated once before, for the three-class Model B (same inputs), and that
  result influenced the later project direction (the move to the two-stage / Stage 1 formulation). The Stage 1
  sale-vs-no-sale ranking itself has never been computed on it. This is therefore a final held-out evaluation with a
  prior-exposure caveat, not a perfectly untouched test.

Model (frozen; identical to the development reference)
- build_stage_model(STAGE_BLOCKS["model_B_inputs"]) from the notebook cells re-executed by
  build_demo_payload.reproduce_reference() (which asserts the development pooled ROC-AUC is 0.627):
  caption TF-IDF (500, 1-2-grams) + log1p(duration) -> StandardScaler + inf_product_category OneHotEncoder
  (min_frequency=5), LogisticRegression(class_weight="balanced", C=1.0, max_iter=5000). Threshold 0.5 (predict()).

Reported (all of them, whatever the outcome)
- Primary: ROC-AUC, with a 95% percentile bootstrap interval (2000 resamples of the 93 rows with replacement,
  numpy default_rng(20261208); resamples containing only one class are skipped and counted).
- PR-AUC (with the same bootstrap), compared with the holdout sale rate.
- Sale precision, recall, F1; no-sale precision/recall; balanced accuracy; accuracy; confusion matrix.
- Baselines on the same 93 rows: random ranking (ROC-AUC 0.5, PR-AUC = sale rate); always "no_sale";
  category base rate (each video scored by its category's development sale rate; a category absent from
  development gets the overall development rate).
- Development reference (0.627 pooled out-of-fold) shown for context only.

Reading rule (fixed now)
- "held-out signal supported": bootstrap lower bound > 0.50.
- "above chance but inconclusive": ROC-AUC > 0.50 and lower bound <= 0.50.
- "no held-out signal": ROC-AUC <= 0.50.
- Whatever the result: the recipe, threshold and features are NOT changed, nothing is tuned, and the result is
  documented as-is in docs/stage1_holdout_results.md. Afterwards the holdout is considered spent.

Output: printed results + data/processed/stage1_holdout_eval_v1.json (private, gitignored: per-video ids, labels
and scores, needed later for the time-respecting score comparison pool). The script refuses to run if it exists.
No API calls.
Usage:  .venv\\Scripts\\python.exe tools\\holdout_evaluation.py
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_demo_payload import reproduce_reference  # noqa: E402

RESULTS_PATH = ROOT / "data/processed/stage1_holdout_eval_v1.json"
BOOT_N, BOOT_SEED = 2000, 20261208
LABELS = ["no_sale", "sale"]


def bootstrap(y_sale: np.ndarray, score: np.ndarray, metric) -> tuple:
    rng = np.random.default_rng(BOOT_SEED)
    vals, skipped = [], 0
    n = len(y_sale)
    for _ in range(BOOT_N):
        idx = rng.integers(0, n, n)
        if y_sale[idx].min() == y_sale[idx].max():
            skipped += 1
            continue
        vals.append(metric(y_sale[idx], score[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), skipped


def main() -> None:
    warnings.filterwarnings("ignore")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    assert not RESULTS_PATH.exists(), f"{RESULTS_PATH.name} exists: the held-out evaluation is run once"

    ns = reproduce_reference()                                   # asserts development pooled ROC-AUC 0.627
    dev, hold = ns["dev_df"].copy(), ns["holdout_df"].copy()
    hold["stage1_target"] = np.where(hold["performance_tier"] == "low", "no_sale", "sale")
    assert len(dev) == 372 and len(hold) == 93
    assert not set(dev["id"].astype(str)) & set(hold["id"].astype(str))
    assert dev["post_datetime"].max() <= hold["post_datetime"].min()
    cols = ns["INPUT_COLUMNS"]

    model = ns["build_stage_model"](ns["STAGE_BLOCKS"]["model_B_inputs"]).fit(dev[cols], dev["stage1_target"])
    sale_col = list(model.classes_).index("sale")
    score = model.predict_proba(hold[cols])[:, sale_col]
    pred = model.predict(hold[cols])
    y = hold["stage1_target"].values
    y_sale = (y == "sale").astype(int)

    rep = ns["binary_report"](y, pred, score, LABELS)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=LABELS).ravel()
    auc_lo, auc_hi, auc_skip = bootstrap(y_sale, score, roc_auc_score)
    pr_lo, pr_hi, _ = bootstrap(y_sale, score, average_precision_score)

    dev_rate = (dev["stage1_target"] == "sale").groupby(dev["inf_product_category"]).mean()
    overall = float((dev["stage1_target"] == "sale").mean())
    cat_score = hold["inf_product_category"].map(dev_rate).fillna(overall).to_numpy(dtype=float)
    base = {
        "random": {"roc_auc": 0.5, "pr_auc": float(y_sale.mean())},
        "always_no_sale": {"accuracy": float((y == "no_sale").mean()), "balanced_accuracy": 0.5,
                           "sale_recall": 0.0},
        "category_base_rate": {"roc_auc": float(roc_auc_score(y_sale, cat_score)),
                               "pr_auc": float(average_precision_score(y_sale, cat_score))},
    }
    auc = float(rep["roc_auc"])
    reading = ("held-out signal supported" if auc_lo > 0.5 else
               "above chance but inconclusive" if auc > 0.5 else "no held-out signal")

    print(f"\nHeld-out: {len(hold)} videos, {int(y_sale.sum())} sales (rate {y_sale.mean():.3f}), "
          f"{hold['post_datetime'].min().date()} to {hold['post_datetime'].max().date()}; trained on {len(dev)} "
          f"development videos ({int((dev['stage1_target'] == 'sale').sum())} sales)")
    print(f"ROC-AUC {auc:.3f}  95% bootstrap CI [{auc_lo:.3f}, {auc_hi:.3f}]  ({auc_skip} one-class resamples skipped)")
    print(f"PR-AUC  {rep['pr_auc']:.3f}  95% CI [{pr_lo:.3f}, {pr_hi:.3f}]  (sale rate {y_sale.mean():.3f})")
    for k in ["sale_precision", "sale_recall", "sale_f1", "no_sale_precision", "no_sale_recall",
              "balanced_accuracy", "accuracy"]:
        print(f"{k:18s} {rep[k]:.3f}")
    print(f"confusion  TN {tn}  FP {fp}  FN {fn}  TP {tp}")
    print("baselines:", json.dumps(base))
    print(f"development reference (context): pooled out-of-fold ROC-AUC 0.627")
    print(f"READING (pre-registered rule): {reading}")

    RESULTS_PATH.write_text(json.dumps({
        "experiment": "stage1_holdout_eval_v1", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prior_exposure_caveat": "period evaluated once earlier for three-class Model B (same inputs); "
                                 "that result influenced the later project direction",
        "n_train": len(dev), "n_holdout": len(hold), "n_holdout_sales": int(y_sale.sum()),
        "metrics": {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in rep.items()},
        "roc_auc_ci95": [auc_lo, auc_hi], "pr_auc_ci95": [pr_lo, pr_hi], "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED,
                                                                                      "skipped": auc_skip},
        "confusion": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "baselines": base, "reading": reading,
        "per_video": {"id": hold["id"].astype(str).tolist(), "true": y.tolist(), "score": score.tolist()},
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {RESULTS_PATH.relative_to(ROOT)} (private, gitignored)")


if __name__ == "__main__":
    main()
