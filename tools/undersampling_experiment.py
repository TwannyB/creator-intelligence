"""Stage 1 undersampling experiment (development folds only; pre-registered 2026-12-03, approved before fitting).

Question (professor's suggestion): does removing some no-sale rows from each fold's TRAINING set improve the
Stage 1 sale vs no-sale ranking? Validation rows, the holdout and the dataset itself are never changed.

Pre-registration (fixed before any fit):
- Reference (US-A): the frozen Stage 1 reference, reproduced by re-executing the notebook cells
  (build_demo_payload.reproduce_reference asserts pooled ROC-AUC 0.627). All training rows,
  class_weight="balanced". Its re-fit scores must equal the stored reference scores.
- Undersampling levels: keep ceil(f * n_no_sale) no-sale training rows, f = 0.75 (B), 0.50 (C), 0.25 (D);
  keep every sale training row. Validation rows are never removed or resampled.
- Sampling: seeds 0-4 (all reported; none selected). For each (seed, fold) one permutation of that fold's no-sale
  training rows from np.random.default_rng([seed, fold_number]); a level keeps the first ceil(f * n) rows, so samples
  are nested (25% subset of 50% subset of 75%). Kept rows stay in their original chronological order.
- Two families on IDENTICAL sampled rows for each (level, seed, fold):
    primary  US-B/C/D: class_weight=None  (undersampling instead of weighting)
    control  US-B/C/D: class_weight="balanced" (same rows; isolates the effect of discarding data)
- Everything else frozen: TF-IDF (500, 1-2-grams), log1p + StandardScaler duration, category OneHotEncoder
  (min_frequency=5), C=1.0, max_iter=5000, default 0.5 threshold, same folds, same 285 validation rows.
  No threshold tuning, no hyperparameter search, no feature changes.
- Primary metric: pooled ROC-AUC over the 285 validation rows. Guardrails: sale precision / recall / F1.
- Credible improvement (a level passes only if ALL hold; evaluated for both families, decision on primary):
    1. mean pooled ROC-AUC across seeds >= reference + 0.02;
    2. pooled ROC-AUC above reference in >= 4 of 5 seeds, and worst seed >= reference - 0.01;
    3. seed-mean per-fold ROC-AUC above reference in >= 2 of 3 folds;
    4. seed-mean sale precision, recall and F1 each >= reference - 0.02.
- Spread across seeds is reported as mean, sample SD (ddof=1), min and max.
- Whatever the result: the reference, the demo and the holdout stay unchanged; no API calls.

Output: printed tables + data/processed/undersampling_eval_v1.json (private, gitignored; written once).
Usage:  .venv\\Scripts\\python.exe tools\\undersampling_experiment.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_demo_payload import reproduce_reference  # noqa: E402  (re-executes the frozen notebook cells)

RESULTS_PATH = ROOT / "data/processed/undersampling_eval_v1.json"
SEEDS = [0, 1, 2, 3, 4]
LEVELS = {"US-B": 0.75, "US-C": 0.50, "US-D": 0.25}
FAMILIES = {"primary": None, "control": "balanced"}          # class_weight per family
METRICS = ["roc_auc", "pr_auc", "sale_precision", "sale_recall", "sale_f1", "balanced_accuracy"]
AUC_BAR, SEED_WINS, WORST_TOL, FOLD_WINS, GUARD_TOL = 0.02, 4, 0.01, 2, 0.02
LABELS = ["no_sale", "sale"]


def fit_and_score(ns, train: pd.DataFrame, val: pd.DataFrame, class_weight):
    """Same unfitted reference pipeline; only class_weight may differ."""
    model = ns["build_stage_model"](ns["STAGE_BLOCKS"]["model_B_inputs"])
    model.set_params(classifier__class_weight=class_weight)
    cols = ns["INPUT_COLUMNS"]
    model.fit(train[cols], train["stage1_target"])
    sale_col = list(model.classes_).index("sale")
    return model.predict_proba(val[cols])[:, sale_col], model.predict(val[cols])


def pooled_report(ns, frame: pd.DataFrame) -> dict:
    out = ns["binary_report"](frame["true"].values, frame["pred"].values, frame["score"].values, LABELS)
    tn, fp, fn, tp = confusion_matrix(frame["true"], frame["pred"], labels=LABELS).ravel()
    out.update({"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)})
    for fold, part in frame.groupby("fold", sort=True):
        out[f"auc_{fold.replace(' ', '')}"] = roc_auc_score(part["true"] == "sale", part["score"])
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def main() -> None:
    warnings.filterwarnings("ignore")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    assert not RESULTS_PATH.exists(), f"{RESULTS_PATH.name} exists: this pre-registered experiment is run once"

    ns = reproduce_reference()                       # asserts pooled ROC-AUC 0.627
    dev, folds = ns["dev_df"], ns["folds"]
    dev_hash = hashlib.sha256(pd.util.hash_pandas_object(dev, index=True).values.tobytes()).hexdigest()
    holdout_ids = set(ns["holdout_df"]["id"].astype(str))
    assert len(dev) == 372 and not set(dev["id"].astype(str)) & holdout_ids
    fold_names = [f for f, _, _ in folds]

    # ---- sampling plan: one nested permutation per (seed, fold), shared by both families ----
    keep, counts = {}, []
    for k, (fold, tr_idx, va_idx) in enumerate(folds, start=1):
        tr = dev.loc[tr_idx]
        no_sale = tr.index[tr["stage1_target"] == "no_sale"].to_numpy()
        n_sale, n_no = int((tr["stage1_target"] == "sale").sum()), len(no_sale)
        va = dev.loc[va_idx]
        counts.append({"fold": fold, "level": "US-A (all)", "train_sale": n_sale, "train_no_sale": n_no,
                       "val_sale": int((va["stage1_target"] == "sale").sum()),
                       "val_no_sale": int((va["stage1_target"] == "no_sale").sum())})
        for seed in SEEDS:
            perm = np.random.default_rng([seed, k]).permutation(no_sale)
            for level, f in LEVELS.items():
                keep[(level, seed, fold)] = set(perm[: math.ceil(f * n_no)].tolist())
        for level, f in LEVELS.items():
            counts.append({"fold": fold, "level": f"{level} ({int(f * 100)}%)", "train_sale": n_sale,
                           "train_no_sale": math.ceil(f * n_no), "val_sale": counts[-1]["val_sale"],
                           "val_no_sale": counts[-1]["val_no_sale"]})
    for seed in SEEDS:                               # nesting check
        for fold in fold_names:
            assert keep[("US-D", seed, fold)] <= keep[("US-C", seed, fold)] <= keep[("US-B", seed, fold)]

    # ---- reference re-fit (must equal the stored reference scores) ----
    stored = ns["stage1_preds"]
    stored = stored[stored["recipe"] == "model_B_inputs"].reset_index(drop=True)
    ref_frames = []
    for fold, tr_idx, va_idx in folds:
        tr, va = dev.loc[tr_idx], dev.loc[va_idx]
        score, pred = fit_and_score(ns, tr, va, "balanced")
        ref_frames.append(pd.DataFrame({"fold": fold, "id": va["id"].values, "true": va["stage1_target"].values,
                                        "pred": pred, "score": score}))
    ref_preds = pd.concat(ref_frames, ignore_index=True)
    assert (ref_preds["id"].values == stored["id"].values).all()
    assert np.allclose(ref_preds["score"].values, stored["score"].values, atol=1e-12), "reference not reproduced"
    ref = pooled_report(ns, ref_preds)
    assert round(ref["roc_auc"], 3) == 0.627
    val_ids = list(ref_preds["id"])

    # ---- undersampled runs ----
    runs = []
    for family, cw in FAMILIES.items():
        for level in LEVELS:
            for seed in SEEDS:
                frames = []
                for fold, tr_idx, va_idx in folds:
                    tr, va = dev.loc[tr_idx], dev.loc[va_idx]
                    kept = keep[(level, seed, fold)]
                    sub = tr[(tr["stage1_target"] == "sale") | tr.index.isin(kept)]   # original order kept
                    assert (sub["stage1_target"] == "sale").sum() == (tr["stage1_target"] == "sale").sum()
                    assert len(sub) == (tr["stage1_target"] == "sale").sum() + len(kept)
                    score, pred = fit_and_score(ns, sub, va, cw)
                    frames.append(pd.DataFrame({"fold": fold, "id": va["id"].values,
                                                "true": va["stage1_target"].values, "pred": pred, "score": score}))
                preds = pd.concat(frames, ignore_index=True)
                assert list(preds["id"]) == val_ids                 # identical 285 validation rows
                runs.append({"family": family, "level": level, "seed": seed, **pooled_report(ns, preds)})
    runs_df = pd.DataFrame(runs)
    after_hash = hashlib.sha256(pd.util.hash_pandas_object(dev, index=True).values.tobytes()).hexdigest()
    assert after_hash == dev_hash, "development data changed"

    # ---- summaries and pre-registered criteria ----
    fold_cols = [f"auc_{f.replace(' ', '')}" for f in fold_names]
    summary, verdicts = [], []
    for (family, level), g in runs_df.groupby(["family", "level"], sort=False):
        row = {"family": family, "level": level}
        for m in METRICS + fold_cols + ["TN", "FP", "FN", "TP"]:
            row.update({f"{m}_mean": g[m].mean(), f"{m}_sd": g[m].std(ddof=1), f"{m}_min": g[m].min(),
                        f"{m}_max": g[m].max()})
        summary.append(row)
        auc = g["roc_auc"]
        c1 = auc.mean() >= ref["roc_auc"] + AUC_BAR
        c2 = int((auc > ref["roc_auc"]).sum()) >= SEED_WINS and auc.min() >= ref["roc_auc"] - WORST_TOL
        fold_wins = int(sum(g[c].mean() > ref[c] for c in fold_cols))
        c3 = fold_wins >= FOLD_WINS
        c4 = all(g[m].mean() >= ref[m] - GUARD_TOL for m in ["sale_precision", "sale_recall", "sale_f1"])
        verdicts.append({"family": family, "level": level,
                         "d_auc_mean": auc.mean() - ref["roc_auc"], "seeds_above_ref": int((auc > ref["roc_auc"]).sum()),
                         "worst_seed_d_auc": auc.min() - ref["roc_auc"], "folds_above_ref": fold_wins,
                         "d_precision": g["sale_precision"].mean() - ref["sale_precision"],
                         "d_recall": g["sale_recall"].mean() - ref["sale_recall"],
                         "d_f1": g["sale_f1"].mean() - ref["sale_f1"],
                         "c1_auc_bar": bool(c1), "c2_seeds": bool(c2), "c3_folds": bool(c3), "c4_guardrails": bool(c4),
                         "PASS": bool(c1 and c2 and c3 and c4)})
    summary_df, verdict_df = pd.DataFrame(summary), pd.DataFrame(verdicts)

    # ---- print ----
    pd.set_option("display.width", 200)
    print("\n=== Training/validation class counts per fold (validation never changes) ===")
    print(pd.DataFrame(counts).to_string(index=False))
    print("\n=== Reference US-A (all rows, balanced) ===")
    print(pd.Series({k: ref[k] for k in METRICS + fold_cols + ["TN", "FP", "FN", "TP"]}).round(3).to_string())
    show = ["roc_auc", "pr_auc", "sale_precision", "sale_recall", "sale_f1", "balanced_accuracy"] + fold_cols \
        + ["TN", "FP", "FN", "TP"]
    for family in FAMILIES:
        print(f"\n=== {family.upper()} family, every seed ===")
        print(runs_df[runs_df["family"] == family][["level", "seed"] + show].round(3).to_string(index=False))
        print(f"\n=== {family.upper()} family, mean ± SD [min, max] across 5 seeds ===")
        s = summary_df[summary_df["family"] == family]
        for _, r in s.iterrows():
            print(f"{r['level']}: " + " | ".join(
                f"{m} {r[m + '_mean']:.3f}±{r[m + '_sd']:.3f} [{r[m + '_min']:.3f},{r[m + '_max']:.3f}]"
                for m in METRICS))
            print(f"       per-fold AUC means: " + ", ".join(f"{c} {r[c + '_mean']:.3f}" for c in fold_cols)
                  + f" | mean confusion TN {r['TN_mean']:.1f} FP {r['FP_mean']:.1f} FN {r['FN_mean']:.1f} TP {r['TP_mean']:.1f}")
    print("\n=== Pre-registered criteria (decision on PRIMARY; control is diagnostic) ===")
    print(verdict_df.round(3).to_string(index=False))

    RESULTS_PATH.write_text(json.dumps({
        "experiment": "stage1_undersampling_v1", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "holdout_used": False, "api_calls": 0, "seeds": SEEDS, "levels": LEVELS,
        "families": {k: str(v) for k, v in FAMILIES.items()},
        "criteria": {"auc_bar": AUC_BAR, "seed_wins": SEED_WINS, "worst_seed_tol": WORST_TOL,
                     "fold_wins": FOLD_WINS, "guardrail_tol": GUARD_TOL},
        "class_counts": counts, "reference": ref, "runs": runs, "summary": summary, "verdicts": verdicts,
    }, indent=2, default=float), encoding="utf-8")
    print(f"\nwrote {RESULTS_PATH.relative_to(ROOT)} (private, gitignored)")


if __name__ == "__main__":
    main()
