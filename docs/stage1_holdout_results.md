# Stage 1 final held-out evaluation (locked)

Status: **run once on 2026-12-08 under a pre-registration written before scoring. Locked.** The holdout is now
considered spent. Code and full pre-registration: [`tools/holdout_evaluation.py`](../tools/holdout_evaluation.py)
(docstring). Private per-video results: `data/processed/stage1_holdout_eval_v1.json` (gitignored). The script refuses
to run again while that file exists.

## Prior-exposure caveat

This is a **final held-out evaluation with a prior-exposure caveat**, not a perfectly untouched test:
- the same 93-video period was evaluated once before, for the three-class Model B, which has the same inputs;
- that result (Model B missed the high tier) influenced the later move to the two-stage / Stage 1 formulation;
- the Stage 1 sale-vs-no-sale ranking itself had never been computed on this period.

## Design (frozen before scoring)

- **Train:** all 372 mature development videos (65 sales).
- **Evaluate:** all 93 mature holdout videos, posted 2026-05-27 to 2026-10-22 (12 sales, rate 0.129).
- **Model:** the frozen Stage 1 reference, unchanged:
  - caption TF-IDF (500 terms, 1–2-grams);
  - `log1p(duration)`, then `StandardScaler`;
  - `inf_product_category` one-hot (`min_frequency=5`);
  - `LogisticRegression(class_weight="balanced", C=1.0)`, threshold 0.5.
- **Primary metric:** ROC-AUC, with a 95% percentile bootstrap interval (2,000 resamples, seed 20261208).
- **Reading rule:**
  - "supported" if the lower bound > 0.50;
  - "above chance but inconclusive" if ROC-AUC > 0.50 and the lower bound ≤ 0.50;
  - otherwise "no held-out signal".

## Results

| metric | held-out (93 videos) | development (context) |
|---|---|---|
| **ROC-AUC** | **0.601** (95% CI 0.402–0.796) | 0.627 (pooled out-of-fold) |
| PR-AUC | 0.202 (95% CI 0.100–0.424); sale rate 0.129 | 0.241; sale rate 0.165 |
| sale precision / recall / F1 | 0.214 / 0.250 / 0.231 | 0.247 / 0.468 / 0.324 |
| no-sale precision / recall | 0.886 / 0.864 | |
| balanced accuracy | 0.557 | 0.593 |
| accuracy | 0.785 | |
| confusion (TN / FP / FN / TP) | 70 / 11 / 9 / 3 | |

| baseline (same 93 videos) | ROC-AUC | PR-AUC | other |
|---|---|---|---|
| random ranking | 0.500 | 0.129 | |
| always "no_sale" | — | — | accuracy 0.871, balanced accuracy 0.500, sale recall 0 |
| **category base rate** (development sale rate by category) | **0.645** | 0.191 | |

**Pre-registered reading: above chance but inconclusive.**

## Interpretation

- **The point estimate (0.601) is close to the development estimate (0.627),** so there is no sign of a collapse.
- **But 12 sales make it very uncertain.** The interval runs from 0.40 to 0.80 and includes 0.5, so the held-out
  period alone can't show that the model ranks better than chance.
- **The simple category base rate ranked this period better (0.645) than the full model (0.601).** On held-out data,
  the caption and duration parts have not shown value beyond product category. The difference is well inside the
  uncertainty, but it is the honest comparison to report.
- **Threshold metrics are weak:**
  - 3 of the 12 sales were caught (recall 0.25);
  - 14 videos were flagged and 3 of them sold (precision 0.21);
  - always predicting "no sale" has higher raw accuracy (0.871), which is the class-imbalance trap.

## Decision

- **Nothing was tuned or changed** after this result: the recipe, threshold and features stay frozen.
- **The holdout is spent.** As approved before the run, the production artifact refits the same frozen recipe on all
  465 mature labeled videos (development + holdout). No immature videos and no post-publication engagement are used.
- **The product must present the score as a weak ranking signal.** It should cite both numbers (development 0.627,
  held-out 0.601 with an interval that includes chance) and must never present it as expected sales.
- **Future evaluation must be prospective:** score drafts before posting and compare with their sales after 30 days.
