# Stage 1 undersampling experiment (final)

Status: **complete 2026-12-03. Negative result.** The class-weighted Stage 1 reference is retained. The holdout was not
used and no API calls were made. Aggregate results only; per-seed results are in the private, gitignored
`data/processed/undersampling_eval_v1.json`.

Code and pre-registration: [`tools/undersampling_experiment.py`](../tools/undersampling_experiment.py) (docstring). The
script re-executes the frozen notebook cells, asserts the reference reproduces exactly (pooled ROC-AUC 0.627), and
refuses to run again once its results file exists.

## Question

The professor suggested that the many zero-sale videos might be hurting the model, and that removing some of them from
the training data could help.

## Design (fixed before fitting)

- **Reference (US-A):** the frozen Stage 1 reference: caption TF-IDF + `log1p(duration)` + `inf_product_category`,
  logistic regression with `class_weight="balanced"`, all training rows.
- **Undersampling only inside each fold's training set:** keep every sale row and `ceil(f × n_no_sale)` no-sale rows,
  with f = 75% (US-B), 50% (US-C), 25% (US-D). Validation rows, the holdout and the dataset were never changed.
- **Seeds 0–4,** all reported. Samples are nested (25% ⊂ 50% ⊂ 75%) within each seed and fold.
- **Two families on identical sampled rows:**
  - **primary:** `class_weight=None` (undersampling *instead of* weighting);
  - **control:** `class_weight="balanced"` (isolates the effect of discarding data).
- **Everything else frozen:** same folds, same 285 validation rows (47 sales), same preprocessing, `C=1.0`, default
  0.5 threshold. No threshold tuning, hyperparameter search or feature changes.
- **Credible improvement required all of:**
  - mean pooled ROC-AUC ≥ reference + 0.02;
  - above the reference in ≥ 4/5 seeds, with the worst seed ≥ reference − 0.01;
  - seed-mean per-fold AUC above the reference in ≥ 2/3 folds;
  - mean sale precision, recall and F1 each ≥ reference − 0.02.

## Training class counts (validation unchanged: 18/96, 18/78, 11/64 sale/no-sale)

| fold | all rows | 75% | 50% | 25% |
|---|---|---|---|---|
| 1 | 18 / 69 | 18 / 52 | 18 / 35 | 18 / 18 |
| 2 | 36 / 165 | 36 / 124 | 36 / 83 | 36 / 42 |
| 3 | 54 / 243 | 54 / 183 | 54 / 122 | 54 / 61 |

## Results (mean across 5 seeds, SD in brackets)

| variant | ROC-AUC | PR-AUC | sale precision | sale recall | sale F1 | per-fold AUC | decision |
|---|---|---|---|---|---|---|---|
| **reference** | **0.627** | 0.241 | 0.247 | 0.468 | 0.324 | 0.638 / 0.568 / 0.673 | retained |
| primary 75% | 0.610 (0.015) | 0.243 | 0.000 | 0.000 | 0.000 | 0.626 / 0.582 / 0.656 | FAIL |
| primary 50% | 0.599 (0.012) | 0.233 | 0.290 | 0.081 | 0.123 | 0.605 / 0.552 / 0.644 | FAIL |
| primary 25% | 0.582 (0.008) | 0.231 | 0.198 | 0.638 | 0.301 | 0.587 / 0.504 / 0.622 | FAIL |
| control 75% | 0.621 (0.011) | 0.244 | 0.232 | 0.494 | 0.316 | 0.639 / 0.555 / 0.666 | fail (diagnostic) |
| control 50% | 0.607 (0.014) | 0.232 | 0.217 | 0.528 | 0.300 | 0.613 / 0.541 / 0.647 | fail (diagnostic) |
| control 25% | 0.584 (0.006) | 0.227 | 0.191 | 0.668 | 0.297 | 0.587 / 0.504 / 0.621 | fail (diagnostic) |

No level met any of the three ranking criteria (AUC bar, seeds, folds). At most 1 of 5 seeds beat the reference
(seed 0 at 75%: 0.632 primary, 0.638 control), which is within seed noise.

## Interpretation

- **Removing zero-sale training rows did not help.** Ranking got steadily worse as more were removed: 0.610 → 0.599 →
  0.582 (primary).
- **The balanced-weight controls also got worse as more data was discarded** (0.621 → 0.607 → 0.584). So the loss
  comes mainly from discarding data, not from the change in weighting.
- **Removing the class weighting mainly moved the decision threshold.** For ranking it cost only −0.011 / −0.008 /
  −0.002 AUC against the control on the same rows. But at 75% the unweighted model predicted "sale" for none of the
  285 validation videos.
- **The zero-sale examples appear to contain useful information.** Class weighting already handles the imbalance
  without discarding them.
- This is consistent with the known result for logistic regression: random undersampling of the majority class mainly
  shifts the intercept and adds variance, without adding ranking information.

## Decision

- **The current class-weighted Stage 1 reference is retained** (pooled development ROC-AUC 0.627).
- **The holdout remains untouched** since its single Model B evaluation.
- **No further undersampling levels, seeds, thresholds or combinations** without a new approved research plan.
