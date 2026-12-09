# Content v2: full experiment record (final)

Status: **complete 2026-11-27.** v2 went through calibration, fresh validation, stability, support / proxy checks
and a pre-registered modeling ablation. **No v2 feature was adopted.** The Stage 1 reference model is unchanged and
the holdout was never used.

This file has aggregate results only. Video ids, labels, extractor outputs and scores are in private, gitignored
files under `data/processed/`.

## Lifecycle at a glance

| step | what was done | outcome |
|---|---|---|
| 1. Calibration | 20 calibration videos; prompt p1 → p2 | p2 matched 119/120 corrected values; p2 frozen |
| 2. Fresh validation (Stage 1) | 50 fresh videos, blind human labels, p2 run once | 4 of 6 fields pass (κ ≥ 0.60, coverage ≥ 80%) |
| 3. Stability (Stage 2) | second p2 run on 10 frozen fresh videos | all 4 pass (≥ 90%) |
| 4. Support / proxy (Stages 3–4) | p2 on all 372 development videos | 3 fields accepted; `purchase_cta` rejected |
| 5. Modeling ablation | Stage 1 reference + v2 fields, variants A–F | every variant fails; reference kept |
| **Final decision** | | **no v2 feature adopted; Stage 1 reference (A) retained** |

## Frozen extractor configuration

| item | value |
|---|---|
| schema | `content_v2`, fingerprint `a64078bb…` ([content_feature_schema_v2.json](content_feature_schema_v2.json), unchanged) |
| prompt | `content_v2_p2`, fingerprint `64c180d51a80efcb1720c2efb63a416ce062571a170dddfb6bc3f5c257c791d5` |
| code | [`tools/content_extractor_v2.py`](../tools/content_extractor_v2.py) (system prompt, output schema, request builder, guarded runners) |
| model / effort | `claude-opus-5-5`, effort `medium`, structured outputs |
| inputs | duration, audio flag, cached v1 faster-whisper transcript (frozen config), v1 frame plan (7 frames over 0–3 s plus up to 8 later frames). **No caption.** |
| evidence rule | any value other than no, none or unclear that has no evidence becomes `unclear` (same as v1) |

The prompt fingerprint covers the system prompt, output schema, frame plan, transcription config, model, effort,
the schema fingerprint and the user-message format. Every v2 record (calibration, fresh, stability and development)
carries the p2 fingerprint and `caption_sent: false`.

**API cost:**

| run | cost |
|---|---|
| calibration p1 | $1.47 |
| calibration p2 | $1.46 |
| fresh 50 | $3.74 |
| stability 10 | $0.74 |
| development (302 remaining videos) | $22.60 |

## 1. Calibration (20 videos)

### Prompt clarifications

These don't change the v2 schema. They make the prompt match the intended meaning of the frozen definitions.

1. **Opening line:** only creator speech counts, meaning talking to the camera or a voiceover made for the video.
   Borrowed soundtrack audio never counts: song lyrics, trending clips, movie or meme quotes, motivational speeches.
2. **`claim`:** a verdict about the product itself, including a negative or ironic one ("X is a scam"), is a claim.
   A pain or problem of the viewer or creator is `problem`.
3. **`product_intro`:** only when the opening's main purpose is presenting the product itself. A product mentioned
   inside a buying nudge, gift suggestion, deal announcement, or challenge or series title is not `product_intro`
   (added in p2).
4. **`claim`:** a price, discount or sale announcement by itself is not a claim (added in p2).
5. **`purchase_cta`:** strict frozen rule, needing a buying verb plus a target, or an arrow graphic.
   - A target alone doesn't count ("link down below").
   - A buying verb alone doesn't count ("get yours today").
   - A pointing gesture or a pointing-hand emoji doesn't count.
6. **`result_claim`:** doses, routines and specifications ("100 reps every other day", "for 30 days") are not
   results.
7. **`hook_text_overlay`:** emoji don't count toward the 3-word minimum.

### Human-label corrections

There are six corrections, recorded in `data/processed/content_eval_v2_calibration_corrections.csv`. The labeler
decided each one, and the workbook itself was not edited.
- `purchase_cta` yes→no: C06, C10 and C20 (a target or a buying verb was missing), and C19 (an emoji is not an arrow
  graphic).
- `purchase_cta` unclear→no: C16 (a gesture alone).
- `hook_text_overlay` yes→no: C19 (2 words).

### Results against the corrected labels

| field | p1 agreement | p2 agreement | p2 κ |
|---|---|---|---|
| `hook_message` | 14/20 | **19/20** | 0.928 |
| `hook_text_overlay` | 19/20* | 20/20 | 1.000 (only 1 "no") |
| `face_in_first_3s` | 20/20 | 20/20 | 1.000 |
| `purchase_cta` | 19/20* | 20/20 | 1.000 (only 1 "yes") |
| `price_or_deal` | 20/20 | 20/20 | 1.000 |
| `result_claim` | 20/20 | 20/20 | not defined (all "no") |

\* p1 was compared before the C19 corrections.

p2 matched 119 of 120 corrected values. The one disagreement is C11 `hook_message`, accepted as a legitimate
borderline case and not tuned around. These numbers come from the set the prompt was refined on, so they are
optimistic, which is why agreement is measured on the fresh 50.

## 2. Fresh validation (Stage 1, 50 videos, scored once)

### Blind labels and label audit

The fresh 50 were labeled blind. A label-consistency audit (`tools/audit_content_v2_labels.py`) compared the labels
and notes against the frozen rules. It used no extractor outputs and no outcomes.

The labeler's decisions are recorded in `data/processed/content_eval_v2_fresh_corrections.csv`:
- one correction: F17 `purchase_cta` yes→no (a buying verb with no target);
- two clarifications that kept the label: F12 `result_claim` and F22 `price_or_deal`.

The final labels and the `hook_message` merge map were then frozen by `tools/freeze_content_v2_fresh_labels.py`.
**Merge map:** `none` → other and `product_intro` → other (both 0 of 50 human labels); every other value is kept.

### Extraction and scoring

p2 ran once on the 50 videos. The first attempt hit a billing stop after 6 videos. The remaining 44 were then run
once each, and no video was called twice.

**Scoring** (`tools/score_content_v2_fresh.py`, method fixed before the run):
- the merge map is applied to both the human labels and the extractor values;
- `unclear` is kept as its own category;
- an undefined κ counts as a fail.

| field | κ | coverage | agreement | Stage 1 | caution |
|---|---|---|---|---|---|
| `hook_message` (merged) | 0.760 | 100% | 42/50 | **PASS** | |
| `hook_text_overlay` | 0.545 | 100% | 47/50 | **FAIL** | imbalanced (2 human "no") |
| `face_in_first_3s` | 0.718 | 100% | 43/50 | **PASS** | |
| `purchase_cta` | 0.658 | 100% | 49/50 | **PASS** | imbalanced (1 human "yes") |
| `price_or_deal` | 1.000 | 100% | 50/50 | **PASS** | imbalanced (4 human "yes") |
| `result_claim` | −0.027 | 100% | 47/50 | **FAIL** | imbalanced (2 human "yes") |

`hook_text_overlay` and `result_claim` were dropped. The fresh labels and results were accepted as final with no
post-hoc corrections.

## 3. Stability (Stage 2, 10 frozen fresh videos)

A second p2 run on the 10 frozen re-label ids was compared with their first run
(`tools/score_content_v2_stability.py`). Pass requires at least 90%.

| field | agreement | Stage 2 |
|---|---|---|
| `hook_message` (merged) | 9/10 | **PASS** (one borderline title, read as claim vs other) |
| `face_in_first_3s` | 10/10 | **PASS** |
| `purchase_cta` | 10/10 | **PASS** (weak test: all 10 were "no") |
| `price_or_deal` | 10/10 | **PASS** (weak test: 1 "yes") |

## 4. Support and proxy checks (Stages 3–4, 372 development videos)

p2 ran on every development video that didn't yet have a first run (302 videos); the 70 calibration and fresh first
runs were reused. Each of the 372 has exactly one first-pass record.

**Scoring** (`tools/score_content_v2_stages34.py`, method fixed before the run):
- Large categories (30+ videos): fitness_equipment 151, fragrance 125, apparel 36.
- Cramér's V is bias-corrected and computed against category (small categories pooled) and against the 4 posting
  periods.

| field | Stage 3 distribution | V(category) | V(period) | large categories that vary | Stage 4 |
|---|---|---|---|---|---|
| `hook_message` | claim 182, other 107, problem 58, curiosity 25 | 0.109 | 0.172 | 3 | **ACCEPT** |
| `face_in_first_3s` | no 191, yes 181 | 0.355 | 0.334 | 2 | **ACCEPT**, moderate association |
| `purchase_cta` | no 348, yes 24 | 0.102 | 0.085 | 0 (fitness 9.9%, just under 10%) | **REJECT** |
| `price_or_deal` | no 304, yes 68 | 0.283 | 0.298 | 1 (fragrance) | **ACCEPT**, single-category |

The extractor gave no `unclear` values. **Rule check:** v1 `product_demo` was REJECTED as a category and time
stand-in (V 0.716 / 0.660), matching the v1 ablation finding.

## 5. Modeling ablation (Stage 1 sale vs no-sale, development folds only)

The design was pre-registered and run once, as notebook section "Stage 1 + v2 content-feature ablation".
- **Inputs:** the replicate-1 p2 outputs of the 372 development videos.
- **Reference (unchanged):** caption TF-IDF + `log1p(duration)` + `inf_product_category`, class-weighted logistic
  regression, `C=1.0`, default threshold.
- **Encoding:** each v2 field is one-hot encoded inside the fold pipeline.
- **Evaluation:** 3 expanding-window folds, 285 pooled validation rows (47 sales).
- **Adoptable PASS:**
  - pooled ROC-AUC +0.02 or more;
  - sale recall and sale F1 each down by no more than 0.02;
  - ROC-AUC above A in at least 2 of the 3 folds.
- **Check:** A reproduced the stored reference exactly.

| variant | pooled ROC-AUC | Δ vs A | per-fold Δ AUC (Oct–Nov / Dec / Jan–May) | decision |
|---|---|---|---|---|
| A: reference | **0.627** | — | — | reference |
| B: + `hook_message` | 0.577 | −0.050 | +0.099 / −0.160 / −0.047 | FAIL |
| C: + `face_in_first_3s` | 0.621 | −0.006 | +0.017 / −0.046 / −0.004 | FAIL |
| D: + `price_or_deal` | 0.620 | −0.007 | +0.005 / −0.019 / +0.007 | FAIL |
| E: + hook + face | 0.590 | −0.037 | +0.104 / −0.151 / −0.045 | FAIL |
| F: + all three | 0.588 | −0.040 | +0.105 / −0.165 / −0.047 | FAIL |

How to read this (associations only, not causes):
- **`hook_message` was strongly unstable over time.** It helped in Oct–Nov 2025 and hurt in later periods.
- **`face_in_first_3s` was about neutral**, and it has a moderate association with category and posting period.
- **`price_or_deal` was neutral to slightly worse**, and any effect may be fragrance-specific.

## Final decision

- **The Stage 1 reference (A) is retained,** with pooled development ROC-AUC 0.627. No v2 feature is adopted.
- **The failure was predictive, not an extraction failure.** Three v2 features:
  - agreed with blind human labels;
  - were stable on repeated runs;
  - had enough examples of each value;
  - were not stand-ins for category or time.

  But they didn't add stable signal beyond caption, duration and category.
- **No further v2 work is planned:** no new combinations, thresholds, hyperparameters, interactions, encodings or
  feature selection. Any further content-feature work needs a deliberate new research plan.
- **The holdout was never used** in any v2 step. Its single evaluation remains the one done for Model B.
- **Not done:** the planned delayed human re-labels of 10 fresh videos are optional now that v2 is closed.
