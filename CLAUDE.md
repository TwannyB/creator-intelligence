# Creator Intelligence — Project Context

## Project Goal

Creator Intelligence is a personalized machine learning system for TikTok Shop affiliate creators.

The system learns from a creator's historical shoppable videos and TikTok Shop performance in order to predict how a new video may perform and eventually provide personalized recommendations.

This is currently a Machine Learning course project, but the longer-term goal is to explore how it could become a SaaS product.

## Important Working Style

This project is also a learning project.

Do not make large architectural changes or rewrite major sections without explaining what is changing and why.

When implementing new functionality:

1. Prefer small, incremental changes.
2. Explain the purpose of new functions/classes/features.
3. Avoid unnecessary abstraction.
4. Do not modify unrelated code.
5. Before making a substantial change, summarize the proposed change.
6. Preserve the existing notebook workflow unless there is a strong reason to refactor it.
7. Do not expose or commit private TikTok data, API secrets, tokens, or credentials.

The user wants to understand the engineering and ML decisions rather than simply receive a finished system.

---

# Current Data

## TikTok Display API

Historical TikTok video data has been collected through TikTok OAuth and the Display API.

Approximately:

- 645 total historical videos
- fields include:
  - video ID
  - creation time
  - title/caption
  - video description
  - duration
  - view count
  - like count
  - comment count
  - share count
  - share URL

## TikTok Shop Data

Six TikTok Shop Affiliate Order exports were combined.

Approximately:

- 3,920 order rows
- 75 unique Content IDs associated with sales
- 74 of those IDs matched Display API video IDs

Orders were aggregated by Content ID and joined to TikTok videos using:

TikTok Display API `id` = TikTok Shop `Content ID`

Aggregated commerce fields include:

- unique_orders
- items_sold
- items_refunded
- total_gmv
- unique_products
- standard_commission
- shop_ads_commission
- first_sale
- last_sale

---

# Shoppable Video Labeling

Not every TikTok video is a TikTok Shop video.

The historical videos were manually reviewed and labeled.

Final dataset:

- 645 total videos
- 463 shoppable videos
- 182 non-shoppable videos

Among the 463 shoppable videos:

- 74 generated at least one sale
- 389 generated zero sales

This is the primary dataset for modeling.

---

# Existing Baseline Model

A baseline binary classification model has already been built.

## Current Target

`made_sale`

- 0 = shoppable video generated zero sales
- 1 = shoppable video generated at least one sale

## Current Input Features

- video description / caption / hashtags
- video duration

Caption text is converted using TF-IDF.

Classifier:

- Logistic Regression
- `class_weight="balanced"`

Chronological train/test split:

- approximately 370 training videos
- approximately 93 test videos

Baseline evaluation:

- ROC-AUC ≈ 0.642
- positive-class recall ≈ 0.22
- positive-class precision ≈ 0.13

This baseline should be preserved for comparison.

Do not treat accuracy as the primary metric because the dataset is imbalanced.

---

# Professor Feedback / Revised Direction

The final project should be more sophisticated than sale vs. no-sale classification.

The improved system should distinguish between low-performing and high-performing videos.

Desired future outputs include:

- low / medium / high performance tier
- estimated orders
- projected GMV or earnings
- probability of strong performance
- personalized recommendations
- explanation of why a video is predicted to perform that way

Potential ML tasks:

## Classification

Predict performance tiers such as:

- Low
- Medium
- High

Compare models such as:

- Logistic Regression
- Random Forest
- Gradient Boosting

## Regression

Predict a continuous measure such as:

- orders
- GMV
- GMV per 1,000 views

Because GMV is extremely skewed by viral videos, consider transformations such as:

`log1p(GMV)`

Potential regression models:

- Ridge Regression baseline
- Random Forest Regressor
- Gradient Boosting Regressor

Do not choose the final model without evaluating alternatives.

---

# Richer Feature Engineering

The next phase is adding richer information about each shoppable video.

## Product Features

Desired fields:

- product_brand
- product_category
- product_type
- product_price

Possible broad categories include:

- fitness_equipment
- apparel
- grooming
- skincare
- fragrance
- supplements
- food_drink
- other

Exact taxonomy may be refined after examining the data.

Product data exists from TikTok Shop order exports for the 74 videos that generated sales.

Approximately 389 shoppable zero-sale videos do not have order-derived product information and therefore require inference from captions and/or video content.

---

# Planned Content Features

Future structured video features may include:

## Content Format

Examples:

- product_demonstration
- talking_head
- workout_integration
- testimonial
- before_after
- lifestyle
- other

## Hook Type

Examples:

- problem_solution
- curiosity
- result_first
- direct_product
- testimonial
- other

## Binary Features

Potential features:

- CTA present
- creator visible
- product visible early
- product demonstrated
- before/after shown
- text overlay present

These definitions should be finalized before extracting them at scale.

---

# LLM / Multimodal Role

An LLM or multimodal model should primarily be used as a structured feature extractor and explanation layer, not as the core performance predictor.

Possible workflow:

Raw video/caption
→ multimodal or LLM feature extraction
→ structured ML features
→ traditional ML prediction
→ LLM-generated human-readable explanation/recommendation

Example extracted structure:

```json
{
  "product_category": "fitness_equipment",
  "product_type": "ab_machine",
  "product_brand": "flybird",
  "content_format": "product_demonstration",
  "hook_type": "problem_solution",
  "creator_visible": true,
  "product_visible_early": true,
  "cta_present": true
}
```

Before processing the entire dataset with an LLM, test the extraction approach on a small sample and inspect consistency.

---

# Current State (checkpoint 2026-11-23)

> **Superseded in part:** the latest state is "CURRENT STATE: Studio checkpoint (2026-12-08)" near the end of this
> file. In particular, **the holdout has since been evaluated once and is now spent.**

The counts in "Current Data", "Shoppable Video Labeling" and "Existing Baseline Model" above describe the original 645-video snapshot. They are superseded by this section.

## Dataset state

- Refreshed Display API pull: **700 videos**. Order exports are deduplicated on `Order ID + SKU ID`, keeping the newest export.
- **516** classified as Shop videos (manual labels plus `MANUAL_LABEL_CORRECTIONS`).
- **465** mature Shop videos under the **30-day maturity rule** (a video counts only once 30 days have passed since posting).
- Mature chronological split (`mature_split`): **372 development / 93 holdout**.
- **The holdout must stay untouched** unless the user explicitly approves a final evaluation. It has been evaluated exactly once, for Model B.
- Modeling export: `data/processed/shop_videos_modeling.csv` plus a column-role sidecar JSON. Inference features are prefixed `inf_*`, ground-truth-derived ones `gt_*`. Only `inf_*` features and pre-publication fields are model inputs.
- Targets: `performance_tier` (0 orders = low, 1 = medium, 2+ = high) and `target_log1p_orders`.
- Development evaluation uses **3 expanding-window folds** (validation blocks: Oct–Nov 2025, Dec 2025, Jan–May 2026).

## Modeling conclusions so far

- The 3-class low/medium/high formulation is weak.
- **Model B** (caption TF-IDF + `log1p(duration)` + `inf_product_category`, class-weighted logistic regression) was the best first 3-class model. It only weakly beat trivial baselines and missed the high tier on the holdout.
- **Two-stage experiment:** Stage 1 (sale vs no-sale) holds the only meaningful signal so far.
  - **Stage 1 reference** = Model B's inputs, class-weighted logistic regression.
  - Expanding-window pooled ROC-AUC is **~0.63**.
  - Stage 2 (medium vs high among sales) shows no reliable ranking signal (AUC ~0.48).
- Ridge regression on `log1p(orders)` did not beat simple baselines and showed little useful signal about order magnitude.
- Caption-metadata features (B+) and simple seasonality flags did not meaningfully improve Stage 1.
- Experiments use criteria fixed before fitting. For Stage 1 the bar is: pooled ROC-AUC up by at least 0.02, with sale recall and sale F1 each down by no more than 0.02.

## Product feature pipeline (frozen)

Product brand/type/category come from this hierarchy, in order:
1. order-backed product data;
2. manual overrides;
3. deterministic rules (frozen v1 extractor);
4. cached LLM fallback (`llm_product_extractions_v1.jsonl`, caption only, prompt fingerprint guarded);
5. `unknown`.

The 64-video product benchmark (frozen by ID) and its cache stay frozen unless explicitly versioned. `RUN_LLM = False`.

## Multimodal content-feature experiment (v1)

- **Schema:** frozen v1 with 16 fields, in `docs/content_feature_schema_v1.json` (fingerprint-checked) and `docs/content_feature_schema.md`.
- **Benchmark:** 60 mature development videos were manually labeled.
  - Frozen IDs: `data/processed/content_eval_v1_sample_ids.csv`.
  - Labels: `data/processed/content_eval_v1_labels.xlsx`.
  - Both are private and gitignored.
- **Video files:** the local MP4s are in `data/raw/videos/<id>.mp4`. **They are private and must never be committed.**
- **Local preparation** (no API):
  - Frames are sampled with OpenCV: 7 frames over the first 3 s, then up to 8 spread over the rest, resized to 1024 px.
  - Audio is decoded with PyAV and transcribed locally with faster-whisper `small`.
  - Loudness and non-silent-time statistics are computed locally.
  - Transcripts are cached in `data/processed/content_transcripts_v1.jsonl` (private).
  - faster-whisper's own `decode_audio` is incompatible with PyAV 19, so the notebook uses `decode_audio_16k`.
- **Extractor request:** caption, sampled frames, local transcript and audio statistics. Model `claude-opus-5-5`, effort `medium`, structured outputs.
  - It **never** receives sales, orders, GMV, engagement, targets, manual benchmark labels or model predictions. The video ID isn't sent either.
- **Cache:** `data/processed/content_extractions_content_v1_p1.jsonl`, append-only. Prompt fingerprint `92e5919f…`.
  - It holds 60 first-pass records (replicate 1) and 15 stability records (replicate 2).
  - `MAX_CONTENT_CALLS = 75` is now fully used.
  - Measured cost is about $0.08 per video (about 16k input / 800 output tokens).
- **Notebook switches** (all default False): `PREPARE_CONTENT_MEDIA`, `RUN_CONTENT_EXTRACTOR`, `RUN_CONTENT_SMOKE_TEST`, `SCORE_CONTENT_EXTRACTIONS`.

## v1 extractor evaluation

- **Agreement with the human labels:** 676/960 values = **70.4%** exact match.
- **Stability:** a 15-video replicate run agreed with itself on 229/240 values = **95.4%**.
- High stability with lower human agreement means the gaps are mostly **schema-definition disagreements**, not random extractor behavior.
- **Approved for modeling:** `product_demo` (κ 0.82), `product_in_first_3s` (κ 0.76), `problem_solution` (κ 0.71).
  - All three passed the pre-registered criteria: κ ≥ 0.60, coverage ≥ 80%, rarest value ≥ 5%. All three are highly stable.
- **`audio_mode`:** fairly accurate (κ 0.62) and 100% stable, but needs value merging or local music detection before modeling.
- **Do not use the other fields** without a v2 redesign.
- **Do not tune v1 definitions** to this same 60-video benchmark and then report the new score as an unbiased evaluation. A v2 needs re-labeling under the new rules and a fresh labeled sample.

## v1 limitations / future work (v2)

- **content_format:** fuzzy boundaries, especially workout vs product demonstration for fitness equipment.
- **hook_type:** `other` is too broad (half the human labels).
- **social_proof:** the human labels count personal endorsement as a testimonial; the extractor reads "experience over time" strictly.
- **creator_on_camera:** unclear whether hands count as "body".
- **text_overlay:** the minimal vs substantial boundary is ambiguous (one persistent headline).
- **cta_strength:** needs explicit rules (e.g. "link down below").
- **product_visibility:** not useful enough (κ −0.10; screen time can't be judged from still frames).
- **humor and benefit_focus:** too sparse or fragmented. `benefit_focus` largely repeats product category.
- **audio_mode:** can't tell voiceover from speech over music with the current inputs.
- **primary_mode:** has no value for "product displayed, nothing happening".

## Former next step (done; superseded by "Current State (checkpoint 2026-11-27)" below)

Test whether the three validated semantic features improve Stage 1 sale-vs-no-sale prediction.

Before any new API call or model fit:
1. Inspect the current modeling dataset and the content-extraction cache.
2. Count how many mature, development and holdout videos already have extractor outputs.
3. Count how many more videos would need extraction.
   - The v1 cache cap (75) is used up. Any further calls need an explicit, approved cap change under the same frozen prompt fingerprint.
4. Estimate the API cost from actual v1 usage (~$0.08 per video).
5. Plan a development-only ablation:
   - Stage 1 reference;
   - + `product_demo`;
   - + `product_demo` and `product_in_first_3s`;
   - + all three approved semantic features.
6. Use **extractor outputs** as features, NEVER the human benchmark labels.
7. Keep the holdout untouched.
8. Define the improvement criterion before training.
9. Stop after the plan, counts and cost estimate, and wait for approval.

## Current State (checkpoint 2026-11-27): content-feature experiments complete

- **v1 content features:** the Stage 1 ablation failed for all of them. The reach × conversion follow-up also
  failed (combined sale ROC-AUC 0.549).
- **v2 content features** (`content_v2_p2`, prompt fingerprint `64c180d5…`): **experimentation is complete.** The
  full record is in [`docs/content_v2_calibration_results.md`](docs/content_v2_calibration_results.md).
  - **Passed acceptance Stages 1–4:** `hook_message`, `face_in_first_3s`, `price_or_deal`.
  - **Dropped:** `purchase_cta` (Stage 4), `hook_text_overlay` and `result_claim` (Stage 1).
  - **Pre-registered ablation:** every variant failed. Reference 0.627; adding v2 features gave 0.577–0.621.
  - **The failure was predictive, not extraction validity.** The features are reproducible but add no stable signal.
- **Stage 1 reference stays the best pre-publication model:** caption TF-IDF + `log1p(duration)` +
  `inf_product_category`, class-weighted logistic regression, pooled development ROC-AUC 0.627. **No v2 feature is
  adopted.**
- **Holdout:** still untouched since its single Model B evaluation.
- **Do not run further v2 modeling or extraction** (new combinations, thresholds, hyperparameters, encodings,
  feature selection, re-labels or re-scoring) without a deliberate new research plan approved by the user. The v2
  caches, frozen labels, merge map and score files under `data/processed/` are final and private.

## Historical-similarity engine (checkpoint 2026-11-27): experiment complete

- **Engine:** [`tools/similarity_engine.py`](tools/similarity_engine.py), with self-tests.
  - **Inputs:** caption TF-IDF, `inf_product_category` and duration only. `post_datetime` sets eligibility only.
  - **No outcomes, engagement, labels or content features** are used to select comparables. Outcomes are joined by
    id only after the comparables are fixed.
  - **Comparables are videos posted at least 30 days before the query.**
- **R1 weights** (text 0.5 / category 0.3 / duration 0.2) are frozen. The notebook pre-registration and result
  cells sit after the v2 ablation result. The private outputs are `data/processed/similarity_eval_v1.json` and
  `similarity_review_v1.xlsx` (manual review complete).
- **KNN classifier: not adopted.** Best was k=5 at 0.634 vs reference 0.627, better on only 1/3 folds. **The Stage 1
  reference stays the only predictive ranking signal.**
- **Retrieval:**
  - **Manual review** (10 queries × 10): 56% yes / 35% unsure / 9% no. The top 5 ranks got 70% yes.
  - **The main gap is filming format,** which the inputs can't see.
  - **Neighbor sale rate predicts no better than the category base rate** (ROC-AUC 0.605 vs 0.607).
  - **Order ranges are no better than random** same-category history, and 94% of comparable sets have a median of
    0 orders.
- **Product decision:**
  - **R1 top-5 comparables are kept as a descriptive "earlier videos like this one" feature,** showing each one's
    actual sale and orders.
  - **Never present** neighbor sale rate, order ranges, median orders or min/max as predictions.
  - **R2 is not used** (identical to R1 on the review).
- **Do not tune** weights, K values or similarity settings, and do not run further classifier experiments, without a
  new approved research plan.

## Stage 1 undersampling experiment (checkpoint 2026-12-03): complete, negative result

- Full record: [`docs/stage1_undersampling_results.md`](docs/stage1_undersampling_results.md). Code and
  pre-registration: [`tools/undersampling_experiment.py`](tools/undersampling_experiment.py). Private per-seed results:
  `data/processed/undersampling_eval_v1.json` (the script refuses to rerun while it exists).
- No-sale rows were undersampled only inside each fold's training set (75% / 50% / 25% kept, all sales kept, seeds
  0–4, nested). A primary family (`class_weight=None`) and a balanced-weight control ran on identical rows.
- **Every level failed.** Primary 0.610 / 0.599 / 0.582, control 0.621 / 0.607 / 0.584, vs reference 0.627.
  Discarding data drives the loss. Removing the weights mainly shifts the threshold: at 75% the unweighted model
  predicted no sales.
- **The class-weighted Stage 1 reference is retained.** Zero-sale examples carry useful information. The holdout is
  untouched.
- **Do not run** further undersampling levels, seeds, thresholds or combinations without a new approved research plan.

## Demo wording (2026-12-03)

- The score card reads "Model score rank" / "Xth percentile of historical validation scores".
- Its main sentence is "The model scored this video higher than X% of the other validation videos."
- Its caveat says this compares model scores only, not actual sales, is not a probability of sale, and the signal is
  weak (ROC-AUC 0.627).
- The similarity formula and worked example are in [`docs/demo_similarity_score.md`](docs/demo_similarity_score.md).

## CURRENT STATE: Studio checkpoint (2026-12-08). Read this first in a new session.

**This supersedes every earlier "holdout untouched" statement and the earlier "next phase / not implemented" notes.**
The replay demo (`demo_app.py`, port 5001, `demo_v1` payloads) is an evaluation and class-demo artifact. It is not the
product and must stay unchanged. The product is the Studio.

### Final held-out evaluation: the holdout is spent

- **What was run:** pre-registered and run once on 2026-12-08 by [`tools/holdout_evaluation.py`](tools/holdout_evaluation.py)
  (run-once guard). Locked report: [`docs/stage1_holdout_results.md`](docs/stage1_holdout_results.md).
- **Prior-exposure caveat:** three-class Model B was evaluated once on this period earlier and influenced the project
  direction. Describe it as a final held-out evaluation *with a prior-exposure caveat*.
- **Design:** trained on the 372 development videos; scored the 93 holdout videos (12 sales).
- **Result:** ROC-AUC **0.601**, 95% bootstrap CI **0.402–0.796**. The pre-registered reading is **"above chance but
  inconclusive"**.
  - The category base rate scored 0.645 on the same videos.
  - PR-AUC 0.202 against a sale rate of 0.129.
  - Sale precision / recall / F1: 0.214 / 0.250 / 0.231.
- **After the result:** nothing was tuned or changed. **The holdout is spent.** Future evaluation must be
  prospective: score drafts before posting, compare with sales after ≥ 30 days.

### Production model

- **Artifact:** `data/models/stage1_production_v1.joblib` + `_meta.json` (private, gitignored), built by
  [`tools/train_production_model.py`](tools/train_production_model.py).
- **Recipe:** the frozen Stage 1 recipe (caption TF-IDF 500 / 1–2-grams, `log1p(duration)` + `StandardScaler`,
  `inf_product_category` one-hot `min_frequency=5`, `LogisticRegression(class_weight="balanced", C=1.0)`).
- **Training data:** all **465 mature labeled videos** (372 development + 93 spent holdout; 77 sales; posted
  2025-06-12 to 2026-10-22). No immature videos, no engagement or post-publication data.
- **Checks:**
  - fitting on only the 3 used columns reproduces all 285 out-of-fold and 93 held-out scores exactly;
  - the save is atomic and reloaded before publishing.
- **`tools/stage1_recipe.py`** loads the notebook's own `fill_caption` so the pipeline can be pickled; the loader
  checks its source hash.

### Score comparison pool (378 chronological scores)

- **Definition:** 285 expanding-window development out-of-fold scores + 93 held-out scores. Each comes from a model
  trained only on videos posted before the scored video. **No random cross-validation.**
- **Known limitation:** the pool scores come from 4 models trained on 87 / 201 / 297 / 372 videos, not the 465-video
  production model. Per-source medians differ (0.38 / 0.45 / 0.36 / 0.26). That is why the UI leads with the coarse
  band.

### Studio wording rules (score card; presentation-ready layout, 2026-12-10)

- **Heading:** "Model score rank". Badge: **"Pre-posting signal"** (replaced "Predictive · weak").
- The prominent output is the band: **Upper third / Middle third / Lower third**.
- **Secondary sentence (exact form):** "This draft received a higher model score than X% of the historical
  validation scores."
  - X = the share of the 378 pool scores strictly below the draft's production-model score.
  - It compares **model scores only**. It is **not** a prediction that the draft will outsell X% of the creator's
    videos, not expected performance, and not a likelihood.
- **Score-card note (exact):** "Model score only. Not a sales probability or guarantee." It is a small neutral line
  (no yellow warning box), followed by a link to the details section. The old yellow caveat ("This compares model
  scores, not expected sales performance… The model signal is weak.") was retired on 2026-12-10 and is **no longer
  required wording**. The yellow box remains only for the per-draft "length outside the training range" warning.
- **No metrics on the score card.** The evidence lives in a collapsed **"Model details & limitations"** section
  (`templates/studio/_limitations.html`, `id="model-details"`) lower on the result page. It must keep these facts,
  read from the artifact metadata: development ROC-AUC 0.627; final held-out ROC-AUC 0.601 (95% interval
  0.402–0.796, which includes chance); simple product-category average 0.645 on the same holdout ("as well or
  better than the model"); and "a model score comparison, not a sales forecast or a calibrated probability". The
  limitations bullets (inputs, comparables are history, content analysis is descriptive and not used by the rank,
  one creator's data, private) sit in the same section. This changes visual hierarchy only. The facts must not be
  removed or softened.
- **Content analysis** stays labeled "Descriptive" and must say its features are **not used** by the score.
- **The word "percentile" is not used anywhere in user-facing Studio UI,** including aria-labels and tooltips (the
  professor found it misleading). The same applies to "likelihood", "expected performance" and "outperform". Tests
  enforce this. Internally the view key is `higher_than_pct`.

### Studio app and flow

- **What it is:** [`studio_app.py`](studio_app.py), localhost-only (127.0.0.1:5002). Pipeline:
  [`tools/upload_pipeline.py`](tools/upload_pipeline.py). Templates: `templates/studio/` (reuses the demo's
  `_comparables.html` and `_content_chips.html` and `static/demo/demo.css` unchanged). Assets: `static/studio/`.
  All uploads, transcripts, analyses and paid caches live in `data/uploads/` (gitignored).
- **Routes:**

  | route | purpose |
  |---|---|
  | `GET /` | Upload form + "Recent drafts" list (reopens saved analyses for free) |
  | `POST /analyze` | Validate + save + free local analysis → 303 redirect |
  | `GET /analysis/<sha256>` | Result page |
  | `POST /analysis/<sha256>/update` | Change caption or category (free) |
  | `POST /analysis/<sha256>/content` | Guarded paid content analysis (explicit click + confirm dialog) |
  | `GET /analysis/<sha256>/video` | Stream the draft (range support, no file name, `no-store`) |

- **Upload limits:** `.mp4`/`.mov` only, `ftyp` container header, ≤ **250 MB**, ≤ **180 s**, must have a video track.
  All of this is checked before any expensive processing. Captions are ≤ 2,200 characters.
- **Categories exposed:** Fitness equipment, Fragrance, Apparel, Grooming, Supplements, Other (model values
  `fitness_equipment`, `fragrance`, `apparel`, `grooming`, `supplements`, `other`). Grooming was added because it has
  39 training videos, more than Supplements. Skincare and unknown are not exposed.
  - The frozen v1 caption rules may *suggest* one; the creator confirms or changes it.
  - **No paid LLM category fallback.**
- **Free / local pipeline steps:**
  1. stream to disk with a size cap; SHA-256 = analysis id (same bytes → same id);
  2. PyAV probe (duration, rounded to whole seconds like the Display API);
  3. local transcription with the notebook's `audio_stats_and_transcript` and the frozen faster-whisper `small`
     config, cached per upload;
  4. category suggestion from the notebook's frozen v1 rules (`BRAND_DEFAULT_TYPE` rebuilt from the `gt_product_*`
     columns), verified at load against all 492 stored rule outputs;
  5. production score → band + share of pool scores below;
  6. R1 top-5 comparables via `similarity_engine.retrieve` over the 465 mature videos (outcome-blind selection;
     outcomes joined afterwards).
- **Paid content analysis:**
  - **What it is:** the frozen `content_v2_p2` extractor (frames + local transcript + duration; **never the
    caption**), via `content_extractor_v2.build_request`.
  - **Output:** shows `hook_message` / `face_in_first_3s` / `price_or_deal` as descriptive chips, not used by the
    score.
  - **Guards:**
    - cache keyed by SHA-256 + prompt fingerprint (`data/uploads/content_extractions_upload_content_v2_p2.jsonl`);
      a cache hit makes no call;
    - **hard cap of 4 attempts in total for the presentation phase, including the smoke test.** Failures count.
      Logged in `data/uploads/paid_attempts.jsonl`;
    - needs `ALLOW_PAID_EXTRACTION=1` *and* `ANTHROPIC_API_KEY`; off by default;
    - explicit POST + JS confirm;
    - one call at a time (thread lock + `data/uploads/.paid_call.lock`);
    - `anthropic.Anthropic(max_retries=0, timeout=180)`;
    - auth or billing errors disable paid calls for the session;
    - early stop or invalid output is not cached.
  - **Cost:** about $0.08 per call (under $0.40 worst case).

### Tests (no API calls; status as of 2026-12-10)

- **`tools/test_upload_pipeline.py`:** validation, caption rules, scoring, comparables, the end-to-end free
  analysis, and the paid guards with fake clients only.
  - Without `--parity`: **46 checks pass.**
  - `--parity` also compares the upload path with the frozen v2 inputs on 3 development MP4s. On 2026-12-09 the old
    per-segment text check failed on whisper segment-boundary drift: the word "the" moved from the end of segment 4
    to the start of segment 5, with identical full transcript words. **Resolved (test-only, in commit `1322abe`):**
    the text check now compares the *joined* transcript (≥ 0.95). Audio flag, segment count and segment times
    (0.2 / 0.3 s) are still checked per segment, and a negative control (every other segment blanked) must fail.
    Passed twice on 2026-12-10 (71 and 70 checks; one run had 3 slightly drifted segments).
  - Known limit: on a long transcript (~1,000 chars), replacing one short segment's text can still score ≥ 0.95.
- **`tools/test_studio_view.py`:** 54 checks. Covers routes, exact wording (note, badge, no metrics or warning box on
  the score card, every model-details fact present below it), banned words, privacy (no paths, ids, links or raw
  score), POST-only paid route, 413, 404s and localhost-only.
- **Unchanged and passing:** `tools/test_demo_view.py`, `tools/similarity_engine.py --self-test`, `py_compile` on all
  tools.
- **Safety:** both new test files refuse to run if `ALLOW_PAID_EXTRACTION` is set.

### Known notes and rough edges

- **Transcription repeatability:** local faster-whisper (CPU, int8) is not bit-reproducible across runs. One re-run
  differed from the cached transcript by one trailing word and 0.1 s; the next run matched exactly.
  - Each draft is transcribed once and cached, so a draft is always consistent.
  - The parity test therefore requires near-identity (same segments, times within 0.2/0.3 s, text ≥ 95% similar)
    and reports exact matches.
- **Upload-file duration** can differ from the Display API duration by ±1 s (rounding).
- **Rough edge:** if "Suggest from caption" finds no category, the form returns an error and the creator must
  **re-select the video file** (browsers don't keep file inputs). The draft itself was already saved by hash.

### Status and next step

- **Manual test:** the user manually tested the free Studio flow successfully with a real unposted draft, with paid
  extraction disabled.
- **Paid smoke test (2026-12-08): done, succeeded.** User-approved, on the saved manual-test draft (`fe5f51f4…`).
  - Exactly **1 paid attempt**, which succeeded. **No retry.** Actual cost **$0.0742** (15,939 input / 522 output
    tokens). **3 of 4 attempts remain.**
  - Cached once (1 record) in `data/uploads/content_extractions_upload_content_v2_p2.jsonl` under the frozen prompt
    fingerprint `64c180d5…`. `claude-opus-5-5`, effort medium, 15 frames, caption not sent. All raw fields were
    valid; the evidence rule downgraded none.
  - No stale `.paid_call.lock` remained.
  - A reload from a paid-disabled Studio instance served the cached result with no new call (attempt log unchanged).
  - Displayed fields: hook type = **claim**, face in first 3 s = **no**, price/deal = **no**. Other cached fields:
    `hook_text_overlay` = yes, `purchase_cta` = no, `result_claim` = no.
  - The draft has no speech (0 transcript segments), so the extractor worked from frames only.
  - Run note: the call went through a temporary second instance on port 5003 (same `create_app()`, project `.venv`,
    `ALLOW_PAID_EXTRACTION=1` for that process only), because the user's paid-off instance held port 5002. Start the
    Studio with `.venv\Scripts\python.exe`; the system Python has no Flask.
- **Final review (2026-12-08/09): passed. The Studio is ready for the presentation.**
  - Automated review: no banned wording; no paths, TikTok ids/links, keys, raw scores, transcripts or fingerprints in
    rendered HTML or error messages; paid analysis off by default; the cached smoke-test result displays with paid
    analysis off; all private artifacts confirmed gitignored.
  - **The user's manual browser checklist passed** (upload page, result page, score card, content chips, comparables,
    limitations, update flow, narrow layout).
  - **One approved wording fix:** the limitations footer now says a simple product-category average ranked videos
    "as well or better" (was "about as well"), because the category base rate scored 0.645 vs the model's 0.601 on
    the holdout. The lock-file path in the stale-lock message and the two synthetic test captions stay as they are.
- **Next step:** the privacy-audited commit (only after the user approves the file list and message).
- **Then:** cache the 2–3 presentation drafts (within the cap) so rehearsals cost nothing. Those drafts can become
  prospective test cases once posted and 30+ days old.

### Later, separate module (not built)

- **Product Opportunity / product recommendation:** may use niche/category fit, product demand or sales momentum,
  number of creators promoting a product (saturation), commission, and the creator's historical performance in that
  niche.
- **It must stay architecturally separate** from the video-score model (own module, route, data and model). Start
  with a data-availability check: demand, momentum and saturation need outside data.

## Notebook-run conventions

- Notebook outputs are stripped on commit by the local `nbstripout` git filter, set in `.git/info/attributes`. It isn't tracked, so re-run `nbstripout --install` in a fresh clone.
- All API switches stay False in the committed notebook. API calls happen only after explicit user approval, with a capped number of calls and retries disabled.

---

# Privacy / Repository Rules

The repository is public or intended to be public.

Do NOT commit:

- raw TikTok video exports
- TikTok Shop order spreadsheets
- processed personal datasets
- API secrets
- access tokens
- client secrets
- `.env`
- personally sensitive commerce information

The repository should contain code, schemas, documentation, and examples but not the private underlying dataset.

Raw and processed data folders are excluded through `.gitignore`.

---

# Longer-Term SaaS Direction

The current project is personalized to one creator.

A production SaaS should not necessarily train an entirely separate large model from scratch for every user.

A future architecture could use:

shared/base model
+
creator-specific historical features
+
creator-specific calibration or personalization

New creators could begin with the shared model and become more personalized as historical performance data accumulates.

Manual labeling performed for this class project should eventually be replaced with automated structured extraction.