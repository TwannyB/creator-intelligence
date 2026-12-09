# Content Feature Schema (v2)

Status: **frozen 2026-11-24** for the v2 manual validation.
Machine-readable source of truth: [`content_feature_schema_v2.json`](content_feature_schema_v2.json), fingerprint
`a64078bbe963cd73220a59191c6b288e23bc5c424f3d36ad28ca3b0798b658f7`. It is computed as the SHA-256 of
`json.dumps(schema, sort_keys=True)`, the same method as v1. Any change means a new version with its own labels,
cache and fresh sample.

v1 ([`content_feature_schema.md`](content_feature_schema.md)) stays frozen. None of its fields are carried into v2.

## Why v2

The three approved v1 features failed the pre-registered Stage 1 ablation:
- `product_demo` acted as a stand-in for product category;
- `product_in_first_3s` and `problem_solution` drifted with the creator's style over time.

A reach × conversion follow-up showed that actual views strongly track sales, but that caption, duration and
category can't predict reach. v2 therefore describes **how a video communicates**, in ways that can differ between
two videos selling the same product:
- the **opening** (reach / scroll-stopping);
- the **in-video pitch** (conversion).

## General rules

- **Caption:** never used and **not sent to the extractor**. It is already represented by caption TF-IDF.
- **First 3 seconds:** frames from 0.0 to 3.0 s (7 frames, every 0.5 s), plus the **opening line**: the first spoken
  sentence, if it begins before 3.0 s (at most 15 words). A human labeler pauses at 3 s.
- **On-screen text** never includes the TikTok interface, text printed on the product or packaging, or the
  reply-to-comment bubble.
- **`unclear`** is allowed for every field. In models it is its own category and is never merged into `no`.
- **Inputs:** the v1 frame plan (sampled in memory from the local MP4s) and the cached v1 faster-whisper transcripts.
  Nothing new is downloaded or transcribed.

## Extractor fields

| field | targets | watch | allowed values |
|---|---|---|---|
| `hook_message` | reach | first 3 s | `none`, `problem`, `claim`, `curiosity`, `product_intro`, `other`, `unclear` |
| `hook_text_overlay` | reach | first 3 s | `yes`, `no`, `unclear` |
| `face_in_first_3s` | reach | first 3 s | `yes`, `no`, `unclear` |
| `purchase_cta` | conversion | whole video | `yes`, `no`, `unclear` |
| `price_or_deal` | conversion | whole video | `yes`, `no`, `unclear` |
| `result_claim` | conversion | whole video | `yes`, `no`, `unclear` |

### `hook_message`
Use only the opening line and the on-screen text at 0–3 s; subtitles count here as message content. Apply in order
and stop at the first match:
1. `none`: no speech starting before 3 s **and** no on-screen text at 0–3 s.
2. `problem`: names a pain, problem, mistake or frustration ("if your back hurts…", "stop doing…", "tired of…").
3. `claim`: states a benefit, result, value or superlative about the product ("best $30 I've spent", "lasts all day").
4. `curiosity`: a question (other than a problem) or a teaser that withholds the answer ("guess what…", "wait for it",
   "you need to see this").
5. `product_intro`: names, unboxes or introduces the product with no claim ("this is the X", "my new…",
   "look what came").
6. `other`: any remaining speech or text.

`unclear` means the opening can't be determined (unreadable or inaudible).

**Merge rule:** a value (other than `unclear`) given to fewer than 5% of the fresh 50 by the **human labels** is
merged into `other` before any check or model.
- The merge map is decided from the human labels only, frozen in its own file, and applied identically to labels and
  extractor outputs.
- The extractor's **raw** `hook_message` stays unchanged in the cache. The merged value is a derived modeling column,
  `hook_message_model`.

### `hook_text_overlay`
`yes` = creator-added **headline or hook text of 3 or more words**, visible in any frame from 0–3 s, that **adds
information or framing beyond a transcription of the spoken words**. Examples: a title, a "POV:" line, or a claim or
question that differs from what is said.
- Text when there is no speech in 0–3 s counts, since it isn't transcribing anything.
- **Word-for-word subtitles** (burned-in or auto-generated text that mostly repeats the opening line) do **not** count
  by themselves. Subtitles plus a separate headline count as `yes`.
- `unclear`: the text is unreadable, or you can't tell whether it is a subtitle.

### `face_in_first_3s`
`yes` = a person's face with eyes and mouth visible in any frame from 0–3 s.
- Hands, body or the back of a head only: `no`.
- A face in a mirror or on a screen counts.
- `unclear`: too dark, blurred or cropped to tell.

### `purchase_cta`
`yes` = speech or on-screen text anywhere in the video directs the viewer to buy or click. That means either:
- a **buying verb** (buy, order, grab, get yours, shop, tap, click) **together with a target** (link, cart, orange
  cart, basket, below, here); or
- an arrow graphic pointing to the product link.

Not counted: "you need this", "check it out" without a target, or anything in the caption.
Known limit: the extractor can miss a brief on-screen CTA between the sparse later frames.

### `price_or_deal`
`yes` = speech or on-screen text mentions any of:
- a price amount;
- a discount or percentage;
- "sale", "deal", "coupon" or "free shipping";
- a shopping event (Black Friday, Prime Day, flash sale);
- a time-limited offer.

A price tag that is merely visible on the product doesn't count unless the creator points to it or adds it as text.

### `result_claim`
`yes` = speech or on-screen text states a **concrete, checkable outcome**. That means either:
- a number with a unit or a time ("12 hours", "10 lbs", "in 2 weeks", "dropped a size"); or
- an explicit before/after comparison.

Generic praise ("amazing", "obsessed", "smells so good") doesn't count, and a price is not a result.

## Local features (deterministic, not labeled)

### `speech_present`
Computed from the cached transcript record with the frozen transcription config. The same transcript always gives
the same result.

1. If `has_audio` is false: `no`.
2. For each segment's text:
   1. Apply Unicode NFKC normalization and lowercase it.
   2. Delete bracketed tags (regex `\[[^\]]*\]` and `\([^)]*\)`) and the music symbols ♪ ♫ ♬ ♩.
   3. Replace every character that isn't a letter, digit, apostrophe or whitespace with a space.
   4. Collapse whitespace and strip.
3. Drop the segment if the result is empty or exactly one of these filler phrases:
   `you`, `thank you`, `thanks`, `thanks for watching`, `thank you for watching`, `thank you so much for watching`,
   `please subscribe`, `subscribe`, `bye`, `music`, `applause`.
4. Words = whitespace-separated tokens of the remaining segments that contain at least one letter or digit.
5. `speech_present = yes` if words ≥ **8**.

Known limit: song lyrics transcribed by Whisper count as speech. The labeler's `speech_yes_no` column measures this.
The implementation in `tools/prepare_content_v2_validation.py` reads this rule from the JSON and has self-tests.

### `cut_rate`
Scene cuts per 10 s, from a local OpenCV frame-difference pass. Its parameters are fixed and unit-tested in a later
step, before any model uses it.

## Acceptance criteria (fixed before labeling)

A field enters a model only if it passes all four stages, in order. A failing field is dropped; it is never fixed
on the same fresh sample.

1. **Agreement** (fresh 50, scored once): Cohen's κ ≥ 0.60 (after the `hook_message` merge) and coverage (not
   `unclear`) ≥ 80%.
2. **Stability:** a 10-video replicate extraction agrees on ≥ 90% of values.
3. **Support** (full 372-video development extraction): every modeled value appears in ≥ 5% of videos **and**
   ≥ 20 videos. `unclear` is exempt but must be ≤ 20%.
4. **Not a category or time stand-in, with variation inside categories** (372-video extraction, no outcomes;
   `unclear` rows excluded only from these statistics):
   - **Large category:** `inf_product_category` with ≥ 30 development videos.
   - **Within-category variation** in a large category: minority share ≥ 10% (for `hook_message`, 1 minus the share
     of its most common value) **and** minority count ≥ 8.
   - **Proxy strength:** bias-corrected Cramér's V (Bergsma–Wicher) against:
     - category, with categories under 10 videos pooled; and
     - posting period: Jun–Sep 2025, Oct–Nov 2025, Dec 2025, Jan–May 2026.

| condition | result |
|---|---|
| V(category) ≥ 0.50 **or** V(period) ≥ 0.50 | **REJECT**, regardless of within-category variation |
| both V < 0.50, variation in ≥ 2 large categories | **ACCEPT** |
| both V < 0.50, variation in exactly 1 large category | **ACCEPT, flagged single-category** |
| both V < 0.50, variation in no large category | **REJECT** |
| accepted, with either V in [0.30, 0.50) | additionally flagged **moderate association** |

As a check of the rule itself, stage 4 is also applied to v1 `product_demo` and reported. No outcomes are used,
and v1 results don't change.

## Validation samples and discipline

Drawn deterministically by `tools/prepare_content_v2_validation.py`. The frozen files live in `data/processed/`;
they are private and gitignored.

| file | contents |
|---|---|
| `content_eval_v2_calibration_ids.csv` | 20 of the 60 v1 benchmark videos |
| `content_eval_v2_sample_ids.csv` | **fresh** 50 of the 312 non-benchmark mature development videos |
| `content_eval_v2_relabel_ids.csv` | 10 of the fresh 50 (2 per category group), for delayed re-labels |
| `content_eval_v2_labels.xlsx` | blind template: sheets `calibration`, `fresh`, `field_guide` |
| `content_eval_v2_relabels.xlsx` | blind template for the delayed re-labels |

**Sampling:**
- **Allowed stratifiers only:** inferred category group, posting period and local `speech_present`.
- **Never used:** sales, orders, GMV, commission, views or engagement, model predictions, v1 extractor outputs,
  holdout or immature data.
- **Method:** a fixed seed (20261124). Each category group takes a round-robin over its period × speech cells.
- **Quotas:**
  - fresh: fitness 15, fragrance 15, apparel 7, supplements 7, other/small 6;
  - calibration: 5 / 5 / 3 / 3 / 4.
- **Checks:** the sets don't overlap; calibration ⊂ v1 benchmark; fresh ∩ v1 benchmark = ∅; every id is a mature
  development video.

**Discipline:**
- **Calibration** videos may be used freely to revise definitions and the prompt.
- **The fresh 50** are scored **exactly once**, only after the schema and prompt fingerprints are frozen.
- If the schema or prompt changes after seeing results on the fresh 50, they are no longer a fresh evaluation set. A
  new fresh set must be drawn, and the old 50 can only serve as calibration.
- **Blind labeling:** the templates show only an id and the local video path. They include no caption, no TikTok
  link (the page shows the caption and engagement), no outcomes and no extractor outputs.
- **Re-labels** are done at least 7 days after the fresh labels, without looking at the first answers.
