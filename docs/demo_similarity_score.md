# Demo: historical similarity score

The demo's "Earlier videos like this one" panel shows the 5 most similar earlier videos (R1, K = 5) from
[`tools/similarity_engine.py`](../tools/similarity_engine.py). The similarity score shown on each card ("0.78 similar")
is computed as below. It chooses which earlier videos to show. **It is not a prediction**, and the comparables' sales
describe what happened then, not what the new video will do.

## Formula

```
similarity = 0.5 × caption similarity + 0.3 × category match + 0.2 × duration similarity
```

Each part is between 0 and 1 and the weights sum to 1, so the total is also between 0 and 1. A weight is the most
that part can contribute.

| part | weight | definition |
|---|---|---|
| caption similarity | 0.5 | Cosine similarity of the two captions' TF-IDF vectors (500 terms, 1–2-grams, same settings as the Stage 1 text block). The vocabulary is fitted only on the eligible earlier videos. 1 = the same distinctive words, 0 = no shared words or an empty caption. |
| category match | 0.3 | 1 if `inf_product_category` is the same, else 0. |
| duration similarity | 0.2 | `exp(−|log(1 + d₁) − log(1 + d₂)|)`. 1 = same length; about 0.5 when one video is roughly twice as long. Nothing is fitted. |

- **The weights are fixed.** They were set before evaluation and never tuned on sales or other outcomes.
- **Eligibility:** only development videos posted at least 30 days before the query (outcome already known), never
  the query itself, never the holdout.
- **Selection uses only** caption, category and duration. Outcomes are joined by id after the five comparables are
  fixed.
- **Ties** are broken by video id, so the result is deterministic.

## Worked example (demo Case 01, comparable #1)

Query: fitness equipment, 29 s. Comparable: fitness equipment, 9 s.

| part | value | weighted |
|---|---|---|
| caption cosine | 0.823 | 0.5 × 0.823 = 0.412 |
| category match | same → 1 | 0.3 × 1 = 0.300 |
| duration | log(1+29) = 3.401, log(1+9) = 2.303, difference 1.098, exp(−1.098) = 0.333 | 0.2 × 0.333 = 0.067 |
| **total** | | **0.778** (shown as "0.78 similar") |

The example also shows the main limitation: the match is driven by caption words and category, while a 9 s clip and a
29 s video may be filmed very differently. Filming format is not measured.

## What the evaluation found (see notebook "Historical-similarity prototype v1")

- **Manual review:** 70% of top-5 comparables were judged genuinely similar. The main gap was filming format.
- **Neighbors' sale rate** predicted the query's sale no better than the plain same-category base rate (ROC-AUC 0.605
  vs 0.607).
- **So comparables are shown individually,** with each one's actual result, and never aggregated into a forecast.
