"""Stages 3 (support) and 4 (category / time stand-in) for the v2 fields that passed Stages 1-2. Scored ONCE.

Written before the full development extraction finished. Inputs (no outcomes):
- the replicate-1 content_v2_p2 record of each of the 372 development videos (calibration, fresh and development
  records all count; there must be exactly one per video);
- data/processed/shop_videos_modeling.csv, columns id, mature_split, inf_product_category, post_datetime ONLY;
- the frozen hook_message merge map;
- for the rule sanity check, v1 `product_demo` (replicate 1 of content_extractions_content_v1_p1.jsonl).

Method (pre-registered, schema acceptance_criteria stages 3-4):
Stage 3: after the merge, every modeled value (hook_message: the merge-map targets other than unclear; binary
  fields: yes and no) appears in >= 5% of the 372 AND >= 20 videos. unclear is exempt but must be <= 20%.
Stage 4 (unclear rows excluded from these statistics only):
  - large category: inf_product_category with >= 30 of the 372 development videos;
  - within-category variation in a large category: minority share >= 10% (binary: less common value; hook_message:
    1 - share of the most common value) AND minority count >= 8;
  - bias-corrected Cramer's V (Bergsma 2013) vs (a) category with categories < 10 videos pooled into 'small' and
    (b) posting period in the 4 frozen bins (same bins as tools/prepare_content_v2_validation.py);
  - REJECT if either V >= 0.50; else ACCEPT if variation in >= 2 large categories, ACCEPT flagged single-category
    if exactly 1, REJECT if none; an accepted field with either V in [0.30, 0.50) is flagged moderate association.
A field that fails Stage 3 is reported through Stage 4 too, for information, but is not eligible.
Writes data/processed/content_eval_v2_stages34.json once (refuses to overwrite).

Usage (project root):  .venv\\Scripts\\python.exe tools\\score_content_v2_stages34.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_content_v2_validation import PERIODS, period_of  # noqa: E402  (frozen period bins)

ROOT = Path(__file__).resolve().parents[1]
CACHE_V2 = ROOT / "data/processed/content_extractions_content_v2_p2.jsonl"
CACHE_V1 = ROOT / "data/processed/content_extractions_content_v1_p1.jsonl"
MODELING_CSV = ROOT / "data/processed/shop_videos_modeling.csv"
MERGE_MAP = ROOT / "data/processed/content_eval_v2_hook_merge_map.json"
OUT = ROOT / "data/processed/content_eval_v2_stages34.json"
PROMPT_FP = "64c180d51a80efcb1720c2efb63a416ce062571a170dddfb6bc3f5c257c791d5"
FIELDS = ["hook_message", "face_in_first_3s", "purchase_cta", "price_or_deal"]
SUPPORT_SHARE, SUPPORT_COUNT, UNCLEAR_MAX = 0.05, 20, 0.20
LARGE_CAT, SMALL_CAT, VAR_SHARE, VAR_COUNT = 30, 10, 0.10, 8
V_REJECT, V_MODERATE = 0.50, 0.30


def cramers_v_bc(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramer's V (Bergsma 2013), chi-square without continuity correction."""
    t = pd.crosstab(x, y)
    if min(t.shape) < 2:
        return float("nan")
    n = t.values.sum()
    chi2 = chi2_contingency(t.values, correction=False)[0]
    r, k = t.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / min(kc - 1, rc - 1)))


def stage4(values: pd.Series, meta: pd.DataFrame, multi: bool) -> dict:
    keep = values != "unclear"
    v, m = values[keep], meta[keep]
    cat_counts_all = meta["inf_product_category"].value_counts()          # category sizes over all 372
    pooled = m["inf_product_category"].where(m["inf_product_category"].map(cat_counts_all) >= SMALL_CAT, "small")
    v_cat, v_per = cramers_v_bc(v, pooled), cramers_v_bc(v, m["period"])
    large = sorted(cat_counts_all[cat_counts_all >= LARGE_CAT].index)
    within = {}
    for c in large:
        vc = v[m["inf_product_category"] == c].value_counts()
        n = int(vc.sum())
        minority = (n - int(vc.max())) if multi else (int(vc.min()) if len(vc) == 2 else 0)
        within[c] = {"n": n, "dist": vc.to_dict(), "minority_count": minority,
                     "minority_share": minority / n if n else 0.0,
                     "varies": bool(n and minority / n >= VAR_SHARE and minority >= VAR_COUNT)}
    n_var = sum(w["varies"] for w in within.values())
    if (v_cat >= V_REJECT) or (v_per >= V_REJECT):
        decision, flags = "REJECT (category or time stand-in)", []
    elif n_var >= 2:
        decision, flags = "ACCEPT", []
    elif n_var == 1:
        decision, flags = "ACCEPT", ["single-category"]
    else:
        decision, flags = "REJECT (no within-category variation)", []
    if decision == "ACCEPT" and any(V_MODERATE <= x < V_REJECT for x in (v_cat, v_per)):
        flags.append("moderate association")
    return {"n_used": int(keep.sum()), "V_category": v_cat, "V_period": v_per, "large_categories": within,
            "n_large_with_variation": n_var, "decision": decision, "flags": flags,
            "pass": decision == "ACCEPT"}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: Stages 3-4 are scored exactly once.")
    meta = pd.read_csv(MODELING_CSV, usecols=["id", "mature_split", "inf_product_category", "post_datetime"],
                       dtype={"id": str}, parse_dates=["post_datetime"])
    meta = meta[meta["mature_split"] == "train"].set_index("id")
    assert len(meta) == 372
    meta["period"] = meta["post_datetime"].map(period_of)
    assert set(meta["period"]) <= {p for p, _, _ in PERIODS}

    recs = [json.loads(l) for l in CACHE_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    first = [r for r in recs if r["replicate"] == 1 and r["id"] in meta.index]
    assert len(first) == 372 and len({r["id"] for r in first}) == 372, f"{len(first)} first-pass records"
    assert all(r["prompt_fingerprint"] == PROMPT_FP for r in first)
    out_v2 = pd.DataFrame({r["id"]: r["output"] for r in first}).T.loc[meta.index]
    merge = json.loads(MERGE_MAP.read_text(encoding="utf-8"))["merge_map"]
    out_v2["hook_message"] = out_v2["hook_message"].map(merge)

    print(f"372 development videos | period bins {meta['period'].value_counts().reindex([p for p, _, _ in PERIODS]).to_dict()}")
    cats = meta["inf_product_category"].value_counts()
    print(f"categories: {cats.to_dict()}\nlarge (>= {LARGE_CAT}): {sorted(cats[cats >= LARGE_CAT].index)} | "
          f"pooled into 'small' (< {SMALL_CAT}): {sorted(cats[cats < SMALL_CAT].index)}")

    results = {}
    for f in FIELDS:
        v = out_v2[f]
        modeled = sorted({t for t in merge.values() if t != "unclear"}) if f == "hook_message" else ["no", "yes"]
        counts = v.value_counts().to_dict()
        unclear = counts.get("unclear", 0) / len(v)
        support = {m: {"count": int(counts.get(m, 0)), "share": counts.get(m, 0) / len(v),
                       "ok": counts.get(m, 0) >= SUPPORT_COUNT and counts.get(m, 0) / len(v) >= SUPPORT_SHARE}
                   for m in modeled}
        s3 = all(s["ok"] for s in support.values()) and unclear <= UNCLEAR_MAX
        s4 = stage4(v, meta, multi=(f == "hook_message"))
        results[f] = {"distribution": counts, "unclear_share": unclear, "support": support, "stage3_pass": s3,
                      "stage4": s4}
        print(f"\n=== {f} ===\nStage 3 {'PASS' if s3 else 'FAIL'} | distribution {counts} | unclear {unclear:.1%}")
        for m, s in support.items():
            print(f"  {m:10s} {s['count']:4d} ({s['share']:.1%}) {'ok' if s['ok'] else 'BELOW MINIMUM'}")
        print(f"Stage 4 {s4['decision']}{' [' + ', '.join(s4['flags']) + ']' if s4['flags'] else ''} | "
              f"V(category) {s4['V_category']:.3f} | V(period) {s4['V_period']:.3f} | n used {s4['n_used']} | "
              f"large categories with variation {s4['n_large_with_variation']}")
        for c, w in s4["large_categories"].items():
            print(f"  {c:22s} n {w['n']:3d} minority {w['minority_count']:3d} ({w['minority_share']:.0%}) "
                  f"{'varies' if w['varies'] else '-'} {w['dist']}")

    v1 = [json.loads(l) for l in CACHE_V1.read_text(encoding="utf-8").splitlines() if l.strip()]
    v1 = {r["id"]: r["output"]["product_demo"] for r in v1 if r["replicate"] == 1 and r["id"] in meta.index}
    assert len(v1) == 372
    pd_v1 = pd.Series(v1).loc[meta.index]
    s4v1 = stage4(pd_v1, meta, multi=pd_v1[pd_v1 != "unclear"].nunique() > 2)
    print(f"\n=== rule sanity check: v1 product_demo (v1 results unchanged) ===\ndistribution {pd_v1.value_counts().to_dict()}"
          f"\nStage 4 {s4v1['decision']}{' [' + ', '.join(s4v1['flags']) + ']' if s4v1['flags'] else ''} | "
          f"V(category) {s4v1['V_category']:.3f} | V(period) {s4v1['V_period']:.3f} | "
          f"large categories with variation {s4v1['n_large_with_variation']}")
    for c, w in s4v1["large_categories"].items():
        print(f"  {c:22s} n {w['n']:3d} minority {w['minority_count']:3d} ({w['minority_share']:.0%}) "
              f"{'varies' if w['varies'] else '-'} {w['dist']}")

    cost = sum(r["usage"]["cost_usd"] for r in first if r["set"] == "development")
    OUT.write_text(json.dumps({"prompt_fingerprint": PROMPT_FP, "results": results,
                               "v1_product_demo_sanity": {"distribution": pd_v1.value_counts().to_dict(), "stage4": s4v1},
                               "development_run_cost_usd": round(cost, 4)}, indent=2, default=str), encoding="utf-8")
    print(f"\ndevelopment-run cost ${cost:.2f} | wrote {OUT.name} (scored once)")


if __name__ == "__main__":
    main()
