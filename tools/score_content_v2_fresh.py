"""Score the one-time content_v2_p2 fresh-50 extraction against the frozen fresh human labels (Stage 1, ONCE).

Written and fixed BEFORE the fresh extraction was run. Inputs:
- data/processed/content_eval_v2_fresh_labels_final.csv (frozen; sha256 checked against the merge-map file);
- data/processed/content_eval_v2_hook_merge_map.json (frozen, pre-registered);
- the 50 `set == "fresh"` records of data/processed/content_extractions_content_v2_p2.jsonl (pinned fingerprint).
No outcomes, engagement, predictions or holdout data are read.

Method (pre-registered, schema acceptance_criteria.stage_1_agreement):
- extractor value = the cached `output` (after the evidence rule); the raw values stay untouched in the cache;
- hook_message: the frozen merge map is applied to BOTH sides (hook_message_model) before scoring;
- all 50 rows are scored; `unclear` is its own category (never merged into no);
- kappa = sklearn cohen_kappa_score over all values. It is UNDEFINED when either rater uses a single value;
  an undefined kappa cannot show kappa >= 0.60, so the field FAILS Stage 1;
- coverage = share of the extractor's values that are not unclear (human coverage reported alongside);
- PASS = kappa >= 0.60 AND extractor coverage >= 80%;
- caution flag (reporting only, does not change pass/fail): the human minority class has < 5 of 50 videos
  (for hook_message: any merged value with < 5), so one or two videos can swing kappa.

Results are written once to data/processed/content_eval_v2_fresh_stage1_scores.json (private); the script refuses
to overwrite it.

Usage (project root):  .venv\\Scripts\\python.exe tools\\score_content_v2_fresh.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
LABELS_FINAL = ROOT / "data/processed/content_eval_v2_fresh_labels_final.csv"
MERGE_MAP = ROOT / "data/processed/content_eval_v2_hook_merge_map.json"
CACHE = ROOT / "data/processed/content_extractions_content_v2_p2.jsonl"
SCORES = ROOT / "data/processed/content_eval_v2_fresh_stage1_scores.json"
PROMPT_FP = "64c180d51a80efcb1720c2efb63a416ce062571a170dddfb6bc3f5c257c791d5"
FIELDS = ["hook_message", "hook_text_overlay", "face_in_first_3s", "purchase_cta", "price_or_deal", "result_claim"]
KAPPA_MIN, COVERAGE_MIN, CAUTION_MIN_COUNT = 0.60, 0.80, 5


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    if SCORES.exists():
        raise SystemExit(f"{SCORES.name} exists: Stage 1 on the fresh 50 is scored exactly once.")
    mm = json.loads(MERGE_MAP.read_text(encoding="utf-8"))
    assert hashlib.sha256(LABELS_FINAL.read_bytes()).hexdigest() == mm["labels_final_sha256"], "frozen labels changed"
    merge = mm["merge_map"]
    human = pd.read_csv(LABELS_FINAL, dtype=str).fillna("").set_index("id")
    assert len(human) == 50

    recs = [json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if r["set"] == "fresh"]
    assert len(recs) == 50 and {r["id"] for r in recs} == set(human.index), f"{len(recs)} fresh records"
    assert all(r["prompt_fingerprint"] == PROMPT_FP and r["replicate"] == 1 for r in recs)
    ext = {r["id"]: r for r in recs}

    results, n = {}, len(human)
    for f in FIELDS:
        h = human[f]
        e = pd.Series({i: ext[i]["output"][f] for i in human.index})
        e_raw = pd.Series({i: ext[i]["raw_output"][f] for i in human.index})
        if f == "hook_message":
            h, e = h.map(merge), e.map(merge)
        agree = int((h == e).sum())
        defined = h.nunique() > 1 and e.nunique() > 1
        kappa = float(cohen_kappa_score(h, e)) if defined else None
        cov_e, cov_h = float((e != "unclear").mean()), float((h != "unclear").mean())
        hvc = h.value_counts()
        caution = bool(hvc.min() < CAUTION_MIN_COUNT or len(hvc) < 2)
        passed = kappa is not None and kappa >= KAPPA_MIN and cov_e >= COVERAGE_MIN
        dis = []
        for i in human.index[(h != e).values]:
            r = ext[i]
            dis.append({"label_row": human.loc[i, "label_row"], "id": i, "human": h[i], "extractor": e[i],
                        "extractor_raw": e_raw[i], "extractor_evidence": r["audit"]["evidence"].get(f, ""),
                        "opening_line": r["audit"]["opening_line"], "hook_text_0_3s": r["audit"]["hook_text_0_3s"],
                        "overall_confidence": r["audit"]["overall_confidence"], "human_note": human.loc[i, "notes"]})
        results[f] = {"agree": agree, "n": n, "kappa": kappa, "kappa_defined": defined,
                      "coverage_extractor": cov_e, "coverage_human": cov_h,
                      "human_dist": hvc.to_dict(), "extractor_dist": e.value_counts().to_dict(),
                      "extractor_raw_dist": e_raw.value_counts().to_dict(),
                      "confusion": pd.crosstab(h.rename("human"), e.rename("extractor")).to_dict(),
                      "caution_imbalance": caution, "stage1_pass": passed, "disagreements": dis}

        print(f"\n=== {f}{' (merged: hook_message_model)' if f == 'hook_message' else ''} ===")
        print(f"agreement {agree}/{n} ({agree / n:.0%}) | kappa "
              f"{'UNDEFINED (a rater uses one value)' if kappa is None else f'{kappa:.3f}'} | coverage extractor "
              f"{cov_e:.0%} (unclear {1 - cov_e:.0%}), human {cov_h:.0%} | caution {caution} | "
              f"STAGE 1 {'PASS' if passed else 'FAIL'}")
        print(f"human     {hvc.to_dict()}\nextractor {e.value_counts().to_dict()}"
              + (f"\nextractor raw (before merge) {e_raw.value_counts().to_dict()}" if f == "hook_message" else ""))
        print(pd.crosstab(h.rename("human"), e.rename("extractor"), margins=True).to_string())
        for d in dis:
            print(f"  - {d['label_row']} human={d['human']} extractor={d['extractor']} (raw {d['extractor_raw']}, "
                  f"conf {d['overall_confidence']})\n      evidence: {d['extractor_evidence']}"
                  + (f"\n      opening: {d['opening_line']!r} | text0-3s: {d['hook_text_0_3s']!r}"
                     if f in ("hook_message", "hook_text_overlay") else "")
                  + f"\n      human note: {d['human_note'] or '(none)'}")

    print("\nSUMMARY")
    print(f"{'field':18s} {'kappa':>9s} {'coverage':>9s} {'agree':>7s}  stage1  caution")
    for f, r in results.items():
        k = "undef" if r["kappa"] is None else f"{r['kappa']:.3f}"
        print(f"{f:18s} {k:>9s} {r['coverage_extractor']:>9.0%} {r['agree']:>3d}/{r['n']}  "
              f"{'PASS' if r['stage1_pass'] else 'FAIL':6s}  {'IMBALANCED' if r['caution_imbalance'] else ''}")
    cost = sum(r["usage"]["cost_usd"] for r in recs)
    SCORES.write_text(json.dumps({"prompt_fingerprint": PROMPT_FP, "labels_final_sha256": mm["labels_final_sha256"],
                                  "merge_map": merge, "cost_usd": round(cost, 4), "results": results},
                                 indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nfresh extraction cost ${cost:.2f} | wrote {SCORES.name} (scored once)")


if __name__ == "__main__":
    main()
