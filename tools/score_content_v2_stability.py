"""Stage 2 stability: compare the replicate-2 content_v2_p2 extraction of the 10 frozen relabel ids against their
replicate-1 (fresh first-pass) extraction. Scored ONCE; written before the replicate run.

Method (pre-registered, schema acceptance_criteria.stage_2_stability: ">= 90% of values"):
- only the four Stage 1 passing fields: hook_message, face_in_first_3s, purchase_cta, price_or_deal
  (hook_text_overlay and result_claim failed Stage 1 and are not evaluated);
- values = the cached `output` (after the evidence rule) of each replicate;
- hook_message is compared after the frozen merge map (hook_message_model), as every acceptance check is;
  raw agreement is printed for information only;
- PASS per field = agreement >= 90% of the 10 videos (>= 9/10). Overall agreement over the 40 values is reported
  but decides nothing.
No human labels, outcomes, engagement, predictions or holdout data are read.

Usage (project root):  .venv\\Scripts\\python.exe tools\\score_content_v2_stability.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/processed/content_extractions_content_v2_p2.jsonl"
RELABEL_IDS = ROOT / "data/processed/content_eval_v2_relabel_ids.csv"
MERGE_MAP = ROOT / "data/processed/content_eval_v2_hook_merge_map.json"
OUT = ROOT / "data/processed/content_eval_v2_stage2_stability.json"
PROMPT_FP = "64c180d51a80efcb1720c2efb63a416ce062571a170dddfb6bc3f5c257c791d5"
FIELDS = ["hook_message", "face_in_first_3s", "purchase_cta", "price_or_deal"]
PASS_SHARE = 0.90


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: Stage 2 is scored exactly once.")
    merge = json.loads(MERGE_MAP.read_text(encoding="utf-8"))["merge_map"]
    ids = pd.read_csv(RELABEL_IDS, dtype={"id": str})["id"].tolist()
    assert len(ids) == 10
    recs = [json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()]
    rep = {k: {r["id"]: r for r in recs if r["set"] == "fresh" and r["replicate"] == k} for k in (1, 2)}
    assert set(ids) <= set(rep[1]) and set(rep[2]) == set(ids), f"{len(rep[2])} replicate-2 records"
    assert all(rep[k][i]["prompt_fingerprint"] == PROMPT_FP for k in (1, 2) for i in ids)
    labels_row = {}                                           # F-row names only, for readable reporting
    try:
        lab = pd.read_csv(ROOT / "data/processed/content_eval_v2_fresh_labels_final.csv", dtype=str, usecols=["label_row", "id"])
        labels_row = dict(zip(lab["id"], lab["label_row"]))
    except (FileNotFoundError, ValueError):
        pass

    results, total = {}, 0
    for f in FIELDS:
        a = {i: rep[1][i]["output"][f] for i in ids}
        b = {i: rep[2][i]["output"][f] for i in ids}
        if f == "hook_message":
            raw_agree = sum(a[i] == b[i] for i in ids)
            a, b = {i: merge[v] for i, v in a.items()}, {i: merge[v] for i, v in b.items()}
        agree = sum(a[i] == b[i] for i in ids)
        total += agree
        dis = [{"label_row": labels_row.get(i, ""), "id": i, "replicate_1": a[i], "replicate_2": b[i],
                "raw_1": rep[1][i]["output"][f], "raw_2": rep[2][i]["output"][f],
                "evidence_1": rep[1][i]["audit"]["evidence"].get(f, ""),
                "evidence_2": rep[2][i]["audit"]["evidence"].get(f, "")} for i in ids if a[i] != b[i]]
        passed = agree / len(ids) >= PASS_SHARE
        results[f] = {"agree": agree, "n": len(ids), "share": agree / len(ids), "stage2_pass": passed,
                      "disagreements": dis, **({"raw_agree": raw_agree} if f == "hook_message" else {})}
        print(f"\n=== {f}{' (merged)' if f == 'hook_message' else ''}: {agree}/{len(ids)} ({agree / len(ids):.0%}) "
              f"STAGE 2 {'PASS' if passed else 'FAIL'}" + (f" | raw before merge {raw_agree}/10" if f == "hook_message" else ""))
        for d in dis:
            print(f"  - {d['label_row']} rep1={d['replicate_1']} (raw {d['raw_1']}) rep2={d['replicate_2']} (raw {d['raw_2']})"
                  f"\n      rep1 evidence: {d['evidence_1']}\n      rep2 evidence: {d['evidence_2']}")
    cost = sum(rep[2][i]["usage"]["cost_usd"] for i in ids)
    print(f"\noverall (information only): {total}/{len(FIELDS) * len(ids)} ({total / (len(FIELDS) * len(ids)):.1%})"
          f" | replicate-2 cost ${cost:.2f}")
    OUT.write_text(json.dumps({"prompt_fingerprint": PROMPT_FP, "ids": ids, "overall_agree": total,
                               "overall_n": len(FIELDS) * len(ids), "cost_usd": round(cost, 4), "results": results},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT.name} (scored once)")


if __name__ == "__main__":
    main()
