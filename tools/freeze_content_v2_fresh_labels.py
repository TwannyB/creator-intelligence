"""Freeze the final fresh-50 HUMAN labels and the hook_message merge map (one time; never overwrites).

Inputs (human labels only, no extractor outputs, no outcomes):
- the `fresh` sheet of data/processed/content_eval_v2_labels.xlsx (read-only);
- the labeler's recorded decisions, data/processed/content_eval_v2_fresh_corrections.csv
  (corrections change a label; clarifications only add to the note);
- the frozen v2 schema (fingerprint-checked) and data/processed/content_eval_v2_sample_ids.csv (the fresh 50 ids).

Outputs (private, gitignored, written once; the script refuses if either exists):
- data/processed/content_eval_v2_fresh_labels_final.csv: the frozen labels the fresh evaluation is scored against;
- data/processed/content_eval_v2_hook_merge_map.json: the pre-registered merge map plus counts and the sha256 of
  the frozen labels file. Rule (schema): a hook_message value other than unclear given to fewer than 5% of the
  fresh 50 by the human labels is merged into `other`, identically for labels and extractor outputs.

Usage (project root):
    .venv\\Scripts\\python.exe tools\\freeze_content_v2_fresh_labels.py            # preview only, writes nothing
    .venv\\Scripts\\python.exe tools\\freeze_content_v2_fresh_labels.py --write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_content_v2_labels import (EXPECTED_ROWS, LABEL_COLS, ROOT, SCHEMA_V2_FINGERPRINT,  # noqa: E402
                                     apply_decisions, audit, load_schema, read_sheet)

SAMPLE_IDS = ROOT / "data/processed/content_eval_v2_sample_ids.csv"
LABELS_FINAL = ROOT / "data/processed/content_eval_v2_fresh_labels_final.csv"
MERGE_MAP = ROOT / "data/processed/content_eval_v2_hook_merge_map.json"
MERGE_SHARE = 0.05                                   # "fewer than 5% of the fresh 50" (schema merge_rule)


def build() -> tuple:
    schema = load_schema()
    assert "fewer than 5% of the fresh 50" in schema["fields"]["hook_message"]["merge_rule"]
    df, decided, _ = apply_decisions(read_sheet("fresh"), "fresh")
    sample = pd.read_csv(SAMPLE_IDS, dtype={"id": str})
    assert len(sample) == 50 and (sample["set"] == "fresh").all()
    assert len(df) == EXPECTED_ROWS["fresh"] and set(df["id"]) == set(sample["id"]) and df["id"].is_unique
    res = audit(df, schema, EXPECTED_ROWS["fresh"])
    assert not (res["action"] == "Fill in / fix the value").any(), "incomplete or invalid labels"
    undecided = pd.Series([(i, f) not in decided for i, f in zip(res["id"], res["field"])], index=res.index, dtype=bool)
    open_high = res[(res["confidence"] == "high") & undecided]
    assert open_high.empty, f"unresolved high-confidence audit findings:\n{open_high}"

    n = len(df)
    allowed = schema["fields"]["hook_message"]["allowed"]
    counts = df["hook_message"].value_counts().reindex(allowed, fill_value=0).astype(int).to_dict()
    merge = {v: ("other" if v not in ("unclear", "other") and counts[v] < MERGE_SHARE * n else v) for v in allowed}
    return df, counts, merge, n


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the two frozen files (refuses if either exists)")
    args = ap.parse_args()
    df, counts, merge, n = build()

    print(f"final fresh human labels: {n} rows (decisions applied in memory; workbook unchanged)\n")
    for c in LABEL_COLS:
        vc = df[c].value_counts()
        print(f"  {c:18s} " + ", ".join(f"{k} {v} ({v / n:.0%})" for k, v in vc.items()))
    print(f"\nhook_message counts (threshold: fewer than {MERGE_SHARE * n:g} of {n} -> other): {counts}")
    print(f"merge map: {merge}")
    merged = df["hook_message"].map(merge).value_counts().to_dict()
    print(f"hook_message_model distribution (human): {merged}")

    if not args.write:
        print("\nPREVIEW ONLY: nothing written (use --write to freeze).")
        return
    for p in (LABELS_FINAL, MERGE_MAP):
        if p.exists():
            raise SystemExit(f"{p.name} already exists; frozen files are never overwritten.")
    df[["label_row", "id"] + LABEL_COLS + ["notes"]].to_csv(LABELS_FINAL, index=False)
    labels_sha = hashlib.sha256(LABELS_FINAL.read_bytes()).hexdigest()
    corrections_sha = hashlib.sha256((ROOT / "data/processed/content_eval_v2_fresh_corrections.csv").read_bytes()).hexdigest()
    MERGE_MAP.write_text(json.dumps({
        "field": "hook_message", "derived_column": "hook_message_model", "frozen_on": date.today().isoformat(),
        "rule": "value other than unclear given to fewer than 5% of the fresh 50 by the HUMAN labels -> other; "
                "applied identically to human labels and extractor outputs; raw extractor values stay in the cache",
        "n_fresh": n, "threshold_count_lt": MERGE_SHARE * n, "human_counts": counts, "merge_map": merge,
        "schema_fingerprint": SCHEMA_V2_FINGERPRINT, "labels_final_file": LABELS_FINAL.name,
        "labels_final_sha256": labels_sha, "fresh_corrections_sha256": corrections_sha,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {LABELS_FINAL.name} (sha256 {labels_sha}) and {MERGE_MAP.name}")


if __name__ == "__main__":
    main()
