"""Freeze the v2 content-feature validation samples and write the blind labeling templates.

No API calls, no model fitting, no outcome data. Reads only:
- shop_videos_modeling.csv: id, post_datetime, inf_product_category, mature_split, target_mature
- content_eval_v1_sample_ids.csv: the v1 benchmark ids (the calibration pool)
- content_transcripts_v1.jsonl: local transcripts (for the speech_present stratifier)
- docs/content_feature_schema_v2.json: field definitions, the speech_present rule

Samples (deterministic, seeded):
- calibration: 20 of the 60 v1 benchmark videos (may be used to revise the v2 prompt)
- fresh:       50 of the 312 non-benchmark mature development videos (scored once, after freezing)
- relabel:     10 of the fresh 50 (delayed consistency re-labels)
Stratified only by inferred product category, posting period and local speech_present.

Frozen outputs are never overwritten: if they already exist, the script re-derives the samples and
checks they are identical, then stops.

Usage (from the project root):
    .venv\\Scripts\\python.exe tools\\prepare_content_v2_validation.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "docs/content_feature_schema_v2.json"
MODELING_CSV = ROOT / "data/processed/shop_videos_modeling.csv"
V1_BENCHMARK_IDS = ROOT / "data/processed/content_eval_v1_sample_ids.csv"
TRANSCRIPTS = ROOT / "data/processed/content_transcripts_v1.jsonl"
OUT_CALIBRATION = ROOT / "data/processed/content_eval_v2_calibration_ids.csv"
OUT_FRESH = ROOT / "data/processed/content_eval_v2_sample_ids.csv"
OUT_RELABEL = ROOT / "data/processed/content_eval_v2_relabel_ids.csv"
OUT_LABELS = ROOT / "data/processed/content_eval_v2_labels.xlsx"
OUT_RELABELS = ROOT / "data/processed/content_eval_v2_relabels.xlsx"

READ_COLUMNS = ["id", "post_datetime", "inf_product_category", "mature_split", "target_mature"]
FROZEN_TRANSCRIBE_CONFIG = {"engine": "faster-whisper", "model": "small", "device": "cpu", "compute_type": "int8",
                            "vad_filter": True, "beam_size": 5}
PERIODS = [("Jun-Sep 2025", None, "2025-10-01"), ("Oct-Nov 2025", "2025-10-01", "2025-12-01"),
           ("Dec 2025", "2025-12-01", "2026-01-01"), ("Jan-May 2026", "2026-01-01", None)]
GROUPS = ["fitness_equipment", "fragrance", "apparel", "supplements", "other_small"]
FRESH_QUOTA = {"fitness_equipment": 15, "fragrance": 15, "apparel": 7, "supplements": 7, "other_small": 6}
CALIBRATION_QUOTA = {"fitness_equipment": 5, "fragrance": 5, "apparel": 3, "supplements": 3, "other_small": 4}
RELABEL_PER_GROUP = 2
SEED = 20261124
FORBIDDEN_TEMPLATE_PATTERN = (r"caption|description|order|gmv|commission|sale|view|like|comment|share|engag|tier|target|"
                              r"pred|score|stage|v1_|split|mature|inf_|gt_|audit|category|period|post|date|speech_present")


# ---------------------------------------------------------------- speech_present (rule from the schema)
def speech_present(record: dict, rule: dict) -> bool:
    """Deterministic: the same transcript record always gives the same answer (see schema local_features)."""
    if not record["has_audio"]:
        return False
    fillers = set(rule["filler_phrases"])
    words = 0
    for seg in record["segments"]:
        t = unicodedata.normalize("NFKC", seg["text"]).lower()
        t = re.sub(r"\[[^\]]*\]", " ", t)
        t = re.sub(r"\([^)]*\)", " ", t)
        t = re.sub("[♪♫♬♩]", " ", t)
        t = "".join(ch if (ch.isalnum() or ch == "'" or ch.isspace()) else " " for ch in t)
        t = " ".join(t.split())
        if not t or t in fillers:
            continue
        words += sum(1 for tok in t.split() if any(ch.isalnum() for ch in tok))
    return words >= rule["threshold_words"]


def _self_test(rule: dict) -> None:
    mk = lambda *texts: {"has_audio": True, "segments": [{"text": x} for x in texts]}
    assert not speech_present(mk("you", "Thanks for watching!", "♪ ♪"), rule)
    assert not speech_present(mk("[Music]", "one two three four five six seven"), rule)          # 7 words
    assert speech_present(mk("(laughs) one two three four five six seven eight"), rule)          # 8 words
    assert not speech_present({"has_audio": False, "segments": [{"text": "a b c d e f g h i j"}]}, rule)
    assert speech_present(mk("You", "I've been using this for two weeks, it's great"), rule)


# ---------------------------------------------------------------- sampling
def period_of(ts: pd.Timestamp) -> str:
    for name, start, end in PERIODS:
        if (start is None or ts >= pd.Timestamp(start)) and (end is None or ts < pd.Timestamp(end)):
            return name
    raise ValueError(ts)


def stratified_draw(pool: pd.DataFrame, quota: dict, seed: int) -> pd.DataFrame:
    """Per category group: round-robin over (period x speech) cells in a fixed order, taking a seeded-random
    video from each non-empty cell, until the quota is met. Balances periods and speech as far as the pool allows."""
    rng = np.random.default_rng(seed)
    cell_order = [(p, s) for k, (p, _, _) in enumerate(PERIODS) for s in ([True, False] if k % 2 == 0 else [False, True])]
    cell_order = cell_order[0::2] + cell_order[1::2]          # visit every period once before any period twice
    picked = []
    for group in GROUPS:
        g = pool[pool["category_group"] == group].sort_values("id")
        assert len(g) >= quota[group], f"pool too small for {group}"
        cells = {c: list(rng.permutation(g.loc[(g["period"] == c[0]) & (g["speech_present"] == c[1]), "id"].tolist()))
                 for c in cell_order}
        taken = []
        while len(taken) < quota[group]:
            for c in cell_order:
                if len(taken) < quota[group] and cells[c]:
                    taken.append(cells[c].pop(0))
        picked += taken
    return pool.set_index("id").loc[picked].reset_index()


def build_samples() -> dict:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    rule = schema["local_features"]["speech_present"]
    _self_test(rule)

    model = pd.read_csv(MODELING_CSV, usecols=READ_COLUMNS, dtype={"id": str}, parse_dates=["post_datetime"])
    dev = model[(model["mature_split"] == "train") & model["target_mature"]].copy()
    assert len(dev) == 372, len(dev)
    bench = set(pd.read_csv(V1_BENCHMARK_IDS, dtype={"id": str})["id"])
    assert len(bench) == 60 and bench <= set(dev["id"])

    transcripts = {}
    for line in TRANSCRIPTS.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["config"] == FROZEN_TRANSCRIBE_CONFIG:
            transcripts[r["id"]] = r
    assert set(dev["id"]) <= set(transcripts), "missing transcripts"

    dev["category_group"] = dev["inf_product_category"].where(dev["inf_product_category"].isin(GROUPS[:-1]), "other_small")
    dev["period"] = dev["post_datetime"].map(period_of)
    dev["speech_present"] = dev["id"].map(lambda i: speech_present(transcripts[i], rule))

    cal = stratified_draw(dev[dev["id"].isin(bench)], CALIBRATION_QUOTA, SEED + 1)
    fresh = stratified_draw(dev[~dev["id"].isin(bench)], FRESH_QUOTA, SEED + 2)
    rng = np.random.default_rng(SEED + 3)
    relabel = [i for gname in GROUPS
               for i in rng.permutation(sorted(fresh.loc[fresh["category_group"] == gname, "id"]))[:RELABEL_PER_GROUP]]

    # ---- hard checks
    all_dev = set(dev["id"])
    assert len(cal) == 20 and len(fresh) == 50 and len(relabel) == 10
    assert cal["id"].is_unique and fresh["id"].is_unique
    assert not set(cal["id"]) & set(fresh["id"]), "calibration and fresh sets overlap"
    assert set(cal["id"]) <= bench and not set(fresh["id"]) & bench
    assert set(cal["id"]) | set(fresh["id"]) <= all_dev, "a selected id is not a mature development video"
    assert set(relabel) <= set(fresh["id"])
    return {"schema": schema, "dev": dev, "cal": cal, "fresh": fresh, "relabel": relabel}


# ---------------------------------------------------------------- templates
LABEL_FIELDS = ["hook_message", "hook_text_overlay", "face_in_first_3s", "purchase_cta", "price_or_deal", "result_claim"]
FIRST_3S = {"hook_message", "hook_text_overlay", "face_in_first_3s"}


def _label_frame(ids: list, prefix: str, seed: int) -> pd.DataFrame:
    order = list(np.random.default_rng(seed).permutation(sorted(ids)))      # shuffled: no grouping by category/period
    df = pd.DataFrame({"label_row": [f"{prefix}{k:02d}" for k in range(1, len(order) + 1)], "id": order,
                       "video_file": [f"data/raw/videos/{i}.mp4" for i in order]})
    for col in LABEL_FIELDS + ["speech_yes_no", "notes"]:
        df[col] = ""
    return df


def write_workbook(path: Path, sheets: dict, schema: dict, instructions: list) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    allowed = {f: schema["fields"][f]["allowed"] for f in LABEL_FIELDS}
    allowed["speech_yes_no"] = schema["labeling_only_columns"]["speech_yes_no"]["allowed"]
    wb = Workbook()
    ws = wb.active
    ws.title = "instructions"
    for line in instructions:
        ws.append([line])
    ws.column_dimensions["A"].width = 140
    for name, df in sheets.items():
        assert not [c for c in df.columns if re.search(FORBIDDEN_TEMPLATE_PATTERN, c)], "forbidden column in template"
        sh = wb.create_sheet(name)
        sh.append(list(df.columns))
        for row in df.itertuples(index=False):
            sh.append([str(v) for v in row])
        for k, col in enumerate(df.columns, start=1):
            sh.column_dimensions[get_column_letter(k)].width = 34 if col in ("video_file", "notes") else 21
            sh.cell(1, k).font = Font(bold=True)
            if col in allowed:
                dv = DataValidation(type="list", formula1='"' + ",".join(allowed[col]) + '"', allow_blank=True,
                                    showErrorMessage=True, errorTitle="Not an allowed value",
                                    error=f"{col}: choose one of {', '.join(allowed[col])}")
                dv.add(f"{get_column_letter(k)}2:{get_column_letter(k)}{len(df) + 1}")
                sh.add_data_validation(dv)
        sh.freeze_panes = "D2"
    ref = wb.create_sheet("field_guide")
    ref.append(["column", "watch", "allowed values", "definition", "decision rules"])
    for f in LABEL_FIELDS:
        spec = schema["fields"][f]
        ref.append([f, "first 3 s only (pause at 3 s)" if f in FIRST_3S else "whole video, audio on",
                    ", ".join(spec["allowed"]), spec["definition"], "\n".join(spec["decision_rules"])])
    sp = schema["labeling_only_columns"]["speech_yes_no"]
    ref.append(["speech_yes_no", "whole video, audio on", ", ".join(sp["allowed"]), sp["definition"], ""])
    ref.append(["notes", "", "free text", schema["labeling_only_columns"]["notes"]["definition"], ""])
    ref.append([])
    ref.append(["general rules", "", "", "\n".join(f"{k}: {v}" for k, v in schema["general_rules"].items()
                                                   if k in ("caption", "first_3_seconds", "on_screen_text_exclusions", "unclear")), ""])
    for k, w in zip("ABCDE", (20, 30, 40, 70, 90)):
        ref.column_dimensions[k].width = w
    for row in ref.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


INSTRUCTIONS = [
    "v2 content labels (blind). Label from the LOCAL video file only (data/raw/videos/<id>.mp4).",
    "Do NOT open the TikTok page for these videos: it shows the caption, views, likes and comments.",
    "Order: 1) sheet 'calibration' (20 videos)  2) sheet 'fresh' (50 videos). Rows are shuffled on purpose.",
    "For each video: play the first 3 seconds and PAUSE at 3 s; label hook_message, hook_text_overlay, face_in_first_3s.",
    "Then play the whole video with audio on; label purchase_cta, price_or_deal, result_claim and speech_yes_no.",
    "Use only the dropdown values (see sheet 'field_guide'). Prefer 'unclear' over guessing. Use 'notes' for anything ambiguous.",
    "Ignore the caption completely (it is not shown here on purpose).",
    "Do not change ids, row order, column names or sheet names. Blank = not labeled yet.",
    "The delayed re-label file (content_eval_v2_relabels.xlsx) must not be opened until at least 7 days after the fresh sheet is complete.",
]
RELABEL_INSTRUCTIONS = [
    "v2 DELAYED RE-LABELS (consistency check). Open only at least 7 days after finishing the 'fresh' sheet.",
    "Do NOT look at your earlier answers in content_eval_v2_labels.xlsx while doing this.",
] + INSTRUCTIONS[1:2] + INSTRUCTIONS[3:8]


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    s = build_samples()
    schema, cal, fresh, relabel = s["schema"], s["cal"], s["fresh"], s["relabel"]
    cols = ["id", "category_group", "inf_product_category", "period", "speech_present"]
    outputs = {OUT_CALIBRATION: cal[cols].assign(set="calibration"),
               OUT_FRESH: fresh[cols].assign(set="fresh"),
               OUT_RELABEL: pd.DataFrame({"id": relabel, "set": "relabel"})}
    existing = [p for p in list(outputs) + [OUT_LABELS, OUT_RELABELS] if p.exists()]
    if existing:
        for p, df in outputs.items():
            if p.exists():
                assert pd.read_csv(p, dtype={"id": str})["id"].tolist() == df["id"].tolist(), f"{p.name} differs from re-derivation"
        print("Frozen files already exist; re-derivation matches. Nothing overwritten:", [p.name for p in existing])
        return
    for p, df in outputs.items():
        df.to_csv(p, index=False)
    write_workbook(OUT_LABELS, {"calibration": _label_frame(cal["id"].tolist(), "C", SEED + 4),
                                "fresh": _label_frame(fresh["id"].tolist(), "F", SEED + 5)}, schema, INSTRUCTIONS)
    write_workbook(OUT_RELABELS, {"relabel": _label_frame(relabel, "R", SEED + 6)}, schema, RELABEL_INSTRUCTIONS)

    schema_fp = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
    print("schema content_v2 fingerprint:", schema_fp)
    for name, df in [("calibration", cal), ("fresh", fresh)]:
        print(f"\n== {name} (n={len(df)}) ==")
        print(pd.crosstab([df["category_group"]], [df["period"], df["speech_present"]], margins=True).to_string())
    print("\nrelabel ids by group:", fresh.set_index("id").loc[relabel, "category_group"].value_counts().to_dict())
    print("\nWrote:", ", ".join(p.name for p in list(outputs) + [OUT_LABELS, OUT_RELABELS]))


if __name__ == "__main__":
    main()
