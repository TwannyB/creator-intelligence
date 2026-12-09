"""Batched v1 content extraction for the 312 non-benchmark mature development videos.

Nothing about the extractor is re-implemented here. The schema cell, the prompt /
fingerprint cell and the request-building / runner functions are executed
straight from the notebook source, so the frozen v1 configuration (schema,
system prompt, output schema, frame plan, transcription config, model, effort,
evidence rule) is exactly what the 60-video benchmark used. The notebook's own
asserts re-check the schema and prompt fingerprints on every run.

This script only adds:
- the target list: the 312 videos in data/processed/media_manifest_dev_v1.csv
  (mature development split, benchmark excluded), oldest first;
- batching: each run extracts at most --batch-size videos that are not yet cached
  (replicate 1). Cached videos are skipped, so an interrupted run just resumes;
- verification of the whole cache after each batch.

It never reads the manual benchmark labels or any outcome column. The holdout
and immature videos can't be selected.

Usage (from the project root, ANTHROPIC_API_KEY set in the environment):
    .venv\\Scripts\\python.exe tools\\run_content_extraction_dev.py --verify-only
    .venv\\Scripts\\python.exe tools\\run_content_extraction_dev.py --batch-size 50 --confirm-api-calls
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "creator_intelligence_data_prep.ipynb"
MODELING_CSV = ROOT / "data/processed/shop_videos_modeling.csv"
BENCHMARK_IDS_CSV = ROOT / "data/processed/content_eval_v1_sample_ids.csv"
MEDIA_MANIFEST = ROOT / "data/processed/media_manifest_dev_v1.csv"
PREP_REPORT = ROOT / "data/processed/content_media_prep_v1.csv"

EXPECTED_CAP = 387                      # 60 benchmark + 15 stability + 312 development first pass
EXPECTED_PROMPT_FINGERPRINT = "92e5919f7652bf4fcf7b01761d0321a40bd3e74e543622e0e0620020b816d2ef"
WHOLE_CELL_MARKERS = ("CONTENT_SCHEMA_V1_FINGERPRINT = ", "CONTENT_PROMPT_FINGERPRINT_FROZEN = ")
PICKED_NAMES = {"VIDEO_DIR", "frame_times", "sample_frames", "load_transcripts", "format_content_user_text",
                "build_content_request", "PRICE_PER_MTOK", "load_content_cache", "apply_evidence_rule",
                "run_content_extraction"}
LABEL_NAMES = {"_labels", "validate_content_labels", "load_manual_content_labels", "CONTENT_EVAL_LABELS_PATH",
               "read_excel", "load_workbook", "_labels_check", "content_report"}


def load_notebook_extractor() -> dict:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    ns = {"np": np, "pd": pd, "Path": Path, "json": json, "re": re}
    whole_done, picked = set(), set()
    with contextlib.redirect_stdout(io.StringIO()):          # silence the cells' own prints
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            marker = next((m for m in WHOLE_CELL_MARKERS if m in src), None)
            if marker:
                exec(compile(src, f"<notebook:{marker.strip()}>", "exec"), ns)   # includes its asserts
                whole_done.add(marker)
                continue
            if not any(n in src for n in PICKED_NAMES):
                continue
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            for node in tree.body:
                name = None
                if isinstance(node, ast.FunctionDef):
                    name = node.name
                elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    name = node.targets[0].id
                if name in PICKED_NAMES:
                    if name in picked:
                        raise RuntimeError(f"{name} defined twice in the notebook")
                    exec(compile(ast.Module([node], []), f"<notebook:{name}>", "exec"), ns)
                    picked.add(name)
    missing = (set(WHOLE_CELL_MARKERS) - whole_done) | (PICKED_NAMES - picked)
    if missing:
        raise RuntimeError(f"not found in the notebook: {sorted(missing)}")
    # Frozen-configuration checks (the cells already asserted the fingerprints; re-check explicitly).
    assert ns["content_prompt_fingerprint"]() == ns["CONTENT_PROMPT_FINGERPRINT_FROZEN"] == EXPECTED_PROMPT_FINGERPRINT
    assert ns["MAX_CONTENT_CALLS"] == EXPECTED_CAP, f"MAX_CONTENT_CALLS is {ns['MAX_CONTENT_CALLS']}, expected {EXPECTED_CAP}"
    assert not ns["RUN_CONTENT_EXTRACTOR"] and not ns["RUN_CONTENT_SMOKE_TEST"], "notebook switches must stay False"
    for fn in ("frame_times", "sample_frames", "load_transcripts", "format_content_user_text",
               "build_content_request", "apply_evidence_rule", "run_content_extraction", "load_content_cache"):
        assert not set(ns[fn].__code__.co_names) & LABEL_NAMES, f"{fn} references manual-label objects"
    return ns


def load_targets(ns: dict) -> pd.DataFrame:
    """The 312 manifest videos, oldest first, with the columns the runner needs (no outcomes)."""
    model = pd.read_csv(MODELING_CSV, usecols=["id", "duration", "video_description", "mature_split"],
                        dtype={"id": str}).set_index("id")
    bench = set(pd.read_csv(BENCHMARK_IDS_CSV, dtype=str)["id"])
    manifest = pd.read_csv(MEDIA_MANIFEST, dtype=str, keep_default_na=False)
    assert len(manifest) == 312 and (manifest["acquisition_status"] == "verified").all()
    ids = list(manifest.sort_values("seq", key=lambda s: s.astype(int))["id"])
    assert not set(ids) & bench, "benchmark video in the target list"
    assert (model.loc[ids, "mature_split"] == "train").all(), "non-development video in the target list"
    rows = pd.DataFrame({"id": ids,
                         "duration": model.loc[ids, "duration"].values,
                         "video_description": model.loc[ids, "video_description"].values})
    rows["video_path"] = rows["id"].map(lambda v: ns["VIDEO_DIR"] / f"{v}.mp4")
    assert rows["video_path"].map(Path.exists).all(), "an MP4 is missing"
    return rows, bench, model


def verify_cache(ns: dict, targets: pd.DataFrame, bench: set, model: pd.DataFrame) -> dict:
    cache = ns["load_content_cache"]()            # raises on foreign fingerprints or duplicate (id, replicate)
    fields, allowed = ns["CONTENT_FIELDS"], ns["CONTENT_ALLOWED"]
    target_ids = set(targets["id"])
    durations = model["duration"]
    decodable = pd.read_csv(PREP_REPORT, dtype={"id": str}).set_index("id")["frames"]
    problems = []
    for r in cache:
        rid = r["id"]
        ok_scope = (rid in bench) or (rid in target_ids and r["replicate"] == 1)
        checks = {
            "in scope (benchmark, or development first pass)": ok_scope,
            "schema version/fingerprint": r["schema_version"] == ns["CONTENT_SCHEMA_V1"]["schema_version"]
                                          and r["schema_fingerprint"] == ns["CONTENT_SCHEMA_V1_FINGERPRINT"],
            "prompt version/fingerprint": r["prompt_version"] == ns["CONTENT_PROMPT_VERSION"]
                                          and r["prompt_fingerprint"] == EXPECTED_PROMPT_FINGERPRINT,
            "model/effort": r["model"] == r["model_requested"] == ns["CONTENT_MODEL"] and r["effort"] == ns["CONTENT_EFFORT"],
            "exactly the 16 fields, allowed values": list(r["output"]) == fields
                                                     and all(r["output"][f] in allowed[f] for f in fields)
                                                     and list(r["raw_output"]) == fields,
            "evidence for all 16 fields": set(r["audit"]["evidence"]) == set(fields),
            # frames that decode locally (content_media_prep_v1.csv); a few videos lose the last planned frame
            "frames sent = frames decodable": len(r["inputs"]["frame_times_s"]) == decodable[rid]
                                              <= len(ns["frame_times"](durations[rid])),
            "no label/sales keys": not {k for k in r if re.search(r"label|order|gmv|sale|tier|view|like", k)},
        }
        bad = [k for k, v in checks.items() if not v]
        if bad:
            problems.append((rid, r["replicate"], bad))
    dev_first = [r for r in cache if r["id"] in target_ids and r["replicate"] == 1]
    return {"cache": cache, "dev_first": dev_first, "problems": problems}


def summarize(v: dict, label: str) -> None:
    cache, dev = v["cache"], v["dev_first"]
    reps = pd.Series([r["replicate"] for r in cache]).value_counts().to_dict()
    cost_dev = sum(r["usage"]["cost_usd"] for r in dev)
    cost_all = sum(r["usage"]["cost_usd"] for r in cache)
    tin = sum(r["usage"]["input_tokens"] for r in dev)
    tout = sum(r["usage"]["output_tokens"] for r in dev)
    print(f"\n== {label} ==")
    print(f"cache records: {len(cache)} (by replicate {reps}) | development first-pass records: {len(dev)}/312")
    print(f"verification problems: {len(v['problems'])}" + (f" -> {v['problems'][:10]}" if v["problems"] else ""))
    print(f"development tokens: in {tin:,} / out {tout:,} | development cost ${cost_dev:.2f} | whole cache ${cost_all:.2f}")
    down = [r for r in dev if r["evidence_downgraded_to_unclear"]]
    print(f"evidence-rule downgrades: {len(down)} records "
          f"{pd.Series([f for r in down for f in r['evidence_downgraded_to_unclear']]).value_counts().to_dict()}")
    for f in ("product_demo", "product_in_first_3s", "problem_solution"):
        print(f"  {f}: {pd.Series([r['output'][f] for r in dev]).value_counts().to_dict()}")


def main() -> None:
    os.chdir(ROOT)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--confirm-api-calls", action="store_true", help="required to make API calls")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    ns = load_notebook_extractor()
    targets, bench, model = load_targets(ns)
    ns["content_transcripts"] = ns["load_transcripts"]()
    assert set(targets["id"]) <= set(ns["content_transcripts"]), "a target video has no local transcript"
    print(f"Frozen config OK: prompt {EXPECTED_PROMPT_FINGERPRINT[:8]} | schema "
          f"{ns['CONTENT_SCHEMA_V1_FINGERPRINT'][:8]} | {ns['CONTENT_MODEL']} effort {ns['CONTENT_EFFORT']} | cap {ns['MAX_CONTENT_CALLS']}")

    before = verify_cache(ns, targets, bench, model)
    summarize(before, "before")
    if before["problems"]:
        raise SystemExit("Cache verification failed before the batch; stopping.")
    if args.verify_only:
        return
    if not args.confirm_api_calls:
        raise SystemExit("Pass --confirm-api-calls to make API calls.")

    done = {r["id"] for r in before["dev_first"]}
    batch = targets[~targets["id"].isin(done)].head(args.batch_size)
    if batch.empty:
        print("Nothing left to extract.")
        return
    cache_bytes_before = ns["CONTENT_CACHE_PATH"].read_bytes()
    print(f"\nBatch: {len(batch)} videos (development rows {targets.index[targets['id'].isin(batch['id'])].min() + 1}-"
          f"{targets.index[targets['id'].isin(batch['id'])].max() + 1} of 312)")

    ns["RUN_CONTENT_EXTRACTOR"] = True              # authorised for this batch only (in this process)
    log = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s)
            log.write(s)
            return len(s)

    error = None
    try:
        with contextlib.redirect_stdout(Tee()):
            ns["run_content_extraction"](batch, replicate=1, max_new_calls=len(batch))
    except Exception as e:                           # systematic failure: stop and report
        error = f"{type(e).__name__}: {e}"
    finally:
        ns["RUN_CONTENT_EXTRACTOR"] = False

    assert ns["CONTENT_CACHE_PATH"].read_bytes().startswith(cache_bytes_before), "existing cache records changed!"
    after = verify_cache(ns, targets, bench, model)
    new = [r for r in after["dev_first"] if r["id"] in set(batch["id"])]
    api_errors = [l for l in log.getvalue().splitlines() if "API error" in l or "stop_reason=" in l]
    summarize(after, "after batch")
    print(f"\nThis batch: requested {len(batch)} | new records {len(new)} | not cached {len(batch) - len(new)}")
    print(f"batch cost ${sum(r['usage']['cost_usd'] for r in new):.2f} | "
          f"downgrades in batch: {sum(bool(r['evidence_downgraded_to_unclear']) for r in new)}")
    for l in api_errors:
        print("  " + l.strip())
    if error:
        print(f"RUN STOPPED BY AN EXCEPTION: {error}")
    if after["problems"] or error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
