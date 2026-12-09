"""Creator Intelligence Studio: processing pipeline for a genuinely new, unposted draft video.

Free / local steps (no API):
  save_upload      stream to disk with a size cap, SHA-256, MP4/MOV container check, PyAV probe (duration <= 180 s)
  transcribe       notebook audio_stats_and_transcript + faster-whisper "small" with the frozen config (cached by hash)
  suggest_category frozen v1 caption rules from the notebook (verified against the 492 stored rule outputs)
  score            frozen Stage 1 production artifact + time-respecting comparison pool -> percentile and band
  comparables      similarity_engine.retrieve (R1, K=5) over mature labeled history; outcomes joined afterwards

Paid step (Anthropic API, guarded; see run_paid_extraction):
  the frozen content_v2_p2 extractor (frames + transcript + duration, never the caption), cached by video SHA-256 +
  prompt fingerprint, hard cap of PAID_CAP attempts, explicit opt-in (ALLOW_PAID_EXTRACTION=1), one call at a time,
  max_retries=0, auth/billing errors disable further calls.

Nothing is re-implemented: frames and the request come from tools/content_extractor_v2.py, transcription from the
notebook (via tools/prepare_content_media.load_notebook_pipeline), caption rules from the notebook, similarity from
tools/similarity_engine.py, display helpers from tools/build_demo_payload.py.
Everything written goes under data/uploads/ (gitignored).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_demo_payload as bdp          # noqa: E402  (display helpers; note: it chdirs to ROOT on import)
import content_extractor_v2 as cev2       # noqa: E402  (frozen v2 extractor: frames, request, evidence rule)
import similarity_engine as sim           # noqa: E402
import stage1_recipe                      # noqa: E402  (needed to unpickle the production pipeline)

UPLOAD_DIR = ROOT / "data/uploads"
NOTEBOOK = ROOT / "creator_intelligence_data_prep.ipynb"
MODELING_CSV = ROOT / "data/processed/shop_videos_modeling.csv"
ARTIFACT = ROOT / "data/models/stage1_production_v1.joblib"
MERGE_MAP = ROOT / "data/processed/content_eval_v2_hook_merge_map.json"

MAX_BYTES = 250 * 1024 * 1024
MAX_DURATION_S = 180
ALLOWED_EXTENSIONS = {".mp4", ".mov"}
K = 5
PAID_CAP = 4                                   # presentation phase: unique paid extraction attempts, incl. smoke test
CATEGORY_OPTIONS = [("fitness_equipment", "Fitness equipment"), ("fragrance", "Fragrance"), ("apparel", "Apparel"),
                    ("grooming", "Grooming"), ("supplements", "Supplements"), ("other", "Other")]
CATEGORY_VALUES = {v for v, _ in CATEGORY_OPTIONS}


class UploadError(Exception):
    """A user-facing validation error (shown on the upload page)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dir(sha: str, upload_dir: Path) -> Path:
    assert re.fullmatch(r"[0-9a-f]{64}", sha), "bad analysis id"
    return upload_dir / sha


# ------------------------------------------------------------------ 1. save + validate (cheap checks first)
def probe_video(path: Path) -> dict:
    import av
    try:
        with av.open(str(path)) as c:
            if not c.streams.video:
                raise UploadError("The file has no video track.")
            v = c.streams.video[0]
            if c.duration is not None:
                duration = c.duration / 1_000_000
            elif v.duration is not None and v.time_base is not None:
                duration = float(v.duration * v.time_base)
            else:
                raise UploadError("Could not read the video's length.")
            has_audio = bool(c.streams.audio)
    except UploadError:
        raise
    except Exception as e:                                       # corrupt / not decodable
        raise UploadError(f"The video could not be read ({type(e).__name__}).") from None
    if duration <= 0:
        raise UploadError("The video has no length.")
    if duration > MAX_DURATION_S:
        raise UploadError(f"The video is {duration:.0f} s long; the limit is {MAX_DURATION_S} s.")
    return {"duration_s": round(duration, 2), "duration": int(round(duration)), "has_audio_stream": has_audio}


def save_upload(stream, filename: str, upload_dir: Path = UPLOAD_DIR) -> str:
    """Validate and store an uploaded file; returns its SHA-256 (the analysis id). Same bytes -> same id."""
    if Path(filename or "").suffix.lower() not in ALLOWED_EXTENSIONS:
        raise UploadError("Please upload an .mp4 or .mov video.")
    incoming = upload_dir / ".incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    tmp = incoming / f"{uuid.uuid4().hex}.part"
    h, size = hashlib.sha256(), 0
    try:
        with open(tmp, "wb") as f:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise UploadError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
                h.update(chunk)
                f.write(chunk)
        if size == 0:
            raise UploadError("The file is empty.")
        with open(tmp, "rb") as f:
            head = f.read(12)
        if head[4:8] != b"ftyp":
            raise UploadError("This is not an MP4/MOV video file.")
        media = probe_video(tmp)
        sha = h.hexdigest()
        d = _dir(sha, upload_dir)
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "video.mp4").exists():
            tmp.replace(d / "video.mp4")
            (d / "media.json").write_text(json.dumps({**media, "bytes": size, "saved_at": _now()}), encoding="utf-8")
        return sha
    finally:
        tmp.unlink(missing_ok=True)


def media_info(sha: str, upload_dir: Path = UPLOAD_DIR) -> dict:
    return json.loads((_dir(sha, upload_dir) / "media.json").read_text(encoding="utf-8"))


def video_path(sha: str, upload_dir: Path = UPLOAD_DIR) -> Path:
    return _dir(sha, upload_dir) / "video.mp4"


# ------------------------------------------------------------------ 2. local transcription (frozen config)
_whisper, _nbp, _whisper_lock = None, None, threading.Lock()


def _notebook_media_functions() -> dict:
    global _nbp
    if _nbp is None:
        import prepare_content_media
        _nbp = prepare_content_media.load_notebook_pipeline()
        assert _nbp["TRANSCRIBE_CONFIG"] == cev2.TRANSCRIBE_CONFIG, "notebook and v2 transcription configs differ"
    return _nbp


def transcribe_file(path: Path) -> dict:
    """The notebook's audio_stats_and_transcript with the frozen faster-whisper config."""
    global _whisper
    nbp = _notebook_media_functions()
    cfg = nbp["TRANSCRIBE_CONFIG"]
    with _whisper_lock:
        if _whisper is None:
            from faster_whisper import WhisperModel
            _whisper = WhisperModel(cfg["model"], device=cfg["device"], compute_type=cfg["compute_type"])
        return {"config": cfg, **nbp["audio_stats_and_transcript"](path, _whisper)}


def transcribe(sha: str, upload_dir: Path = UPLOAD_DIR) -> dict:
    p = _dir(sha, upload_dir) / "transcript.json"
    if p.exists():
        t = json.loads(p.read_text(encoding="utf-8"))
        if t.get("config") == cev2.TRANSCRIBE_CONFIG:
            return t
    t = transcribe_file(video_path(sha, upload_dir))
    p.write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    return t


# ------------------------------------------------------------------ 3. caption rules (frozen v1, from the notebook)
_rules = None


def _modeling_df() -> pd.DataFrame:
    return pd.read_csv(MODELING_CSV, parse_dates=["post_datetime"], dtype={"id": str})


def _load_caption_rules() -> dict:
    """Execute the notebook's rule definitions; BRAND_DEFAULT_TYPE is rebuilt from the order-backed product per video
    (gt_product_brand/type = the notebook's order_labels_df true_brand/true_type). Verified against stored outputs."""
    global _rules
    if _rules is not None:
        return _rules
    df = _modeling_df()
    gt = df[df["gt_product_brand"].notna() | df["gt_product_type"].notna()]
    ns = {"re": re, "pd": pd,
          "order_labels_df": pd.DataFrame({"true_brand": gt["gt_product_brand"].values,
                                           "true_type": gt["gt_product_type"].values})}
    want_assign = {"TYPE_TO_CATEGORY", "BRAND_KEYWORDS", "BRAND_RULES", "CAPTION_TYPE_RULES", "BRAND_DEFAULT_TYPE",
                   "GENERIC_TYPE_KEYWORDS"}
    want_def = {"find_first_match", "infer_product_from_text"}
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    found = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if not any(n in src for n in want_assign | want_def):
            continue
        for node in ast.parse(src).body:
            name = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id if node.targets[0].id in want_assign else None
            elif isinstance(node, ast.FunctionDef) and node.name in want_def:
                name = node.name
            elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                  and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "update"
                  and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id in want_assign):
                name = f"{node.value.func.value.id}.update"
            if name:
                exec(compile(ast.Module([node], []), f"<notebook:{name}>", "exec"), ns)
                found.append(name)
    for n in want_assign | want_def:
        assert found.count(n) == 1, f"{n} found {found.count(n)} times in the notebook"
    # verification: same rules -> same stored answers for every rule-sourced video
    ruled = df[df["inf_product_source"] == "rule"]
    got = ruled["video_description"].map(lambda t: ns["infer_product_from_text"](t)["inferred_category"])
    mismatch = int((got.fillna("unknown").values != ruled["inf_product_category"].values).sum())
    assert mismatch == 0, f"caption rules disagree with {mismatch} stored rule outputs"
    ns["_verified_rows"] = len(ruled)
    _rules = ns
    return ns


def suggest_category(caption: str) -> dict:
    """Local rule suggestion; only offered if it is one of the creator-facing categories."""
    r = _load_caption_rules()["infer_product_from_text"](caption or "")
    cat = r["inferred_category"]
    return {"category": cat if cat in CATEGORY_VALUES else None, "matched": r["matched_keyword"]}


# ------------------------------------------------------------------ 4. scoring (frozen production artifact)
_artifact = None


def load_artifact() -> dict:
    global _artifact
    if _artifact is None:
        import joblib
        a = joblib.load(ARTIFACT)
        assert a["meta"]["fill_caption_source_sha256"] == stage1_recipe.FILL_CAPTION_SOURCE_SHA256, \
            "notebook fill_caption changed since the artifact was trained"
        assert a["meta"]["input_columns"] == ["video_description", "duration", "inf_product_category"]
        _artifact = a
    return _artifact


def band(p: float) -> str:
    return "lower third" if p < 100 / 3 else ("middle third" if p < 200 / 3 else "upper third")


def score(caption: str, duration: int, category: str) -> dict:
    a = load_artifact()
    x = pd.DataFrame({"video_description": [caption], "duration": [float(duration)],
                      "inf_product_category": [category]})
    s = float(a["model"].predict_proba(x)[0, list(a["model"].classes_).index("sale")])
    pool = np.asarray(a["pool_scores"])
    p = float((pool < s).mean() * 100)
    lo, hi = a["meta"]["duration_range_s"]
    return {"raw_score_debug_only": round(s, 4), "percentile": int(round(p)), "band": band(p), "pool_n": len(pool),
            "heldout_roc_auc": a["meta"]["evaluation"]["heldout_roc_auc"],
            "heldout_ci": a["meta"]["evaluation"]["heldout_roc_auc_ci95"],
            "dev_roc_auc": a["meta"]["evaluation"]["development_pooled_oof_roc_auc"],
            "trained_on": a["meta"]["training"]["n"], "trained_through": a["meta"]["training"]["posted_to"],
            "duration_outside_training": not (lo <= duration <= hi)}


# ------------------------------------------------------------------ 5. comparables (R1, mature labeled history)
def comparables(sha: str, caption: str, duration: int, category: str) -> dict:
    df = _modeling_df()
    mature = df[df["target_mature"]].copy()
    hist = mature[sim.SELECTION_COLUMNS].copy()
    qid = f"upload:{sha[:16]}"
    query = pd.DataFrame([{"id": qid, "post_datetime": pd.Timestamp.now().floor("s"), "video_description": caption,
                           "duration": float(duration), "inf_product_category": category}])
    hist = pd.concat([hist, query], ignore_index=True)
    sim.check_selection_frame(hist)
    r = sim.retrieve(qid, hist, K, "R1")                # outcome-blind: only the five selection columns are in scope
    if r["status"] != "ok":
        return {"status": r["status"], "n_eligible": r["n_eligible"], "items": []}
    info = mature.set_index("id")
    assert set(r["neighbors"]["id"]) <= set(info.index), "a comparable is not a mature labeled video"
    brands = {bdp._norm(b) for b in mature["inf_product_brand"].dropna().astype(str) if b != "unknown"}
    items = []
    for _, nb in r["neighbors"].iterrows():             # outcomes joined only after the list is fixed
        row = info.loc[nb["id"]]
        orders = int(0 if pd.isna(row["unique_orders"]) else row["unique_orders"])
        items.append({"rank": int(nb["rank"]),
                      "caption_snippet": bdp.snippet(bdp.mask_handles(row["video_description"], brands)),
                      "category": str(row["inf_product_category"]), "same_category": bool(nb["category"]),
                      "duration_s": int(round(float(row["duration"]))),
                      "posted_date": row["post_datetime"].date().isoformat(),
                      "similarity": round(float(nb["similarity"]), 3),
                      "similarity_parts": {"text": round(float(nb["text"]), 3), "category": float(nb["category"]),
                                           "duration": round(float(nb["duration"]), 3)},
                      "made_sale": orders > 0, "orders": orders})
    return {"status": "ok", "n_eligible": int(r["n_eligible"]), "items": items}


# ------------------------------------------------------------------ 6. full free analysis
def analyze(sha: str, caption: str, category_choice: str, upload_dir: Path = UPLOAD_DIR) -> dict:
    caption = (caption or "").strip()
    if not caption:
        raise UploadError("Please enter the planned caption.")
    if len(caption) > 2200:
        raise UploadError("The caption is longer than TikTok's 2,200-character limit.")
    suggestion = suggest_category(caption)
    if category_choice in CATEGORY_VALUES:
        category, source = category_choice, "creator"
    elif category_choice == "suggest" and suggestion["category"]:
        category, source = suggestion["category"], "suggested from caption"
    else:
        raise UploadError("No category could be suggested from the caption. Please choose one.")
    media = media_info(sha, upload_dir)
    transcript = transcribe(sha, upload_dir)            # local; prepares the optional content analysis
    rec = {"analysis_id": sha, "created_at": _now(), "caption": caption, "category": category,
           "category_source": source, "suggestion": suggestion, "duration": media["duration"],
           "duration_s": media["duration_s"],
           "transcript_summary": {"has_audio": transcript["has_audio"], "segments": len(transcript["segments"])},
           "score": score(caption, media["duration"], category),
           "comparables": comparables(sha, caption, media["duration"], category)}
    (_dir(sha, upload_dir) / "analysis.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), "utf-8")
    return rec


def load_analysis(sha: str, upload_dir: Path = UPLOAD_DIR) -> dict | None:
    p = _dir(sha, upload_dir) / "analysis.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ------------------------------------------------------------------ 7. paid content extraction (guarded)
_paid_lock = threading.Lock()
_paid_disabled_reason: str | None = None


def paid_paths(upload_dir: Path = UPLOAD_DIR) -> dict:
    return {"cache": upload_dir / f"content_extractions_upload_{cev2.PROMPT_VERSION}.jsonl",
            "attempts": upload_dir / "paid_attempts.jsonl", "lock": upload_dir / ".paid_call.lock"}


def _read_jsonl(p: Path) -> list:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def _append_jsonl(p: Path, rec: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def cached_content(sha: str, upload_dir: Path = UPLOAD_DIR) -> dict | None:
    fp = cev2.prompt_fingerprint()
    hits = [r for r in _read_jsonl(paid_paths(upload_dir)["cache"]) if r["id"] == sha and r["prompt_fingerprint"] == fp]
    return hits[-1] if hits else None


def attempts_used(upload_dir: Path = UPLOAD_DIR) -> int:
    return sum(1 for r in _read_jsonl(paid_paths(upload_dir)["attempts"]) if r.get("event") == "started")


def paid_status(upload_dir: Path = UPLOAD_DIR) -> dict:
    """Why a paid call is or isn't possible right now (shown next to the button)."""
    used = attempts_used(upload_dir)
    reason = None
    if os.environ.get("ALLOW_PAID_EXTRACTION") != "1":
        reason = "Paid content analysis is switched off (start the app with ALLOW_PAID_EXTRACTION=1)."
    elif not os.environ.get("ANTHROPIC_API_KEY"):
        reason = "No ANTHROPIC_API_KEY is set."
    elif _paid_disabled_reason:
        reason = f"Paid calls are disabled for this session: {_paid_disabled_reason}"
    elif used >= PAID_CAP:
        reason = f"The paid-call cap ({PAID_CAP}) has been reached."
    elif paid_paths(upload_dir)["lock"].exists():
        reason = "A paid call is in progress (or a stale lock file exists: data/uploads/.paid_call.lock)."
    elif cev2.prompt_fingerprint() != cev2.PROMPT_FINGERPRINT_FROZEN:
        reason = "The extractor prompt fingerprint is not the frozen one."
    return {"allowed": reason is None, "reason": reason, "used": used, "cap": PAID_CAP,
            "remaining": max(PAID_CAP - used, 0)}


def _default_client():
    import anthropic
    return anthropic.Anthropic(max_retries=0, timeout=180.0)     # one HTTP request per click; no automatic retries


def _is_fatal(e: Exception) -> bool:
    msg = str(e).lower()
    return (type(e).__name__ in {"AuthenticationError", "PermissionDeniedError"} or "credit balance" in msg
            or "billing" in msg)


def run_paid_extraction(sha: str, upload_dir: Path = UPLOAD_DIR, client_factory=_default_client) -> dict:
    """One guarded paid call for one uploaded video. Returns {"status": ..., "message": ...}.
    Cache hit -> no call. Every started attempt counts against the cap, even if it fails."""
    global _paid_disabled_reason
    hit = cached_content(sha, upload_dir)
    if hit:
        return {"status": "cached", "message": "Content analysis loaded from cache (no API call)."}
    st = paid_status(upload_dir)
    if not st["allowed"]:
        return {"status": "refused", "message": st["reason"]}
    paths = paid_paths(upload_dir)
    if not _paid_lock.acquire(blocking=False):
        return {"status": "refused", "message": "Another paid call is in progress."}
    try:
        try:
            fd = os.open(paths["lock"], os.O_CREAT | os.O_EXCL | os.O_WRONLY)   # also blocks other processes
        except FileExistsError:
            return {"status": "refused", "message": "A paid call is in progress (lock file present)."}
        os.close(fd)
        try:
            if cached_content(sha, upload_dir):                               # re-check inside the lock
                return {"status": "cached", "message": "Content analysis loaded from cache (no API call)."}
            if attempts_used(upload_dir) >= PAID_CAP:
                return {"status": "refused", "message": f"The paid-call cap ({PAID_CAP}) has been reached."}
            media, transcript = media_info(sha, upload_dir), transcribe(sha, upload_dir)
            frames = cev2.sample_frames(video_path(sha, upload_dir), media["duration"])
            request = cev2.build_request(media["duration"], transcript, frames)   # frozen request; no caption
            _append_jsonl(paths["attempts"], {"event": "started", "id": sha, "at": _now(),
                                              "prompt_fingerprint": cev2.prompt_fingerprint()})
            try:
                response = client_factory().messages.create(**request)
            except Exception as e:                                            # noqa: BLE001
                fatal = _is_fatal(e)
                if fatal:
                    _paid_disabled_reason = f"{type(e).__name__} (billing or authentication)"
                _append_jsonl(paths["attempts"], {"event": "failed", "id": sha, "at": _now(),
                                                  "error": type(e).__name__, "fatal": fatal})
                return {"status": "error", "message": f"Content analysis failed ({type(e).__name__}); nothing was "
                        f"cached.{' Paid calls are now disabled for this session.' if fatal else ''}"}
            if response.stop_reason != "end_turn":
                _append_jsonl(paths["attempts"], {"event": "failed", "id": sha, "at": _now(),
                                                  "error": f"stop_reason={response.stop_reason}"})
                return {"status": "error", "message": f"Content analysis stopped early ({response.stop_reason}); "
                                                      "nothing was cached."}
            try:
                raw = json.loads(next(b.text for b in response.content if b.type == "text"))
                assert all(raw[f] in cev2.SCHEMA_V2["fields"][f]["allowed"] for f in cev2.FIELDS)
            except Exception as e:                                            # noqa: BLE001
                _append_jsonl(paths["attempts"], {"event": "failed", "id": sha, "at": _now(),
                                                  "error": f"invalid output ({type(e).__name__})"})
                return {"status": "error", "message": "Content analysis returned an invalid result; nothing was cached."}
            clean, downgraded = cev2.apply_evidence_rule(raw)
            u = response.usage
            cost = u.input_tokens / 1e6 * cev2.PRICE_PER_MTOK[0] + u.output_tokens / 1e6 * cev2.PRICE_PER_MTOK[1]
            _append_jsonl(paths["cache"], {
                "id": sha, "set": "upload", "replicate": 1, "schema_version": cev2.SCHEMA_V2["schema_version"],
                "schema_fingerprint": cev2.SCHEMA_V2_FINGERPRINT, "prompt_version": cev2.PROMPT_VERSION,
                "prompt_fingerprint": cev2.prompt_fingerprint(), "model_requested": cev2.MODEL,
                "model": getattr(response, "model", None), "effort": cev2.EFFORT, "created_at": _now(),
                "request_id": getattr(response, "_request_id", None),
                "inputs": {"frame_times_s": [t for t, _, _ in frames], "transcript_segments": len(transcript["segments"]),
                           "caption_sent": False},
                "output": clean, "raw_output": {f: raw[f] for f in cev2.FIELDS},
                "evidence_downgraded_to_unclear": downgraded,
                "audit": {"opening_line": raw["opening_line"], "hook_text_0_3s": raw["hook_text_0_3s"],
                          "evidence": raw["evidence"], "overall_confidence": raw["overall_confidence"]},
                "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens, "cost_usd": round(cost, 4)}})
            _append_jsonl(paths["attempts"], {"event": "succeeded", "id": sha, "at": _now(), "cost_usd": round(cost, 4)})
            return {"status": "ok", "message": f"Content analysis complete (cost about ${cost:.2f})."}
        finally:
            paths["lock"].unlink(missing_ok=True)
    finally:
        _paid_lock.release()


def content_display(sha: str, upload_dir: Path = UPLOAD_DIR) -> dict | None:
    """The three validated descriptive fields, merged and labelled exactly as in the replay demo."""
    rec = cached_content(sha, upload_dir)
    if not rec:
        return None
    merge = json.loads(MERGE_MAP.read_text(encoding="utf-8"))["merge_map"]
    o = dict(rec["output"])
    o["hook_message"] = merge[o["hook_message"]]
    return {f: o[f] for f in bdp.CONTENT_FIELDS}
