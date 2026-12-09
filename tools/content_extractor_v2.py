"""v2 content-feature extractor: prompt, request builder, dry run and guarded calibration runner.

Scope: the 20 frozen calibration videos (data/processed/content_eval_v2_calibration_ids.csv) and, once, the fresh 50
(data/processed/content_eval_v2_sample_ids.csv) with the frozen content_v2_p2 prompt. The fresh run refuses unless
the prompt fingerprint is pinned and the fresh human labels + hook_message merge map have already been frozen
(content_eval_v2_hook_merge_map.json must exist; its contents are not read). A cached video is never called again.

What the extractor receives per video (see docs/content_feature_schema_v2.md):
- duration and whether there is an audio track;
- the cached v1 faster-whisper transcript (frozen config), every segment with timestamps;
- frames from the frozen v1 frame plan (sampled in memory from data/raw/videos/<id>.mp4).
It NEVER receives the TikTok caption (this file does not read the caption column at all), the id, date, category,
engagement, sales, targets, manual labels, v1 outputs or speech_present. The tool never reads the label workbook.

Usage (project root):
    .venv\\Scripts\\python.exe tools\\content_extractor_v2.py --set fresh                      # dry run, no API calls
    .venv\\Scripts\\python.exe tools\\content_extractor_v2.py --set fresh --confirm-api-calls  # 50 calls (needs approval)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "docs/content_feature_schema_v2.json"
MODELING_CSV = ROOT / "data/processed/shop_videos_modeling.csv"
CALIBRATION_IDS = ROOT / "data/processed/content_eval_v2_calibration_ids.csv"
TRANSCRIPTS = ROOT / "data/processed/content_transcripts_v1.jsonl"
VIDEO_DIR = ROOT / "data/raw/videos"

SCHEMA_V2_FINGERPRINT = "a64078bbe963cd73220a59191c6b288e23bc5c424f3d36ad28ca3b0798b658f7"
MODEL = "claude-opus-5-5"
EFFORT = "medium"
PROMPT_VERSION = "content_v2_p2"
CACHE_PATH = ROOT / f"data/processed/content_extractions_{PROMPT_VERSION}.jsonl"
FRESH_IDS = ROOT / "data/processed/content_eval_v2_sample_ids.csv"
MERGE_MAP_FROZEN = ROOT / "data/processed/content_eval_v2_hook_merge_map.json"   # existence = labels frozen first
RELABEL_IDS = ROOT / "data/processed/content_eval_v2_relabel_ids.csv"     # frozen 10 of the fresh 50
STAGE1_SCORES = ROOT / "data/processed/content_eval_v2_fresh_stage1_scores.json"  # existence = Stage 1 done
STAGE2_RESULTS = ROOT / "data/processed/content_eval_v2_stage2_stability.json"   # existence = Stage 2 done
MAX_CALLS = {"calibration": 20, "fresh": 50, "stability": 10,   # per run kind: each (video, replicate) called once
             "development": 372}                                # development: first-pass records over all 372
RUN_KIND = {"calibration": ("calibration", 1), "fresh": ("fresh", 1),     # --set -> (record set, replicate)
            "stability": ("fresh", 2),                                     # Stage 2: replicate 2 of 10 fresh videos
            "development": ("development", 1)}                             # Stages 3-4: remaining first passes
PRICE_PER_MTOK = (4.0, 20.0)                       # input, output USD for claude-opus-5-5

# Frozen v1 frame plan and transcription config (unchanged; the v2 schema requires the same inputs).
FRAME_PLAN = {"dense_times_s": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], "rest_frames": 8, "rest_start_s": 3.5,
              "long_edge_px": 1024, "jpeg_quality": 80}
TRANSCRIBE_CONFIG = {"engine": "faster-whisper", "model": "small", "device": "cpu", "compute_type": "int8",
                     "vad_filter": True, "beam_size": 5}

FIELDS = ["hook_message", "hook_text_overlay", "face_in_first_3s", "purchase_cta", "price_or_deal", "result_claim"]
DEFAULT_VALUES = {"none", "no", "unclear"}         # values that need no evidence
USER_TEXT_FORMAT = "v2: Duration / Audio track / Transcript lines '[start-end s] text' / frames labelled 'Frame at t=..s'"

SYSTEM_PROMPT = """You annotate short TikTok Shop videos with six descriptive features.
DESCRIPTION ONLY: do not judge quality and do not predict views, sales or performance. Ignore anything
that reflects what happened after posting (view, like or comment counts visible on screen).

You receive, for one video:
- its duration in seconds and whether it has an audio track;
- a timestamped transcript from a local speech-recognition model. It can be empty, can miss quiet speech,
  can transcribe song lyrics as if they were speech, and often invents short filler such as "you",
  "thank you" or "thanks for watching" over music or silence;
- still frames, each labelled with its timestamp: one every 0.5 s from 0.0 to 3.0 s, then up to 8 spread
  over the rest of the video, the last one just before the end. You cannot see motion between frames and
  cannot hear the audio.
You do NOT receive the post's caption. Never guess or use what a caption might say.

SHARED DEFINITIONS
- First 3 seconds: the frames at t = 0.0 to 3.0 s, plus the opening line.
- Speech: words someone speaks in the video. Song lyrics are sung, not spoken, and are never speech.
  Isolated filler segments ("you", "thank you", "thanks for watching") are not speech.
- Opening line: the first sentence of creator speech whose transcript segment starts before 3.0 s; use at
  most its first 15 words. Creator speech means the creator talking to the camera or a voiceover made for
  this video. Borrowed soundtrack audio is NEVER the opening line: song lyrics, a trending audio clip, a
  movie or meme quote, a motivational speech, or any other audio not made for this video. Signs of borrowed
  audio: nobody on screen is talking to the camera and the words do not refer to the product or the
  video's topic. If no creator speech starts before 3.0 s, there is no opening line.
- On-screen text: words the creator added on top of the video (titles, headlines, burned-in subtitles,
  text stickers, labelled arrows). NEVER count: the TikTok interface (logo, @username watermark, buttons,
  counts), text printed on the product or packaging, or the reply-to-comment bubble.

FIELDS (exactly one allowed value each)

hook_message: one of [none, problem, claim, curiosity, product_intro, other, unclear]
Use ONLY the opening line and the on-screen text visible in frames 0.0-3.0 s (subtitles count here as
message content). Consider the opening line and the text together and go down this list; choose the FIRST
value that either source matches:
 1. none: no opening line AND no on-screen text at 0-3 s.
 2. problem: names a pain, problem, mistake or frustration of the viewer or creator ("if your back
    hurts...", "stop doing...", "tired of...", "PSA for musty people").
 3. claim: states a benefit, result, value or superlative about the product ("best $30 I've spent",
    "lasts all day", "BEST gray sweats on TikTok"), including an implied promise of benefit ("thank me
    later"). A verdict about the product itself, positive or negative/ironic ("X is a scam"), is a
    claim, not a problem. A price, discount or sale announcement by itself is not a claim.
 4. curiosity: a question (other than a problem) or a teaser that withholds the answer ("guess what...",
    "wait for it", "you need to see this").
 5. product_intro: the opening's primary purpose is presenting the product itself: naming it as the
    subject, unboxing it, or introducing it ("this is the X", "my new...", "look what came"), with no
    claim. A value word ("favorite", "best", "obsessed") makes it a claim instead. If the product is only
    mentioned inside a different kind of message (a nudge to buy or try it: "your sign to cop X"; a gift
    suggestion: "get her this"; a sale or deal announcement; a challenge or series title: "Day 10 of the
    X challenge"), it is not product_intro.
 6. other: any remaining speech or text (for example a joke, a song title, a scene-setting line, a nudge
    to buy, a gift suggestion, a deal announcement, or a challenge/series title with no problem, claim
    or question).
 unclear: the opening cannot be determined (text unreadable AND speech unintelligible).

hook_text_overlay: one of [yes, no, unclear]
yes = creator-added on-screen text of 3 or more words (not counting emoji), visible in any frame
0.0-3.0 s, that adds information or framing beyond a transcription of the spoken words: a title, a
"POV:" line, or a claim, question or instruction that differs from what is said.
- If there is no opening line (no speech, only lyrics, or only borrowed audio), any such text of 3+
  words counts.
- Word-for-word subtitles (text that mostly repeats the opening line) do not count by themselves.
  Subtitles plus a separate headline: yes. Text that paraphrases or summarises the speech instead of
  transcribing it: yes.
- Fewer than 3 words ("POV", "Part 2"): no, unless other qualifying text is present.
- unclear: the text is unreadable, or you cannot tell whether it is a subtitle.

face_in_first_3s: one of [yes, no, unclear]
yes = a person's face with BOTH eyes and mouth visible in at least one frame from 0.0 to 3.0 s. A face
in a mirror or on a screen counts.
- Hands, body, the back of a head, a face cut off so the eyes or mouth are missing, or a mirror selfie
  where the phone hides the eyes or mouth: no (unless another frame in 0-3 s shows the full face).
- unclear: too dark, blurred or cropped to tell.

purchase_cta: one of [yes, no, unclear]
yes = speech or on-screen text anywhere in the video directs the viewer to buy or click. That requires
either:
 (a) a buying verb (buy, order, grab, get yours, shop, tap, click) TOGETHER WITH a target (link, cart,
     orange cart, basket, below, here) in the same sentence or text block, for example "grab it from my
     link", "tap the orange cart", "shop here"; or
 (b) an arrow graphic pointing toward the product link.
Does NOT count:
- a target without a buying verb ("link down below", "I've got it linked in this video",
  "link in bio", "check it out, I've got a link right down below");
- a buying verb without a target ("get yours today", "get it now");
- "you need this", "check it out", or urgency alone ("don't wait");
- a hand or finger pointing gesture by itself (only an arrow graphic counts);
- anything in the caption.
unclear: CTA-like words are present but unreadable or garbled.

price_or_deal: one of [yes, no, unclear]
yes = speech or on-screen text mentions any of: a price amount; a discount or percentage; the words
sale, deal, coupon or free shipping (including "on sale", "restock sale"); a shopping event (Black
Friday, Prime Day, flash sale); or a time-limited offer.
Does NOT count: a price merely visible on a product tag or packaging, unless the creator points to it
or adds it as text; vague value words ("affordable", "cheap", "worth it", "a lot of money"); urgency
without an offer ("don't wait", "it sells out fast").

result_claim: one of [yes, no, unclear]
yes = speech or on-screen text states a concrete, checkable outcome the product produced:
 - a number with a unit or a time describing the outcome ("lasts 12 hours", "lost 10 lbs",
   "results in 2 weeks", "dropped a size"); or
 - an explicit before/after: both states shown or stated ("before" vs "after" footage, "I went from X
   to Y").
Does NOT count: generic praise ("amazing", "obsessed", "smells so good"); a change stated without a
number and without the earlier state ("now my hair is thicker"); numbers that describe a dose, routine,
specification, quantity or price ("2 sprays", "100 reps every other day", "do this for 30 days",
"10-in-1 blend", "comes in 5 colors", "$30").

RULES
1. Absence is not uncertainty. If you find no qualifying speech or text, answer no (or none for
   hook_message). Use unclear only when the relevant text or speech exists but cannot be read or
   understood.
2. First record what you observed: opening_line = the opening line verbatim (or "" if none);
   hook_text_0_3s = all distinct on-screen text in frames 0.0-3.0 s, verbatim, separated by " | " (or "").
3. Evidence: for every field write one short reason (under 25 words) tied to something observable: a
   frame timestamp with the exact text or what is visible ("t=1.0s: 'PSA FOR MUSTY PEOPLE'"), or a
   transcript quote with its time. Any value other than no, none or unclear must quote its evidence.
4. overall_confidence is your confidence in the whole annotation.
"""


def _output_schema(schema_v2: dict) -> dict:
    allowed = {f: schema_v2["fields"][f]["allowed"] for f in FIELDS}
    return {
        "type": "object",
        "properties": {
            "opening_line": {"type": "string"},
            "hook_text_0_3s": {"type": "string"},
            **{f: {"type": "string", "enum": allowed[f]} for f in FIELDS},
            "evidence": {"type": "object", "properties": {f: {"type": "string"} for f in FIELDS},
                         "required": FIELDS, "additionalProperties": False},
            "overall_confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        },
        "required": ["opening_line", "hook_text_0_3s", *FIELDS, "evidence", "overall_confidence"],
        "additionalProperties": False,
    }


def load_schema_v2() -> dict:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    fp = hashlib.sha256(json.dumps(schema, sort_keys=True).encode("utf-8")).hexdigest()
    assert fp == SCHEMA_V2_FINGERPRINT, f"v2 schema changed ({fp[:8]}); it is frozen"
    assert list(schema["fields"]) == FIELDS
    return schema


SCHEMA_V2 = load_schema_v2()
OUTPUT_SCHEMA = _output_schema(SCHEMA_V2)


def prompt_fingerprint() -> str:
    payload = (SYSTEM_PROMPT + json.dumps(OUTPUT_SCHEMA, sort_keys=True) + json.dumps(FRAME_PLAN, sort_keys=True)
               + json.dumps(TRANSCRIBE_CONFIG, sort_keys=True) + MODEL + EFFORT + SCHEMA_V2_FINGERPRINT + USER_TEXT_FORMAT)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# content_v2_p1 = 24426ab4... (calibration run 1). content_v2_p2 below is FROZEN (2026-11-24) for the fresh-50 evaluation:
# calibration is complete; any edit above changes the fingerprint and invalidates the fresh evaluation.
PROMPT_FINGERPRINT_FROZEN = "64c180d51a80efcb1720c2efb63a416ce062571a170dddfb6bc3f5c257c791d5"


# ---------------------------------------------------------------- local inputs (copied from the frozen v1 notebook code)
def frame_times(duration_s: float) -> list:
    dense = [t for t in FRAME_PLAN["dense_times_s"] if t < duration_s]
    start, end = FRAME_PLAN["rest_start_s"], duration_s - 0.25
    rest = list(np.linspace(start, end, FRAME_PLAN["rest_frames"])) if end > start else []
    if end > start and end - start < FRAME_PLAN["rest_frames"] * 0.5:       # short videos: no more than one frame per 0.5 s
        rest = list(np.arange(start, end + 1e-9, 0.5))
    return [round(float(t), 2) for t in dense + rest]


def sample_frames(video_path: Path, duration_s: float) -> list:
    """Return [(t_seconds, jpeg_bytes, (w, h))] for frame_times(duration_s)."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    for t in frame_times(duration_s):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        scale = FRAME_PLAN["long_edge_px"] / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, FRAME_PLAN["jpeg_quality"]])
        frames.append((t, buf.tobytes(), (img.shape[1], img.shape[0])))
    cap.release()
    return frames


def load_transcripts() -> dict:
    recs = [json.loads(line) for line in TRANSCRIPTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in recs if r["config"] == TRANSCRIBE_CONFIG}


# ---------------------------------------------------------------- request
def format_user_text(duration_s: float, transcript: dict) -> str:
    """No caption parameter exists: the caption cannot reach the request."""
    segs = transcript["segments"]
    lines = [f"Duration: {duration_s:.1f} s",
             f"Audio track: {'yes' if transcript['has_audio'] else 'no'}",
             "Transcript (local speech recognition; may contain lyrics or invented filler):",
             *([f"[{s['start']:.1f}-{s['end']:.1f}s] {s['text']}" for s in segs] or ["(no speech detected)"]),
             "Frames follow, each labelled with its timestamp."]
    return "\n".join(lines)


def check_user_text(text: str, duration_s: float, transcript: dict) -> None:
    """Structural leak check: the text block is exactly the header lines plus the transcript segments."""
    expected = format_user_text(duration_s, transcript).splitlines()
    assert text.splitlines() == expected and len(expected) == 4 + max(len(transcript["segments"]), 1), "unexpected text"
    assert not any(f"{f}:" in text or f"{f} =" in text for f in FIELDS), "field-value text in the request"


def build_request(duration_s: float, transcript: dict, frames: list) -> dict:
    text = format_user_text(duration_s, transcript)
    check_user_text(text, duration_s, transcript)
    content = [{"type": "text", "text": text}]
    for t, jpeg, _ in frames:
        content.append({"type": "text", "text": f"Frame at t={t:.1f}s"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                     "data": base64.standard_b64encode(jpeg).decode("ascii")}})
    return {"model": MODEL, "max_tokens": 16000, "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}}}


def apply_evidence_rule(raw: dict) -> tuple:
    """Same design rule as v1: a non-default value without evidence becomes unclear."""
    clean, downgraded = {f: raw[f] for f in FIELDS}, []
    for f in FIELDS:
        if raw[f] not in DEFAULT_VALUES and not raw["evidence"].get(f, "").strip():
            clean[f] = "unclear"
            downgraded.append(f)
    return clean, downgraded


# ---------------------------------------------------------------- targets and cache
def load_targets(set_name: str) -> pd.DataFrame:
    """The frozen calibration 20 or fresh 50 ids (duration from the modeling file; no caption, no outcomes)."""
    cal = pd.read_csv(CALIBRATION_IDS, dtype={"id": str})
    assert len(cal) == 20 and cal["id"].is_unique and (cal["set"] == "calibration").all()
    ids = cal
    if set_name == "development":                     # all 372 mature development videos (never holdout/immature)
        split = pd.read_csv(MODELING_CSV, usecols=["id", "mature_split"], dtype={"id": str})
        ids = split.loc[split["mature_split"] == "train", ["id"]].sort_values("id").reset_index(drop=True)
        fresh = pd.read_csv(FRESH_IDS, dtype={"id": str})
        assert len(ids) == 372 and set(cal["id"]) | set(fresh["id"]) <= set(ids["id"])
    if set_name in ("fresh", "stability"):
        ids = pd.read_csv(FRESH_IDS, dtype={"id": str})
        assert len(ids) == 50 and ids["id"].is_unique and (ids["set"] == "fresh").all()
        assert not set(ids["id"]) & set(cal["id"]), "fresh overlaps calibration"
    if set_name == "stability":
        sub = pd.read_csv(RELABEL_IDS, dtype={"id": str})
        assert len(sub) == 10 and sub["id"].is_unique and set(sub["id"]) <= set(ids["id"]), "relabel ids not 10 of fresh"
        ids = sub
    dur = pd.read_csv(MODELING_CSV, usecols=["id", "duration", "mature_split"], dtype={"id": str}).set_index("id")
    assert (dur.loc[ids["id"], "mature_split"] == "train").all(), "non-development video"
    rows = pd.DataFrame({"id": ids["id"], "duration": dur.loc[ids["id"], "duration"].astype(float).values})
    rows["video_path"] = rows["id"].map(lambda v: VIDEO_DIR / f"{v}.mp4")
    assert rows["video_path"].map(Path.exists).all(), "an MP4 is missing"
    return rows


def load_cache() -> list:
    if not CACHE_PATH.exists():
        return []
    recs = [json.loads(line) for line in CACHE_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert {r["prompt_fingerprint"] for r in recs} <= {prompt_fingerprint()}, "foreign prompt fingerprint in cache"
    assert len({(r["id"], r["replicate"]) for r in recs}) == len(recs), "duplicate records"
    return recs


# ---------------------------------------------------------------- dry run / runner
def dry_run(rows: pd.DataFrame, transcripts: dict) -> list:
    fixed_tokens = (len(SYSTEM_PROMPT) + len(json.dumps(OUTPUT_SCHEMA))) / 3.5
    out = []
    for _, r in rows.iterrows():
        frames = sample_frames(r["video_path"], r["duration"])
        req = build_request(r["duration"], transcripts[r["id"]], frames)
        text = req["messages"][0]["content"][0]["text"]
        frame_tokens = sum(round(w * h / 750) + 8 for _, _, (w, h) in frames)
        out.append({"id": r["id"], "duration": r["duration"], "frames": len(frames),
                    "frames_planned": len(frame_times(r["duration"])),
                    "frames_0_3s": sum(t <= 3.0 for t, _, _ in frames),
                    "frame_px": f"{frames[0][2][0]}x{frames[0][2][1]}" if frames else None,
                    "segments": len(transcripts[r["id"]]["segments"]), "text_chars": len(text),
                    "input_tokens_est": round(fixed_tokens + len(text) / 3.5 + frame_tokens)})
    return out


def run_set(rows: pd.DataFrame, transcripts: dict, set_name: str) -> None:
    import anthropic
    record_set, replicate = RUN_KIND[set_name]
    cached = [r for r in load_cache() if r["set"] == record_set and r["replicate"] == replicate]
    if set_name == "development":                     # reuse every existing first pass (calibration, fresh, development)
        cached = [r for r in load_cache() if r["replicate"] == 1 and r["id"] in set(rows["id"])]
    done = {(r["id"], r["replicate"]) for r in cached}
    todo = rows[~rows["id"].map(lambda v: (v, replicate) in done)]   # a cached (video, replicate) is never called again
    if len(cached) + len(todo) > MAX_CALLS[set_name]:
        raise SystemExit(f"{len(cached)} cached + {len(todo)} new > MAX_CALLS[{set_name}]={MAX_CALLS[set_name]}")
    client = anthropic.Anthropic(max_retries=0)       # key from ANTHROPIC_API_KEY; one HTTP request per video
    print(f"Calling {MODEL} for {len(todo)} {set_name} videos; {len(rows) - len(todo)} already cached")
    for _, r in todo.iterrows():
        frames = sample_frames(r["video_path"], r["duration"])
        request = build_request(r["duration"], transcripts[r["id"]], frames)
        try:
            response = client.messages.create(**request)
        except anthropic.APIError as e:
            print(f"  {r['id']}: API error, not cached ({type(e).__name__}: {e})")
            if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)) or "credit balance" in str(e):
                raise SystemExit("Billing/authentication error: stopping before sending the remaining requests.")
            continue
        if response.stop_reason != "end_turn":
            print(f"  {r['id']}: stop_reason={response.stop_reason}, not cached")
            continue
        raw = json.loads(next(b.text for b in response.content if b.type == "text"))
        assert all(raw[f] in SCHEMA_V2["fields"][f]["allowed"] for f in FIELDS)
        clean, downgraded = apply_evidence_rule(raw)
        cost = response.usage.input_tokens / 1e6 * PRICE_PER_MTOK[0] + response.usage.output_tokens / 1e6 * PRICE_PER_MTOK[1]
        record = {
            "id": r["id"], "replicate": replicate, "set": record_set,
            "schema_version": SCHEMA_V2["schema_version"], "schema_fingerprint": SCHEMA_V2_FINGERPRINT,
            "prompt_version": PROMPT_VERSION, "prompt_fingerprint": prompt_fingerprint(),
            "model_requested": MODEL, "model": response.model, "effort": EFFORT,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "request_id": response._request_id,
            "inputs": {"frame_times_s": [t for t, _, _ in frames], "frame_px": frames[0][2] if frames else None,
                       "transcript_segments": len(transcripts[r["id"]]["segments"]), "caption_sent": False},
            "output": clean,                                   # raw hook_message kept; merging happens later, elsewhere
            "raw_output": {f: raw[f] for f in FIELDS},
            "evidence_downgraded_to_unclear": downgraded,
            "audit": {"opening_line": raw["opening_line"], "hook_text_0_3s": raw["hook_text_0_3s"],
                      "evidence": raw["evidence"], "overall_confidence": raw["overall_confidence"]},
            "usage": {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens,
                      "cost_usd": round(cost, 4)},
        }
        with open(CACHE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  {r['id']}: cached | in {response.usage.input_tokens:,} out {response.usage.output_tokens:,} | ${cost:.4f}")


def main() -> None:
    os.chdir(ROOT)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(RUN_KIND), required=True, help="which frozen id set")
    ap.add_argument("--confirm-api-calls", action="store_true", help="make the API calls for --set (needs approval)")
    ap.add_argument("--show-example", type=int, default=None, help="calibration only: print the text block of row N")
    args = ap.parse_args()

    fp = prompt_fingerprint()
    rows = load_targets(args.set)
    transcripts = load_transcripts()
    assert set(rows["id"]) <= set(transcripts), f"a {args.set} video has no frozen-config transcript"
    in_cache = load_cache()
    print(f"{PROMPT_VERSION} | prompt fingerprint {fp} | pinned: {PROMPT_FINGERPRINT_FROZEN}")
    print(f"schema {SCHEMA_V2['schema_version']} {SCHEMA_V2_FINGERPRINT[:8]} | {MODEL} effort {EFFORT} | cache {CACHE_PATH.name} "
          f"({len(in_cache)} records, {sum((r['set'], r['replicate']) == RUN_KIND[args.set] for r in in_cache)} for '{args.set}') "
          f"| set '{args.set}' {len(rows)} videos | cap {MAX_CALLS[args.set]}")
    print(f"system prompt: {len(SYSTEM_PROMPT):,} chars | output schema: {len(json.dumps(OUTPUT_SCHEMA)):,} chars")

    if not args.confirm_api_calls:
        rep = pd.DataFrame(dry_run(rows, transcripts))
        print(f"\nDRY RUN (no API calls): built {len(rep)} requests, structural leak check passed for all")
        print(f"frames per video {rep['frames'].min()}-{rep['frames'].max()} (total {rep['frames'].sum()}); "
              f"fewer than planned: {int((rep['frames'] < rep['frames_planned']).sum())}; "
              f"0-3 s frames {rep['frames_0_3s'].min()}-{rep['frames_0_3s'].max()}; sizes {rep['frame_px'].value_counts().to_dict()}")
        print(f"transcript segments per video {rep['segments'].min()}-{rep['segments'].max()}; "
              f"no speech detected: {int((rep['segments'] == 0).sum())}")
        tin = rep["input_tokens_est"].sum()
        print(f"input tokens est. {tin:,} (~{rep['input_tokens_est'].mean():,.0f}/call); cost est. "
              f"${tin / 1e6 * PRICE_PER_MTOK[0] + len(rep) * 1500 / 1e6 * PRICE_PER_MTOK[1]:.2f}-"
              f"${tin / 1e6 * PRICE_PER_MTOK[0] + len(rep) * 4000 / 1e6 * PRICE_PER_MTOK[1]:.2f} for {len(rep)} calls "
              f"(1.5k-4k output tokens each)")
        if args.show_example is not None:
            assert args.set == "calibration", "examples are printed for calibration videos only"
            r = rows.iloc[args.show_example]
            print("\n--- example text block ---\n" + format_user_text(r["duration"], transcripts[r["id"]]))
            print(f"--- then {len(frame_times(r['duration']))} frames at {frame_times(r['duration'])} ---")
        return
    if PROMPT_FINGERPRINT_FROZEN != fp:
        raise SystemExit("Prompt fingerprint is not pinned to the approved value; refusing to call the API.")
    if args.set == "fresh" and not MERGE_MAP_FROZEN.exists():
        raise SystemExit("Fresh human labels and the hook_message merge map must be frozen before the fresh run.")
    if args.set == "development" and not STAGE2_RESULTS.exists():
        raise SystemExit("The development extraction needs the frozen Stage 2 results first.")
    if args.set == "stability":
        first = {r["id"] for r in load_cache() if r["set"] == "fresh" and r["replicate"] == 1}
        if len(first) != 50 or not STAGE1_SCORES.exists() or not set(rows["id"]) <= first:
            raise SystemExit("Stage 2 needs all 50 fresh first-pass records and the frozen Stage 1 scores first.")
    run_set(rows, transcripts, args.set)


if __name__ == "__main__":
    main()
