"""Tests for tools/upload_pipeline.py. No API calls: the paid path is exercised only with fake clients.

Run:  .venv\\Scripts\\python.exe tools\\test_upload_pipeline.py            (fast: validation, rules, score, comparables,
                                                                         end-to-end free analysis, paid guards)
      .venv\\Scripts\\python.exe tools\\test_upload_pipeline.py --parity   (+ upload path vs frozen v2 inputs on 3
                                                                         development MP4s; transcribes locally)
Uses a temporary upload folder; never touches data/uploads/. Refuses to run with paid extraction enabled.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
if os.environ.get("ALLOW_PAID_EXTRACTION"):
    raise SystemExit("Refusing to run tests with ALLOW_PAID_EXTRACTION set.")

import pandas as pd  # noqa: E402

import content_extractor_v2 as cev2  # noqa: E402
import upload_pipeline as up  # noqa: E402

N = 0


def check(cond, msg):
    global N
    if not cond:
        raise AssertionError(msg)
    N += 1


def raises(fn, text):
    try:
        fn()
    except up.UploadError as e:
        check(text.lower() in str(e).lower(), f"wrong message: {e}")
        return
    raise AssertionError(f"expected UploadError containing {text!r}")


def dev_videos(n):
    ids = pd.read_csv(ROOT / "data/processed/content_eval_v2_calibration_ids.csv", dtype={"id": str})["id"][:n]
    return [ROOT / "data/raw/videos" / f"{i}.mp4" for i in ids]


def test_rules():
    r = up._load_caption_rules()
    check(r["_verified_rows"] == 492, f"rules verified on {r['_verified_rows']} rows")
    check(up.suggest_category("Game changer fr #mbzoey #foilshaver")["category"] == "grooming", "grooming rule")
    check(up.suggest_category("Post workout pump #gym #lockin")["category"] is None, "no-match caption")
    check(up.suggest_category("this ab machine is crazy")["category"] == "fitness_equipment", "fitness rule")


def test_validation(tmp: Path, mp4: Path):
    raises(lambda: up.save_upload(io.BytesIO(b"x"), "clip.avi", tmp), ".mp4 or .mov")
    raises(lambda: up.save_upload(io.BytesIO(b""), "clip.mp4", tmp), "empty")
    raises(lambda: up.save_upload(io.BytesIO(b"0123456789abcdefghij"), "clip.mp4", tmp), "not an mp4")
    data = mp4.read_bytes()
    old_bytes, old_dur = up.MAX_BYTES, up.MAX_DURATION_S
    try:
        up.MAX_BYTES = 1000
        raises(lambda: up.save_upload(io.BytesIO(data), "clip.mp4", tmp), "larger than")
        up.MAX_BYTES = old_bytes
        up.MAX_DURATION_S = 1
        raises(lambda: up.save_upload(io.BytesIO(data), "clip.mp4", tmp), "limit is 1 s")
    finally:
        up.MAX_BYTES, up.MAX_DURATION_S = old_bytes, old_dur
    sha = up.save_upload(io.BytesIO(data), "Clip.MP4", tmp)
    check(sha == hashlib.sha256(data).hexdigest(), "id is the SHA-256 of the bytes")
    check(up.save_upload(io.BytesIO(data), "again.mp4", tmp) == sha, "same bytes -> same id")
    check(not any((tmp / ".incoming").iterdir()), "no partial files left behind")
    m = up.media_info(sha, tmp)
    check(0 < m["duration"] <= 180 and m["duration"] == round(m["duration_s"]), "media info")
    return sha


def test_score_and_comparables(sha: str):
    s1 = up.score("this ab machine is crazy #fitness", 20, "fitness_equipment")
    s2 = up.score("this ab machine is crazy #fitness", 20, "fitness_equipment")
    check(s1 == s2 and 0 <= s1["percentile"] <= 100 and s1["band"] == up.band(s1["percentile"]), "score")
    check(s1["pool_n"] == 378 and s1["trained_on"] == 465, "artifact metadata")
    c = up.comparables(sha, "this ab machine is crazy #fitness", 20, "fitness_equipment")
    cutoff = pd.Timestamp(up.load_artifact()["meta"]["maturity_cutoff"])
    check(c["status"] == "ok" and len(c["items"]) == 5, "five comparables")
    check(all(pd.Timestamp(i["posted_date"]) <= cutoff for i in c["items"]), "comparables are mature")
    check(all({"made_sale", "orders", "similarity"} <= set(i) for i in c["items"]), "comparable fields")


def test_analyze(tmp: Path, sha: str):
    raises(lambda: up.analyze(sha, "   ", "suggest", tmp), "planned caption")
    raises(lambda: up.analyze(sha, "Post workout pump #gym", "suggest", tmp), "please choose")
    rec = up.analyze(sha, "this ab machine is crazy #fitness", "suggest", tmp)
    check(rec["category"] == "fitness_equipment" and rec["category_source"] == "suggested from caption", "suggest")
    rec = up.analyze(sha, "this ab machine is crazy #fitness", "apparel", tmp)
    check(rec["category"] == "apparel" and rec["category_source"] == "creator", "creator choice wins")
    check(up.load_analysis(sha, tmp)["category"] == "apparel", "analysis saved")
    check((tmp / sha / "transcript.json").exists(), "transcript cached")


# ---------------------------------------------------------------- paid path: fake clients only
class FakeMessages:
    def __init__(self, behaviour):
        self.behaviour, self.calls = behaviour, 0

    def create(self, **request):
        self.calls += 1
        check("ab machine is crazy" not in json.dumps(request).lower(), "the planned caption is never sent")
        check(request["model"] == cev2.MODEL and request["output_config"]["effort"] == cev2.EFFORT, "frozen request")
        return self.behaviour(request)


def ok_response(_request):
    out = {"opening_line": "", "hook_text_0_3s": "", "hook_message": "claim", "hook_text_overlay": "no",
           "face_in_first_3s": "yes", "purchase_cta": "no", "price_or_deal": "no", "result_claim": "no",
           "evidence": {f: "t=0.0s: test" for f in cev2.FIELDS}, "overall_confidence": "high"}
    return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(out))],
                           usage=SimpleNamespace(input_tokens=16000, output_tokens=800), model="fake",
                           _request_id="fake")


class AuthenticationError(Exception):
    pass


def test_paid(tmp: Path, sha: str):
    os.environ.pop("ALLOW_PAID_EXTRACTION", None)
    fake = FakeMessages(ok_response)
    factory = lambda: SimpleNamespace(messages=fake)            # noqa: E731
    r = up.run_paid_extraction(sha, tmp, factory)
    check(r["status"] == "refused" and "switched off" in r["message"] and fake.calls == 0, "off by default")
    os.environ["ALLOW_PAID_EXTRACTION"] = "1"
    had_key = "ANTHROPIC_API_KEY" in os.environ
    key = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        r = up.run_paid_extraction(sha, tmp, factory)
        check(r["status"] == "refused" and "api_key" in r["message"].lower() and fake.calls == 0, "needs a key")
        os.environ["ANTHROPIC_API_KEY"] = "test-not-a-real-key"
        # success -> cached; second request is a cache hit with no call
        r = up.run_paid_extraction(sha, tmp, factory)
        check(r["status"] == "ok" and fake.calls == 1 and up.attempts_used(tmp) == 1, f"first call: {r}")
        r = up.run_paid_extraction(sha, tmp, factory)
        check(r["status"] == "cached" and fake.calls == 1 and up.attempts_used(tmp) == 1, "cache hit: no call")
        disp = up.content_display(sha, tmp)
        check(disp == {"hook_message": "claim", "face_in_first_3s": "yes", "price_or_deal": "no"}, "display fields")
        rec = up.cached_content(sha, tmp)
        check(rec["inputs"]["caption_sent"] is False and rec["prompt_fingerprint"] == cev2.PROMPT_FINGERPRINT_FROZEN,
              "record provenance")
        # a second video: early stop -> not cached, but counts against the cap
        sha2 = sha[::-1]
        shutil.copytree(tmp / sha, tmp / sha2)
        fake2 = FakeMessages(lambda req: SimpleNamespace(stop_reason="max_tokens", content=[], usage=None))
        r = up.run_paid_extraction(sha2, tmp, lambda: SimpleNamespace(messages=fake2))
        check(r["status"] == "error" and up.cached_content(sha2, tmp) is None and up.attempts_used(tmp) == 2,
              "early stop not cached, counted")
        # invalid JSON output -> not cached, counted
        bad = FakeMessages(lambda req: SimpleNamespace(stop_reason="end_turn",
                                                       content=[SimpleNamespace(type="text", text="{}")], usage=None))
        r = up.run_paid_extraction(sha2, tmp, lambda: SimpleNamespace(messages=bad))
        check(r["status"] == "error" and up.attempts_used(tmp) == 3, "invalid output not cached")
        # lock file present -> refused without a call
        up.paid_paths(tmp)["lock"].write_text("x")
        r = up.run_paid_extraction(sha2, tmp, lambda: SimpleNamespace(messages=fake))
        check(r["status"] == "refused" and fake.calls == 1, "lock blocks calls")
        up.paid_paths(tmp)["lock"].unlink()
        # auth/billing error -> counted, nothing cached, further calls disabled
        def boom(_req):
            raise AuthenticationError("invalid x-api-key")
        r = up.run_paid_extraction(sha2, tmp, lambda: SimpleNamespace(messages=FakeMessages(boom)))
        check(r["status"] == "error" and "disabled" in r["message"] and up.attempts_used(tmp) == 4, "auth error")
        r = up.run_paid_extraction(sha2, tmp, lambda: SimpleNamespace(messages=fake))
        check(r["status"] == "refused" and fake.calls == 1, "disabled after auth error")
        up._paid_disabled_reason = None
        r = up.run_paid_extraction(sha2, tmp, lambda: SimpleNamespace(messages=fake))
        check(r["status"] == "refused" and "cap" in r["message"] and fake.calls == 1, "cap of 4 reached")
        check(up.run_paid_extraction(sha, tmp, factory)["status"] == "cached", "cache hit still works at the cap")
        # the real default client is built with max_retries=0
        import inspect
        check("max_retries=0" in inspect.getsource(up._default_client), "no automatic retries")
    finally:
        os.environ.pop("ALLOW_PAID_EXTRACTION", None)
        os.environ.pop("ANTHROPIC_API_KEY", None)
        if had_key:
            os.environ["ANTHROPIC_API_KEY"] = key
        up._paid_disabled_reason = None


def test_parity(tmp: Path):
    """Upload path vs frozen v2 inputs for development videos, no API.

    Local faster-whisper (CPU, int8) is not bit-reproducible across runs: a re-transcription can differ from the
    cached one by an occasional word or 0.1 s (observed 2026-12-08). It can also move an identical word across
    adjacent segment boundaries while the complete transcript is unchanged (observed 2026-12-09: "the" moved from the
    end of one segment to the start of the next, so a 31-character segment scored 0.94 on its own). So: same audio
    flag and segment count, segment times within 0.2 s (start) / 0.3 s (end), and the JOINED transcript text >= 95%
    similar (a word-boundary shift between segments is not a transcript change). A negative control checks that a
    materially different transcript still fails. When the transcripts happen to be identical, the full extractor
    request must be byte-identical too. Exact matches are reported."""
    from difflib import SequenceMatcher

    def joined(segs):
        return " ".join(s["text"].strip() for s in segs)

    cached = cev2.load_transcripts()
    dur = pd.read_csv(up.MODELING_CSV, usecols=["id", "duration"], dtype={"id": str}).set_index("id")["duration"]
    for mp4 in dev_videos(3):
        vid = mp4.stem
        new, old = up.transcribe_file(mp4), cached[vid]
        check(new["has_audio"] == old["has_audio"] and len(new["segments"]) == len(old["segments"]),
              f"{vid}: audio flag / segment count")
        diffs = 0
        for a, b in zip(new["segments"], old["segments"]):
            check(abs(a["start"] - b["start"]) <= 0.2 and abs(a["end"] - b["end"]) <= 0.3, f"{vid}: segment times")
            diffs += a != b
        ratio = SequenceMatcher(None, joined(new["segments"]), joined(old["segments"])).ratio()
        check(ratio >= 0.95, f"{vid}: joined transcript text differs too much ({ratio:.2f})")
        if len(old["segments"]) >= 2:    # negative control: dropping every other segment's text must fail the same bar
            damaged = [dict(s, text="" if i % 2 else s["text"]) for i, s in enumerate(old["segments"])]
            bad = SequenceMatcher(None, joined(damaged), joined(old["segments"])).ratio()
            check(bad < 0.95, f"{vid}: negative control should fail the text check ({bad:.2f})")
        d_api = float(dur[vid])
        frames = cev2.sample_frames(mp4, d_api)
        if diffs == 0:
            same = json.dumps(cev2.build_request(d_api, old, frames), sort_keys=True) == \
                json.dumps(cev2.build_request(d_api, new, frames), sort_keys=True)
            check(same, f"{vid}: identical request")
        probe = up.probe_video(mp4)["duration"]
        state = "identical (request identical)" if diffs == 0 else f"near-identical ({diffs} segment(s) differ slightly)"
        print(f"  parity {vid[:6]}…: transcript {state}; duration file {probe} s vs API {d_api:.0f} s")


def main():
    parity = "--parity" in sys.argv
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t) / "uploads"
        test_rules()
        sha = test_validation(tmp, dev_videos(1)[0])
        test_score_and_comparables(sha)
        test_analyze(tmp, sha)
        test_paid(tmp, sha)
        if parity:
            test_parity(tmp)
    print(f"upload pipeline tests OK ({N} checks{', incl. parity' if parity else ''}; no API calls)")


if __name__ == "__main__":
    main()
