"""View/privacy checks for the demo_v1 Flask app (demo_app.py). Uses Flask's test client; no server, no API calls.

Run:  .venv\\Scripts\\python.exe tools\\test_demo_view.py

Checks:
- view models are explicit allow-lists (exact key sets);
- the picker and the normal analysis HTML contain none of:
  - the raw score;
  - the case's outcome or order count;
  - the selection rule;
  - TikTok URLs;
  - raw video ids (query or comparables);
  - local filesystem paths or .mp4 file names;
  - category-source information;
- no non-brand @handle from any original caption survives into the HTML;
- the reveal endpoint is POST-only and returns exactly {made_sale, orders};
- the video route streams the right MP4 with range support and leaks no path;
- unknown cases, path tricks and non-local clients are refused.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import pandas as pd  # noqa: E402

import demo_app  # noqa: E402
from build_demo_payload import _MENTION, _REPLY, _norm, is_brand_mention  # noqa: E402

VIEW_KEYS = {"case_id", "number", "video", "score", "content", "comparables", "n_eligible"}
VIDEO_KEYS = {"caption", "duration_s", "category", "posted"}
SCORE_KEYS = {"percentile", "band", "band_key", "display_text", "caveat", "auc", "trained_on", "trained_through"}
CHIP_KEYS = {"label", "value", "help"}
COMP_KEYS = {"rank", "caption_snippet", "category", "same_category", "duration_s", "posted", "similarity",
             "similarity_pct", "made_sale", "orders"}
PICKER_KEYS = {"case_id", "number", "caption_preview", "category", "duration_s"}
FORBIDDEN_TEXT = ["tiktok.com", "share_url", "http://", "https://", "raw_score", "raw score", "category_source",
                  "category source", "inf_product_source", "order-backed", "order backed", "llm_cache",
                  "selection_rule", "data/raw", "data\\raw", "data/processed", ".mp4", ".json", "internal",
                  "reveal-headline", "This video sold", "This video made no sale"]


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def text_of(html: str) -> str:
    return re.sub(r"\s+", " ", html)


def main() -> None:
    app = demo_app.create_app()
    app.testing = True
    client = app.test_client()
    index, cases = demo_app.load_payloads(demo_app.DEMO_DIR)
    check(len(cases) == 4, f"expected 4 cases, got {len(cases)}")
    model = pd.read_csv(ROOT / "data/processed/shop_videos_modeling.csv", dtype={"id": str},
                        usecols=["id", "video_description", "inf_product_brand", "mature_split"]).set_index("id")
    brands = {_norm(b) for b in model.loc[model["mature_split"] == "train", "inf_product_brand"].dropna().astype(str)
              if b != "unknown"}
    abs_paths = [str(ROOT), str(ROOT).replace("\\", "/"), str(demo_app.VIDEO_DIR), "C:\\", "C:/Users"]
    n_checks = 0

    # picker
    pv = demo_app.picker_view(index)
    check(all(set(c) == PICKER_KEYS for c in pv), "picker view keys")
    html = client.get("/").get_data(as_text=True)
    for p in cases.values():
        check(p["case"]["demo_case_id"] in html, "case missing from picker")
        check(p["internal"]["video_id"] not in html, "picker leaks video id")
        check(f"{p['score']['raw_score_debug_only']}" not in html, "picker leaks raw score")
    for bad in FORBIDDEN_TEXT + ["Sold", "No sale", "orders", "percentile"]:
        check(bad.lower() not in html.lower(), f"picker contains {bad!r}")
    n_checks += 1

    for cid, p in cases.items():
        # allow-list view model
        v = demo_app.case_view(p)
        check(set(v) == VIEW_KEYS and set(v["video"]) == VIDEO_KEYS and set(v["score"]) == SCORE_KEYS, "view keys")
        check(all(set(c) == CHIP_KEYS for c in v["content"]) and len(v["content"]) == 3, "chip keys")
        check(all(set(c) == COMP_KEYS for c in v["comparables"]) and len(v["comparables"]) == 5, "comparable keys")

        r = client.get(f"/case/{cid}")
        check(r.status_code == 200, f"{cid} status {r.status_code}")
        html = r.get_data(as_text=True)
        low = html.lower()
        for bad in FORBIDDEN_TEXT:
            check(bad.lower() not in low, f"{cid}: analysis HTML contains {bad!r}")
        for path in abs_paths:
            check(path.lower() not in low, f"{cid}: analysis HTML contains a local path")
        check(str(p["score"]["raw_score_debug_only"]) not in html, f"{cid}: raw score in HTML")
        check(p["case"]["selection_rule"] not in html, f"{cid}: selection rule in HTML")
        ids = [p["internal"]["video_id"]] + [c["internal"]["video_id"] for c in p["comparables"]["items"]]
        for i in ids:
            check(i not in html, f"{cid}: raw video id in HTML")
        # query outcome absent: the only sale badges are the 5 comparables'
        n_sold = sum(c["made_sale"] for c in p["comparables"]["items"])
        check(html.count('class="outcome outcome-sold"') == n_sold, f"{cid}: unexpected sold badge")
        check(html.count('class="outcome outcome-nosale"') == 5 - n_sold, f"{cid}: unexpected no-sale badge")
        check(re.search(r'id="reveal-result"[^>]*hidden', html) and 'id="reveal-result" hidden aria-live="polite"></div>'
              in html, f"{cid}: reveal box not empty/hidden")
        check(p["reveal"]["category_source"].lower() not in set(re.findall(r"[a-z_]+", low)),
              f"{cid}: category source value {p['reveal']['category_source']!r} appears in HTML")
        # required content is present
        check(p["score"]["display_text"] in html and "not a probability" in html, f"{cid}: score text/caveat")
        check("not used</strong> to produce the ranking" in html, f"{cid}: descriptive note")
        check("historical examples, not forecasts" in html, f"{cid}: comparables note")
        check(f'/case/{cid}/video' in html, f"{cid}: video player missing")
        for bad in ["median", "iqr", "expected orders", "predicted orders", "sale rate", "% chance"]:
            check(bad not in low, f"{cid}: contains {bad!r}")
        # no non-brand @handle from any original caption survives
        for i in ids:
            raw = str(model.loc[i, "video_description"])
            m = _REPLY.match(raw)
            if m:
                handle = raw[m.start():m.end()].split("@", 1)[1].split()[0]
                check(not re.search(rf"(?<![\w.]){re.escape(handle)}(?![\w])", html), f"{cid}: reply handle visible")
                dropped = (m.group(2) or "").split()
                if dropped:   # possible display-name words right after the handle must not follow the mask
                    check(f"Replying to a comment {dropped[0]}" not in text_of(html), f"{cid}: reply name visible")
            for mm in _MENTION.finditer(raw):
                if not is_brand_mention(raw[mm.start():], brands):
                    check(mm.group() not in html, f"{cid}: non-brand handle visible")
        check("Replying to @" not in html, f"{cid}: unmasked reply")

        # reveal endpoint: POST only, exactly two fields, matches the private payload
        check(client.get(f"/case/{cid}/outcome").status_code == 405, f"{cid}: outcome via GET")
        o = client.post(f"/case/{cid}/outcome")
        check(o.status_code == 200 and o.headers.get("Cache-Control") == "no-store", f"{cid}: outcome response")
        j = o.get_json()
        check(set(j) == {"made_sale", "orders"}, f"{cid}: outcome keys {set(j)}")
        check(j == {"made_sale": p["reveal"]["made_sale"], "orders": p["reveal"]["orders"]}, f"{cid}: outcome value")

        # video: correct file, range support, no path or id in headers
        mp4 = demo_app.VIDEO_DIR / f"{p['internal']['video_id']}.mp4"
        full = client.get(f"/case/{cid}/video")
        check(full.status_code == 200 and full.mimetype == "video/mp4", f"{cid}: video status")
        check(full.data == mp4.read_bytes() and full.data[4:8] == b"ftyp", f"{cid}: video bytes")
        part = client.get(f"/case/{cid}/video", headers={"Range": "bytes=0-1023"})
        check(part.status_code == 206 and len(part.data) == 1024, f"{cid}: range request")
        hdrs = " ".join(f"{k}: {val}" for k, val in full.headers.items())
        check(p["internal"]["video_id"] not in hdrs and "C:" not in hdrs and ".mp4" not in hdrs, f"{cid}: header leak")
        n_checks += 1

    # refusals
    for url in ["/case/case_99", "/case/../app.py", "/case/case_01x/video", "/case/..%2F..%2Fapp.py/video"]:
        check(client.get(url).status_code == 404, f"{url} not refused")
    check(client.get("/", environ_base={"REMOTE_ADDR": "10.0.0.5"}).status_code == 403, "non-local client allowed")
    check(client.get("/case/case_01/video", environ_base={"REMOTE_ADDR": "192.168.1.20"}).status_code == 403,
          "non-local video allowed")
    print(f"demo view/privacy tests OK: picker + {n_checks - 1} case pages, reveal, video, refusals")


if __name__ == "__main__":
    main()
