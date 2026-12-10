"""View / privacy / safety checks for the Studio app (studio_app.py). Flask test client, temporary upload folder,
paid extraction switched off. No server, no API calls.

Run:  .venv\\Scripts\\python.exe tools\\test_studio_view.py
"""
from __future__ import annotations

import io
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
if os.environ.get("ALLOW_PAID_EXTRACTION"):
    raise SystemExit("Refusing to run tests with ALLOW_PAID_EXTRACTION set.")

import pandas as pd  # noqa: E402

import studio_app  # noqa: E402
import upload_pipeline as up  # noqa: E402

LOCAL = {"REMOTE_ADDR": "127.0.0.1"}
N = 0


def check(cond, msg):
    global N
    if not cond:
        raise AssertionError(msg)
    N += 1


def main():
    vid = pd.read_csv(ROOT / "data/processed/content_eval_v2_calibration_ids.csv", dtype={"id": str})["id"][0]
    mp4 = ROOT / "data/raw/videos" / f"{vid}.mp4"
    data = mp4.read_bytes()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t) / "uploads"
        app = studio_app.create_app(tmp)
        c = app.test_client()

        check(c.get("/", environ_base={"REMOTE_ADDR": "10.0.0.5"}).status_code == 403, "non-local refused")
        r = c.get("/", environ_base=LOCAL)
        check(r.status_code == 200 and b"Analyze a draft video" in r.data and b"Recent drafts" not in r.data, "home")

        r = c.post("/analyze", data={"caption": "x", "category": "suggest"}, environ_base=LOCAL)
        check(r.status_code == 400 and b"choose a video file" in r.data, "missing file")
        r = c.post("/analyze", data={"caption": "x", "category": "suggest",
                                     "video": (io.BytesIO(b"not a video at all"), "fake.mp4")},
                   environ_base=LOCAL, content_type="multipart/form-data")
        check(r.status_code == 400 and b"not an MP4/MOV" in r.data and b"not a video at all" not in r.data, "bad file")
        r = c.post("/analyze", data={"caption": "Post workout pump #gym", "category": "suggest",
                                     "video": (io.BytesIO(data), "draft.mp4")},
                   environ_base=LOCAL, content_type="multipart/form-data")
        check(r.status_code == 400 and b"Please choose one" in r.data and b"Post workout pump" in r.data,
              "no suggestion -> asks for a category, keeps the caption")

        caption = "this ab machine is crazy #fitness"
        r = c.post("/analyze", data={"caption": caption, "category": "suggest",
                                     "video": (io.BytesIO(data), "draft.mp4")},
                   environ_base=LOCAL, content_type="multipart/form-data")
        check(r.status_code == 303 and "/analysis/" in r.headers["Location"], "analyze redirects (POST-redirect-GET)")
        sha = r.headers["Location"].rsplit("/", 1)[1]
        rec = up.load_analysis(sha, tmp)

        r = c.get(f"/analysis/{sha}", environ_base=LOCAL)
        html = r.data.decode("utf-8")
        check(r.status_code == 200, "result page")
        pct = rec["score"]["percentile"]
        check("Model score rank" in html, "heading")
        check(f"This draft received a higher model score than {pct}% of the historical validation scores." in html,
              "exact model-score sentence")
        check("Model score only. Not a sales probability or guarantee." in html, "exact score-card note")
        check("Pre-posting signal" in html and "Predictive · weak" not in html, "score-card badge")
        check(f'aria-label="Model score higher than {pct}% of the historical validation scores"' in html,
              "accessible label uses model-score wording")
        check(re.search(r'class="band-headline[^"]*">\s*(Upper|Middle|Lower) third', html) is not None, "band headline")
        card = html[html.index('aria-labelledby="score-title"'):]
        card = card[:card.index("</section>")]
        check("ROC-AUC" not in card and "chance" not in card and 'class="caveat"' not in card,
              "no metrics or warning box on the score card itself")
        check(html.index('id="model-details"') > html.index("</section>", html.index('aria-labelledby="score-title"')),
              "model details sit below the score card")
        details = html[html.index('id="model-details"'):]
        details = details[:details.index("</details>")]
        ev = up.load_artifact()["meta"]["evaluation"]
        lo, hi = ev["heldout_roc_auc_ci95"]
        for fact in ["Model details &amp; limitations", "Development ROC-AUC 0.627",
                     f"Final held-out ROC-AUC {ev['heldout_roc_auc']:.3f}", f"95% interval {lo:.3f}–{hi:.3f}",
                     "which includes chance", f"Simple product-category average: "
                     f"{ev['heldout_category_base_rate_roc_auc']:.3f}", "not a sales forecast or a calibrated probability",
                     "Content analysis is descriptive"]:
            check(fact in details, f"model details contain {fact!r}")
        check("0.601" in details and "0.402–0.796" in details and "0.645" in details, "locked holdout numbers shown")
        check("not used</strong> by the ranking" in html, "content panel says it is not used by the score")
        check(str(rec["score"]["raw_score_debug_only"]) not in html, "raw score hidden")
        check(html.count('class="comp-card"') == 5, "five comparables")
        check("Fitness equipment" in html and "suggested from caption" in html, "category and source")
        check("switched off" in html and "disabled" in html, "paid button disabled by default")
        for bad in ["tiktok.com", "share_url", "C:\\", "C:/Users", "data/uploads", ".mp4", "raw_score",
                    "percentile", "likelihood", "expected performance", "outperform"]:
            check(bad.lower() not in html.lower(), f"result page contains {bad!r}")
        check(not re.search(r"\b\d{18,20}\b", html), "no TikTok video ids in the page")

        r = c.post(f"/analysis/{sha}/content", environ_base=LOCAL)
        check(r.status_code == 303, "content POST redirects")
        html = c.get(f"/analysis/{sha}", environ_base=LOCAL).data.decode("utf-8")
        check("switched off" in html and up.attempts_used(tmp) == 0, "no paid attempt when switched off")
        check(c.get(f"/analysis/{sha}/content", environ_base=LOCAL).status_code == 405, "content is POST-only")

        r = c.post(f"/analysis/{sha}/update", data={"caption": caption, "category": "apparel"}, environ_base=LOCAL)
        html = c.get(f"/analysis/{sha}", environ_base=LOCAL).data.decode("utf-8")
        check(r.status_code == 303 and "Apparel" in html and "(creator)" in html, "category change")

        r = c.get(f"/analysis/{sha}/video", environ_base=LOCAL, headers={"Range": "bytes=0-99"})
        check(r.status_code == 206 and r.mimetype == "video/mp4" and "Content-Disposition" not in r.headers
              and r.headers.get("Cache-Control") == "no-store", "video streams with range support, no file name")
        check(c.get("/analysis/notahash", environ_base=LOCAL).status_code == 404, "bad id")
        check(c.get(f"/analysis/{'0' * 64}", environ_base=LOCAL).status_code == 404, "unknown id")
        check(c.get("/analysis/..%2f..%2fCLAUDE.md/video", environ_base=LOCAL).status_code == 404, "path trick")

        home = c.get("/", environ_base=LOCAL).data.decode("utf-8")
        check("Recent drafts" in home and f"/analysis/{sha}" in home, "recent drafts listed")
        err = c.post("/analyze", data={"caption": "x"}, environ_base=LOCAL).data.decode("utf-8")
        for page, name in [(home, "home"), (err, "error page"), (html, "result after update")]:
            check("percentile" not in page.lower(), f"'percentile' appears on the {name}")

        small = studio_app.create_app(tmp)
        small.config["MAX_CONTENT_LENGTH"] = 1000
        r = small.test_client().post("/analyze", data={"caption": caption, "category": "suggest",
                                                       "video": (io.BytesIO(data), "draft.mp4")},
                                     environ_base=LOCAL, content_type="multipart/form-data")
        check(r.status_code == 413 and b"larger than" in r.data, "oversize upload handled")
    print(f"studio view/privacy tests OK ({N} checks; no API calls)")


if __name__ == "__main__":
    main()
