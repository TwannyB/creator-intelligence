"""Creator Intelligence Studio: analyze a new, unposted draft video (localhost-only Flask app, port 5002).

Separate from the replay/evaluation demo (demo_app.py, port 5001), which stays unchanged.

Flow:  GET /  upload form  ->  POST /analyze  (save + validate + local analysis)  ->  GET /analysis/<id>
       optional: POST /analysis/<id>/content  (guarded paid content analysis; explicit click)
                 POST /analysis/<id>/update   (change caption or category; free, local)
The analysis id is the SHA-256 of the uploaded file. All files stay under data/uploads/ (gitignored).

Privacy and safety by construction:
- pages are rendered from allow-list view models: no raw model score, no file paths, no TikTok ids or links;
- the comparables' outcomes are history; the draft has no outcome;
- paid calls need ALLOW_PAID_EXTRACTION=1, an API key, an explicit POST, and stay under the cap (see
  tools/upload_pipeline.py); a cache hit never calls the API;
- only this machine can connect (bound to 127.0.0.1, other clients refused).

Launch:  .venv\\Scripts\\python.exe studio_app.py   then open http://127.0.0.1:5002
         (paid content analysis additionally needs:  set ALLOW_PAID_EXTRACTION=1  and ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import re
import secrets
import sys
from datetime import date
from pathlib import Path

from flask import Flask, abort, flash, redirect, render_template, request, send_file, url_for
from werkzeug.exceptions import RequestEntityTooLarge

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
import upload_pipeline as up  # noqa: E402
from demo_app import (BAND_LABELS, CONTENT_CHIPS, LOCAL_ADDRS, category_label, nice_date,  # noqa: E402
                      orders_label)

SHA = re.compile(r"^[0-9a-f]{64}$")
CATEGORY_LABELS = dict(up.CATEGORY_OPTIONS)


def score_view(s: dict) -> dict:
    lo, hi = s["heldout_ci"]
    return {
        "band": BAND_LABELS[s["band"]], "band_key": s["band"].split()[0],
        "higher_than_pct": int(s["percentile"]),        # share of historical validation scores below this draft's
        "sentence": f"This draft received a higher model score than {s['percentile']}% of the historical "
                    f"validation scores.",
        "pool_n": s["pool_n"],
        "note": "Model score only. Not a sales probability or guarantee.",
        # Shown in the "Model details & limitations" section lower on the page (same facts, less prominent).
        "dev_auc": f"{s['dev_roc_auc']:.3f}",
        "heldout_auc": f"{s['heldout_roc_auc']:.3f}",
        "heldout_ci": f"{lo:.3f}–{hi:.3f}",
        # Read-only from the frozen artifact's metadata (not stored per analysis, so older saved drafts still render).
        "category_avg_auc": f"{up.load_artifact()['meta']['evaluation']['heldout_category_base_rate_roc_auc']:.3f}",
        "fineprint": f"Model trained on {s['trained_on']} labeled videos posted through "
                     f"{nice_date(s['trained_through'])}. Compared with {s['pool_n']} historical out-of-sample "
                     f"scores, each from a model trained only on earlier videos.",
        "duration_warning": s["duration_outside_training"],
    }


def analysis_view(rec: dict, content: dict | None, paid: dict) -> dict:
    """Allow-list: exactly what the result page may show."""
    return {
        "id": rec["analysis_id"],
        "video": {"caption": rec["caption"], "duration_s": int(rec["duration"]),
                  "category": CATEGORY_LABELS.get(rec["category"], category_label(rec["category"])),
                  "category_value": rec["category"], "category_source": rec["category_source"],
                  "analyzed": nice_date(rec["created_at"][:10])},
        "score": score_view(rec["score"]),
        "content": ([{"label": label, "value": labels[content[f]], "help": help_}
                     for f, label, labels, help_ in CONTENT_CHIPS] if content else None),
        "paid": {"allowed": paid["allowed"], "reason": paid["reason"], "remaining": paid["remaining"],
                 "cap": paid["cap"]},
        "comparables": [{"rank": c["rank"], "caption_snippet": c["caption_snippet"],
                         "category": category_label(c["category"]), "same_category": c["same_category"],
                         "duration_s": c["duration_s"], "posted": nice_date(c["posted_date"]),
                         "similarity": f"{c['similarity']:.2f}", "similarity_pct": round(100 * c["similarity"]),
                         "made_sale": c["made_sale"], "orders": orders_label(c["orders"])}
                        for c in rec["comparables"]["items"]],
        "n_eligible": rec["comparables"]["n_eligible"],
        "comparables_status": rec["comparables"]["status"],
    }


def recent_view(upload_dir: Path, limit: int = 8) -> list:
    recs = [r for d in upload_dir.glob("*/analysis.json") if (r := up.load_analysis(d.parent.name, upload_dir))]
    recs.sort(key=lambda r: r["created_at"], reverse=True)
    return [{"id": r["analysis_id"], "caption_preview": up.bdp.snippet(r["caption"]),
             "category": CATEGORY_LABELS.get(r["category"], category_label(r["category"])),
             "band": BAND_LABELS[r["score"]["band"]], "content_cached": up.cached_content(r["analysis_id"], upload_dir)
             is not None} for r in recs[:limit]]


def create_app(upload_dir: Path = up.UPLOAD_DIR) -> Flask:
    app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
    app.secret_key = secrets.token_hex(32)
    app.config["MAX_CONTENT_LENGTH"] = up.MAX_BYTES + 1024 * 1024        # file limit + room for the form fields

    @app.before_request
    def localhost_only():
        if request.remote_addr not in LOCAL_ADDRS:
            abort(403)

    def render_upload(error=None, form=None, status=200):
        return render_template("studio/upload.html", categories=up.CATEGORY_OPTIONS, error=error,
                               form=form or {}, recent=recent_view(upload_dir), max_mb=up.MAX_BYTES // 2**20,
                               max_s=up.MAX_DURATION_S), status

    def get_record(sha):
        if not SHA.match(sha):
            abort(404)
        rec = up.load_analysis(sha, upload_dir)
        if rec is None:
            abort(404)
        return rec

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_e):
        return render_upload(f"The file is larger than {up.MAX_BYTES // 2**20} MB.", status=413)

    @app.get("/")
    def home():
        return render_upload()

    @app.post("/analyze")
    def analyze():
        form = {"caption": request.form.get("caption", ""), "category": request.form.get("category", "suggest")}
        f = request.files.get("video")
        if f is None or not f.filename:
            return render_upload("Please choose a video file.", form, 400)
        try:
            sha = up.save_upload(f.stream, f.filename, upload_dir)
            up.analyze(sha, form["caption"], form["category"], upload_dir)
        except up.UploadError as e:
            return render_upload(str(e), form, 400)
        return redirect(url_for("analysis_page", sha=sha), code=303)

    @app.get("/analysis/<sha>")
    def analysis_page(sha):
        rec = get_record(sha)
        view = analysis_view(rec, up.content_display(sha, upload_dir), up.paid_status(upload_dir))
        return render_template("studio/result.html", c=view, categories=up.CATEGORY_OPTIONS)

    @app.post("/analysis/<sha>/update")
    def analysis_update(sha):
        rec = get_record(sha)
        try:
            up.analyze(sha, request.form.get("caption", rec["caption"]), request.form.get("category", "suggest"),
                       upload_dir)
            flash("Analysis updated.", "ok")
        except up.UploadError as e:
            flash(str(e), "error")
        return redirect(url_for("analysis_page", sha=sha), code=303)

    @app.post("/analysis/<sha>/content")
    def analysis_content(sha):
        get_record(sha)
        r = up.run_paid_extraction(sha, upload_dir)
        flash(r["message"], "ok" if r["status"] in ("ok", "cached") else "error")
        return redirect(url_for("analysis_page", sha=sha), code=303)

    @app.get("/analysis/<sha>/video")
    def analysis_video(sha):
        get_record(sha)
        resp = send_file(up.video_path(sha, upload_dir), mimetype="video/mp4", conditional=True)
        resp.headers.pop("Content-Disposition", None)
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.after_request
    def headers(resp):
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5002, debug=False)
