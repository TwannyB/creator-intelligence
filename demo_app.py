"""Creator Intelligence demo (demo_v1): a localhost-only Flask app over the private demo payloads.

It is separate from the TikTok OAuth app (app.py) and reads what tools/build_demo_payload.py wrote to
data/processed/demo/ (private, gitignored). Nothing is computed here: no model, no API calls.

Privacy by construction:
- Pages are rendered from an explicit allow-list view model (`case_view`, `picker_view`). The payload's `internal`
  block (video ids, links), `reveal` block (the case's real outcome, category source), the raw model score and the
  case-selection rule never reach a template.
- The case's outcome is returned only by POST /case/<id>/outcome (the "Reveal" button), with exactly two fields.
- The case's MP4 is streamed from data/raw/videos/ through /case/<id>/video. The case id is mapped to the private
  file on the server, so no filesystem path or video id appears in HTML. Comparables are not playable.
- Requests from anything other than this machine are refused, and the server binds to 127.0.0.1.

Launch:  .venv\\Scripts\\python.exe demo_app.py   then open http://127.0.0.1:5001
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parent
DEMO_DIR = ROOT / "data" / "processed" / "demo"
VIDEO_DIR = ROOT / "data" / "raw" / "videos"
CASE_ID = re.compile(r"^case_\d{2}$")
LOCAL_ADDRS = {"127.0.0.1", "::1"}

HOOK_LABELS = {"problem": "Problem", "claim": "Claim", "curiosity": "Curiosity", "other": "Other",
               "unclear": "Unclear"}
YES_NO = {"yes": "Yes", "no": "No", "unclear": "Unclear"}
CONTENT_CHIPS = [  # (payload field, chip label, value labels, one-line explanation)
    ("hook_message", "Hook type", HOOK_LABELS, "What the opening line and on-screen text say in the first 3 s"),
    ("face_in_first_3s", "Face in first 3 s", YES_NO, "A face with eyes and mouth visible in the first 3 s"),
    ("price_or_deal", "Price or deal mentioned", YES_NO, "A price, discount, sale or limited-time offer is mentioned"),
]
BAND_LABELS = {"upper third": "Upper third", "middle third": "Middle third", "lower third": "Lower third"}


def category_label(cat: str) -> str:
    return "Unknown category" if cat in ("", "unknown") else cat.replace("_", " ").capitalize()


def ordinal_suffix(n) -> str:
    """English ordinal suffix for the percentile label: 1st, 2nd, 3rd, 4th, 11th, 21st."""
    n = int(n)
    if 11 <= n % 100 <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def nice_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.strftime('%b')} {d.day}, {d.year}"


def orders_label(n: int) -> str:
    return f"{n} order" if n == 1 else f"{n} orders"


def load_payloads(demo_dir: Path) -> tuple[list[dict], dict[str, dict]]:
    index_path = demo_dir / "index.json"
    if not index_path.exists():
        raise SystemExit(f"No demo payloads found. Run: .venv\\Scripts\\python.exe tools\\build_demo_payload.py")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assert index["contract_version"] == "demo_v1"
    cases = {}
    for entry in index["cases"]:
        cid = entry["demo_case_id"]
        assert CASE_ID.match(cid), cid
        payload = json.loads((demo_dir / f"{cid}.json").read_text(encoding="utf-8"))
        assert payload["contract_version"] == "demo_v1" and payload["case"]["demo_case_id"] == cid
        cases[cid] = payload
    return index["cases"], cases


# ---- allow-list view models: the ONLY data templates receive ----
def picker_view(index: list[dict]) -> list[dict]:
    """Picker cards: only what is known before posting (case number, caption preview, category, duration)."""
    return [{"case_id": e["demo_case_id"], "number": e["demo_case_id"].split("_")[1],
             "caption_preview": e["caption_preview"], "category": category_label(e["category"]),
             "duration_s": int(e["duration_s"])} for e in index]


def case_view(p: dict) -> dict:
    """Main analysis page. Deliberately leaves out: internal (ids, links), reveal (outcome, category source),
    raw_score_debug_only, case.selection_rule."""
    s = p["score"]
    fields = p["content_analysis"]["fields"]
    return {
        "case_id": p["case"]["demo_case_id"],
        "number": p["case"]["demo_case_id"].split("_")[1],
        "video": {"caption": p["video"]["caption"], "duration_s": int(p["video"]["duration_s"]),
                  "category": category_label(p["video"]["inferred_product_category"]),
                  "posted": nice_date(p["video"]["posted_date"])},
        "score": {"percentile": int(s["percentile"]), "band": BAND_LABELS[s["band"]],
                  "band_key": s["band"].split()[0], "display_text": s["display_text"],
                  "caveat": s["caveat"], "auc": f"{s['validation_roc_auc']:.3f}",
                  "trained_on": int(s["trained_on_videos"]), "trained_through": nice_date(s["trained_through"])},
        "content": [{"label": label, "value": labels[fields[f]["value"]], "help": help_}
                    for f, label, labels, help_ in CONTENT_CHIPS],
        "comparables": [{"rank": int(c["rank"]), "caption_snippet": c["caption_snippet"],
                         "category": category_label(c["category"]), "same_category": bool(c["same_category"]),
                         "duration_s": int(c["duration_s"]), "posted": nice_date(c["posted_date"]),
                         "similarity": f"{c['similarity']:.2f}", "similarity_pct": round(100 * c["similarity"]),
                         "made_sale": bool(c["made_sale"]), "orders": orders_label(int(c["orders"]))}
                        for c in p["comparables"]["items"]],
        "n_eligible": int(p["comparables"]["n_eligible"]),
    }


def create_app(demo_dir: Path = DEMO_DIR, video_dir: Path = VIDEO_DIR) -> Flask:
    app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
    app.jinja_env.filters["ordinal_suffix"] = ordinal_suffix
    index, cases = load_payloads(demo_dir)
    # case id -> private local MP4 (server side only)
    videos = {cid: video_dir / f"{p['internal']['video_id']}.mp4" for cid, p in cases.items()}

    @app.before_request
    def localhost_only():
        if request.remote_addr not in LOCAL_ADDRS:
            abort(403)

    def get_case(case_id: str) -> dict:
        if not CASE_ID.match(case_id) or case_id not in cases:
            abort(404)
        return cases[case_id]

    @app.get("/")
    def picker():
        return render_template("demo/picker.html", cases=picker_view(index))

    @app.get("/case/<case_id>")
    def case_page(case_id):
        view = case_view(get_case(case_id))
        nav = [c["demo_case_id"] for c in index]
        return render_template("demo/case.html", c=view, nav=nav, has_video=videos[case_id].exists())

    @app.get("/case/<case_id>/video")
    def case_video(case_id):
        get_case(case_id)
        path = videos[case_id]
        if not path.exists():
            abort(404)
        resp = send_file(path, mimetype="video/mp4", conditional=True)   # conditional=True -> range requests
        resp.headers.pop("Content-Disposition", None)    # Flask puts the private file name (video id) here
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.post("/case/<case_id>/outcome")
    def case_outcome(case_id):
        r = get_case(case_id)["reveal"]
        resp = jsonify({"made_sale": bool(r["made_sale"]), "orders": int(r["orders"])})
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.after_request
    def no_referrer(resp):
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5001, debug=False)
