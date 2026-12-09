"""Build the private demo_v1 payloads: development videos replayed as if scored before they were posted.

What it does (no API calls, no new experiments, no tuning):
1. Reproduces the frozen Stage 1 reference exactly, by executing the same notebook cells as the similarity harness:
   path constants (171), data split (194), fold definitions only (196), feature blocks (198), INPUT_COLUMNS (205),
   Stage 1 helpers and reference (218, 219). The one-time holdout cells are never executed. It asserts the pooled
   ROC-AUC is still 0.627.
2. Score = the case's OUT-OF-FOLD reference score. This comes from the fold model trained only on videos before that
   validation block, so it is never an in-sample score.
   Percentile = the share of the other 284 pooled out-of-fold validation scores strictly below it. Bands are thirds.
   The raw probability is kept only for debugging and is not a calibrated chance of sale.
3. Comparables = R1, K=5 from tools/similarity_engine.py. Only development videos are eligible, and only those
   posted at least 30 days before the case (the frozen rule). The holdout is never in the index.
4. Content analysis = cached content_v2_p2 replicate-1 outputs (hook_message merged with the frozen merge map,
   face_in_first_3s, price_or_deal). These are descriptive and are not score inputs.
5. Outcomes:
   - a comparable's actual sale and orders are attached after retrieval;
   - the case's own outcome goes only in the "reveal" block, which the UI keeps hidden in the main analysis view;
   - so does the category's source, because "order-backed" exists only for videos that sold.

Case selection (fixed rule, applied once to the 285 validation videos; curated, not representative):
  case_01 upper band, sold          (the score pointing the right way on a seller)
  case_02 lower band, no sale       (the score pointing the right way on a non-seller)
  case_03 upper band, no sale       (an honest miss: a high score does not mean a sale)
  case_04 middle band, a category not used by cases 01-03 (another product area; shows the format gap)
Within each group, the most recently posted eligible video is chosen.

Captions are shown with other people's @handles masked (see mask_handles); brand mentions are kept.

Output: data/processed/demo/case_XX.json and index.json. They are private and gitignored by data/processed/*.
They contain captions, outcomes and links.
Usage: .venv\\Scripts\\python.exe tools\\build_demo_payload.py
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "tools"))
import similarity_engine as sim  # noqa: E402

OUT_DIR = Path("data/processed/demo")
CACHE_V2 = Path("data/processed/content_extractions_content_v2_p2.jsonl")
MERGE_MAP = Path("data/processed/content_eval_v2_hook_merge_map.json")
PROMPT_FP = "64c180d51a80efcb1720c2efb63a416ce062571a170dddfb6bc3f5c257c791d5"
K = 5
SNIPPET_CHARS = 120
CONTENT_FIELDS = ["hook_message", "face_in_first_3s", "price_or_deal"]
DISPLAY = {
    "hook_message": {"problem": "Opening states a problem", "claim": "Opening makes a claim",
                     "curiosity": "Opening creates curiosity", "other": "Other kind of opening",
                     "unclear": "Opening: unclear"},
    "face_in_first_3s": {"yes": "Face visible in first 3 s", "no": "No face in first 3 s",
                         "unclear": "Face in first 3 s: unclear"},
    "price_or_deal": {"yes": "Mentions a price or deal", "no": "No price or deal mentioned",
                      "unclear": "Price or deal: unclear"},
}
DISCLAIMERS = [
    "Only the score is predictive, and its signal is weak (development ROC-AUC 0.63). It is a ranking, not a "
    "probability of sale.",
    "Earlier videos are matched by caption, product category and length, not filming format.",
    "Their sales show what happened then, not what this video will do.",
    "Content analysis is descriptive and is not used by the score.",
]
_CTRL = re.compile("[" + "".join(map(chr, list(range(0, 9)) + [11, 12] + list(range(14, 32)))) + "]")


def clean(text) -> str:
    return "" if text is None or (isinstance(text, float) and text != text) else _CTRL.sub("", str(text)).strip()


_MENTION = re.compile(r"@[^\s#@]+")
_REPLY = re.compile(r"^(\s*)(?i:replying to) @[^\s#@]+((?:\s+[a-z][a-z'’.]*){0,3}(?=[\s#]|$))?")


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def is_brand_mention(mention_and_after: str, brands: set[str]) -> bool:
    """'@Crowned Skin ...' is a brand if the handle (optionally joined with up to 2 following words) starts or
    equals a known product brand (from inf_product_brand), e.g. 'crowned' / 'crownedskin' -> crowned_skin."""
    words = mention_and_after.lstrip("@").split()[:3]
    for n in range(len(words), 0, -1):
        joined = _norm("".join(words[:n]))
        if len(joined) >= 4 and any(joined == b or b.startswith(joined) or joined.startswith(b) for b in brands):
            return True
    return False


def mask_handles(text: str, brands: set[str]) -> str:
    """Hide other people's usernames before anything is shown in a classroom demo.

    - Brand mentions (matching a known product brand) are kept, e.g. '@Haus Apparel'.
    - 'Replying to @name ...' becomes 'Replying to a comment'. Up to 3 following all-lowercase words are dropped
      too, because reply captions can carry multi-word display names. Over-masking is the safe direction.
    - Any other @mention becomes '@user'."""
    t = clean(text)
    m = _REPLY.match(t)
    if m and not is_brand_mention(t[m.start() + len(m.group(1)) + len("Replying to "):], brands):
        t = m.group(1) + "Replying to a comment" + t[m.end():]
    out, pos = [], 0
    for mm in _MENTION.finditer(t):
        out.append(t[pos:mm.start()])
        out.append(mm.group() if is_brand_mention(t[mm.start():], brands) else "@user")
        pos = mm.end()
    return "".join(out) + t[pos:]


def snippet(text: str) -> str:
    t = " ".join(clean(text).split())
    return t if len(t) <= SNIPPET_CHARS else t[: SNIPPET_CHARS - 1].rstrip() + "…"


def reproduce_reference() -> dict:
    """Execute only the notebook cells that define the data split, folds and Stage 1 reference."""
    nb = json.load(open("creator_intelligence_data_prep.ipynb", encoding="utf-8"))
    src = ["".join(c["source"]) for c in nb["cells"]]

    def find(pred):
        hits = [i for i, s in enumerate(src) if pred(s)]
        assert len(hits) == 1, hits
        return hits[0]

    def targets(n):
        return {t.id for t in getattr(n, "targets", []) if isinstance(t, ast.Name)} | (
            {n.name} if isinstance(n, ast.FunctionDef) else set())

    def run(i, keep=None):
        tree = ast.parse(src[i])
        nodes = tree.body if keep is None else [n for n in tree.body if keep(n)]
        exec(compile(ast.Module(nodes, []), f"<cell {i}>", "exec"), ns)

    ns = {"__name__": "__notebook__"}
    exec("import json, warnings\nimport numpy as np\nimport pandas as pd\nfrom pathlib import Path\n"
         "from sklearn.metrics import confusion_matrix", ns)
    run(find(lambda s: "MODELING_EXPORT_PATH = " in s and "MODELING_COLUMNS_PATH = " in s),
        lambda n: bool(targets(n) & {"MODELING_EXPORT_PATH", "MODELING_COLUMNS_PATH"}))
    run(find(lambda s: "dev_df = mature_df[" in s and "holdout_df = mature_df[" in s))
    run(find(lambda s: s.startswith("VALIDATION_BLOCKS = [")),
        lambda n: bool(targets(n) & {"VALIDATION_BLOCKS", "MIN_CLASS_SUPPORT", "make_expanding_folds", "folds",
                                     "pooled_val"}) or (isinstance(n, ast.Assert) and "pooled_val" in ast.unparse(n)))
    run(find(lambda s: s.startswith("def fill_caption(captions):")))
    run(find(lambda s: s.startswith("import warnings\nfrom sklearn.metrics import confusion_matrix")),
        lambda n: "INPUT_COLUMNS" in targets(n))
    run(find(lambda s: s.startswith("from sklearn.base import clone\nfrom sklearn.metrics import roc_auc_score")))
    run(find(lambda s: s.startswith("# ---- Stage 1 on the 3 folds ----")))
    auc = ns["stage1_metrics_df"].loc["model_B_inputs", "roc_auc"]
    assert round(auc, 3) == 0.627, f"reference not reproduced: {auc}"
    return ns


def main() -> None:
    warnings.filterwarnings("ignore")
    import numpy as np
    import pandas as pd

    ns = reproduce_reference()
    dev = ns["dev_df"].copy()
    dev["id"] = dev["id"].astype(str)
    holdout_ids = set(ns["holdout_df"]["id"].astype(str))
    assert len(dev) == 372 and not set(dev["id"]) & holdout_ids
    info = dev.set_index("id")
    outcome = pd.DataFrame({"made_sale": (info["unique_orders"].fillna(0) > 0),
                            "orders": info["unique_orders"].fillna(0).astype(int)})

    # out-of-fold reference scores (one per validation video) and the fold that produced each
    preds = ns["stage1_preds"]
    preds = preds[preds["recipe"] == "model_B_inputs"].assign(id=lambda d: d["id"].astype(str))
    assert len(preds) == 285 and preds["id"].is_unique
    oof = preds.set_index("id")["score"]
    fold_of, train_end, n_train = {}, {}, {}
    for fold_name, tr_idx, va_idx in ns["folds"]:
        for i in dev.loc[va_idx, "id"]:
            fold_of[i] = fold_name
        train_end[fold_name] = dev.loc[tr_idx, "post_datetime"].max()
        n_train[fold_name] = len(tr_idx)

    def percentile(i):
        others = oof.drop(i)
        return float((others < oof[i]).mean() * 100)

    def band(p):
        return "lower third" if p < 100 / 3 else ("middle third" if p < 200 / 3 else "upper third")

    # cached v2 descriptive fields (replicate 1, frozen prompt), hook merged with the frozen map
    recs = [json.loads(l) for l in CACHE_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    first = {r["id"]: r for r in recs if r["replicate"] == 1}
    assert all(first[i]["prompt_fingerprint"] == PROMPT_FP for i in dev["id"])
    merge = json.loads(MERGE_MAP.read_text(encoding="utf-8"))["merge_map"]

    def content(i, display=True):
        o = dict(first[i]["output"])
        o["hook_message"] = merge[o["hook_message"]]
        if not display:
            return {f: o[f] for f in CONTENT_FIELDS}
        return {f: {"value": o[f], "display": DISPLAY[f][o[f]]} for f in CONTENT_FIELDS}

    brands = {_norm(b) for b in dev["inf_product_brand"].dropna().astype(str) if b != "unknown"}

    def display_caption(i):
        return mask_handles(info.loc[i, "video_description"], brands)

    select = dev[sim.SELECTION_COLUMNS].copy()
    sim.check_selection_frame(select)

    # case selection over the 285 validation videos (fixed rule; see module docstring)
    rows = []
    for i in oof.index:
        if not clean(info.loc[i, "video_description"]):
            continue
        p = percentile(i)
        rows.append({"id": i, "posted": info.loc[i, "post_datetime"], "pct": p, "band": band(p),
                     "sold": bool(outcome.loc[i, "made_sale"]), "category": str(info.loc[i, "inf_product_category"])})
    cand = pd.DataFrame(rows).sort_values(["posted", "id"], ascending=False)
    rules = [("case_01", "upper band, sold", lambda d: d[(d.band == "upper third") & d.sold]),
             ("case_02", "lower band, no sale", lambda d: d[(d.band == "lower third") & ~d.sold]),
             ("case_03", "upper band, no sale (model miss)", lambda d: d[(d.band == "upper third") & ~d.sold])]
    chosen = []
    for case_id, why, f in rules:
        pick = f(cand[~cand.id.isin([c[2] for c in chosen])])
        for _, r in pick.iterrows():
            if sim.retrieve(r.id, select, K, "R1")["status"] == "ok":
                chosen.append((case_id, why, r.id))
                break
    used_cats = {str(info.loc[c[2], "inf_product_category"]) for c in chosen}
    pick = cand[(cand.band == "middle third") & ~cand.category.isin(used_cats) & (cand.category != "unknown")]
    for _, r in pick.iterrows():
        if sim.retrieve(r.id, select, K, "R1")["status"] == "ok":
            chosen.append(("case_04", f"middle band, different category ({r.category})", r.id))
            break

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index = []
    for case_id, why, i in chosen:
        r = sim.retrieve(i, select, K, "R1")
        assert r["status"] == "ok" and not set(r["neighbors"]["id"]) & holdout_ids
        posted = info.loc[i, "post_datetime"]
        assert (r["neighbors"]["days_before"] >= sim.KNOWN_OUTCOME_DAYS).all()
        p, fold = percentile(i), fold_of[i]
        items = []
        for _, nb in r["neighbors"].iterrows():                   # outcomes joined only after selection
            n = nb["id"]
            items.append({
                "rank": int(nb["rank"]), "caption_snippet": snippet(display_caption(n)),
                "category": str(info.loc[n, "inf_product_category"]), "same_category": bool(nb["category"]),
                "duration_s": int(round(float(info.loc[n, "duration"]))),
                "posted_date": info.loc[n, "post_datetime"].date().isoformat(),
                "days_before": int(round(nb["days_before"])), "similarity": round(float(nb["similarity"]), 3),
                "similarity_parts": {"text": round(float(nb["text"]), 3), "category": float(nb["category"]),
                                     "duration": round(float(nb["duration"]), 3)},
                "made_sale": bool(outcome.loc[n, "made_sale"]), "orders": int(outcome.loc[n, "orders"]),
                "content_analysis": content(n, display=False),
                "internal": {"video_id": n, "link": clean(info.loc[n, "share_url"])},   # never rendered
            })
        payload = {
            "contract_version": "demo_v1", "generated_at": generated,
            "privacy": "private: local demo only, gitignored, never committed",
            "case": {"demo_case_id": case_id, "selection_rule": why,
                     "mode": "development_replay (scored as of the video's posting time)"},
            "video": {"caption": display_caption(i),
                      "duration_s": int(round(float(info.loc[i, "duration"]))),
                      "posted_date": posted.date().isoformat(),
                      "inferred_product_category": str(info.loc[i, "inf_product_category"])},
            "score": {
                "model": "stage1_reference",
                "model_description": "caption TF-IDF + log1p(duration) + product category, class-weighted "
                                     "logistic regression",
                "score_type": "out-of-fold (fold model trained only on videos before this period)",
                "fold": fold, "trained_on_videos": int(n_train[fold]),
                "trained_through": train_end[fold].date().isoformat(),
                "validation_roc_auc": 0.627, "holdout_used": False,
                "percentile": round(p), "band": band(p),
                "reference_distribution": "the other 284 out-of-fold development validation scores",
                "display_text": f"The model scored this video higher than {round(p)}% of the other validation videos.",
                "caveat": (f"This compares model scores only, not actual sales performance. It does not mean this "
                           f"video will outsell {round(p)}% of your videos, and it is not a probability of sale. "
                           f"Weak signal (validation ROC-AUC 0.627)."),
                "raw_score_debug_only": round(float(oof[i]), 4),
            },
            "content_analysis": {"label": "Content analysis (descriptive; not used in the score)",
                                 "status": "extracted", "extractor": "content_v2_p2 (frozen, cached)",
                                 "fields": content(i)},
            "comparables": {"label": "Earlier videos of yours like this one",
                            "method": "R1 (caption 0.5 / category 0.3 / duration 0.2)", "k": K,
                            "eligibility": "development videos posted at least 30 days before this video",
                            "n_eligible": int(r["n_eligible"]), "status": r["status"], "items": items},
            "reveal": {"ui": "hidden in the main analysis view; shown only on an explicit presenter reveal",
                       "made_sale": bool(outcome.loc[i, "made_sale"]), "orders": int(outcome.loc[i, "orders"]),
                       "category_source": clean(info.loc[i, "inf_product_source"])},
            "internal": {"video_id": i, "link": clean(info.loc[i, "share_url"])},          # never rendered
            "disclaimers": DISCLAIMERS,
        }
        (OUT_DIR / f"{case_id}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        index.append({"demo_case_id": case_id, "caption_preview": snippet(payload["video"]["caption"]),
                      "category": payload["video"]["inferred_product_category"],
                      "duration_s": payload["video"]["duration_s"], "posted_date": payload["video"]["posted_date"]})
    (OUT_DIR / "index.json").write_text(json.dumps({"contract_version": "demo_v1", "cases": index}, indent=2,
                                                   ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(chosen)} cases + index.json to {OUT_DIR} (private, gitignored)")


if __name__ == "__main__":
    main()
