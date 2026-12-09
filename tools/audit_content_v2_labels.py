"""Consistency audit of the HUMAN v2 content labels against the frozen v2 rules (no extractor, no outcomes).

Reads ONLY:
- one sheet of data/processed/content_eval_v2_labels.xlsx (the human labels and notes);
- docs/content_feature_schema_v2.json (frozen; fingerprint-checked) for the allowed values;
- the recorded labeler decisions for that sheet (only with --apply-corrections):
  data/processed/content_eval_v2_{calibration,fresh}_corrections.csv.

It never reads extractor caches, transcripts, frames, captions, sales, orders, views, engagement, predictions or
holdout data, and it never writes to the workbook. Labels are not corrected: every finding is a review suggestion.

What it can check: completeness, allowed values, contradictions between fields, and conflicts between a label and the
labeler's own note (keyword rules mirroring the frozen rules and the calibration clarifications). It cannot see the
video, so a row with no note can only be checked for internal consistency.

Usage (project root):
    .venv\\Scripts\\python.exe tools\\audit_content_v2_labels.py --self-test
    .venv\\Scripts\\python.exe tools\\audit_content_v2_labels.py --sheet calibration            # original labels
    .venv\\Scripts\\python.exe tools\\audit_content_v2_labels.py --sheet calibration --apply-corrections
    .venv\\Scripts\\python.exe tools\\audit_content_v2_labels.py --sheet fresh --out data/processed/content_eval_v2_fresh_label_audit.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "docs/content_feature_schema_v2.json"
SCHEMA_V2_FINGERPRINT = "a64078bbe963cd73220a59191c6b288e23bc5c424f3d36ad28ca3b0798b658f7"
LABELS_XLSX = ROOT / "data/processed/content_eval_v2_labels.xlsx"
CORRECTIONS_CSV = {"calibration": ROOT / "data/processed/content_eval_v2_calibration_corrections.csv",
                   "fresh": ROOT / "data/processed/content_eval_v2_fresh_corrections.csv"}


def apply_decisions(df: pd.DataFrame, sheet: str) -> tuple:
    """Apply the labeler's recorded decisions IN MEMORY (the workbook is never written).

    kind=correction changes the label (the original must match the sheet); kind=clarification keeps the label and
    appends the recorded reason to the note. Returns (df, {(id, field): reason} of decided cells, counts)."""
    cor = pd.read_csv(CORRECTIONS_CSV[sheet], dtype=str)
    if "kind" not in cor.columns:                       # the calibration file predates the kind column
        cor["kind"] = "correction"
    assert set(cor["kind"]) <= {"correction", "clarification"}, cor["kind"].unique()
    df = df.copy()
    decided = {}
    for _, c in cor.iterrows():
        m = df["id"] == c["id"]
        assert m.sum() == 1 and df.loc[m, "label_row"].item() == c["label_row"], c.to_dict()
        assert df.loc[m, c["field"]].item() == c["original"], c.to_dict()
        if c["kind"] == "correction":
            df.loc[m, c["field"]] = c["corrected"]
        else:
            assert c["original"] == c["corrected"], "a clarification must not change the label"
            df.loc[m, "notes"] = (df.loc[m, "notes"].item() + f" [clarification {c['field']}: {c['reason']}]").strip()
        decided[(c["id"], c["field"])] = f"{c['kind']} ({c['decided_on']}): {c['reason']}"
    return df, decided, cor["kind"].value_counts().to_dict()
FIELDS = ["hook_message", "hook_text_overlay", "face_in_first_3s", "purchase_cta", "price_or_deal", "result_claim"]
LABEL_COLS = FIELDS + ["speech_yes_no"]
EXPECTED_ROWS = {"calibration": 20, "fresh": 50}

# Keyword vocabularies taken from the frozen rules and the calibration clarifications.
BUY_VERB = r"\b(buy|order|grab|get yours|shop|tap|click)\b"
TARGET = r"\b(link|cart|orange cart|basket|below|here)\b"
TARGET_ONLY = r"\b(link (is )?(right )?(down )?below|link'?s (right )?(down )?below|link in (my )?bio|linked|link below|check (it|them) out)\b"
VERB_NO_TARGET = r"\bget (it|yours|one|them) (now|today)\b|\bget yours\b(?!.*\b(link|cart|basket|below|here)\b)"
GESTURE = r"\b(point(s|ed|ing)?|gesture|finger|hand)\b|👇|👉|☝|👈"
ARROW = r"\barrow"
DEAL = (r"\$\s?\d|\b\d+\s?%|\b\d+\s?percent\b|\b(on )?sale\b|\bdeal\b|\bcoupon\b|\bfree shipping\b|\bdiscount|\b\d+\s?off\b|"
        r"\bblack friday\b|\bprime day\b|\bflash sale\b|\blimited[- ]time\b|\brestock sale\b")
VAGUE_VALUE = r"\b(affordable|cheap|worth it|worth every|good price|budget)\b"
ON_PACKAGING = r"\b(on (the )?(packag|box|tag|label|bottle)|price tag|printed)\w*"
OUTCOME = (r"\bbefore\s*(/|and|&|vs\.?|-)\s*after\b|\bwent from\b|\b(lost|dropped|gained)\s+\d|"
           r"\b\d+(\.\d+)?\s?(lbs?|pounds?|kg|inches|in\.|cm|sizes?|hours?|hrs?)\b")
ROUTINE = r"\b(reps?|sets?|sprays?|scoops?|capsules?|gummies|every other day|a day|per day|times a)\b|\bfor \d+ (days|weeks)\b|\d+[- ]in[- ]1"
NO_NUMBER_CHANGE = r"\b(now (my|it|its|it's)|thicker|longer|better|stronger|clearer)\b"
INTRO_NUDGE = (r"\byour sign\b|\bsign to\b|\bgift\b|\bget her\b|\bget him\b|\bgf\b|\bbf\b|\bsale\b|\bdeal\b|\bchallenge\b|"
               r"\bday \d+\b|\bpart \d+\b|\bseries\b|\bepisode\b")
SUPERLATIVE = r"\b(best|favorite|favourite|obsessed|amazing|top tier|must[- ]have|game ?changer|lasts?|works?)\b"
PROBLEM_WORDS = r"\b(problem|pain|tired of|struggl\w*|hurts?|stop (doing|wrecking|using)|mistake|frustrat\w*|musty|broke)\b"
SCAM = r"\bscam\b"
BORROWED = r"\b(lyric\w*|song|sing\w*|trend\w*|sound|audio clip|meme|movie|motivational|borrowed|soundtrack|music)\b"
SUBTITLE = r"\b(subtitles?|auto[- ]?captions?|closed captions?|transcri\w*|word[- ]for[- ]word)\b"
FEW_WORDS = r"\b(one|two|1|2)[- ]words?\b|\bonly (an )?emoji|\bjust (an )?emoji"
OVERLAY_TEXT = r"\b(headline|title|pov|text overlay|on[- ]screen text|text on screen|caption says|text says)\b"
FACE_BLOCKED = (r"\bphone (covers|covering|hides|hiding|blocks|over)\b|\bside profile\b|\bback of (the|my) head\b|"
                r"\bhands only\b|\bonly hands\b|\bno face\b|\bface (not|isn't|is not) (shown|visible)\b|\bcropped\b")
FACE_SHOWN = r"\b(talking to (the )?camera|face (is )?visible|on camera|looks at (the )?camera|selfie)\b"
SPEECH_SAID = r"\b(says|said|saying|voice ?over|narrat\w*|talks|talking|speaks|speaking)\b"
LYRICS = r"\b(lyric\w*|singing|sings|song only|only (a )?song|only music|music only)\b"
ABSENCE = r"\b(no text|no speech|nothing|not shown|none|no cta|no price|no face)\b"


def has(pattern: str, text: str) -> bool:
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


TEXT_SAYS = r"\b(caption|text|overlay|sticker|title|headline|sign)\s+(that\s+)?(says|said|reads|read)\b"
LATER = r"\b(at the end|end of|near the end|later|after 3|toward the end|towards the end|outro)\b"


def first3_part(note: str) -> str:
    """Note clauses that may describe the first 3 s: drop clauses that explicitly refer to later in the video."""
    clauses = re.split(r"[.;\n]|,\s*(?:and|but|then)\b", note)
    return " ".join(c for c in clauses if not has(LATER, c))


def spoken_part(note: str) -> str:
    """The note without on-screen-text phrases ('caption says ...', 'text says ...'). In these notes 'caption' means
    creator-added on-screen text, not the TikTok post caption."""
    return re.sub(TEXT_SAYS, " ", note, flags=re.IGNORECASE)


def audit_row(r: dict) -> list:
    """Return [(field, conflicting_rule, suggested_action, confidence)] for one labeled row."""
    note = (r.get("notes") or "").strip()
    n = note.lower()
    n3 = first3_part(n)                 # used by the first-3-seconds fields
    nsp = spoken_part(n)                # used by the speech checks
    out = []

    def flag(field, rule, action, conf):
        out.append((field, rule, action, conf))

    hm, ov, face = r["hook_message"], r["hook_text_overlay"], r["face_in_first_3s"]
    cta, price, res, sp = r["purchase_cta"], r["price_or_deal"], r["result_claim"], r["speech_yes_no"]

    # ---- hook_message (ordering, product_intro vs other, verdict = claim, deal != claim, borrowed audio)
    if hm == "none" and ov == "yes":
        flag("hook_message", "none requires no opening line AND no on-screen text at 0-3 s; hook_text_overlay is yes",
             "Re-check 0-3 s: with qualifying text present, hook_message cannot be none", "high")
    if hm == "none" and sp == "yes":
        flag("hook_message", "none requires no creator speech starting before 3.0 s",
             "Confirm the creator's speech starts after 3.0 s (or is borrowed audio)", "low")
    if hm == "product_intro" and has(INTRO_NUDGE, n3):
        flag("hook_message", "product_intro only when the opening's primary purpose is presenting the product; a product "
             "inside a buying nudge, gift suggestion, deal announcement or challenge/series title falls through (usually other)",
             "Re-check whether the opening is a nudge/gift/deal/challenge framing rather than a presentation", "medium")
    if hm == "claim" and has(DEAL, n3) and not has(SUPERLATIVE, n3):
        flag("hook_message", "a price, discount or sale announcement by itself is not a claim",
             "Re-check whether the opening states a product benefit/value, or only a deal", "medium")
    if hm == "problem" and has(SCAM, n3):
        flag("hook_message", "a verdict about the product itself (even negative/ironic, e.g. 'X is a scam') is claim, not problem",
             "Re-check whether the opening is a verdict on the product (claim) or a viewer/creator pain (problem)", "medium")
    if hm in {"curiosity", "product_intro", "other"} and has(PROBLEM_WORDS, n3):
        flag("hook_message", "order: problem is checked before curiosity/product_intro/other",
             "If the note describes the 0-3 s opening, re-check whether it names a pain or problem", "low")
    if hm not in {"none", "unclear"} and has(BORROWED, n3):
        flag("hook_message", "borrowed audio (lyrics, trending clips, movie/meme quotes, motivational clips) is never the "
             "opening line; only creator speech or a voiceover made for the video counts",
             "Confirm the label rests on creator speech or on-screen text, not on borrowed audio", "low")

    # ---- hook_text_overlay (3 words excluding emoji; subtitles alone do not count)
    if ov == "yes" and has(FEW_WORDS, n3):
        flag("hook_text_overlay", "yes needs 3+ words of creator text; emoji do not count toward the minimum",
             "Count the words at 0-3 s excluding emoji", "high")
    if ov == "yes" and has(SUBTITLE, n3) and not has(r"\b(headline|title|pov|plus|separate)\b", n3):
        flag("hook_text_overlay", "word-for-word subtitles alone do not count (subtitles plus a separate headline: yes)",
             "Check whether any text at 0-3 s goes beyond transcribing the speech", "medium")
    if ov == "no" and has(OVERLAY_TEXT, n3):
        flag("hook_text_overlay", "creator-added headline/POV/title text of 3+ words at 0-3 s is yes",
             "Check whether the text the note mentions appears at 0-3 s and has 3+ words", "medium")
    if hm == "none" and ov == "unclear":
        flag("hook_text_overlay", "hook_message none asserts there is no on-screen text, but the overlay is unclear",
             "Make the two first-3-seconds labels consistent", "medium")

    # ---- face_in_first_3s (both eyes and mouth visible at 0-3 s)
    if face == "yes" and has(FACE_BLOCKED, n3):
        flag("face_in_first_3s", "yes needs both eyes AND mouth visible in some frame at 0-3 s (phone-covered mirror selfie, "
             "side profile, hands or back of head: no)", "Re-check 0-3 s for a frame with eyes and mouth visible", "medium")
    if face == "no" and has(FACE_SHOWN, n3):
        flag("face_in_first_3s", "a face with eyes and mouth visible at 0-3 s (incl. mirror/screen) is yes",
             "Check whether the visible face appears before 3.0 s", "low")

    # ---- purchase_cta (strict: buying verb + target, or an arrow GRAPHIC; gesture/emoji never)
    if cta == "yes":
        if has(GESTURE, n) and not has(ARROW, n):
            flag("purchase_cta", "a pointing gesture or pointing-hand emoji is not an arrow graphic",
                 "Keep yes only if speech/text has a buying verb + target, or a drawn arrow graphic", "high")
        elif has(ARROW, n) and has(r"emoji|👇|👉", n):
            flag("purchase_cta", "only an arrow graphic counts; an emoji (e.g. 👇) does not",
                 "Check whether the 'arrow' is a drawn arrow graphic or an emoji", "high")
        if has(VERB_NO_TARGET, n) and not has(TARGET, n):
            flag("purchase_cta", "a buying verb without a target ('get yours today', 'get it now') is no",
                 "Look for a target (link/cart/basket/below/here) in the same sentence or text block", "high")
        if has(TARGET_ONLY, n) and not has(BUY_VERB, n) and not has(ARROW, n):
            flag("purchase_cta", "a target without a buying verb ('link down below', 'check it out') is no",
                 "Look for a listed buying verb (buy/order/grab/get yours/shop/tap/click) with the target", "high")
        if not note:
            flag("purchase_cta", "strict verb + target rule (or arrow graphic)",
                 "No note: write the exact CTA words (or 'arrow graphic') so the label can be checked", "low")
    if cta == "no":
        if has(BUY_VERB, n) and has(TARGET, n) and not has(GESTURE, n):
            flag("purchase_cta", "a buying verb together with a target is yes",
                 "Check whether the verb and target the note mentions occur in the same sentence or text block", "medium")
        if has(ARROW, n) and not has(r"emoji|👇|👉", n):
            flag("purchase_cta", "an arrow graphic pointing to the product link is yes",
                 "Check whether the arrow the note mentions is a graphic pointing to the product link", "medium")
    if cta == "unclear" and has(GESTURE, n):
        flag("purchase_cta", "a gesture by itself is no, not unclear (unclear = CTA words present but unreadable)",
             "Use no unless qualifying CTA words or an arrow graphic are present", "high")

    # ---- price_or_deal
    if price == "no" and has(DEAL, n) and not has(ON_PACKAGING, n):
        flag("price_or_deal", "a price amount, %/discount, sale/deal/coupon/free shipping, shopping event or time-limited "
             "offer in speech or added text is yes", "Check whether the deal/price the note mentions is spoken or added text",
             "medium")
    if price == "yes" and has(ON_PACKAGING, n) and not has(r"\b(points?|says|text|caption)\b", n):
        flag("price_or_deal", "a price merely visible on the product/packaging does not count unless the creator points to "
             "it or adds it as text", "Check whether the price is spoken, added as text, or pointed to", "medium")
    if price == "yes" and has(VAGUE_VALUE, n) and not has(DEAL, n):
        flag("price_or_deal", "vague value words ('affordable', 'cheap', 'worth it') do not count",
             "Look for an actual price, discount or deal word", "medium")

    # ---- result_claim (concrete outcome or explicit before/after)
    if res == "yes" and not has(OUTCOME, n):
        conf = "medium" if (has(ROUTINE, n) or has(NO_NUMBER_CHANGE, n)) else "low"
        flag("result_claim", "yes needs a concrete outcome (number with a unit/time describing the result) or an explicit "
             "before/after; doses, routines, specs and 'now it's better' do not count",
             "Write the exact outcome statement in notes and confirm it is a result, not a routine/spec", conf)
    if res == "no" and has(OUTCOME, n) and not has(r"\b(no|not|without)\b.{0,25}\b(number|before|after)\b", n):
        flag("result_claim", "a number with a unit/time describing the outcome, or an explicit before/after, is yes",
             "Check whether the note's number/comparison describes an outcome the product produced", "medium")

    # ---- speech_yes_no (labeling-only column)
    if sp == "yes" and has(LYRICS, n) and not has(SPEECH_SAID, nsp):
        flag("speech_yes_no", "singing/lyrics alone is no", "Confirm someone is heard talking (not singing)", "medium")
    if sp == "no" and has(r"\b(says|said|voice ?over|narrat\w*|talks|speaks)\b", nsp):
        flag("speech_yes_no", "talking to camera, narration or voiceover (any length) is yes",
             "The note describes something being said: confirm whether it is spoken (yes) or only text/lyrics", "medium")

    # ---- unclear used for absence
    for f in FIELDS:
        if r[f] == "unclear" and has(ABSENCE, n):
            flag(f, "unclear is only for present-but-unreadable/inaudible evidence; absence is no (none for hook_message)",
                 "Use no/none if the thing is simply absent", "low")
    return out


# ---------------------------------------------------------------- I/O
def load_schema() -> dict:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest() == SCHEMA_V2_FINGERPRINT, "schema changed"
    return schema


def read_sheet(sheet: str) -> pd.DataFrame:
    """Read ONE sheet of the label workbook (read-only)."""
    import openpyxl
    wb = openpyxl.load_workbook(LABELS_XLSX, read_only=True, data_only=True)
    assert sheet in wb.sheetnames
    rows = [r for r in wb[sheet].iter_rows(values_only=True)]
    wb.close()
    hdr = list(rows[0])
    assert hdr[:3] == ["label_row", "id", "video_file"] and all(c in hdr for c in LABEL_COLS + ["notes"]), hdr
    data = [dict(zip(hdr, r)) for r in rows[1:] if len(r) > 1 and r[0]]
    df = pd.DataFrame(data)[["label_row", "id"] + LABEL_COLS + ["notes"]]
    df["id"] = df["id"].astype(str)
    for c in LABEL_COLS + ["notes"]:
        df[c] = df[c].map(lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip())
    return df


def audit(df: pd.DataFrame, schema: dict, expected_rows: int | None) -> pd.DataFrame:
    allowed = {f: schema["fields"][f]["allowed"] for f in FIELDS}
    allowed["speech_yes_no"] = schema["labeling_only_columns"]["speech_yes_no"]["allowed"]
    findings = []
    if expected_rows is not None and len(df) != expected_rows:
        findings.append({"label_row": "(sheet)", "id": "", "field": "", "human_label": "", "note": "",
                         "rule": f"expected {expected_rows} rows", "action": f"found {len(df)}", "confidence": "high"})
    for _, r in df.iterrows():
        bad = [c for c in LABEL_COLS if r[c] not in allowed[c]]
        for c in bad:
            findings.append({"label_row": r["label_row"], "id": r["id"], "field": c, "human_label": r[c] or "(blank)",
                             "note": r["notes"], "rule": f"allowed: {', '.join(allowed[c])}",
                             "action": "Fill in / fix the value", "confidence": "high"})
        if bad:
            continue                                     # rule checks need a complete, valid row
        for field, rule, action, conf in audit_row(r.to_dict()):
            findings.append({"label_row": r["label_row"], "id": r["id"], "field": field, "human_label": r[field],
                             "note": r["notes"], "rule": rule, "action": action, "confidence": conf})
    out = pd.DataFrame(findings, columns=["label_row", "id", "field", "human_label", "note", "rule", "action", "confidence"])
    order = {"high": 0, "medium": 1, "low": 2}
    return out.sort_values(["confidence", "label_row", "field"], key=lambda s: s.map(order) if s.name == "confidence" else s)


def self_test() -> None:
    base = {"hook_message": "claim", "hook_text_overlay": "yes", "face_in_first_3s": "yes", "purchase_cta": "no",
            "price_or_deal": "no", "result_claim": "no", "speech_yes_no": "yes", "notes": ""}
    def fields(**kw):
        return {f for f, *_ in audit_row({**base, **kw})}
    assert fields() == set()
    assert "purchase_cta" in fields(purchase_cta="yes", notes='says "get yours today" at the end')
    assert "purchase_cta" in fields(purchase_cta="yes", notes='says "I\'ve got a link right down below, check it out"')
    assert "purchase_cta" in fields(purchase_cta="yes", notes="points down at the product link at the end")
    assert "purchase_cta" in fields(purchase_cta="yes", notes='text "link below" with 👇 emoji')
    assert "purchase_cta" in fields(purchase_cta="unclear", notes="points downward at the end")
    assert "purchase_cta" not in fields(purchase_cta="yes", notes='says "grab it from my link"')
    assert "purchase_cta" not in fields(purchase_cta="yes", notes='text "link below" with arrow pointing to product link')
    assert "purchase_cta" in fields(purchase_cta="no", notes='says "tap the orange cart"')
    assert "hook_message" in fields(hook_message="none", hook_text_overlay="yes")
    assert "hook_message" in fields(hook_message="product_intro", notes="Day 10 of the challenge title")
    assert "hook_message" in fields(hook_message="claim", notes="opening text announces a limited sale")
    assert "hook_message" in fields(hook_message="problem", notes='text says "X is a scam"')
    assert "hook_text_overlay" in fields(notes="only two words plus emoji at 0-3 s")
    assert "hook_text_overlay" in fields(notes="text is just subtitles of what he says")
    assert "face_in_first_3s" in fields(notes="mirror selfie, phone covers face")
    assert "price_or_deal" in fields(notes='text says "on restock sale now" at the end')
    assert "price_or_deal" not in fields(notes="price visible on the packaging")
    assert "result_claim" in fields(result_claim="yes", notes="now my hair is thicker")
    assert "result_claim" in fields(notes="before and after shown side by side")
    assert "result_claim" not in fields(notes="Claims thicker hair but no number/time and no explicit before/after")
    assert "speech_yes_no" in fields(speech_yes_no="no", notes='says "check it out" at the end')
    assert "speech_yes_no" not in fields(speech_yes_no="no", notes='caption says "link below" at the end')
    assert "hook_message" not in fields(hook_message="claim", notes='a caption says "on restock sale now" at the end')
    assert "hook_text_overlay" not in fields(hook_text_overlay="no", notes='text says "link below" at the end')
    assert "purchase_cta" not in fields(purchase_cta="no", notes="points at the link at the end, intended for viewers to buy")
    print("self-test OK")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", choices=["calibration", "fresh"])
    ap.add_argument("--apply-corrections", action="store_true", help="apply the recorded labeler decisions (corrections and clarifications) in memory first")
    ap.add_argument("--out", type=Path, help="optional CSV for the findings (keep it under data/processed/, which is private)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    self_test()
    if args.self_test or not args.sheet:
        return
    schema = load_schema()
    df = read_sheet(args.sheet)
    decided = {}
    if args.apply_corrections:
        df, decided, counts = apply_decisions(df, args.sheet)
        print(f"applied recorded {args.sheet} decisions {counts} (in memory only; workbook unchanged)")
    res = audit(df, schema, EXPECTED_ROWS[args.sheet])
    is_decided = [(i, f) in decided for i, f in zip(res["id"], res["field"])]
    resolved, res = res[is_decided], res[[not d for d in is_decided]]
    for _, f in resolved.iterrows():
        print(f"\n[RESOLVED BY LABELER DECISION] {f['label_row']} {f['field']} = {f['human_label']}"
              f"\n  rule:     {f['rule']}\n  decision: {decided[(f['id'], f['field'])]}")
    complete = len(df) == EXPECTED_ROWS[args.sheet] and not (res["action"] == "Fill in / fix the value").any()
    print(f"sheet '{args.sheet}': {len(df)} rows | complete and valid: {complete} | findings: {len(res)} "
          f"{res['confidence'].value_counts().reindex(['high', 'medium', 'low'], fill_value=0).to_dict()} "
          f"in {res['label_row'].nunique()} rows")
    for _, f in res.iterrows():
        print(f"\n[{f['confidence'].upper()}] {f['label_row']} ({f['id']}) {f['field']} = {f['human_label']}"
              f"\n  note:   {f['note'] or '(none)'}\n  rule:   {f['rule']}\n  action: {f['action']}")
    if args.out:
        res.to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")
    print("\nNo labels were changed. Review the flags and edit the workbook yourself if needed.")


if __name__ == "__main__":
    main()
