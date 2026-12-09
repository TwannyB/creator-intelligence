"""Stable import location for the notebook function the pickled Stage 1 pipeline references.

The Stage 1 text block is Pipeline([FunctionTransformer(fill_caption), TfidfVectorizer(...)]). fill_caption is
defined in the notebook; a function created by exec'ing notebook code cannot be pickled. This module executes the
notebook's own `def fill_caption` (found by AST, exactly once) in this module's namespace, so the production artifact
can reference `stage1_recipe.fill_caption` and be loaded later. No copy of the code is kept here, and
FILL_CAPTION_SOURCE_SHA256 lets the loader check that the notebook definition has not changed.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "creator_intelligence_data_prep.ipynb"


def _load() -> str:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    hits = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        hits += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fill_caption"]
    assert len(hits) == 1, f"expected one fill_caption in the notebook, found {len(hits)}"
    exec(compile(ast.Module(hits, []), "<notebook:fill_caption>", "exec"), globals())
    return ast.unparse(hits[0])


FILL_CAPTION_SOURCE = _load()
FILL_CAPTION_SOURCE_SHA256 = hashlib.sha256(FILL_CAPTION_SOURCE.encode("utf-8")).hexdigest()
