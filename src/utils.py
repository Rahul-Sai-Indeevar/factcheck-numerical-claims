"""Shared data loaders and label normalization for the fact-checking project.

Every script uses these loaders, so the JSON files are parsed the same way
everywhere. The ``norm()`` function reproduces exactly the normalization
used by the official scorer ``evaluate_t3.py`` so that local scores match the
grader's scores.
"""

from __future__ import annotations

import json
import os
from typing import Any

# ---------------------------------------------------------------------------
# Paths (relative to the repository root)
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Data folder: English/ in the repo root, or set FACTCHECK_DATA to another path.
DATA_DIR = os.environ.get("FACTCHECK_DATA", os.path.join(ROOT, "English"))

TRAIN_CLAIMS = os.path.join(DATA_DIR, "train_claims_quantemp.json")
VAL_CLAIMS = os.path.join(DATA_DIR, "val_claims_quantemp.json")
TEST_CLAIMS = os.path.join(DATA_DIR, "test_set_english_claim.json")
TEST_GOLD = os.path.join(DATA_DIR, "english_test_gold_labels.json")

# Pre-retrieved evidence mappings
TRAIN_BM25_MAP = os.path.join(
    DATA_DIR, "claim_to_bm25_evidence_mapping", "train_claimonly_evidence_question_mapping.json"
)
VAL_BM25_MAP = os.path.join(
    DATA_DIR, "claim_to_bm25_evidence_mapping", "val_claimonly_evidence_question_mapping.json"
)
TEST_DECOMP_MAP = os.path.join(
    DATA_DIR,
    "decomposed_questions_with_mapped_bm25_evidence",
    "test_english_final_claim_question_mapping.json",
)
TRAIN_DECOMP_MAP = os.path.join(
    DATA_DIR,
    "decomposed_questions_with_mapped_bm25_evidence",
    "train_claimdecomp_evidence_question_mapping.json",
)
VAL_DECOMP_MAP = os.path.join(
    DATA_DIR,
    "decomposed_questions_with_mapped_bm25_evidence",
    "val_claimdecomp_evidence_question_mapping.json",
)

# Top-100 BM25 evidence for dev (useful as an upper bound / fallback)
VAL_TOP100_EVIDENCE = os.path.join(DATA_DIR, "bm25_evidence", "val_claim_only_evidence_final.json")

# Full evidence corpus (~420,000 snippets): dict doc_id -> text
EVIDENCE_CORPUS = os.path.join(DATA_DIR, "Evidence corpus", "final_english_corpus.json")


# ---------------------------------------------------------------------------
# Label normalization (must match evaluate_t3.py exactly)
# ---------------------------------------------------------------------------
LABELS = ["True", "False", "Conflicting"]


def norm(x: Any) -> str:
    """Normalize a raw prediction/label to one of True / False / Conflicting.

    Reproduces the scorer's ``norm()``:
      - strip whitespace
      - "conflicting" or "half true/false" (any case) -> "Conflicting"
      - otherwise .capitalize() -> "True" / "False"
    """
    x = str(x).strip()
    if x.lower() in {"conflicting", "half true/false"}:
        return "Conflicting"
    return x.capitalize()


# ---------------------------------------------------------------------------
# Generic JSON loaders
# ---------------------------------------------------------------------------
def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_claims(path: str) -> list[dict]:
    """Load a claims file (train / val / test / gold). Returns a list of dicts."""
    return load_json(path)


def load_evidence_corpus(path: str | None = None) -> dict[str, str]:
    """Load the full evidence corpus as {doc_id: snippet_text}."""
    path = path or EVIDENCE_CORPUS
    return load_json(path)


# ---------------------------------------------------------------------------
# Convenience: extract claim text / label / index
# ---------------------------------------------------------------------------
def get_claim_text(item: dict) -> str:
    return item.get("claim", "")


def get_claim_label(item: dict) -> str | None:
    """Return the normalized label, or None if the file has no label (e.g. test)."""
    if "label" in item and item["label"] is not None:
        return norm(item["label"])
    return None


def build_index_claim_pairs(claims: list[dict]) -> list[tuple[int, str]]:
    """Return [(index, claim_text), ...] in file order."""
    return [(i, get_claim_text(c)) for i, c in enumerate(claims)]
