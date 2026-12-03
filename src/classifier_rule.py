"""Rule-based verdict classifier (Phase 1 baseline, kept as fallback).

Heuristic:
  - No evidence retrieved       -> "Conflicting"  (required fallback)
  - Claim numbers found in evidence -> "True"
  - Evidence has numbers but none match the claim -> "False"
  - Otherwise                   -> "Conflicting"
"""

from __future__ import annotations

import re

from src.features import extract_numbers

_NUMBER_RE = re.compile(r"\d[\d,\.]*")


def extract_numbers_rule(text):
    """Return the set of numeric tokens found in text (normalized, no commas)."""
    nums = set()
    for m in _NUMBER_RE.findall(str(text)):
        norm = m.replace(",", "").replace(".", "")
        if norm.isdigit() and len(norm) >= 2:
            nums.add(norm)
    return nums


def predict_verdict(claim, evidences):
    """Predict one verdict: True / False / Conflicting."""
    # Required fallback: no evidence -> Conflicting
    if not evidences:
        return "Conflicting"

    evidence_text = " ".join(e.get("text", "") for e in evidences)

    claim_nums = set(extract_numbers(claim))
    ev_nums = set(extract_numbers(evidence_text))

    if claim_nums and ev_nums:
        if claim_nums & ev_nums:
            return "True"
        return "False"

    # No usable numbers on either side -> cannot confirm or refute
    return "Conflicting"


def predict_for_claims(claims_with_evidence):
    """Add a "verdict" key to each {index, claim, evidences} dict."""
    for item in claims_with_evidence:
        item["verdict"] = predict_verdict(item.get("claim", ""), item.get("evidences", []))
    return claims_with_evidence
