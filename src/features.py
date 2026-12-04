"""Handcrafted features for claim × evidence verification (Phase 3).

Extracts numeric, temporal, lexical and negation features from a claim and its
retrieved evidence passages. Designed for numerical/date claims where small
numeric differences flip a claim from True to False.

All functions are deterministic and require no external model downloads, so
results are fully reproducible.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable

# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------
# Numbers with optional commas/decimals (e.g. 40,000  3.5  35 crore)
_NUMBER_RE = re.compile(r"\d[\d,\.]*(?:\s*(?:crore|lakh|million|billion|thousand))?")

# ISO dates and common date patterns (2019-07-06, Jul 5 2019, 5 July 2019)
_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|" \
          r"jul(?:y)?|aug(?:ust)?|sep(?:t)?(?:ember)?|oct(?:ober)?|" \
          r"nov(?:ember)?|dec(?:ember)?)"

_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"              # 07/06/2019
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|"                        # 2019-07-06
    r"\d{1,2}\s+" + _MONTHS + r"\s*\d{2,4}|"               # 5 July 2019
    r"" + _MONTHS + r"\s*\d{1,2},?\s*\d{2,4}"              # July 5, 2019
    r")\b",
    re.IGNORECASE,
)

# Standalone 4-digit years (19xx, 20xx)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

# Negation cues
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|nobody|none|neither|nor|nothing|nowhere|"
    r"cannot|cant|can't|don't|doesn't|didn't|won't|wouldn't|"
    r"couldn't|shouldn't|isn't|aren't|wasn't|weren't|hasn't|"
    r"haven't|hadn't|without|refuse|deny|reject|fail\s+to)\b",
    re.IGNORECASE,
)


def normalize_number(token: str) -> float | None:
    """Convert a numeric token to a float, stripping commas/units.

    Returns None if it cannot be parsed.
    """
    if token is None:
        return None
    t = str(token).strip().lower()
    # Remove unit suffixes but keep the numeric part
    for unit in ("crore", "lakh", "million", "billion", "thousand"):
        if t.endswith(unit):
            t = t[: -len(unit)].strip()
    t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def extract_numbers(text: str) -> list[float]:
    """Return parsed numeric values found in text."""
    vals = []
    for m in _NUMBER_RE.findall(str(text)):
        v = normalize_number(m)
        if v is not None:
            vals.append(v)
    return vals


def extract_dates(text: str) -> list[str]:
    """Return date strings found in text (normalized to lowercase)."""
    return [m.group(0).lower() for m in _DATE_RE.finditer(str(text))]


def extract_years(text: str) -> list[int]:
    """Return 4-digit years found in text."""
    years = []
    for m in _YEAR_RE.findall(str(text)):
        try:
            years.append(int(m))
        except ValueError:
            pass
    return years


def has_negation(text: str) -> bool:
    return bool(_NEGATION_RE.search(str(text)))


def _word_set(text: str) -> set[str]:
    return set(str(text).lower().split())


# ---------------------------------------------------------------------------
# Pairwise features between a claim and one evidence passage
# ---------------------------------------------------------------------------
def pair_features(claim: str, evidence: str) -> dict:
    """Features comparing a single claim to a single evidence passage."""
    claim_nums = extract_numbers(claim)
    ev_nums = extract_numbers(evidence)
    claim_years = extract_years(claim)
    ev_years = extract_years(evidence)
    claim_dates = extract_dates(claim)
    ev_dates = extract_dates(evidence)

    claim_words = _word_set(claim)
    ev_words = _word_set(evidence)

    feat = {}

    # ---- Number features ----
    feat["claim_num_count"] = len(claim_nums)
    feat["ev_num_count"] = len(ev_nums)

    # Overlap: claim numbers approximately present in evidence
    overlap = 0
    for cn in claim_nums:
        for en in ev_nums:
            if abs(cn - en) <= max(1.0, 0.02 * abs(cn)):  # 2% tolerance
                overlap += 1
                break
    feat["num_overlap_count"] = overlap
    feat["num_overlap_ratio"] = (overlap / len(claim_nums)) if claim_nums else 0.0
    feat["has_num_match"] = 1.0 if overlap > 0 else 0.0

    # Numeric comparison direction
    greater = less = equal = 0
    for cn in claim_nums:
        for en in ev_nums:
            if abs(cn - en) <= max(1.0, 0.02 * abs(cn)):
                equal += 1
            elif en > cn:
                greater += 1
            elif en < cn:
                less += 1
    feat["num_greater_count"] = greater
    feat["num_less_count"] = less
    feat["num_equal_count"] = equal

    # ---- Date / year features ----
    feat["claim_year_count"] = len(claim_years)
    feat["ev_year_count"] = len(ev_years)
    year_overlap = len(set(claim_years) & set(ev_years))
    feat["year_overlap_count"] = year_overlap
    feat["has_year_match"] = 1.0 if year_overlap > 0 else 0.0

    date_overlap = len(set(claim_dates) & set(ev_dates))
    feat["date_overlap_count"] = date_overlap
    feat["has_date_match"] = 1.0 if date_overlap > 0 else 0.0

    # Temporal: evidence year before/after claim year
    yr_before = yr_after = 0
    for cy in claim_years:
        for ey in ev_years:
            if ey < cy:
                yr_before += 1
            elif ey > cy:
                yr_after += 1
    feat["ev_year_before_claim"] = yr_before
    feat["ev_year_after_claim"] = yr_after

    # ---- Negation ----
    feat["claim_negation"] = 1.0 if has_negation(claim) else 0.0
    feat["ev_negation"] = 1.0 if has_negation(evidence) else 0.0
    feat["negation_mismatch"] = (
        1.0 if has_negation(claim) != has_negation(evidence) else 0.0
    )

    # ---- Lexical overlap ----
    if claim_words:
        inter = len(claim_words & ev_words)
        feat["word_overlap_count"] = inter
        feat["word_overlap_ratio"] = inter / len(claim_words)
        feat["jaccard"] = inter / max(1, len(claim_words | ev_words))
    else:
        feat["word_overlap_count"] = 0
        feat["word_overlap_ratio"] = 0.0
        feat["jaccard"] = 0.0

    # Claim length (longer claims may be more specific)
    feat["claim_len"] = len(claim.split())
    feat["ev_len"] = len(evidence.split())

    return feat


@lru_cache(maxsize=None)
def _pair_features_cached(claim: str, evidence: str) -> dict:
    # Same passage is featurized again for every top_k in a sweep. Read-only.
    return pair_features(claim, evidence)


# ---------------------------------------------------------------------------
# Aggregation across multiple evidence passages
# ---------------------------------------------------------------------------
def aggregate_features(claim: str, evidences: list[dict]) -> dict:
    """Aggregate pair features across all evidence passages.

    For each feature we compute max, mean and (for counts) sum across passages.
    If there are no evidences, all features are zero (fallback case).
    """
    if not evidences:
        return _zero_features()

    passage_feats = [_pair_features_cached(claim, e.get("text", "")) for e in evidences]
    keys = passage_feats[0].keys()

    agg = {}
    for k in keys:
        vals = [f[k] for f in passage_feats]
        agg[k + "_max"] = max(vals)
        agg[k + "_mean"] = sum(vals) / len(vals)
        if k.endswith("_count") or k in ("claim_len", "ev_len"):
            agg[k + "_sum"] = sum(vals)
        agg[k + "_any"] = 1.0 if any(v > 0 for v in vals if isinstance(v, (int, float))) else 0.0

    # Number of evidence passages
    agg["n_evidence"] = float(len(evidences))
    return agg


def _zero_features() -> dict:
    """Return a zero feature vector for the no-evidence fallback case.

    Must produce the exact same key set as aggregate_features with evidence,
    so the feature dimension stays constant.
    """
    dummy = pair_features("", "")
    agg = {}
    for k in dummy:
        agg[k + "_max"] = 0.0
        agg[k + "_mean"] = 0.0
        agg[k + "_any"] = 0.0
        if k.endswith("_count") or k in ("claim_len", "ev_len"):
            agg[k + "_sum"] = 0.0
    agg["n_evidence"] = 0.0
    return agg


# ---------------------------------------------------------------------------
# Feature vectorization helpers
# ---------------------------------------------------------------------------
FEATURE_NAMES: list[str] | None = None


def fit_feature_names(claims_evidences):
    """Learn the canonical feature name list from sample data."""
    global FEATURE_NAMES
    sample = aggregate_features(claims_evidences[0][0], claims_evidences[0][1])
    FEATURE_NAMES = sorted(sample.keys())


def features_to_vector(feat: dict) -> list[float]:
    """Convert a feature dict to a vector in the canonical order."""
    if FEATURE_NAMES is None:
        raise RuntimeError("Feature names not fitted. Call fit_feature_names first.")
    return [float(feat.get(k, 0.0)) for k in FEATURE_NAMES]
