"""Verdict classification (Phase 3).

Multiple classifier backends, all normalizing output to True / False /
Conflicting:

  1. RuleClassifier   - heuristic number/date overlap (Phase 1 baseline)
  2. FeatureClassifier- LogisticRegression on handcrafted numeric/temporal/
                        lexical features (no downloads, fully reproducible)
  3. NLIClassifier    - optional zero-shot cross-encoder NLI (needs internet
                        to download the model the first time)

Each backend exposes ``predict_verdict(claim, evidences) -> str`` and, where
applicable, ``predict_proba`` for threshold tuning.  The recommended Phase 3
backend is ``FeatureClassifier`` trained on train labels; thresholds are tuned
on dev to maximize macro-F1.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from src.classifier_rule import predict_verdict as rule_predict_verdict
from src.features import (
    aggregate_features,
    features_to_vector,
    fit_feature_names,
    pair_features,
)

LABELS = ["True", "False", "Conflicting"]


def norm(x):
    """Normalize a raw prediction/label to True / False / Conflicting."""
    x = str(x).strip()
    if x.lower() in {"conflicting", "half true/false"}:
        return "Conflicting"
    return x.capitalize()


# ===========================================================================
# 1. Rule-based classifier (Phase 1 baseline, kept as fallback)
# ===========================================================================
class RuleClassifier:
    """Heuristic: number overlap -> True, conflicting numbers -> False,
    no evidence/numbers -> Conflicting."""

    def predict_verdict(self, claim, evidences):
        return rule_predict_verdict(claim, evidences)

    def predict_proba(self, claim, evidences):
        """Return a pseudo-probability dict (one-hot)."""
        v = self.predict_verdict(claim, evidences)
        return {l: (1.0 if l == v else 0.0) for l in LABELS}


# ===========================================================================
# 2. Feature-based LogisticRegression classifier (recommended)
# ===========================================================================
class FeatureClassifier:
    """LogisticRegression over handcrafted claim×evidence features.

    Trained on train labels.  No model downloads required.
    """

    def __init__(self, C=1.0, max_iter=5000, class_weight="balanced", scaler=None):
        self.model = LogisticRegression(
            C=C, max_iter=max_iter, class_weight=class_weight,
            solver="lbfgs",
        )
        self.le = LabelEncoder()
        self.scaler = scaler
        self._fitted = False

    def _build_xy(self, claims_evidences, labels=None):
        """claims_evidences: list of (claim, evidences)"""
        X = [features_to_vector(aggregate_features(c, ev)) for c, ev in claims_evidences]
        X = np.array(X, dtype=float)
        if labels is None:
            return X
        y = self.le.fit_transform([norm(l) for l in labels])
        return X, y

    def fit(self, claims_evidences, labels):
        X, y = self._build_xy(claims_evidences, labels)
        self.model.fit(X, y)
        self._fitted = True
        return self

    def predict_proba_dict(self, claim, evidences):
        if not self._fitted:
            raise RuntimeError("FeatureClassifier not fitted yet.")
        x = features_to_vector(aggregate_features(claim, evidences))
        x = np.array([x], dtype=float)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        proba = self.model.predict_proba(x)[0]
        classes = [self.le.inverse_transform([i])[0] for i in range(len(LABELS))]
        # Ensure all three labels present
        out = {l: 0.0 for l in LABELS}
        for c, p in zip(classes, proba):
            out[c] = float(p)
        return out

    def predict_verdict(self, claim, evidences, thresholds=None):
        proba = self.predict_proba_dict(claim, evidences)
        return self._apply_thresholds(proba, thresholds)

    @staticmethod
    def _apply_thresholds(proba, thresholds=None):
        """Pick the label with highest adjusted score = proba * threshold_weight.

        thresholds: dict label -> weight multiplier (default 1.0).
        """
        if thresholds is None:
            thresholds = {l: 1.0 for l in LABELS}
        best_label, best_score = None, -1.0
        for l in LABELS:
            score = proba.get(l, 0.0) * float(thresholds.get(l, 1.0))
            if score > best_score:
                best_score = score
                best_label = l
        return best_label


# ===========================================================================
# 3. Optional NLI zero-shot classifier (cross-encoder)
# ===========================================================================
class NLIClassifier:
    """Zero-shot NLI: premise = evidence, hypothesis = claim.

    entailment   -> True
    contradiction-> False
    neutral      -> Conflicting

    Requires ``sentence-transformers`` (or transformers + torch).  The model is
    downloaded from HuggingFace on first use (needs internet).  Falls back to
    the rule-based classifier if unavailable.
    """

    def __init__(self, model_name="cross-encoder/nli-deberta-base", device=None):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._available = None

    def _ensure(self):
        if self._available is not None:
            return self._available
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, device=self.device)
            self._available = True
        except Exception:
            self._available = False
        return self._available

    def predict_verdict(self, claim, evidences, thresholds=None):
        if not self._ensure():
            return RuleClassifier().predict_verdict(claim, evidences)
        if not evidences:
            return "Conflicting"

        premise = " ".join(e.get("text", "") for e in evidences)
        hypothesis = claim
        try:
            scores = self._model.predict([(premise, hypothesis)])
            # scores shape: [n_labels] in model label order
            labels = self._model.config.id2label if hasattr(self._model, "config") else {}
            # Map by standard NLI label names present in scores
            label_map = {"entailment": "True", "contradiction": "False", "neutral": "Conflicting"}
            proba = {l: 0.0 for l in LABELS}
            # CrossEncoder returns raw scores; convert via softmax
            scores = np.array(scores, dtype=float)
            if scores.ndim == 1:
                scores = scores.reshape(1, -1)
            exp = np.exp(scores - scores.max(axis=1, keepdims=True))
            softmax = exp / exp.sum(axis=1, keepdims=True)
            # Try to read label order from model config
            config_labels = []
            if hasattr(self._model, "config") and hasattr(self._model.config, "id2label"):
                config_labels = [self._model.config.id2label[i].lower() for i in range(scores.shape[1])]
            else:
                config_labels = ["entailment", "neutral", "contradiction"]
            for i, lab in enumerate(config_labels):
                lab = lab.lower()
                if lab in label_map:
                    proba[label_map[lab]] = float(softmax[0][i])
            return self._apply_thresholds(proba, thresholds)
        except Exception:
            return RuleClassifier().predict_verdict(claim, evidences)

    @staticmethod
    def _apply_thresholds(proba, thresholds=None):
        if thresholds is None:
            thresholds = {l: 1.0 for l in LABELS}
        best_label, best_score = None, -1.0
        for l in LABELS:
            score = proba.get(l, 0.0) * float(thresholds.get(l, 1.0))
            if score > best_score:
                best_score = score
                best_label = l
        return best_label


# ===========================================================================
# Convenience: default classifier (feature-based, no download)
# ===========================================================================
_default_clf = None


def get_default_classifier():
    """Lazily build the default FeatureClassifier."""
    global _default_clf
    if _default_clf is None:
        _default_clf = FeatureClassifier()
    return _default_clf


def predict_verdict(claim, evidences, thresholds=None):
    """Default entry point: FeatureClassifier if fitted, else rule-based."""
    clf = get_default_classifier()
    if clf._fitted:
        return clf.predict_verdict(claim, evidences, thresholds)
    return RuleClassifier().predict_verdict(claim, evidences)


def predict_for_claims(claims_with_evidence, thresholds=None):
    """Add a "verdict" key to each {index, claim, evidences} dict."""
    for item in claims_with_evidence:
        item["verdict"] = predict_verdict(
            item.get("claim", ""), item.get("evidences", []), thresholds
        )
    return claims_with_evidence


# Backward-compatible alias (Phase 1 used predict_for_claims from this module)
__all__ = [
    "RuleClassifier",
    "FeatureClassifier",
    "NLIClassifier",
    "predict_verdict",
    "predict_for_claims",
    "norm",
    "LABELS",
]
