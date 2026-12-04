"""The verdict model: features -> StandardScaler -> LogisticRegression -> label weights.

Everything the pipeline needs at prediction time is in one object, `Verifier`,
saved to `models/verifier.pkl`. It does not depend on anything in `.cache/`.
"""

from __future__ import annotations

import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from src.features import _zero_features, aggregate_features

LABELS = ["True", "False", "Conflicting"]

# Canonical feature order. Same key set with or without evidence.
FEATURE_NAMES = sorted(_zero_features().keys())

# Feature groups, used for the ablation. n_evidence is always kept.
FEATURE_GROUPS = {
    "numeric": ("claim_num_count", "ev_num_count", "num_", "has_num_match"),
    "temporal": ("claim_year_count", "ev_year_count", "year_overlap", "has_year_match",
                 "date_overlap", "has_date_match", "ev_year_before", "ev_year_after"),
    "negation": ("claim_negation", "ev_negation", "negation_mismatch"),
    "lexical": ("word_overlap", "jaccard", "claim_len", "ev_len"),
}

THRESHOLD_GRID = (0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.7)


def group_of(name):
    for g, prefixes in FEATURE_GROUPS.items():
        if name.startswith(prefixes):
            return g
    return None


def columns_without(groups):
    """Indices of the feature columns that are not in any of `groups`."""
    groups = set(groups or ())
    return [i for i, n in enumerate(FEATURE_NAMES) if group_of(n) not in groups]


def featurize(claims_evidences):
    """[(claim, evidences)] -> (n, d) float matrix in FEATURE_NAMES order."""
    rows = []
    for claim, evs in claims_evidences:
        f = aggregate_features(claim, evs)
        rows.append([float(f.get(k, 0.0)) for k in FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64)


def weighted_argmax(proba, weights):
    """proba: (n, 3) in LABELS order. Returns a list of labels."""
    w = np.array([weights[l] for l in LABELS])
    return [LABELS[i] for i in np.argmax(proba * w, axis=1)]


def macro_f1(gold, pred):
    return f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)


def tune_weights(proba, gold, grid=THRESHOLD_GRID):
    """Coordinate ascent over one multiplicative weight per label, on dev."""
    w = {l: 1.0 for l in LABELS}
    for label in LABELS:
        best_v, best_f1 = w[label], -1.0
        for v in grid:
            w[label] = v
            f1 = macro_f1(gold, weighted_argmax(proba, w))
            if f1 > best_f1 + 1e-12:
                best_f1, best_v = f1, v
        w[label] = best_v
    return w


class Verifier:
    def __init__(self, C=0.3, class_weight="balanced", columns=None, config=None):
        self.C = C
        self.class_weight = class_weight
        self.columns = columns  # None = all features
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=5000)
        self.weights = {l: 1.0 for l in LABELS}
        self.config = dict(config or {})

    def _x(self, X):
        if self.columns is not None:
            X = X[:, self.columns]
        return X

    def fit(self, X, y):
        X = self.scaler.fit_transform(self._x(X))
        self.clf.fit(X, y)
        return self

    def proba(self, X):
        """(n, 3) probabilities in LABELS order."""
        p = self.clf.predict_proba(self.scaler.transform(self._x(X)))
        order = [list(self.clf.classes_).index(l) for l in LABELS]
        return p[:, order]

    def predict(self, X):
        return weighted_argmax(self.proba(X), self.weights)

    def predict_one(self, claim, evidences):
        return self.predict(featurize([(claim, evidences)]))[0]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
