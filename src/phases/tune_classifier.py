"""Phase 3: train + tune the verdict classifier.

Trains FeatureClassifier (LogisticRegression on handcrafted features) on the
train split using pre-retrieved evidence, then tunes per-label threshold
weights on dev to maximize macro-F1.

Artifacts saved to .cache/:
  - feature_classifier.pkl  (trained model + feature names)
  - best_thresholds.json    (tuned threshold weights)
"""

from __future__ import annotations

import json
import os
import pickle

import numpy as np
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in __import__("sys").path:
    __import__("sys").path.insert(0, ROOT)

from src.utils import (
    TRAIN_CLAIMS,
    VAL_CLAIMS,
    TRAIN_BM25_MAP,
    VAL_BM25_MAP,
    load_claims,
    load_json,
    norm,
)
from src.retrieval import load_pre_retrieved
from src.classifier import FeatureClassifier, LABELS
from src.features import (
    aggregate_features,
    fit_feature_names,
    features_to_vector,
)

CACHE_DIR = os.path.join(ROOT, ".cache")
MODEL_PATH = os.path.join(CACHE_DIR, "feature_classifier.pkl")
THRESH_PATH = os.path.join(CACHE_DIR, "best_thresholds.json")


def build_xy(claims, pre_retrieved):
    """Return (claims_evidences, labels, indexes) using pre-retrieved evidence."""
    ce, labels, indexes = [], [], []
    for item in claims:
        claim = item["claim"]
        ev_passages = pre_retrieved.get(claim, [])
        evidences = [{"text": t, "doc_id": str(i), "score": 0.0, "rank": i + 1}
                     for i, t in enumerate(ev_passages)]
        ce.append((claim, evidences))
        labels.append(norm(item.get("label", "Conflicting")))
        indexes.append(item.get("index", len(indexes)))
    return ce, labels, indexes


def tune_thresholds(clf, dev_ce, dev_labels, grid=None):
    """Search per-label threshold weights to maximize macro-F1 on dev."""
    if grid is None:
        grid = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

    # Dev probabilities
    dev_probas = []
    for claim, ev in dev_ce:
        dev_probas.append(clf.predict_proba_dict(claim, ev))

    best = {"thresholds": {l: 1.0 for l in LABELS}, "macro_f1": -1.0}

    # Coordinate descent over each label's weight
    current = {l: 1.0 for l in LABELS}
    for label in LABELS:
        best_w = current[label]
        best_f1 = -1.0
        for w in grid:
            current[label] = w
            preds = []
            for p in dev_probas:
                best_label, best_score = None, -1.0
                for l in LABELS:
                    s = p.get(l, 0.0) * current[l]
                    if s > best_score:
                        best_score = s
                        best_label = l
                preds.append(best_label)
            f1 = f1_score(dev_labels, preds, labels=LABELS, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_w = w
        current[label] = best_w

    # Evaluate best
    preds = []
    for p in dev_probas:
        best_label, best_score = None, -1.0
        for l in LABELS:
            s = p.get(l, 0.0) * current[l]
            if s > best_score:
                best_score = s
                best_label = l
        preds.append(best_label)
    best["thresholds"] = current
    best["macro_f1"] = f1_score(dev_labels, preds, labels=LABELS, average="macro", zero_division=0)
    return best, current, dev_probas, preds


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)

    # 1. Load train + pre-retrieved evidence
    train = load_claims(TRAIN_CLAIMS)
    train_pre = load_pre_retrieved(TRAIN_BM25_MAP)
    train_ce, train_labels, _ = build_xy(train, train_pre)
    print("Train claims: " + str(len(train_ce)))

    # 2. Fit feature names
    fit_feature_names(train_ce)

    # 3. Train FeatureClassifier
    clf = FeatureClassifier(C=1.0, class_weight="balanced")
    clf.fit(train_ce, train_labels)
    print("FeatureClassifier trained on train set.")

    # 4. Load dev + pre-retrieved evidence
    dev = load_claims(VAL_CLAIMS)
    dev_pre = load_pre_retrieved(VAL_BM25_MAP)
    dev_ce, dev_labels, _ = build_xy(dev, dev_pre)
    print("Dev claims: " + str(len(dev_ce)))

    # 5. Baseline (default thresholds = 1.0)
    base_preds = []
    for claim, ev in dev_ce:
        base_preds.append(clf.predict_verdict(claim, ev, thresholds={l: 1.0 for l in LABELS}))
    base_f1 = f1_score(dev_labels, base_preds, labels=LABELS, average="macro", zero_division=0)
    print("Dev macro-F1 (default thresholds): " + format(base_f1, ".4f"))

    # 6. Tune thresholds on dev
    best, thresholds, dev_probas, tuned_preds = tune_thresholds(clf, dev_ce, dev_labels)
    print("Dev macro-F1 (tuned thresholds):   " + format(best["macro_f1"], ".4f"))
    print("Best thresholds: " + json.dumps(thresholds))

    # 7. Save artifacts
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"clf": clf, "feature_names": sorted(
            aggregate_features(train_ce[0][0], train_ce[0][1]).keys())}, f)
    with open(THRESH_PATH, "w") as f:
        json.dump(thresholds, f, indent=2)
    print("Saved model -> " + MODEL_PATH)
    print("Saved thresholds -> " + THRESH_PATH)


if __name__ == "__main__":
    main()
