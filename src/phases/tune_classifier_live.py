"""Phase 3 experiment: train FeatureClassifier on LIVE BM25 train evidence
(to match test-time evidence quality), then tune thresholds on dev (live BM25).

This reduces the train/test evidence-quality distribution mismatch.
"""

from __future__ import annotations

import json
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.utils import (
    TRAIN_CLAIMS,
    VAL_CLAIMS,
    load_claims,
    norm,
    build_index_claim_pairs,
)
from src.retrieval import retrieve_for_claims, EVIDENCE_CORPUS
from src.classifier import FeatureClassifier, LABELS
from src.features import (
    aggregate_features,
    fit_feature_names,
    features_to_vector,
)
from sklearn.metrics import f1_score

CACHE_DIR = os.path.join(ROOT, '.cache')
MODEL_PATH = os.path.join(CACHE_DIR, 'feature_classifier_live.pkl')
THRESH_PATH = os.path.join(CACHE_DIR, 'best_thresholds_live.json')


def build_live_ce(claims, top_k=3, k1=1.5, b=0.75):
    """Build (claim, evidences, label) using live BM25 retrieval.

    Alignment is by position: retrieve_for_claims returns results in the same
    order as the input pairs, so we zip claims with retrieved results.
    """
    pairs = build_index_claim_pairs(claims)
    retrieved = retrieve_for_claims(
        pairs, top_k=top_k, corpus_path=EVIDENCE_CORPUS,
        k1=k1, b=b, use_pre_retrieved=None,
    )
    ce, labels = [], []
    for (idx, claim), item in zip(pairs, retrieved):
        ce.append((claim, item['evidences']))
        labels.append(norm(claims[idx].get('label', 'Conflicting')))
    return ce, labels


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)

    train = load_claims(TRAIN_CLAIMS)
    dev = load_claims(VAL_CLAIMS)

    print('Building live-BM25 train evidence...')
    train_ce, train_labels = build_live_ce(train)
    print('Train claims: ' + str(len(train_ce)))

    print('Building live-BM25 dev evidence...')
    dev_ce, dev_labels = build_live_ce(dev)
    print('Dev claims: ' + str(len(dev_ce)))

    fit_feature_names(train_ce)

    clf = FeatureClassifier(C=1.0, class_weight='balanced')
    clf.fit(train_ce, train_labels)
    print('FeatureClassifier trained on LIVE BM25 train evidence.')

    # Dev evaluation
    dev_preds = [clf.predict_verdict(c, e, thresholds={l: 1.0 for l in LABELS})
                 for c, e in dev_ce]
    dev_f1 = f1_score(dev_labels, dev_preds, labels=LABELS,
                      average='macro', zero_division=0)
    print('Dev macro-F1 (live BM25, default thresholds): ' + format(dev_f1, '.4f'))

    # Save
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({'clf': clf,
                     'feature_names': sorted(
                         aggregate_features(train_ce[0][0], train_ce[0][1]).keys())}, f)
    with open(THRESH_PATH, 'w') as f:
        json.dump({l: 1.0 for l in LABELS}, f, indent=2)
    print('Saved live model -> ' + MODEL_PATH)
    print('Dev macro-F1 (live BM25): ' + format(dev_f1, '.4f'))


if __name__ == '__main__':
    main()
