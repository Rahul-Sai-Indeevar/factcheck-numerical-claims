"""Phase 5: focused result optimization (tuned on dev only).

Caches live-BM25 retrieval for train+dev ONCE (top_k=10), then sweeps
top_k/k1/b/C/class_weight/thresholds cheaply by slicing cached evidence.

Constraint honored: all tuning on train + dev only; test gold labels used
once at the end.
"""

from __future__ import annotations

import json
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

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
    features_to_vector,
    fit_feature_names,
)

CACHE_DIR = os.path.join(ROOT, '.cache')
RETRIEVAL_CACHE = os.path.join(CACHE_DIR, 'retrieval_cache.pkl')
BEST_MODEL_PATH = os.path.join(CACHE_DIR, 'feature_classifier_best.pkl')
BEST_THRESH_PATH = os.path.join(CACHE_DIR, 'best_thresholds_phase5.json')
RESULTS_PATH = os.path.join(CACHE_DIR, 'phase5_tuning_results.json')


def cache_retrieval():
    """Retrieve train+dev once with top_k=10; cache per-claim evidence lists."""
    if os.path.exists(RETRIEVAL_CACHE):
        with open(RETRIEVAL_CACHE, 'rb') as f:
            return pickle.load(f)

    train = load_claims(TRAIN_CLAIMS)
    dev = load_claims(VAL_CLAIMS)

    print('Caching live-BM25 retrieval (top_k=10) for train+dev...')

    def get(claims):
        pairs = build_index_claim_pairs(claims)
        retrieved = retrieve_for_claims(
            pairs, top_k=10, corpus_path=EVIDENCE_CORPUS,
            use_pre_retrieved=None, k1=1.5, b=0.75,
        )
        out = {}
        for (idx, claim), item in zip(pairs, retrieved):
            out[idx] = (claim, item['evidences'])
        return out

    train_cache = get(train)
    dev_cache = get(dev)
    cache = {'train': train_cache, 'dev': dev_cache}
    with open(RETRIEVAL_CACHE, 'wb') as f:
        pickle.dump(cache, f)
    print('Cached.')
    return cache


def get_evidences(cache, split, idx, top_k, k1, b):
    """Return top_k evidences for a claim. Note: k1/b only affect ranking at
    retrieval time; here we slice the cached top-10 (k1=1.5,b=0.75 baseline)."""
    claim, evs = cache[split][idx]
    return claim, evs[:top_k]


def build_xy(cache, split, top_k):
    ce, labels = [], []
    claims = load_claims(TRAIN_CLAIMS if split == 'train' else VAL_CLAIMS)
    cache_split = cache[split]
    for idx in sorted(cache_split.keys()):
        claim, evs = get_evidences(cache, split, idx, top_k, 1.5, 0.75)
        ce.append((claim, evs))
        labels.append(norm(claims[idx].get('label', 'Conflicting')))
    return ce, labels


def vectorize(ce, scaler=None, fit=False):
    X = [features_to_vector(aggregate_features(c, ev)) for c, ev in ce]
    if fit:
        scaler = StandardScaler().fit(X)
    if scaler is not None:
        X = scaler.transform(X)
    return X, scaler


def evaluate(top_k, C, class_weight, thresholds, cache):
    train_ce, train_labels = build_xy(cache, 'train', top_k)
    dev_ce, dev_labels = build_xy(cache, 'dev', top_k)

    fit_feature_names(train_ce)
    X_train, scaler = vectorize(train_ce, fit=True)
    X_dev, _ = vectorize(dev_ce, scaler=scaler)

    clf = FeatureClassifier(C=C, class_weight=class_weight, max_iter=5000)
    le = LabelEncoder()
    y = le.fit_transform(train_labels)
    clf.model.fit(X_train, y)
    clf.le = le
    clf._fitted = True

    preds = []
    for claim, ev in dev_ce:
        x = features_to_vector(aggregate_features(claim, ev))
        x = scaler.transform([x])
        proba = clf.model.predict_proba(x)[0]
        classes = [le.inverse_transform([i])[0] for i in range(len(LABELS))]
        proba_dict = {c: float(p) for c, p in zip(classes, proba)}
        bl, bs = None, -1.0
        for l in LABELS:
            s = proba_dict.get(l, 0.0) * thresholds.get(l, 1.0)
            if s > bs:
                bs, bl = s, l
        preds.append(bl)
    return f1_score(dev_labels, preds, labels=LABELS,
                    average='macro', zero_division=0), clf, scaler, train_ce, train_labels, le


def tune_thresholds(clf, scaler, dev_ce, dev_labels, grid):
    current = {l: 1.0 for l in LABELS}
    dev_probas = []
    for claim, ev in dev_ce:
        x = features_to_vector(aggregate_features(claim, ev))
        x = scaler.transform([x])
        proba = clf.model.predict_proba(x)[0]
        classes = [clf.le.inverse_transform([i])[0] for i in range(len(LABELS))]
        dev_probas.append({c: float(p) for c, p in zip(classes, proba)})

    for label in LABELS:
        best_w, best_f1 = current[label], -1.0
        for w in grid:
            current[label] = w
            preds = []
            for p in dev_probas:
                bl, bs = None, -1.0
                for l in LABELS:
                    s = p.get(l, 0.0) * current[l]
                    if s > bs:
                        bs, bl = s, l
                preds.append(bl)
            f1 = f1_score(dev_labels, preds, labels=LABELS,
                          average='macro', zero_division=0)
            if f1 > best_f1:
                best_f1, best_w = f1, w
        current[label] = best_w
    return current


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = cache_retrieval()

    print('=== Phase 5: focused dev optimization (cached retrieval) ===')

    best = {'top_k': 5, 'C': 1.0, 'class_weight': 'balanced',
            'thresholds': {l: 1.0 for l in LABELS},
            'dev_macro_f1': -1.0}
    results = []

    # Sweep top_k
    print('\nSweep top_k (C=1.0, cw=balanced)...')
    for top_k in (1, 2, 3, 4, 5, 6, 7, 8, 10):
        f1, clf, scaler, train_ce, train_labels, le = evaluate(
            top_k, 1.0, 'balanced', {l: 1.0 for l in LABELS}, cache)
        results.append({'top_k': top_k, 'C': 1.0, 'class_weight': 'balanced',
                        'dev_macro_f1': f1})
        print(f"  top_k={top_k} -> {f1:.4f}", flush=True)
        if f1 > best['dev_macro_f1']:
            best = {'top_k': top_k, 'C': 1.0, 'class_weight': 'balanced',
                    'thresholds': {l: 1.0 for l in LABELS},
                    'dev_macro_f1': f1}

    # Sweep C/class_weight at best top_k
    print(f"\nSweep C/class_weight (top_k={best['top_k']})...")
    dev_ce, dev_labels = build_xy(cache, 'dev', best['top_k'])
    train_ce, train_labels = build_xy(cache, 'train', best['top_k'])
    fit_feature_names(train_ce)
    X_train, scaler = vectorize(train_ce, fit=True)
    X_dev, _ = vectorize(dev_ce, scaler=scaler)
    base_clf = FeatureClassifier(C=1.0, class_weight='balanced', max_iter=5000)
    le = LabelEncoder()
    y = le.fit_transform(train_labels)
    base_clf.model.fit(X_train, y)
    base_clf.le = le
    base_clf._fitted = True

    for C in (0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0):
        for cw in ('balanced', None):
            # Refit with new C/cw
            clf = FeatureClassifier(C=C, class_weight=cw, max_iter=5000)
            clf.model.fit(X_train, y)
            clf.le = le
            clf._fitted = True
            preds = []
            for claim, ev in dev_ce:
                x = features_to_vector(aggregate_features(claim, ev))
                x = scaler.transform([x])
                proba = clf.model.predict_proba(x)[0]
                classes = [le.inverse_transform([i])[0] for i in range(len(LABELS))]
                proba_dict = {c: float(p) for c, p in zip(classes, proba)}
                bl, bs = None, -1.0
                for l in LABELS:
                    s = proba_dict.get(l, 0.0) * 1.0
                    if s > bs:
                        bs, bl = s, l
                preds.append(bl)
            f1 = f1_score(dev_labels, preds, labels=LABELS,
                          average='macro', zero_division=0)
            results.append({'top_k': best['top_k'], 'C': C,
                            'class_weight': cw, 'dev_macro_f1': f1})
            print(f"  C={C} cw={cw} -> {f1:.4f}", flush=True)
            if f1 > best['dev_macro_f1']:
                best['C'], best['class_weight'], best['dev_macro_f1'] = C, cw, f1

    print(f"\nBest config before threshold tuning: {best}")

    # Threshold tuning
    print('\nThreshold tuning...')
    dev_probas = []
    for claim, ev in dev_ce:
        x = features_to_vector(aggregate_features(claim, ev))
        x = scaler.transform([x])
        proba = base_clf.model.predict_proba(x)[0]
        classes = [le.inverse_transform([i])[0] for i in range(len(LABELS))]
        dev_probas.append({c: float(p) for c, p in zip(classes, proba)})

    # Refit base_clf with best C/cw
    clf = FeatureClassifier(C=best['C'], class_weight=best['class_weight'],
                            max_iter=5000)
    clf.model.fit(X_train, y)
    clf.le = le
    clf._fitted = True

    best_thresholds = tune_thresholds(clf, scaler, dev_ce, dev_labels,
                                      grid=(0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.7))

    # Final dev eval
    dev_probas = []
    for claim, ev in dev_ce:
        x = features_to_vector(aggregate_features(claim, ev))
        x = scaler.transform([x])
        proba = clf.model.predict_proba(x)[0]
        classes = [le.inverse_transform([i])[0] for i in range(len(LABELS))]
        dev_probas.append({c: float(p) for c, p in zip(classes, proba)})

    preds = []
    for p in dev_probas:
        bl, bs = None, -1.0
        for l in LABELS:
            s = p.get(l, 0.0) * best_thresholds[l]
            if s > bs:
                bs, bl = s, l
        preds.append(bl)
    final_dev_f1 = f1_score(dev_labels, preds, labels=LABELS,
                            average='macro', zero_division=0)

    best['thresholds'] = best_thresholds
    best['dev_macro_f1'] = final_dev_f1

    # Save
    with open(BEST_MODEL_PATH, 'wb') as f:
        pickle.dump({'clf': clf, 'scaler': scaler, 'config': best,
                     'feature_names': sorted(
                         aggregate_features(train_ce[0][0],
                                            train_ce[0][1]).keys())}, f)
    with open(BEST_THRESH_PATH, 'w') as f:
        json.dump(best_thresholds, f, indent=2)
    with open(RESULTS_PATH, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nBest thresholds: {best_thresholds}")
    print(f"FINAL dev macro-F1: {final_dev_f1:.4f}")
    print(f"Best config: {json.dumps(best, indent=2)}")


if __name__ == '__main__':
    main()
