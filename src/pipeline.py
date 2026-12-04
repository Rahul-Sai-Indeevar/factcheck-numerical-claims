"""End-to-end fact-checking pipeline (Phase 1 + Phase 2 + Phase 3).

Usage:
    python -m src.pipeline --split dev   # dev predictions + local score
    python -m src.pipeline --split test  # test predictions (submission file)

Outputs:
    predictions/dev_predictions.csv
    predictions/test_predictions.csv

Configuration (validated on dev macro-F1 via ablation):
    Retrieval:   k1=1.5, b=0.75, top_k=5, live BM25, no reranking
    Classifier:  FeatureClassifier (LogisticRegression on handcrafted
                 numeric/temporal/lexical features), trained on train
                 with live-BM25 evidence, thresholds tuned on dev (all 1.0).

Ablation (dev macro-F1):
    Feature + live BM25 k=5    = 0.4205  (best)
    Feature + live BM25 k=3    = 0.4151
    Feature + pre-retrieved k=3 = 0.3875
    Rule + live BM25 k=3       = 0.3094
    Rule + pre-retrieved k=3   = 0.2843
    NLI cross-encoder          = 0.2763 (rejected: worse + too slow)
    Decomp-question fusion     = 0.4045 (rejected: hurts performance)
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.classifier import (
    FeatureClassifier,
    LABELS,
    norm,
    predict_for_claims,
)
from src.classifier_rule import predict_verdict as rule_predict_verdict
from src.retrieval import retrieve_for_claims, EVIDENCE_CORPUS, load_pre_retrieved
from src.utils import (
    TEST_CLAIMS,
    VAL_CLAIMS,
    TRAIN_CLAIMS,
    TRAIN_BM25_MAP,
    VAL_BM25_MAP,
    build_index_claim_pairs,
    get_claim_label,
    load_claims,
)
from src.features import aggregate_features, features_to_vector, fit_feature_names

import json

PRED_DIR = os.path.join(ROOT, 'predictions')
CACHE_DIR = os.path.join(ROOT, '.cache')
# Best model (Phase 5 tuned on dev: top_k=4, C=0.3, class_weight=balanced)
BEST_MODEL_PATH = os.path.join(CACHE_DIR, 'feature_classifier_best.pkl')
BEST_THRESH_PATH = os.path.join(CACHE_DIR, 'best_thresholds_phase5.json')
MODEL_PATH_FALLBACK = os.path.join(CACHE_DIR, 'feature_classifier_live.pkl')
THRESH_PATH_FALLBACK = os.path.join(CACHE_DIR, 'best_thresholds.json')

# Best config (validated on dev macro-F1 ablation)
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
DEFAULT_TOP_K = 4
DEFAULT_C = 0.3


def load_trained_classifier(retrain=False):
    """Load the trained FeatureClassifier from cache, or train if missing.

    Prefers the Phase 5 best model (top_k=4, C=0.3, trained on live-BM25
    train evidence), falling back to the Phase 3 live-trained model.
    """
    candidates = [
        (BEST_MODEL_PATH, BEST_THRESH_PATH),
        (MODEL_PATH_FALLBACK, THRESH_PATH_FALLBACK),
    ]
    if not retrain:
        for mp, tp in candidates:
            if os.path.exists(mp) and os.path.exists(tp):
                with open(mp, 'rb') as f:
                    blob = pickle.load(f)
                clf = blob['clf']
                with open(tp) as f:
                    thresholds = {k: float(v) for k, v in json.load(f).items()}
                clf._fitted = True
                clf.scaler = blob.get('scaler')
                from src.features import fit_feature_names as _ffn
                _ffn([("x", [{"text": "dummy", "doc_id": "1", "score": 0.0, "rank": 1}])])
                return clf, thresholds

    # Train from scratch (fast; no downloads) using pre-retrieved train evidence
    from src.retrieval import load_pre_retrieved as _lpr
    train = load_claims(TRAIN_CLAIMS)
    train_pre = _lpr(TRAIN_BM25_MAP)
    ce, labels, _ = _build_xy(train, train_pre)
    fit_feature_names(ce)
    clf = FeatureClassifier(C=DEFAULT_C, class_weight='balanced')
    clf.fit(ce, labels)
    thresholds = {l: 1.0 for l in LABELS}
    return clf, thresholds


def json_load(path):
    import json
    with open(path) as f:
        return json.load(f)


def _build_xy(claims, pre_retrieved):
    ce, labels, indexes = [], [], []
    for item in claims:
        claim = item['claim']
        ev_passages = pre_retrieved.get(claim, [])
        evidences = [{'text': t, 'doc_id': str(i), 'score': 0.0, 'rank': i + 1}
                     for i, t in enumerate(ev_passages)]
        ce.append((claim, evidences))
        labels.append(norm(item.get('label', 'Conflicting')))
        indexes.append(item.get('index', len(indexes)))
    return ce, labels, indexes


def predict_with_clf(clf, thresholds, claim, evidences):
    """Predict using FeatureClassifier if fitted, else rule-based fallback."""
    if clf is not None and getattr(clf, '_fitted', False):
        return clf.predict_verdict(claim, evidences, thresholds)
    return rule_predict_verdict(claim, evidences)


def run_split(split, top_k=DEFAULT_TOP_K, k1=DEFAULT_K1, b=DEFAULT_B,
              use_rerank=False, use_pre_retrieved=False, retrain=False):
    if split == 'dev':
        claims = load_claims(VAL_CLAIMS)
    elif split == 'test':
        claims = load_claims(TEST_CLAIMS)
    else:
        raise ValueError('Unknown split: ' + str(split))

    pairs = build_index_claim_pairs(claims)

    # Pre-retrieved mappings only exist for dev/train; test uses live BM25.
    pre_retrieved = None
    if use_pre_retrieved and split == 'dev':
        pre_retrieved = load_pre_retrieved(VAL_BM25_MAP)

    # 1. Retrieve evidence (live BM25 with Phase 2 tuned params)
    retrieved = retrieve_for_claims(
        pairs,
        top_k=top_k,
        corpus_path=EVIDENCE_CORPUS,
        use_pre_retrieved=pre_retrieved,
        k1=k1,
        b=b,
        use_rerank=use_rerank,
        use_sub_questions=False,
    )

    # 2. Load / train classifier
    clf, thresholds = load_trained_classifier(retrain=retrain)

    # 3. Predict verdicts
    for item in retrieved:
        item['verdict'] = predict_with_clf(
            clf, thresholds, item.get('claim', ''), item.get('evidences', []))

    # 4. Write predictions CSV: index, claim, verdict
    os.makedirs(PRED_DIR, exist_ok=True)
    rows = []
    for item in retrieved:
        rows.append({
            'index': item['index'],
            'claim': item['claim'],
            'verdict': norm(item.get('verdict', 'Conflicting')),
        })
    df = pd.DataFrame(rows, columns=['index', 'claim', 'verdict'])
    out_path = os.path.join(PRED_DIR, split + '_predictions.csv')
    df.to_csv(out_path, index=False)
    print('Wrote ' + out_path + ' (' + str(len(df)) + ' rows)')

    # 5. If gold labels available (dev), score locally
    if split == 'dev':
        gold = [get_claim_label(c) for c in claims]
        from sklearn.metrics import f1_score, classification_report, confusion_matrix

        preds = [norm(r['verdict']) for r in rows]
        print('\n--- Dev evaluation (macro-F1) ---')
        print(classification_report(gold, preds, labels=LABELS, digits=4, zero_division=0))
        print('Confusion matrix (rows=gold, cols=pred): [True, False, Conflicting]')
        print(confusion_matrix(gold, preds, labels=LABELS))
        print('Macro-F1: ' + format(
            f1_score(gold, preds, labels=LABELS, average='macro'), '.4f'))

    return df


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['dev', 'test'], default='dev')
    ap.add_argument('--top_k', type=int, default=DEFAULT_TOP_K)
    ap.add_argument('--k1', type=float, default=DEFAULT_K1)
    ap.add_argument('--b', type=float, default=DEFAULT_B)
    ap.add_argument('--rerank', action='store_true', default=False)
    ap.add_argument('--use-pre-retrieved', action='store_true', default=False,
                    help='use project pre-retrieved mappings (dev only)')
    ap.add_argument('--retrain', action='store_true', default=False,
                    help='retrain classifier instead of loading cache')
    args = ap.parse_args()
    run_split(
        args.split,
        top_k=args.top_k,
        k1=args.k1,
        b=args.b,
        use_rerank=args.rerank,
        use_pre_retrieved=args.use_pre_retrieved,
        retrain=args.retrain,
    )
