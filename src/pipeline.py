"""End-to-end fact-checking pipeline (Phase 1 baseline)."""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.classifier import predict_for_claims
from src.retrieval import (
    retrieve_for_claims,
    load_pre_retrieved,
    VAL_BM25_MAP,
)
from src.utils import (
    TEST_CLAIMS,
    VAL_CLAIMS,
    build_index_claim_pairs,
    get_claim_label,
    load_claims,
    norm,
)

PRED_DIR = os.path.join(ROOT, 'predictions')
LABELS = ['True', 'False', 'Conflicting']


def run_split(split, top_k=3):
    if split == 'dev':
        claims = load_claims(VAL_CLAIMS)
        # Use the pre-retrieved BM25 mappings for dev (fast, provided by the project)
        pre_retrieved = load_pre_retrieved(VAL_BM25_MAP)
    elif split == 'test':
        claims = load_claims(TEST_CLAIMS)
        pre_retrieved = None  # test has no pre-retrieved evidence; use live BM25
    else:
        raise ValueError('Unknown split: ' + str(split))

    pairs = build_index_claim_pairs(claims)

    # 1. Retrieve evidence
    retrieved = retrieve_for_claims(pairs, top_k=top_k, use_pre_retrieved=pre_retrieved)

    # 2. Predict verdicts
    predicted = predict_for_claims(retrieved)

    # 3. Write predictions CSV: index, claim, verdict
    os.makedirs(PRED_DIR, exist_ok=True)
    rows = []
    for item in predicted:
        rows.append({
            'index': item['index'],
            'claim': item['claim'],
            'verdict': norm(item.get('verdict', 'Conflicting')),
        })
    df = pd.DataFrame(rows, columns=['index', 'claim', 'verdict'])
    out_path = os.path.join(PRED_DIR, split + '_predictions.csv')
    df.to_csv(out_path, index=False)
    print('Wrote ' + out_path + ' (' + str(len(df)) + ' rows)')

    # 4. If gold labels available (dev), score locally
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
    ap.add_argument('--top_k', type=int, default=3)
    args = ap.parse_args()
    run_split(args.split, top_k=args.top_k)
