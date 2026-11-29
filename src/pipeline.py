"""End-to-end fact-checking pipeline (Phase 1 baseline + Phase 2 retrieval tuning).

Usage:
    python -m src.pipeline --split dev   # dev predictions + local score
    python -m src.pipeline --split test  # test predictions (submission file)

Outputs:
    predictions/dev_predictions.csv
    predictions/test_predictions.csv

Best retrieval config selected on dev by end-task macro-F1:
    k1=1.5, b=0.75, top_k=3, live BM25, no reranking.
    (MRR@5 tuning suggested k1=1.2/top_k=5, but macro-F1 is maximized by
    k1=1.5/b=0.75/k=3, showing the retrieval proxy MRR does not perfectly
    align with the end-task macro-F1.)
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.classifier import predict_for_claims
from src.retrieval import retrieve_for_claims, EVIDENCE_CORPUS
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

# Best config (validated on dev macro-F1)
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
DEFAULT_TOP_K = 3


def run_split(split, top_k=DEFAULT_TOP_K, k1=DEFAULT_K1, b=DEFAULT_B,
              use_rerank=False, use_pre_retrieved=False):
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
        from src.retrieval import load_pre_retrieved, VAL_BM25_MAP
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
    ap.add_argument('--top_k', type=int, default=DEFAULT_TOP_K)
    ap.add_argument('--k1', type=float, default=DEFAULT_K1)
    ap.add_argument('--b', type=float, default=DEFAULT_B)
    ap.add_argument('--rerank', action='store_true', default=False)
    ap.add_argument('--use-pre-retrieved', action='store_true', default=False,
                    help='use project pre-retrieved mappings (dev only)')
    args = ap.parse_args()
    run_split(
        args.split,
        top_k=args.top_k,
        k1=args.k1,
        b=args.b,
        use_rerank=args.rerank,
        use_pre_retrieved=args.use_pre_retrieved,
    )
